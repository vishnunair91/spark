"""Speech input for a push-to-talk assistant: utterance segmentation + Whisper.

Portable: needs only numpy, plus openai-whisper (the `whisper` package) for
the transcriber. No project imports. Copy the file anywhere.

  SpeechSegmenter     continuous 16 kHz mono PCM in -> utterance segments out.
                      Splits at pauses; an operator who never pauses is cut at
                      the quietest moment near max_segment_s, so audio keeps
                      flowing to the recogniser in bounded pieces and no speech
                      is dropped between pieces.
  WhisperTranscriber  one segment in -> text out (whisper, "turbo" model).
                      Runs in its own process by default, so a host program
                      that is busy in Python (a real-time pipeline) is not
                      slowed down while speech is being transcribed.
"""

import logging
import multiprocessing
import os
import time
from collections import deque

import numpy as np

LOG = logging.getLogger("speech")

SAMPLE_RATE = 16000


def voiced_s(audio, sample_rate=SAMPLE_RATE, frame_ms=30, low_hz=70.0, high_hz=400.0,
             min_peak=0.5, min_rms=0.003):
    """Seconds of the audio that sound voiced: frames that repeat themselves
    at a speaking pitch (the vowels of any spoken word). A knock, a click,
    a rustle or hiss has none, however loud it is."""
    audio = np.asarray(audio, dtype=np.float32)
    frame = int(sample_rate * frame_ms / 1000)
    lags = slice(int(sample_rate / high_hz), int(sample_rate / low_hz) + 1)
    voiced = 0
    for start in range(0, len(audio) - frame + 1, frame):
        piece = audio[start:start + frame]
        piece = piece - piece.mean()
        energy = float(np.dot(piece, piece))
        if energy < frame * min_rms * min_rms:
            continue
        # Autocorrelation, each lag scaled for the samples it has left.
        correlation = np.correlate(piece, piece, "full")[frame - 1:]
        scaled = correlation[lags] / energy * frame / (frame - np.arange(lags.start, lags.stop))
        voiced += bool(scaled.max() >= min_peak)
    return voiced * frame / sample_rate


class SpeechSegmenter:
    """Energy-based endpointing over a stream of int16 PCM.

    feed(pcm) returns the segments completed by that audio; flush() ends the
    stream (talk button released). Each segment is a dict:
      {"audio": float32 array in [-1, 1], "start_s": float, "duration_s": float,
       "ended_by": "silence" | "forced" | "flush"}
    "forced" means the speaker was still talking when the piece was cut, so
    the next segment continues the same utterance.

    Anything louder than the threshold is kept as speech. Steady loud noise
    therefore never ends a segment by "silence" - it is cut by length instead
    and left for the recogniser to judge, because discarding it here could
    discard a steady voice. A finished segment with no voiced sound in it at
    all (less than min_voiced_s: a knock, a key click, a rustle) is dropped:
    the recogniser needs seconds for every piece, and would spend them on
    noise while real speech waits. (Whispering has no voiced sound either.)"""

    def __init__(self, sample_rate=SAMPLE_RATE, frame_ms=30, min_rms=250.0, speech_ratio=3.0,
                 end_silence_s=0.7, max_segment_s=20.0, pre_roll_s=0.3, tail_s=0.2,
                 min_speech_s=0.25, min_voiced_s=0.12):
        self.sample_rate = sample_rate
        self.min_voiced_s = min_voiced_s
        self.frame = int(sample_rate * frame_ms / 1000)
        self.frame_s = self.frame / sample_rate
        self.min_rms = min_rms
        self.speech_ratio = speech_ratio
        self.end_silence_frames = max(1, round(end_silence_s / self.frame_s))
        self.max_frames = max(2, int(max_segment_s / self.frame_s))
        self.tail_frames = max(1, round(tail_s / self.frame_s))
        self.min_speech_frames = max(1, round(min_speech_s / self.frame_s))
        self._pre_roll = deque(maxlen=max(1, round(pre_roll_s / self.frame_s)))
        self._remainder = np.empty(0, dtype=np.int16)
        self._noise = min_rms / speech_ratio
        self._frames = []   # frames of the segment being built
        self._levels = []   # RMS per frame
        self._speech = []   # speech flag per frame
        self._silence_run = 0
        self._consumed = 0  # samples turned into frames so far (stream clock)
        self._segment_start = 0

    @property
    def buffered_s(self):
        return len(self._frames) * self.frame_s

    def feed(self, pcm):
        samples = np.concatenate((self._remainder, np.asarray(pcm, dtype=np.int16)))
        usable = len(samples) - len(samples) % self.frame
        self._remainder = samples[usable:]
        segments = []
        for offset in range(0, usable, self.frame):
            segment = self._push_frame(samples[offset:offset + self.frame])
            if segment is not None:
                segments.append(segment)
        return segments

    def flush(self):
        """End of the stream: emit whatever speech is still buffered."""
        if len(self._remainder) and self._frames:
            self._frames.append(self._remainder)
            self._levels.append(0.0)
            self._speech.append(False)
        self._remainder = np.empty(0, dtype=np.int16)
        segment = self._emit(len(self._frames), "flush") if self._frames else None
        self._frames, self._levels, self._speech = [], [], []
        self._silence_run = 0
        self._pre_roll.clear()
        return [segment] if segment is not None else []

    def _push_frame(self, frame):
        level = float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)))
        speaking = level > max(self.min_rms, self._noise * self.speech_ratio)
        self._consumed += len(frame)
        if not speaking:
            self._noise = 0.95 * self._noise + 0.05 * level
        if not self._frames:
            if not speaking:
                self._pre_roll.append(frame)
                return None
            # Speech starts: keep a little audio from before it so the first
            # consonant is not clipped.
            self._frames = list(self._pre_roll) + [frame]
            self._levels = [0.0] * len(self._pre_roll) + [level]
            self._speech = [False] * len(self._pre_roll) + [True]
            self._segment_start = self._consumed - sum(len(f) for f in self._frames)
            self._pre_roll.clear()
            self._silence_run = 0
            return None
        self._frames.append(frame)
        self._levels.append(level)
        self._speech.append(speaking)
        self._silence_run = 0 if speaking else self._silence_run + 1
        if self._silence_run >= self.end_silence_frames:
            keep = len(self._frames) - self._silence_run + self.tail_frames
            segment = self._emit(keep, "silence")
            self._frames, self._levels, self._speech = [], [], []
            self._silence_run = 0
            return segment
        if len(self._frames) >= self.max_frames:
            return self._force_cut()
        return None

    def _force_cut(self):
        """Non-stop speech: cut at the quietest frame of the last two seconds
        (least likely to be mid-word) and carry the rest into the next piece."""
        window = min(len(self._frames) // 2, round(2.0 / self.frame_s))
        start = len(self._frames) - window
        cut = start + int(np.argmin(self._levels[start:])) + 1
        segment = self._emit(cut, "forced")
        self._segment_start += sum(len(f) for f in self._frames[:cut])
        self._frames = self._frames[cut:]
        self._levels = self._levels[cut:]
        self._speech = self._speech[cut:]
        self._silence_run = 0
        if not any(self._speech):
            self._pre_roll.extend(self._frames[-self._pre_roll.maxlen:])
            self._frames, self._levels, self._speech = [], [], []
        return segment

    def _emit(self, frame_count, ended_by):
        if sum(self._speech[:frame_count]) < self.min_speech_frames:
            return None  # a click or bump, not speech
        audio = np.concatenate(self._frames[:frame_count]).astype(np.float32) / 32768.0
        if self.min_voiced_s and voiced_s(audio, self.sample_rate) < self.min_voiced_s:
            return None  # loud, but nothing voiced in it: not somebody speaking
        return {"audio": audio, "start_s": self._segment_start / self.sample_rate,
                "duration_s": len(audio) / self.sample_rate, "ended_by": ended_by}


class WhisperTranscriber:
    """Segment -> text with the `whisper` package. load() must succeed before use.

    The model file is fetched by the whisper package itself on first use and
    kept in download_root (default ~/.cache/whisper; about 1.5 GB for turbo).
    device "auto" uses an NVIDIA GPU when the installed torch supports it,
    otherwise the CPU. Not thread-safe: call transcribe() from one thread.

    Decoding settings were chosen by measuring word recall on long speech:
    - no vocabulary hint (initial_prompt): with one, the turbo model skipped
      several seconds of speech in pieces that start mid-sentence;
    - without_timestamps: each call is one pass over one 30 s window. The
      default timestamp mode re-decodes whatever follows its last timestamp
      as a tiny extra window, which was seen to come back empty (a lost word).
    Callers must therefore pass at most 30 s of audio per call."""

    def __init__(self, model="turbo", device="auto", language="en", download_root=None,
                 isolate=True, threads=None, load_timeout_s=3600.0, reply_timeout_s=180.0):
        self.model_name = model
        self.device = device
        self.language = language
        self.download_root = download_root
        # isolate: run Whisper in a worker process. In-process, its decoding
        # loop competes for the interpreter with the host's own threads
        # (measured: a radar pipeline fell 3 s behind during long speech).
        self.isolate = isolate
        # CPU threads for the worker; the rest stay free for the host.
        self.threads = threads or max(2, (os.cpu_count() or 4) // 3)
        self.load_timeout_s = load_timeout_s   # includes the first-use download
        self.reply_timeout_s = reply_timeout_s
        self.active_device = None
        self._model = None
        self._process = None
        self._pipe = None

    def load(self):
        if self.isolate:
            self._start_worker()
        else:
            self._load_model()
        LOG.info("Whisper model %s loaded on %s%s", self.model_name, self.active_device,
                 f" (worker process, {self.threads} threads)" if self.isolate else "")

    def _load_model(self):
        try:
            import torch
            import whisper
        except ImportError as error:
            raise RuntimeError("the whisper package is not installed "
                               "(pip install openai-whisper)") from error
        device = self.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = whisper.load_model(self.model_name, device=device,
                                         download_root=self.download_root)
        self.active_device = device
        self._decode(np.zeros(SAMPLE_RATE, dtype=np.float32))  # first call is slow

    def _decode(self, audio):
        result = self._model.transcribe(
            np.ascontiguousarray(audio, dtype=np.float32), language=self.language,
            condition_on_previous_text=False, without_timestamps=True,
            fp16=self.active_device == "cuda", verbose=None)
        parts = []
        for segment in result["segments"]:
            # Whisper invents text for noise; such pieces score as "no speech"
            # with low confidence.
            if segment["no_speech_prob"] > 0.6 and segment["avg_logprob"] < -0.8:
                continue
            parts.append(segment["text"].strip())
        return " ".join(part for part in parts if part)

    def _start_worker(self):
        context = multiprocessing.get_context("spawn")
        self._pipe, child = context.Pipe()
        self._process = context.Process(
            target=_whisper_worker, name="whisper-worker", daemon=True,
            args=(child, self.model_name, self.device, self.language, self.download_root,
                  self.threads))
        self._process.start()
        child.close()
        kind, value = self._reply(self.load_timeout_s)
        if kind != "ready":
            self.close()
            raise RuntimeError(value)
        self.active_device = value

    def _reply(self, timeout_s):
        deadline = time.monotonic() + timeout_s
        try:
            while not self._pipe.poll(0.25):
                if not self._process.is_alive():
                    raise RuntimeError("the Whisper worker process stopped")
                if time.monotonic() > deadline:
                    raise RuntimeError("the Whisper worker process did not answer in time")
            return self._pipe.recv()
        except (EOFError, OSError) as error:
            raise RuntimeError("the Whisper worker process stopped") from error

    def transcribe(self, audio):
        """Text of one segment ("" when it holds no recognisable speech).

        Raises RuntimeError when the speech could not be transcribed, so the
        caller can report it instead of mistaking it for silence."""
        if not self.isolate:
            return self._decode(audio)
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        for attempt in (1, 2):
            try:
                self._pipe.send(audio)
                kind, value = self._reply(self.reply_timeout_s)
                if kind == "text":
                    return value
                raise RuntimeError(value)
            except (RuntimeError, OSError) as error:
                if attempt == 2:
                    raise RuntimeError(str(error)) from error
                LOG.warning("Whisper worker failed (%s); restarting it once", error)
                self.close()
                self._start_worker()

    def close(self):
        if self._process is not None:
            try:
                self._pipe.send(None)
            except OSError:
                pass
            self._process.join(2.0)
            if self._process.is_alive():
                self._process.terminate()
            self._pipe.close()
            self._process = self._pipe = None


def _whisper_worker(pipe, model, device, language, download_root, threads):
    """Body of the worker process: load once, then audio in -> text out."""
    try:
        import torch
        torch.set_num_threads(threads)
        engine = WhisperTranscriber(model, device, language, download_root, isolate=False)
        engine._load_model()
        pipe.send(("ready", engine.active_device))
    except Exception as error:  # reported to the parent, which decides what to do
        pipe.send(("error", f"{type(error).__name__}: {error}"))
        return
    while True:
        try:
            audio = pipe.recv()
        except (EOFError, OSError):
            return  # the parent process is gone
        if audio is None:
            return
        try:
            pipe.send(("text", engine._decode(audio)))
        except Exception as error:
            pipe.send(("error", f"{type(error).__name__}: {error}"))
