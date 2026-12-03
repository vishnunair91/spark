"""Micro-Doppler gait analysis: detects walking humans from limb motion.

A rigid machine moves every reflector at the same radial velocity. A walking
human is not rigid: the torso advances steadily while arms and legs swing,
so the per-point Doppler of a human cluster oscillates around the torso line
at the limb cadence (roughly twice the stride rate - each leg swings forward
AND back per stride cycle). That time-frequency signature cannot be produced
by trucks, rocks or walls, which makes it a physically grounded "this is a
person" confirmation, independent of the shape-based classifier.

  input : a track's points_history - deque of (window_time, points) where
          points rows are [t, x, y, z, v, snr, ...] (tracker collects these)
  output: feature dict {doppler_spread_mps, limb_peak_mps, cadence_hz,
          cadence_ratio, duration_s, human_like} or None when the history is
          too short to judge.

The analysis needs ~MIN_DURATION_S of track history before the cadence peak
is resolvable; until then the shape classifier alone labels the track.
"""

import numpy as np

FRAME_HZ = 20.0          # radar frame rate: Doppler sampling rate per point
CADENCE_BAND_HZ = (0.5, 4.0)  # human limb cadence lives here
ANALYSIS_SPAN_S = 4.0    # gait is only quasi-stationary: analyze recent history
LOW_CUT_HZ = 0.4         # patrol-speed modulation sits below this


def doppler_slice(points):
    """(time, radial_velocity) columns of a cluster's point rows, as an array.

    Tracks store this pre-sliced form in points_history so each window is
    converted exactly once, not on every per-update gait analysis."""
    data = np.asarray(points, dtype=float)
    if data.ndim == 2 and data.shape[1] > 2:
        return data[:, [0, 4]]
    return data


def analyze(points_history, min_duration_s=1.5, min_points=60,
            min_spread_mps=0.2, min_ratio=0.25):
    """Gait features for one track; None when there is not enough history."""
    # A walker pauses and turns; spectra over long spans smear. Only the tail
    # windows matter - skip old ones before touching their points.
    if not points_history:
        return None
    last_window_time = points_history[-1][0]
    chunks = [doppler_slice(points)
              for window_time, points in points_history
              if window_time >= last_window_time - ANALYSIS_SPAN_S and len(points)]
    if not chunks:
        return None
    data = np.concatenate(chunks)
    if len(data) < min_points:
        return None
    times, velocities = data[:, 0], data[:, 1]
    recent = times >= times.max() - ANALYSIS_SPAN_S
    times, velocities = times[recent], velocities[recent]
    if len(times) < min_points:
        return None
    span = float(times.max() - times.min())
    if span < min_duration_s:
        return None

    # Bin points into radar frames; the torso (rigid-body) velocity is the
    # per-frame median, limb motion is the deviation from it.
    bins = np.round((times - times.min()) * FRAME_HZ).astype(np.int64)
    order = np.argsort(bins, kind="stable")
    bins, velocities = bins[order], velocities[order]
    boundaries = np.flatnonzero(np.diff(bins)) + 1
    frame_ids = bins[np.concatenate(([0], boundaries))]
    deviation = np.empty(len(frame_ids))
    spread_sq, total = 0.0, 0
    for k, group in enumerate(np.split(velocities, boundaries)):
        torso = np.median(group)
        offsets = np.abs(group - torso)
        deviation[k] = np.percentile(offsets, 90)
        spread_sq += float(np.sum((group - torso) ** 2))
        total += len(group)
    doppler_spread = float(np.sqrt(spread_sq / total))

    # Deviation over time on a uniform 20 Hz grid -> spectrum -> cadence peak.
    grid = np.arange(frame_ids.min(), frame_ids.max() + 1)
    series = np.interp(grid, frame_ids, deviation)
    series = series - series.mean()
    cadence_hz, cadence_ratio = 0.0, 0.0
    if len(series) >= int(min_duration_s * FRAME_HZ):
        power = np.abs(np.fft.rfft(series)) ** 2
        freqs = np.fft.rfftfreq(len(series), d=1.0 / FRAME_HZ)
        band = (freqs >= CADENCE_BAND_HZ[0]) & (freqs <= CADENCE_BAND_HZ[1])
        # Concentration measure: power in the peak and its neighbours vs all
        # power above the patrol-modulation cutoff. Robust to the leftover
        # broadband jitter a real point cloud always carries.
        reference = float(power[freqs >= LOW_CUT_HZ].sum())
        if reference > 0 and band.any():
            peak = int(np.argmax(power * band))
            cadence_hz = float(freqs[peak])
            around = slice(max(peak - 1, 0), peak + 2)
            cadence_ratio = float(power[around].sum() / reference)

    human_like = (doppler_spread >= min_spread_mps
                  and CADENCE_BAND_HZ[0] <= cadence_hz <= CADENCE_BAND_HZ[1]
                  and cadence_ratio >= min_ratio)
    return {
        "doppler_spread_mps": round(doppler_spread, 3),
        "limb_peak_mps": round(float(deviation.max()), 3),
        "cadence_hz": round(cadence_hz, 2),
        "cadence_ratio": round(cadence_ratio, 3),
        "duration_s": round(span, 2),
        "human_like": bool(human_like),
    }
