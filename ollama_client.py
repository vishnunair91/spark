"""Small dependency-free client for a local Ollama server.

Portable: standard library only, no project imports. Copy the file anywhere.

    client = OllamaClient(model=pick_model())          # llama3.2:3b when installed
    reply = client.chat_json([{"role": "user", "content": "..."}])   # dict or None

Every call is bounded by a timeout and returns None on any failure (server
down, timeout, malformed reply), so a caller can always fall back to its own
text instead of waiting on, or crashing with, the model.
"""

import json
import logging
import time
import urllib.error
import urllib.request

LOG = logging.getLogger("ollama")

DEFAULT_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "llama3.2:3b"
# Used only when the named model is not installed: nothing is ever downloaded.
PREFERRED_FAMILIES = ("llama3.2", "qwen3", "llama3.1", "gemma3", "phi4-mini", "phi3")


def _size_b(name):
    """Parameter count in billions from a tag such as 'qwen3:14b' (0 if unknown)."""
    tag = name.partition(":")[2].lower()
    try:
        return float(tag[:-1]) if tag.endswith("b") else 0.0
    except ValueError:
        return 0.0


def pick_model(url=DEFAULT_URL, wanted=DEFAULT_MODEL, families=PREFERRED_FAMILIES,
               installed=None):
    """An installed chat model: `wanted` when the server has it, otherwise the
    first family in `families` that is installed (largest size within it).
    None when the server is unreachable or holds none of them. The family is
    the exact name before the colon, so 'qwen3-vl' never stands in for 'qwen3'."""
    if installed is None:
        installed = OllamaClient(model="", url=url).installed_models()
    if not installed:
        return None
    if wanted in installed:
        return wanted
    for family in families:
        matches = [name for name in installed if name.partition(":")[0] == family]
        if matches:
            return max(matches, key=_size_b)
    return None


class OllamaClient:
    def __init__(self, model=DEFAULT_MODEL, url=DEFAULT_URL, timeout_s=8.0,
                 temperature=0.0, max_tokens=96, keep_alive="30m", think=False):
        self.model = model
        self.url = url.rstrip("/")
        self.timeout_s = timeout_s
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.keep_alive = keep_alive
        # Reasoning models (qwen3) otherwise spend the whole token budget
        # "thinking" and return an empty answer several seconds later.
        self.think = think
        self.calls = 0
        self.failures = 0
        self.last_error = None
        self.last_latency_s = None

    def _request(self, path, body=None, timeout_s=None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(self.url + path, data=data,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=timeout_s or self.timeout_s) as response:
            return json.loads(response.read().decode("utf-8"))

    def installed_models(self):
        """Model names the server has, or None when it cannot be reached."""
        try:
            return [model["name"] for model in self._request("/api/tags", timeout_s=3.0)["models"]]
        except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError) as error:
            self.last_error = str(error)
            return None

    def chat_json(self, messages, timeout_s=None, schema=None):
        """Send chat messages; return the model's JSON object, or None on failure.

        messages: [{"role": "system"|"user"|"assistant", "content": str}, ...].
        schema: optional JSON schema the reply must follow (the server then
        constrains the model to it); without one any JSON object is accepted."""
        self.calls += 1
        started = time.perf_counter()
        try:
            reply = self._request("/api/chat", {
                "model": self.model, "stream": False, "format": schema or "json",
                "keep_alive": self.keep_alive, "think": self.think,
                "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
                "messages": messages,
            }, timeout_s)
            content = json.loads(reply["message"]["content"])
            if not isinstance(content, dict):
                raise ValueError("model reply is not a JSON object")
            self.last_latency_s = time.perf_counter() - started
            self.last_error = None
            return content
        except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError) as error:
            self.failures += 1
            self.last_error = str(error)
            if self.failures in (1, 10, 100):
                LOG.warning("Ollama call failed (%s); callers fall back to fixed text", error)
            return None

    def warm_up(self, timeout_s=90.0):
        """Load the model into memory so the first real question is not slow.

        Returns True when the model answered."""
        started = time.perf_counter()
        reply = self.chat_json([{"role": "user", "content": 'Reply with {"ok": true}'}], timeout_s)
        if reply is None:
            return False
        LOG.info("Ollama model %s ready in %.1f s", self.model, time.perf_counter() - started)
        return True
