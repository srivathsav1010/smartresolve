"""Local LLM through Ollama (free, runs on this laptop). Ollama must be installed and running:
  ollama pull qwen2.5:3b
"""
import os
import shutil
import subprocess
import sys
import threading
import time
from urllib.parse import urlparse

import httpx

from app.config import LLM_MODEL, LLM_TIMEOUT_SECONDS, OLLAMA_URL


class LLMUnavailable(RuntimeError):
    """Ollama is not running, or the model is not installed."""


_start_lock = threading.Lock()
_last_start_attempt = 0.0
START_COOLDOWN_SECONDS = 60
START_WAIT_SECONDS = 25


def try_start_ollama(base_url: str) -> bool:
    """Ollama is not answering: start `ollama serve` in the background (local address only) and wait for it.
    Returns True if it answers afterwards. Disabled with SMARTRESOLVE_OLLAMA_AUTOSTART=0. Tried at most once a minute."""
    global _last_start_attempt
    if os.getenv("SMARTRESOLVE_OLLAMA_AUTOSTART", "1") == "0":
        return False
    if (urlparse(base_url).hostname or "") not in ("127.0.0.1", "localhost", "::1"):
        return False
    exe = shutil.which("ollama")
    if not exe:
        return False
    with _start_lock:
        if time.time() - _last_start_attempt < START_COOLDOWN_SECONDS:
            return _answers(base_url)
        if _answers(base_url):
            return True
        _last_start_attempt = time.time()
        flags = 0
        if sys.platform == "win32":
            flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        try:
            subprocess.Popen([exe, "serve"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, creationflags=flags, close_fds=True)
        except OSError:
            return False
        deadline = time.time() + START_WAIT_SECONDS
        while time.time() < deadline:
            if _answers(base_url):
                return True
            time.sleep(1)
        return False


def _answers(base_url: str) -> bool:
    try:
        return httpx.get(f"{base_url}/api/tags", timeout=2).status_code == 200
    except Exception:  # noqa: BLE001
        return False


class OllamaClient:
    def __init__(self, base_url: str | None = None, model: str | None = None, timeout: float | None = None):
        self.base_url = (base_url or os.getenv("SMARTRESOLVE_OLLAMA_URL", OLLAMA_URL)).rstrip("/")
        self.model = model or os.getenv("SMARTRESOLVE_LLM_MODEL", LLM_MODEL)
        self.timeout = timeout or LLM_TIMEOUT_SECONDS

    def chat(self, messages: list[dict]) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.1, "num_ctx": 2048, "num_predict": 220},
        }
        try:
            try:
                r = httpx.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
            except httpx.ConnectError:
                if not try_start_ollama(self.base_url):
                    raise
                r = httpx.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
        except httpx.ConnectError as exc:
            raise LLMUnavailable(f"Ollama is not reachable at {self.base_url}. Start Ollama and try again.") from exc
        except httpx.TimeoutException as exc:
            raise LLMUnavailable(f"The model did not answer within {self.timeout:.0f} s.") from exc
        if r.status_code == 404:
            raise LLMUnavailable(f"Model '{self.model}' is not installed. Run: ollama pull {self.model}")
        if r.status_code != 200:
            raise LLMUnavailable(f"Ollama returned HTTP {r.status_code}: {r.text[:200]}")
        return r.json()["message"]["content"]

    def status(self) -> dict:
        """Quick check used by /health/llm (short timeout, never raises)."""
        try:
            r = httpx.get(f"{self.base_url}/api/tags", timeout=3)
            names = [m.get("name", "") for m in r.json().get("models", [])]
        except Exception as exc:  # noqa: BLE001
            return {"reachable": False, "model": self.model, "installed": False, "error": str(exc)[:120]}
        installed = any(n == self.model or n.startswith(self.model + ":") or n.split(":")[0] == self.model for n in names)
        return {"reachable": True, "model": self.model, "installed": installed, "installed_models": names}


_client = None


def get_llm():
    global _client
    if _client is None:
        _client = OllamaClient()
    return _client


def set_llm(client) -> None:
    """Used by tests to plug in a fake model."""
    global _client
    _client = client


def reset_llm() -> None:
    global _client
    _client = None
