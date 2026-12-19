"""Throttle repeated failed logins (in memory, per account and client address).

After LOGIN_MAX_FAILURES wrong passwords within LOGIN_WINDOW_SECONDS, further attempts for that
account from that address are refused with 429 until the window has passed. The key includes the
address so that a stranger cannot lock the real owner out from elsewhere. State is kept in the
server process: it is cleared by a restart, which is acceptable for a single-server project.
"""
import threading
import time

from app import config

_lock = threading.Lock()
_failures: dict[tuple[str, str], list[float]] = {}


def _recent(key, now):
    kept = [t for t in _failures.get(key, []) if now - t < config.LOGIN_WINDOW_SECONDS]
    if kept:
        _failures[key] = kept
    else:
        _failures.pop(key, None)
    return kept


def retry_after(email: str, ip: str) -> int:
    """Seconds the caller must wait (0 = may try)."""
    now = time.monotonic()
    with _lock:
        kept = _recent((email, ip), now)
        if len(kept) >= config.LOGIN_MAX_FAILURES:
            return max(1, int(config.LOGIN_WINDOW_SECONDS - (now - kept[0])))
    return 0


def record_failure(email: str, ip: str) -> None:
    with _lock:
        _failures.setdefault((email, ip), []).append(time.monotonic())


def clear(email: str, ip: str) -> None:
    with _lock:
        _failures.pop((email, ip), None)


def reset() -> None:
    with _lock:
        _failures.clear()
