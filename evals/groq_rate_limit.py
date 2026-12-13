"""Serialize and pace all Groq calls made by the standalone eval process."""

from __future__ import annotations

import os
import threading
import time

_lock = threading.Lock()
_next_request_at = 0.0


def wait_for_groq_slot() -> None:
    """Wait for the shared minimum gap between answer and judge requests."""
    global _next_request_at

    interval = float(os.getenv("GROQ_MIN_REQUEST_INTERVAL_SECONDS", "20"))
    if interval < 0:
        raise ValueError("GROQ_MIN_REQUEST_INTERVAL_SECONDS cannot be negative.")

    with _lock:
        now = time.monotonic()
        delay = max(0.0, _next_request_at - now)
        if delay:
            print(
                f"[throttle] Shared Groq request spacing: "
                f"waiting {delay:.1f}s."
            )
            time.sleep(delay)
        _next_request_at = time.monotonic() + interval
