"""Wall-clock budget for one solve() call: the search stops cleanly (UNKNOWN)
instead of trying every tier, multiplier and case split for minutes."""
import time

_deadline = None


def start(seconds):
    global _deadline
    _deadline = time.monotonic() + seconds if seconds else None


def expired():
    return _deadline is not None and time.monotonic() > _deadline


def remaining():
    """Seconds left, or None when there is no limit."""
    return None if _deadline is None else max(0.0, _deadline - time.monotonic())
