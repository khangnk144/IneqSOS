"""Wall-clock budget for one solve() call: the search stops cleanly (UNKNOWN)
instead of trying every tier, multiplier and case split for minutes.

It also holds the solve's pricing allowance: separator pricing runs after
every failed LP (each formulation, multiplier, case branch, ...), so a
per-call cap alone lets its total grow with the number of routes tried."""
import time

# pricing allowance of a solve: PRICING_SECONDS, and with a limit T at most
# PRICING_SHARE * T (so no limit never gets less than a long one); one call
# takes at most PRICING_CALL_SECONDS and PRICING_SHARE of the time left
PRICING_SECONDS, PRICING_SHARE, PRICING_CALL_SECONDS = 30.0, 0.15, 8.0
MIN_SECONDS = 0.05        # less than this is no use to a float solver
# HiGHS checks its own time limit only now and then and can overshoot it by
# seconds, so under a limit it gets a third of what is left, and nothing
# when too little is left to absorb such an overshoot
HIGHS_SHARE, HIGHS_FLOOR = 1 / 3, 1.5

_deadline = None
_pricing = PRICING_SECONDS


def start(seconds):
    global _deadline, _pricing
    _deadline = time.monotonic() + seconds if seconds else None
    _pricing = min(PRICING_SHARE * seconds, PRICING_SECONDS) if seconds \
        else PRICING_SECONDS


def expired():
    return _deadline is not None and time.monotonic() > _deadline


def remaining():
    """Seconds left, or None when there is no limit."""
    return None if _deadline is None else max(0.0, _deadline - time.monotonic())


def clip(limit, share=1.0, floor=MIN_SECONDS):
    """A solver's own time limit cut to `share` of what is left of the
    solve; 0.0 when less than `floor` is left or the cut limit is too little
    to start the solver.  Unchanged when there is no limit."""
    left = remaining()
    if left is None:
        return limit
    limit = min(limit, share * left)
    return limit if left >= floor and limit >= MIN_SECONDS else 0.0


def clip_highs(limit):
    """clip() for a HiGHS solve (see HIGHS_SHARE)."""
    return clip(limit, HIGHS_SHARE, HIGHS_FLOOR)


def pricing_left():
    """Seconds of separator pricing this solve may still spend."""
    return _pricing


def pricing_cap():
    """Seconds one pricing call may take (see PRICING_CALL_SECONDS)."""
    left = remaining()
    cap = min(PRICING_CALL_SECONDS, _pricing)
    return cap if left is None else min(cap, PRICING_SHARE * left)


def charge_pricing(seconds):
    global _pricing
    _pricing = max(0.0, _pricing - seconds)


def snapshot():
    """The current budget (deadline and pricing allowance), to put back
    with restore() after a nested search that started its own."""
    return _deadline, _pricing


def restore(state):
    global _deadline, _pricing
    _deadline, _pricing = state
