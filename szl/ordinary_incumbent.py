"""Verified-but-not-nice certificate seen during a nice search.

In nice mode a certificate that passes the exact verifier but has ugly
coefficients is thrown away by the search.  When the whole nice search then
ends UNKNOWN, the user would rather see that proof (clearly labelled as not
nice) than nothing, so the discard sites hand it to offer() first.

The holder belongs to one top-level solve(): reset() starts it, take() ends
it.  Only certificates produced for the very problem object being solved are
kept; those found for a sub-problem (case branch, substituted variable) are
not proofs of the original statement.
"""
from .certificate import verify

_root = None
_best = None


def reset(problem=None):
    """Start a new solve (problem=None: nothing is collected)."""
    global _root, _best
    _root, _best = problem, None


def offer(cert, problem):
    """Remember cert (already verified for `problem`); fewest terms wins,
    the first one among equals, so the shortest ordinary proof is shown."""
    global _best
    if problem is not _root or cert is None:
        return
    if _best is None or len(cert.terms) < len(_best.terms):
        _best = cert


def take():
    """The kept certificate, re-verified exactly against the root problem;
    None when there is none.  Clears the holder."""
    global _root, _best
    cert, problem = _best, _root
    _root, _best = None, None
    if cert is None:
        return None
    ok, msg = verify(cert, problem)
    return (cert, msg) if ok else None
