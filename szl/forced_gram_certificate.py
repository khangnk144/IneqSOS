"""Squares from an exactly contracted Gram system (no SDP solver).

A fully determined contracted Gram is decided by exact LDL.  Otherwise a few
guesses make one 2x2 minor singular, the typical shape of a low-rank
certificate:  Q_ii = d > 0 and Q_ij = c forced, Q_jj free -> Q_jj = c^2/d
(its least PSD value);  Q_ii = d, Q_jj = e forced, Q_ij free -> Q_ij =
+-sqrt(d e) when rational.  Either way z_j is proportional to z_i and is
merged into it.  A guess can only lose certificates, never create a wrong
one: each result is an exact PSD Gram and is verified again downstream."""
from . import time_budget
from .exact_gram_rounding import gram_columns
from .forced_gram_contraction import contract, merge, q_index, size
from .quadric_rational_points import _rational_sqrt

MAX_GUESSES = 8


def _guesses(blocks, kinds, forced):
    """[(order, b, i, j, t)]: z_i + t z_j replaces z_i and z_j."""
    idx = q_index(kinds)
    out = []
    for b, (_, _, Z) in enumerate(blocks):
        val = lambda i, j: forced.get(idx[("Q", b, min(i, j), max(i, j))])
        for i in range(len(Z)):
            d = val(i, i)
            for j in range(len(Z)):
                c, e = val(i, j), val(j, j)
                if i == j or not d:
                    continue
                if c is not None and e is None:
                    out.append((2 if c == 0 else 0, b, i, j, c / d))
                s = _rational_sqrt(d * e) if c is None and e else None
                if s is not None and i < j:
                    out += [(1, b, i, j, s / d), (1, b, i, j, -s / d)]
    return sorted(out, key=lambda g: g[:4])


def exact_columns(state, build, P, budget=None):
    """(columns, {index: lambda}) from an exact PSD Gram in the contracted
    blocks, or None.  At most MAX_GUESSES guessed merges are tried."""
    budget = [MAX_GUESSES] if budget is None else budget
    blocks, polys, kinds, forced = state
    if len(forced) == len(polys):
        x = [forced[u] for u in range(len(polys))]
        return gram_columns(blocks, kinds, x)
    for _, b, i, j, t in _guesses(blocks, kinds, forced):
        if budget[0] <= 0 or time_budget.expired():
            return None
        budget[0] -= 1
        sub = contract(merge(blocks, b, i, j, t), build, P)
        found = exact_columns(sub, build, P, budget) if sub else None
        if found is not None:
            return found
    return None


def fallback(blocks, build, P, log, resolve=None):
    """Columns from an exact Gram of the contracted blocks; else
    resolve(contracted blocks) when they shrank (the SDP); else None."""
    state = contract(blocks, build, P)
    if state is None:
        return None
    found = exact_columns(state, build, P)
    how = "chứng chỉ không cần SDP" if found is not None else "giải lại SDP"
    if found is None and (resolve is None or time_budget.expired()
                          or size(state[0]) >= size(blocks)):
        return None
    log(f"  co Gram chính xác: {size(blocks)} -> {size(state[0])} "
        f"đặc trưng, {how}")
    return found if found is not None else resolve(state[0])
