"""Solve A lambda = b, lambda >= 0 exactly.

Order of attack (spec sections 15-18):
  1. small systems: the lpsolve heuristic (from SUI Zhen-lin's lpsos) on all columns;
  2. a float LP (HiGHS if scipy is installed, else numpy simplex) proposes a
     support S -- a suggestion only;
  3. lpsolve, then exact phase I with Bland, re-solve on S in exact rationals;
  4. small systems: exact phase I on all columns.
Every candidate is checked against the original A, b before it is returned.
"""
from fractions import Fraction

from .exact_phase_one import phase_one
from .float_support import min_support, propose_support
from .nice_solution import NICE_SECONDS, nice_solution
from .lpsolve_heuristic import FEASIBLE, lpsolve

LPSOLVE_MAX_COLS = 300
EXACT_MAX_COLS = 600


def system_rows(target, columns, keep_row=None):
    """Monomial of each row of build_system's system, in row order."""
    rows = sorted(set(target).union(*[c.poly for c in columns]), reverse=True)
    return rows if keep_row is None else [m for m in rows if keep_row(m)]


def build_system(target, columns, keep_row=None):
    rows = system_rows(target, columns, keep_row)
    index = {m: i for i, m in enumerate(rows)}
    A = [{index[m]: v for m, v in c.poly.items() if m in index}
         for c in columns]
    b = {index[m]: v for m, v in target.items() if m in index}
    return A, b, len(rows)


def _check(A, b, nrows, lam):
    if any(v < 0 for v in lam.values()):
        return False
    acc = [Fraction(0)] * nrows
    for j, v in lam.items():
        for i, a in A[j].items():
            acc[i] += a * v
    return all(acc[i] == b.get(i, 0) for i in range(nrows))


def _try_lpsolve(A, b, nrows, cols):
    rows = [(-b.get(i, 0), {}) for i in range(nrows)]
    for j in cols:
        for i, a in A[j].items():
            rows[i][1][j] = a
    status, sol = lpsolve(rows)
    if status == FEASIBLE:
        lam = {j: v for j, v in sol.items() if v}
        if _check(A, b, nrows, lam):
            return lam
    return None


def _try_exact(A, b, nrows, cols):
    try:
        status, x = phase_one([A[j] for j in cols], b, nrows)
    except ArithmeticError:      # internal inconsistency: treat as not found
        return None
    if status != "FEASIBLE":
        return None
    lam = {cols[k]: v for k, v in enumerate(x) if v}
    return lam if _check(A, b, nrows, lam) else None


def exact_status(A, b, nrows, max_pivots=20000, stop=None):
    """Exact phase I on every column: ('FEASIBLE', lam) with lam checked
    against A, b; ('INFEASIBLE', y) with y = {row: value} a checked Farkas
    separator (A^T y >= 0, b.y < 0); else ('BUDGET', None) -- out of pivots
    or time, or an internal check failed, which proves nothing either way."""
    try:
        status, x = phase_one(A, b, nrows, max_pivots, stop)
    except ArithmeticError:
        return "BUDGET", None
    if status == "FEASIBLE":
        lam = {j: v for j, v in enumerate(x) if v}
        if _check(A, b, nrows, lam):
            return "FEASIBLE", lam
        return "BUDGET", None
    if status == "INFEASIBLE":
        return "INFEASIBLE", {i: v for i, v in enumerate(x) if v}
    return "BUDGET", None


def _find(A, b, nrows, costs):
    every = list(range(len(A)))
    if len(A) <= LPSOLVE_MAX_COLS:
        lam = _try_lpsolve(A, b, nrows, every)
        if lam is not None:
            return lam
    support = propose_support(A, b, nrows, costs)
    if support:
        lam = _try_lpsolve(A, b, nrows, support) or \
            _try_exact(A, b, nrows, support)
        if lam is not None:
            return lam
    if len(A) <= EXACT_MAX_COLS:
        return _try_exact(A, b, nrows, every)
    return None


def _bits(lam):
    return sum(v.numerator.bit_length() + v.denominator.bit_length()
               for v in lam.values())


def solve_feasibility(A, b, nrows, costs=None, sizes=None, nice=False,
                      nice_limit=NICE_SECONDS):
    """Return an exact solution {column index: lambda > 0} or None.

    Several LP objectives are tried, plus a MILP proposal of the fewest
    squares (sizes[j] = squares column j prints); the exact solution with the
    fewest squares, then the fewest bits (simplest fractions), is kept."""
    if not any(b.values()):
        return {}
    if not A:
        return None
    if nice:
        return nice_solution(A, b, nrows, lambda lam: _check(A, b, nrows, lam),
                             nice_limit)
    sizes = sizes or [1] * len(A)
    key = lambda lam: (sum(sizes[j] for j in lam), _bits(lam))
    variants = [costs, None] + ([[c * c for c in costs]] if costs else [])
    best = None
    for cost in variants:
        lam = _find(A, b, nrows, cost)
        if lam is None:
            if best is None:
                return None
            continue
        if best is None or key(lam) < key(best):
            best = lam
    support = min_support(A, b, nrows, sizes)
    lam = support and _try_exact(A, b, nrows, support)
    if lam and key(lam) < key(best):
        best = lam
    return best
