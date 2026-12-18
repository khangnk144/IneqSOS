"""'Nice' mode: look only for certificates with small, readable numbers
(small fractions, possibly with simple radicals such as sqrt(10)).

Instead of an LP vertex (whose entries solve a dense linear system and can
have 50-digit denominators), solve the integer program  A k = D b, k >= 0
integer, for small common denominators D, so every lambda is k_j / D.  The
float MILP only proposes k; it is rounded and re-checked in exact arithmetic.
"""
from fractions import Fraction
from math import lcm

import numpy as np

from . import time_budget

try:
    from scipy.optimize import Bounds, LinearConstraint, linprog, milp
    from scipy import sparse
except ImportError:          # scipy is optional
    milp = None

NICE_DENOMS = (1, 2, 3, 4, 6, 8, 12, 24, 36, 48, 60, 120)
LCM_D = 720                   # every D above divides it
MAX_NUMERATOR = 10_000        # bound on each lambda = k_j / D
NICE_DEN, NICE_NUM = 1000, 100_000
NICE_SECONDS = 4.0            # nice_solution's own HiGHS time limit


def _integer_rows(A, b, nrows, D):
    """Row-scaled integer data for A k = D b (exact while < 2^53)."""
    rows = [dict() for _ in range(nrows)]
    for j, col in enumerate(A):
        for i, v in col.items():
            rows[i][j] = v
    M = sparse.lil_matrix((nrows, len(A)))
    rhs = np.zeros(nrows)
    for i, row in enumerate(rows):
        rb = Fraction(b.get(i, 0)) * D
        s = lcm(rb.denominator, *[v.denominator for v in row.values()])
        for j, v in row.items():
            M[i, j] = float(v * s)
        rhs[i] = float(rb * s)
    return M.tocsr(), rhs


def _milp(A, b, nrows, D, time_limit):
    n = len(A)
    M, rhs = _integer_rows(A, b, nrows, D)
    res = milp(np.ones(n), constraints=[LinearConstraint(M, rhs, rhs)],
               integrality=np.ones(n),
               bounds=Bounds(np.zeros(n), np.full(n, MAX_NUMERATOR * D)),
               options={"time_limit": time_limit})
    if res.x is None:
        return None
    return {j: Fraction(round(x), D) for j, x in enumerate(res.x)
            if round(x) > 0}


def nice_solution(A, b, nrows, check, time_limit=NICE_SECONDS):
    """Exact {j: k_j/D} with the smallest D in NICE_DENOMS found, or None.
    Every D divides LCM_D, so no solution over 1/LCM_D means none at all:
    one LP and one MILP settle the common 'no' case; smaller D are tried
    only to polish an existing solution.  `check(lam)` is the exact test."""
    # HiGHS may only use a share of what is left of the solve's own budget
    limit = time_budget.clip_highs(time_limit)
    if milp is None or not A or not limit:
        return None
    M, rhs = _integer_rows(A, b, nrows, 1)
    bounded = {} if time_budget.remaining() is None else \
        {"options": {"time_limit": limit}}
    lp = linprog(np.zeros(len(A)), A_eq=M, b_eq=rhs, bounds=(0, None),
                 method="highs", **bounded)
    if lp.status == 2:                        # not even a real solution
        return None
    limit = time_budget.clip_highs(limit)      # the clock ran during the LP
    best = _milp(A, b, nrows, LCM_D, limit) if limit else None
    if best is None or not check(best):
        return None
    for D in NICE_DENOMS:
        limit = time_budget.clip_highs(time_limit / 4)
        if D >= LCM_D or not limit:
            break
        lam = _milp(A, b, nrows, D, limit)
        if lam is not None and check(lam):
            return lam
    return best


def _small(r):
    return r.q <= NICE_DEN and abs(r.p) <= NICE_NUM


def _nice_number(x):
    """Small rationals, or short sums  rational * (small integer)^(k/m),
    m <= 3 -- e.g. (5*sqrt(10) - 14)/27 is nice, a 50-digit fraction is not."""
    import sympy as sp
    x = sp.expand(sp.radsimp(sp.sympify(x)))
    terms = sp.Add.make_args(x)
    if len(terms) > 4:
        return False
    for term in terms:
        coef, rest = term.as_coeff_Mul()
        if not (coef.is_Rational and _small(coef)):
            return False
        for f in sp.Mul.make_args(rest):
            if f == 1:
                continue
            if not (f.is_Pow and f.base.is_Integer and abs(f.base) <= NICE_DEN
                    and f.exp.is_Rational and f.exp.q <= 3):
                return False
    return True


def is_nice(cert, gens):
    """Every number the reader sees is a small rational."""
    import sympy as sp
    exprs = [R for _, R in cert.eq_parts]
    for t in cert.terms:          # as printed: coef * content(q)^2 * (...)^2
        const, factors = sp.factor_list(t.q)
        exprs += [t.coef * const**2] + [f for f, _ in factors]
    exprs.append(cert.den)
    for e in exprs:
        nums = [e] if e.is_number else sp.Poly(sp.expand(e), *gens).coeffs()
        if not all(_nice_number(c) for c in nums):
            return False
    return True
