"""Shrink the Gram basis with conditions every certificate must satisfy, so
the SDP can find an INTERIOR point (exact rounding needs one).

1. Newton polytope: if T = sum q_i^2 then 2*supp(q_i) lies in the Newton
   polytope of T.  Monomials outside it are the "zeros at infinity" that keep
   every Gram matrix singular (e.g. (1-ab)^2(a^2+b^2-2)+(2-a-b)^2).
   With weights: if every weight W has only positive coefficients, then
   Newt(W) + 2*supp(q_i) lies in Newt(T) for each term W q_i^2 (see
   sdp_gram._blocks for why a mixed-sign weight breaks this).
2. Flat zeros: at an equality point p with T(p + s v) = O(s^(2m)), each
   q_i(p + s v) = O(s^m), since W q_i^2 <= T near p (W(p) > 0).  Directions v
   come from the kernel of the Hessian of T at p.

Both are necessary conditions, so no certificate is lost.  They need T to
have no equality multipliers (R_k h_k could cancel anything); (1) also needs
positive-coefficient weights, (2) a point p inside the domain (all g_i(p) > 0)."""
from fractions import Fraction
from functools import lru_cache

import numpy as np
import sympy as sp

from . import factor_candidates as fc
from . import sparse_poly as sp_
from . import time_budget
from .conjugate_point_kernel import restricts, short_integer_basis

try:
    from scipy.optimize import linprog
except ImportError:          # scipy is optional
    linprog = None


def newton_monomials(mons, supports, weight=None, memo=None):
    """The m in mons with w + 2m in the convex hull of `supports` (exponents)
    for every exponent w of `weight` (default: w = 0 only).  memo: a dict
    shared by calls with the same supports, {point: inside}."""
    pts = np.array(sorted(supports), dtype=float)
    if linprog is None or not len(pts) or not mons:
        return mons
    have = set(supports)
    memo = {} if memo is None else memo
    A = np.vstack([pts.T, np.ones(len(pts))])

    def inside(x):
        if x in have:
            return True
        if x not in memo:
            res = linprog(np.zeros(len(pts)), A_eq=A, b_eq=np.r_[x, 1.0],
                          bounds=(0, None), method="highs")
            memo[x] = res.status != 2    # only a proven "infeasible" removes m
        return memo[x]
    shifts = list(weight) if weight else [(0,) * len(mons[0])]
    return [m for m in mons
            if all(inside(tuple(a + 2 * e for a, e in zip(w, m)))
                   for w in shifts)]


def flat_directions(P, zeros, gens_n):
    """[(p, v, m)]: T(p + s v) = O(s^(2m)) with m >= 2, v in ker Hess T(p)."""
    xs = sp.symbols(f"x0:{gens_n}")
    s = sp.Symbol("s")
    T = sp_.to_sympy(P, xs)
    H = sp.hessian(T, xs)
    out = []
    for p in zeros:
        if time_budget.expired():
            break
        at = dict(zip(xs, [sp.Rational(c.numerator, c.denominator) for c in p]))
        for v in H.subs(at).nullspace():
            line = sp.Poly(sp.expand(T.subs({x: at[x] + s * c
                                             for x, c in zip(xs, v)},
                                            simultaneous=True)), s)
            if line.is_zero:         # e.g. the ray through p (homogeneous T)
                continue
            order = min(e for (e,) in line.monoms())
            if order >= 4:
                out.append((p, tuple(v), order // 2))
    return out


def flat_rows(mons, flats, k):
    """Linear conditions on the coefficients of q (degree <= k): the s^j
    coefficients of q(p + s v), j < m, vanish."""
    rows = []
    if not mons:
        return rows
    for p, v, m in flats:
        cols = [_line_coeffs(p, v, mon, min(m, k + 1)) for mon in mons]
        rows += [[c[j] for c in cols] for j in range(len(cols[0]))]
    return rows


@lru_cache(maxsize=None)
def _line_coeffs(p, v, mon, count):
    """s^0..s^(count-1) coefficients of mon(p + s v) (same for every block)."""
    s = sp.Symbol("s")
    e = sp.Mul(*[(sp.Rational(c.numerator, c.denominator) + s * d) ** a
                 for c, d, a in zip(p, v, mon)])
    pe = sp.Poly(sp.expand(e), s)
    return tuple(pe.coeff_monomial(s ** j) for j in range(count))


def binding(mons, pts, approx, rows):
    """Drop points and rows that vanish on every monomial: they restrict
    nothing, and an all-zero system would read as 'no q allowed'."""
    def exact(p):
        return any(sp_.evaluate({m: Fraction(1)}, p) for m in mons)

    # a float point is never exactly on that locus, only negligibly close
    return ([p for p in pts if exact(p)],
            [p for p in approx if restricts(mons, p)],
            [r for r in rows if any(r)])


def exact_kernel(mons, points, rows):
    """Integer basis of {c : q vanishes at points, rows . c = 0} (LLL-short),
    or None when nothing (or everything) is allowed."""
    if not rows:
        return fc._exact_kernel(mons, points)
    V = sp.Matrix([[sp.Rational(x.numerator, x.denominator) for x in
                    (sp_.evaluate({m: Fraction(1)}, p) for m in mons)] for p in points]
                  + rows)
    basis = V.nullspace()
    if not basis or len(basis) == len(mons):
        return None
    return short_integer_basis([list(b) for b in basis])
