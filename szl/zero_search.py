"""Exact rational sample points: equality points (to prune columns) and
counterexamples (to disprove).  Only exact Fraction arithmetic is used, so a
reported zero or counterexample is always a true one.
"""
import random
from fractions import Fraction
from itertools import product

import numpy as np
import sympy as sp

from . import sparse_poly as sp_
from .quadric_rational_points import quadric_point_maker

_GRID = [0, 1, -1, 2, -2, Fraction(1, 2), -Fraction(1, 2), 3, -3,
         Fraction(1, 3), Fraction(3, 2)]
_GRID_CAP = 20000
_RANDOM_POINTS = 3000


def _solve_one_at_a_time(gens, eqs):
    """Eliminate, one equation at a time, a variable the equation is linear
    in (e.g. c = (4-a-b)/(1+a*b) from a+b+c+abc = 4).  Returns
    (free vars, [(index, numerator, denominator)] in the free vars) or None."""
    eqs, solved = [sp.expand(e) for e in eqs], {}
    while eqs:
        for e in eqs:
            v = next((g for g in gens if g not in solved and
                      sp.Poly(e, g).degree() == 1), None)
            if v is not None:
                break
        else:
            return None
        h1, h0 = sp.Poly(e, v).all_coeffs()
        val = sp.cancel(-h0 / h1)
        solved = {g: sp.cancel(x.subs(v, val)) for g, x in solved.items()}
        solved[v] = val
        eqs = [sp.numer(sp.together(x.subs(v, val))) for x in eqs if x is not e]
        eqs = [sp.expand(x) for x in eqs if sp.expand(x) != 0]
    free = [g for g in gens if g not in solved]
    out = []
    for g, x in solved.items():
        num, den = sp.fraction(sp.together(x))
        out.append((gens.index(g), sp_.from_sympy(sp.expand(num), free),
                    sp_.from_sympy(sp.expand(den), free)))
    return free, out


def _point_maker(gens, eqs):
    """Return (free_count, make) where make(values) gives a full point that
    satisfies all equalities (None if that choice of values is unusable),
    or None if eqs cannot be parametrised."""
    n = len(gens)
    if not eqs:
        return n, lambda vals: tuple(vals)
    if any(sp.Poly(e, *gens).total_degree() > 1 for e in eqs):
        try:
            sol = _solve_one_at_a_time(gens, eqs)
        except (ValueError, sp.PolynomialError):
            return None
        if sol is None:          # e.g. a^2+b^2+c^2 = 3: lines through a point
            return quadric_point_maker(gens, eqs[0]) if len(eqs) == 1 else None
        free, parts = sol

        def make_nonlinear(vals):
            pt = [None] * n
            for g, v in zip(free, vals):
                pt[gens.index(g)] = v
            for i, num, den in parts:
                d = sp_.evaluate(den, vals)
                if d == 0:
                    return None
                pt[i] = sp_.evaluate(num, vals) / d
            return tuple(pt)
        return len(free), make_nonlinear
    sols = sp.linsolve(eqs, *gens)
    if not sols:
        return 0, None            # inconsistent equalities: empty domain
    sol = next(iter(sols))
    free = sorted(set().union(*[c.free_symbols for c in sol]) & set(gens),
                  key=gens.index)
    coords = [sp_.from_sympy(c, free) if free else
              {(): Fraction(int(sp.Rational(c).p), int(sp.Rational(c).q))}
              for c in sol]

    def make(vals):
        return tuple(sp_.evaluate(c, vals) for c in coords)
    return len(free), make


def _univariate_roots(g, eqs):
    """All rational roots of the common zeros of univariate equalities."""
    common = sp.Poly(0, g)
    for e in eqs:
        common = sp.gcd(common, sp.Poly(e, g))
    if common.is_zero or common.degree() < 1:
        return []                # no equality, or inconsistent: no point
    roots = sp.roots(common, filter='Q')
    return [(Fraction(int(r.p), int(r.q)),) for r in sorted(roots)]


def sample_points(gens, eqs, seed=0):
    """Grid + random rational points lying on all linear equalities."""
    eqs = [e for e in eqs if sp.expand(e) != 0]     # 0 = 0 restricts nothing
    if len(gens) == 1 and eqs:
        try:
            return _univariate_roots(gens[0], eqs)
        except sp.PolynomialError:
            return []
    maker = _point_maker(gens, eqs)
    if maker is None or maker[1] is None:
        return []
    k, make = maker
    size = len(_GRID)
    while size > 2 and size ** k > _GRID_CAP:
        size -= 1
    pts = [make(v) for v in product(_GRID[:size], repeat=k)]
    rng = random.Random(seed)
    for _ in range(_RANDOM_POINTS if k else 0):
        pts.append(make([Fraction(rng.randint(-9, 9), rng.randint(1, 4))
                         for _ in range(k)]))
    return [p for p in pts if p is not None]


def _maybe_nonpositive(poly, pts):
    """Float prefilter: False only where P(p) > 0 for sure.  The float error
    is far below 1e-9 * sum|c_i m_i(p)|, so a point with P(p) <= 0 is never
    dropped; every kept point is re-evaluated exactly by the caller."""
    if not pts or not poly:
        return [True] * len(pts)
    # Scale exactly first: only signs matter, and float(c) overflows for huge c.
    big = max(abs(c) for c in poly.values())
    try:
        X = np.array([[float(x) for x in p] for p in pts])
        E = np.array(list(poly.keys()), dtype=float)
        C = np.array([float(c / big) for c in poly.values()])
        with np.errstate(all="ignore"):
            mon = np.prod(X[:, None, :] ** E[None, :, :], axis=2)
            val, scale = mon @ C, np.abs(mon) @ np.abs(C)
            keep = (val <= 1e-9 * (scale + 1)) | ~np.isfinite(val + scale)
    except OverflowError:        # unrepresentable point: keep all, check exactly
        return [True] * len(pts)
    return list(keep)


def find_counterexample(problem, prep):
    gens = problem.gens
    P = sp_.from_sympy(prep.P, gens)
    den = sp_.from_sympy(sp.expand(prep.den), gens)
    ineqs = [(sp_.from_sympy(i.poly, gens), i.strict) for i in problem.ineqs]
    neqs = [sp_.from_sympy(e, gens) for e in problem.neqs]
    pts = sample_points(gens, problem.eqs)
    for p, maybe in zip(pts, _maybe_nonpositive(P, pts)):
        if not maybe:
            continue
        ok = all((v > 0) if strict else (v >= 0)
                 for v, strict in ((sp_.evaluate(g, p), s) for g, s in ineqs))
        if not ok or any(sp_.evaluate(e, p) == 0 for e in neqs):
            continue
        if sp_.evaluate(den, p) != 0 and sp_.evaluate(P, p) < 0:
            return p
    return None


def find_zero_points(gens, P, weights, mult_eqs, homogeneous, limit=40):
    """Points with all weights >= 0, mult_eqs = 0 and P = 0 (exactly).
    mult_eqs are sympy expressions (sampled points lie on them).

    Returns (zeros, negative_point).  A negative point (P < 0 there) proves
    that no certificate exists in this formulation."""
    zeros, seen = [], set()
    pts = sample_points(gens, mult_eqs)
    for p, maybe in zip(pts, _maybe_nonpositive(P, pts)):
        if not maybe:
            continue
        if homogeneous and not any(p):
            continue
        if any(sp_.evaluate(w, p) < 0 for w in weights):
            continue
        v = sp_.evaluate(P, p)
        if v < 0:
            return zeros, p
        if v == 0:
            key = _ray_key(p) if homogeneous else p
            if key not in seen:
                seen.add(key)
                zeros.append(p)
    zeros.sort(key=lambda q: sum(abs(x) for x in q))
    return zeros[:limit], None


def _ray_key(p):
    scale = max(abs(x) for x in p)
    return tuple(x / scale for x in p)
