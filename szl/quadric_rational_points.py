"""Exact rational points on one quadratic equality such as a^2+b^2+c^2 = 3.

Same idea as Pythagorean triples: a line through a known rational point p0
of the quadric meets it again at p0 + t*d with t = -L(d)/Q2(d), where L is
the gradient at p0 and Q2 the degree-2 part -- rational for every rational
direction d.  So one rational point gives as many as we like.
"""
from fractions import Fraction
from itertools import product
from math import isqrt

import sympy as sp

from . import sparse_poly as sp_

_SMALL = [0, 1, -1, 2, -2, 3, -3, Fraction(1, 2), -Fraction(1, 2)]


def _rational_sqrt(r):
    r = Fraction(r)
    if r < 0:
        return None
    a, b = isqrt(r.numerator), isqrt(r.denominator)
    return Fraction(a, b) if a * a == r.numerator and b * b == r.denominator \
        else None


def _rational_point(gens, eq):
    """Fix all variables but one on a small grid; solve the quadratic in the
    last one when its discriminant is a rational square."""
    for k, v in enumerate(gens):
        coeffs = sp.Poly(eq, v).all_coeffs()
        if len(coeffs) != 3:
            continue
        others = [g for g in gens if g is not v]
        A, B, C = [sp_.from_sympy(sp.expand(c), others) for c in coeffs]
        for vals in product(_SMALL, repeat=len(others)):
            a, b, c = (Fraction(sp_.evaluate(p, vals)) for p in (A, B, C))
            if a == 0:
                continue
            d = _rational_sqrt(b * b - 4 * a * c)
            if d is not None:
                pt = list(vals)
                pt.insert(k, (-b + d) / (2 * a))
                return tuple(pt)
    return None


def quadric_point_maker(gens, eq):
    """(free count, make) with make(d) a rational point on eq = 0, or None."""
    if sp.Poly(eq, *gens).total_degree() != 2:
        return None
    p0 = _rational_point(gens, eq)
    if p0 is None:
        return None
    grad = [Fraction(sp_.evaluate(sp_.from_sympy(sp.diff(eq, g), gens), p0))
            for g in gens]
    q2 = sp_.homogeneous_part(sp_.from_sympy(eq, gens), 2)

    def make(d):
        denom = sp_.evaluate(q2, d)
        if denom == 0:
            return None
        t = -sum(g * x for g, x in zip(grad, d)) / Fraction(denom)
        return tuple(Fraction(p) + t * x for p, x in zip(p0, d))
    return len(gens), make
