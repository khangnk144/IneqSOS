"""Sparse exact polynomials: dict {exponent tuple: Fraction}.

Used to build thousands of candidate columns quickly; sympy is only used at
the boundaries (parsing, final independent verification).
"""
from fractions import Fraction
from itertools import combinations_with_replacement
from math import gcd

import sympy as sp


def from_sympy(expr, gens):
    if not gens:                 # zero variables: a constant, {(): c} or {}
        c = sp.expand(expr)
        if not c.is_Rational:
            raise ValueError(f"Hệ số không hữu tỉ: {c}")
        return {(): Fraction(int(c.p), int(c.q))} if c != 0 else {}
    poly = sp.Poly(sp.expand(expr), *gens)
    out = {}
    for mon, coef in poly.terms():
        if not coef.is_Rational:
            raise ValueError(f"Hệ số không hữu tỉ: {coef}")
        if coef != 0:
            out[mon] = Fraction(int(coef.p), int(coef.q))
    return out


def to_sympy(p, gens):
    terms = []
    for mon, c in p.items():
        mono = sp.Mul(*[g**e for g, e in zip(gens, mon)])
        terms.append(sp.Rational(c.numerator, c.denominator) * mono)
    return sp.Add(*terms)


def one(n):
    return {(0,) * n: Fraction(1)}


def add(p, q, sign=1):
    r = dict(p)
    for m, c in q.items():
        v = r.get(m, 0) + sign * c
        if v:
            r[m] = v
        else:
            r.pop(m, None)
    return r


def mul(p, q):
    r = {}
    for m1, c1 in p.items():
        for m2, c2 in q.items():
            m = tuple(a + b for a, b in zip(m1, m2))
            r[m] = r.get(m, 0) + c1 * c2
    return {m: c for m, c in r.items() if c}


def scale(p, k):
    return {m: c * k for m, c in p.items()} if k else {}


def degree(p):
    return max((sum(m) for m in p), default=0)


def is_homogeneous(p):
    return len({sum(m) for m in p}) <= 1


def homogeneous_part(p, k):
    return {m: c for m, c in p.items() if sum(m) == k}


def evaluate(p, point):
    total = Fraction(0)
    for m, c in p.items():
        t = c
        for x, e in zip(point, m):
            if e:
                t *= x**e
        total += t
    return total


def monomials_of_degree(n, k):
    out = []
    for combo in combinations_with_replacement(range(n), k):
        e = [0] * n
        for i in combo:
            e[i] += 1
        out.append(tuple(e))
    return sorted(out, reverse=True)


def monomials_up_to(n, k):
    out = []
    for d in range(k, -1, -1):
        out.extend(monomials_of_degree(n, d))
    return out


def normal_form(p, allow_sign_flip):
    """(key, s) with p = s * (the polynomial that `key` encodes): `key` is the
    primitive integer form of p up to a nonzero rational factor, and s is the
    exact factor.  Two polynomials with the same key differ by a scalar only
    in magnitude/sign, so anything quadratic in them (W*q^2) must be rescaled
    by s^2 before it is added together."""
    if not p:
        return frozenset(), Fraction(1)
    den = 1
    for c in p.values():
        den = den * c.denominator // gcd(den, c.denominator)
    ints = {m: int(c * den) for m, c in p.items()}
    g = 0
    for v in ints.values():
        g = gcd(g, abs(v))
    if allow_sign_flip and ints[max(ints)] < 0:
        g = -g
    return frozenset((m, v // g) for m, v in ints.items()), Fraction(g, den)


def normal_key(p, allow_sign_flip):
    """Canonical key of p up to a positive (or any nonzero) rational factor."""
    return normal_form(p, allow_sign_flip)[0]


def square_ratio(q, rep):
    """(q / rep)^2 as an exact sympy Rational, for q = s * rep with s any
    nonzero rational (same normal_key): W*q^2 = ratio * W*rep^2."""
    r = normal_form(q, True)[1] / normal_form(rep, True)[1]
    return sp.Rational(r.numerator ** 2, r.denominator ** 2)
