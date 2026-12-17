"""Presentation polish: rewrite a verified certificate, exactly, so that it
prints with fewer squares and smaller numbers.

Only terms sharing the same weight W are combined, and every rewrite keeps
the polynomial  sum lam_j * q_j^2  of that group identical, so the identity
F = ... is untouched.  Two exact moves over Q:
  * coalescing: q_j = c_j * q0  gives  sum lam_j q_j^2 = (sum lam_j c_j^2) q0^2;
  * pivot on a monomial m with a = [m]u, b = [m]v:
        A u^2 + B v^2 = s p^2 + (A B / s) r^2,
        s = A a^2 + B b^2,  p = (A a u + B b v) / s,  r = a v - b u,
    which can turn  1/10001*(10001x+y)^2 + 10000/10001*y^2  into
    (x+y)^2 + 10000*x^2, or make p / r proportional to a third square.
A rewrite is kept only when the score (number of squares, then the largest
printed number, then printed length) strictly drops.  Groups holding a
non-rational number (radicals, floats) are left alone.
"""
import time
from dataclasses import replace
from fractions import Fraction
from math import gcd, lcm

import sympy as sp

from . import search_options, time_budget
from .certificate import Term, verify
from .nice_solution import is_nice

MAX_PIVOTS = 32       # accepted pivots per certificate
MAX_TRIALS = 4000     # pivot candidates scored per certificate
# Soft limit, checked between candidates only: one scoring already running
# and the final exact verify are not interrupted, so it can overrun a little.
MAX_SECONDS = 2.0
HEIGHT_CAP = 10_000   # fewer squares win only among forms printed this small
PIVOT_SIZE_CAP = 300  # coefficients in all roots; beyond it: coalescing only


def _rational_dict(q, gens):
    """q as {monomial: Fraction}, or None when a coefficient is not in Q."""
    try:
        terms = sp.Poly(sp.expand(q), *gens).terms()
    except sp.PolynomialError:
        return None
    if not all(c.is_Rational for _, c in terms):
        return None
    return {m: Fraction(int(c.p), int(c.q)) for m, c in terms if c != 0}


def _combine(x, u, y, v):
    """x*u + y*v on coefficient dicts, zeros dropped."""
    out = {m: x * c for m, c in u.items()}
    for m, c in v.items():
        out[m] = out.get(m, 0) + y * c
    return {m: c for m, c in out.items() if c != 0}


def _coalesce(group):
    """Merge proportional squares (scale-aware); drop zero squares."""
    buckets = {}
    for A, q in group:
        if not q:
            continue
        lead = max(q)
        key = frozenset((m, c / q[lead]) for m, c in q.items())
        if key in buckets:
            B, q0 = buckets[key]
            ratio = q[lead] / q0[lead]
            buckets[key] = (B + A * ratio * ratio, q0)
        else:
            buckets[key] = (A, q)
    return list(buckets.values())


def _pivot(A, u, B, v, m):
    a, b = u.get(m, 0), v.get(m, 0)
    s = A * a * a + B * b * b
    return (s, _combine(A * a / s, u, B * b / s, v)), \
        (A * B / s, _combine(a, v, -b, u))


def _printed(A, q):
    """(outer coefficient, primitive integer root) as the certificate prints
    them: the content of q moved out and squared into the coefficient."""
    content = Fraction(gcd(*[c.numerator for c in q.values()]),
                       lcm(*[c.denominator for c in q.values()]))
    if q[max(q)] < 0:
        content = -content
    return A * content * content, {m: c / content for m, c in q.items()}


_stats_cache = {}


def _stats(A, q):
    """(height, approximate printed length) of one square."""
    if not q:
        return 0, 0
    key = (A, frozenset(q.items()))
    if len(_stats_cache) > 100_000:
        _stats_cache.clear()
    if key not in _stats_cache:
        coef, prim = _printed(A, q)
        nums = [abs(coef.numerator), coef.denominator] + \
            [abs(c.numerator) for c in prim.values()]
        length = (len(str(coef)) if coef != 1 else 0) + sum(
            (len(str(abs(c))) if abs(c) != 1 else 0) + 2 for c in prim.values())
        _stats_cache[key] = (max(nums), length)
    return _stats_cache[key]


def _score(groups):
    stats = [_stats(A, q) for g in groups for A, q in g]
    return (len(stats), max((h for h, _ in stats), default=0),
            sum(n for _, n in stats))


def _candidates(groups):
    """Every single pivot (followed by coalescing) of every group."""
    for gi, g in enumerate(groups):
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                (A, u), (B, v) = g[i], g[j]
                for m in sorted(set(u) | set(v)):
                    rest = [t for k, t in enumerate(g) if k not in (i, j)]
                    p, r = _pivot(A, u, B, v, m)
                    new = _coalesce(rest[:i] + [p] + rest[i:j - 1] + [r] + rest[j - 1:])
                    yield groups[:gi] + [new] + groups[gi + 1:]


def _improve(groups):
    """Greedy steepest descent on the score, within the caps."""
    groups = [_coalesce(g) for g in groups]
    trials, stop = 0, time.monotonic() + MAX_SECONDS
    cap = max(_score(groups)[1], HEIGHT_CAP)
    big = sum(len(q) for g in groups for _, q in g) > PIVOT_SIZE_CAP
    for _ in range(0 if big else MAX_PIVOTS):
        best, best_score = None, _score(groups)
        for cand in _candidates(groups):
            trials += 1
            if trials > MAX_TRIALS or time_budget.expired() \
                    or time.monotonic() > stop:
                break
            sc = _score(cand)
            if sc < best_score and sc[1] <= cap:
                best, best_score = cand, sc
        if best is None:
            break
        groups = best
    return groups


def _to_term(A, q, weights, gens):
    coef, prim = _printed(A, q)
    expr = sp.Add(*[sp.Rational(c.numerator, c.denominator) *
                    sp.Mul(*[g**e for g, e in zip(gens, m)])
                    for m, c in sorted(prim.items(), reverse=True)])
    return Term(sp.Rational(coef.numerator, coef.denominator), weights, expr)


def _weight_key(t):
    return tuple(sorted((sp.sstr(sp.expand(u)), sp.sstr(sp.expand(o)))
                        for u, o, _ in t.weights))


def polish_certificate(cert, problem, nice=False):
    """A verified, strictly better-scoring rewrite of cert, or cert itself.
    Cyclic mode is skipped: its Σ_cyc display groups must stay intact."""
    if search_options.symmetric or len(cert.terms) < 2 or \
            time_budget.expired():
        return cert
    gens = problem.gens
    members, dicts = {}, {}            # weight key -> term indices / dicts
    for i, t in enumerate(cert.terms):
        q = _rational_dict(t.q, gens) if sp.sympify(t.coef).is_Rational \
            else None
        if q is None:
            continue                   # radicals etc.: printed as found
        key = _weight_key(t)
        members.setdefault(key, []).append(i)
        c = sp.sympify(t.coef)
        dicts.setdefault(key, []).append((Fraction(int(c.p), int(c.q)), q))
    keys = list(dicts)
    before = [dicts[k] for k in keys]
    after = _improve(before)
    changed = {k: g for k, g0, g in zip(keys, before, after) if g != g0}
    if not changed or _score(after) >= _score(before):
        return cert
    first = {members[k][0]: k for k in changed}
    dropped = {i for k in changed for i in members[k]}
    terms = []
    for i, t in enumerate(cert.terms):
        if i in first:
            terms += [_to_term(A, q, t.weights, gens) for A, q in changed[first[i]]]
        elif i not in dropped:
            terms.append(t)
    new = replace(cert, terms=terms)
    if nice and is_nice(cert, gens) and not is_nice(new, gens):
        return cert
    return new if verify(new, problem)[0] else cert
