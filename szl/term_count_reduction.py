"""Fewer squares by an exact Caratheodory step across all terms.

With v_j = W_j * q_j^2, an exact null vector d (sum_j d_j v_j = 0) having
some d_j > 0 moves  c_j -> c_j - t*d_j,  t = min_{d_j > 0} c_j / d_j:  all
c_j stay >= 0, sum_j c_j v_j (hence the identity) is unchanged and at least
one term vanishes.  Only outer coefficients change; q_j, W_j, the
denominator and the cofactors R_k*h_k are kept.  Multiples of h_k are not
added as free columns: that needs a monomial basis for R_k and a rewrite of
it, while the dependencies that matter are among the squares themselves.

Quality policy: fewer printed terms first, then the smallest printed height.
A shorter proof is not worth an unreadable one: no move may push the height
above max(height of the input, HEIGHT_CAP), and in nice mode the result must
print only small fractions and pass is_nice.  The greedy path depends on the
null basis, so a few cheap variants run and the best admissible one is kept.
"""
import time
from dataclasses import replace
from fractions import Fraction

import sympy as sp

from . import search_options, time_budget
from .certificate import Term, verify
from .merge_same_weight_squares import merge_same_weight
from .nice_solution import NICE_DEN, NICE_NUM, is_nice
from .presentation_polish import HEIGHT_CAP, _printed, _rational_dict, _stats

MAX_STEPS = 64        # accepted moves per run (each drops >= 1 term)
# MAX_STEPS is the real bound, so the result does not depend on machine load;
# this clock is only a soft safety net, checked between moves.
MAX_SECONDS = 10.0


def _axpy(u, f, v):
    """u + f*v on sparse dicts, zeros dropped."""
    out = dict(u)
    for k, c in v.items():
        s = out.get(k, 0) + f * c
        if s:
            out[k] = s
        else:
            out.pop(k, None)
    return out


def _size(v):
    return max(max(abs(c.numerator), c.denominator) for c in v.values()), len(v)


def _null_basis(vectors, order):
    """Exact basis of {d : sum_j d_j v_j = 0} by Gauss-Jordan over Q, columns
    taken in `order`: in reduced echelon form each free column is written
    with earlier pivots only, so simplest-first gives dependencies on the
    simplest squares and keeps the moves' numbers small."""
    rows = {}
    for j, v in enumerate(vectors):
        for m, c in v.items():
            rows.setdefault(m, {})[j] = c
    rows, pivots = list(rows.values()), {}
    for col in order:
        live = [i for i, r in enumerate(rows) if r.get(col)]
        if not live:
            continue
        r = rows.pop(min(live, key=lambda i: len(rows[i])))
        r = {k: c / r[col] for k, c in r.items()}
        rows = [_axpy(s, -s[col], r) if s.get(col) else s for s in rows]
        pivots = {pc: _axpy(p, -p[col], r) if p.get(col) else p
                  for pc, p in pivots.items()}
        pivots[col] = r
    basis = []
    for f in (j for j in order if j not in pivots):
        d = {f: Fraction(1)}
        d.update({pc: -p[f] for pc, p in pivots.items() if p.get(f)})
        basis.append(d)
    return basis


def _drop_columns(basis, cols):
    """Null basis once `cols` are gone: the part of span(basis) with d_k = 0."""
    for k in cols:
        hit = [b for b in basis if b.get(k)]
        if hit:
            b = min(hit, key=len)
            basis = [o if not o.get(k) else _axpy(o, -o[k] / b[k], b)
                     for o in basis if o is not b]
    return basis


def _height(coef, qs):
    return max((_stats(c, qs[j])[0] for j, c in coef.items()), default=0)


def _readable(c, q):
    """The printed outer coefficient is a small fraction (as is_nice asks)."""
    coef = _printed(c, q)[0]
    return coef.denominator <= NICE_DEN and abs(coef.numerator) <= NICE_NUM


def _best_move(coef, qs, basis, strict, cap):
    """Coefficients after the best admissible move, or None."""
    best, best_key = None, None
    for d in basis:
        for sign in (1, -1):
            pos = [j for j, x in d.items() if sign * x > 0]
            if not pos:
                continue
            t = min(coef[j] / (sign * d[j]) for j in pos)
            new = dict(coef)
            for j, x in d.items():
                new[j] -= t * sign * x
                if new[j] == 0:
                    del new[j]
            if strict and not all(_readable(new[j], qs[j])
                                  for j in d if j in new):
                continue
            key = (len(new), _height(new, qs))
            if key[1] <= cap and (best is None or key < best_key):
                best, best_key = new, key
    return best


def _reduce(coef, qs, basis, strict, cap, stop):
    for _ in range(MAX_STEPS):
        if not basis or time_budget.expired() or time.monotonic() > stop:
            break
        new = _best_move(coef, qs, basis, strict, cap)
        if new is None:
            break
        basis = _drop_columns(basis, [j for j in coef if j not in new])
        coef = new
    return coef


def _movable(cert, gens):
    """(index, coefficient, root dict, vector W*q^2) of every term whose
    numbers are all rational; the others are kept exactly as found."""
    out = []
    for i, t in enumerate(cert.terms):
        c = sp.sympify(t.coef)
        q = _rational_dict(t.q, gens) if c.is_Rational else None
        w = sp.Mul(*[u for u, _, _ in t.weights])
        v = _rational_dict(w * t.q**2, gens) if q else None
        if v:
            out.append((i, Fraction(int(c.p), int(c.q)), q, v))
    return out


def _search(coef0, qs, vecs, nice):
    """Fewest-term admissible coefficients over a few greedy variants."""
    cap = max(_height(coef0, qs), HEIGHT_CAP)
    stop = time.monotonic() + MAX_SECONDS
    simple = sorted(range(len(vecs)), key=lambda j: _size(vecs[j]))
    best = coef0
    for order in (simple, list(range(len(vecs)))):
        basis = _null_basis(vecs, order)
        for strict in ((True, False) if nice and basis else (False,)):
            c = _reduce(coef0, qs, basis, strict, cap, stop)
            if nice and not all(_readable(x, qs[j]) for j, x in c.items()):
                continue
            if (len(c), _height(c, qs)) < (len(best), _height(best, qs)):
                best = c
    return best


def reduce_term_count(cert, problem, nice=False):
    """A verified certificate with strictly fewer terms, or cert itself.
    Cyclic mode is skipped: its Σ_cyc display needs orbit-equal
    coefficients, which a per-term move would break."""
    if search_options.symmetric or len(cert.terms) < 2 or \
            time_budget.expired():
        return cert
    gens = problem.gens
    rows = _movable(cert, gens)
    if len(rows) < 2:
        return cert
    coef0 = {k: c for k, (_, c, _, _) in enumerate(rows)}
    qs = [q for _, _, q, _ in rows]
    coef = _search(coef0, qs, [v for _, _, _, v in rows], nice)
    if len(coef) >= len(coef0):
        return cert
    where = {i: k for k, (i, _, _, _) in enumerate(rows)}
    terms = []
    for i, t in enumerate(cert.terms):
        k = where.get(i)
        if k is None or coef.get(k) == coef0[k]:
            terms.append(t)
        elif k in coef:
            c = coef[k]
            terms.append(Term(sp.Rational(c.numerator, c.denominator),
                              t.weights, t.q))
    merged = merge_same_weight(terms, gens)
    if len(merged) < len(terms) and (not nice or is_nice(
            replace(cert, terms=merged), gens)):
        terms = merged               # the reduction can expose a merge
    new = replace(cert, terms=terms)
    if nice and not is_nice(new, gens):
        return cert
    return new if verify(new, problem)[0] else cert
