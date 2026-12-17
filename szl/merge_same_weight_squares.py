"""Fewer squares after the LP: terms sharing the same weight W are merged.

sum_i lam_i * W * q_i^2 = W * e^T G e, where e is a basis of span{q_i} and
G = C^T diag(lam) C is positive semidefinite; LDL^T of G rewrites the group
as rank(G) <= #terms squares.  Done only when every number is rational (so
the result stays exact) and the merged group prints shorter than before:
fewer squares are not worth 1/52872660-style coefficients.
"""
import sympy as sp

from . import search_options
from .certificate import Term
from .certificate_text import cyclic_groups


def _rational(x):
    return sp.nsimplify(x).is_Rational


def _basis(qs, gens):
    """Independent subset of qs (simplest first) and coordinates of every q."""
    monos = sorted({m for q in qs for m in sp.Poly(q, *gens).monoms()})
    vec = lambda q: [sp.Poly(q, *gens).coeff_monomial(m) for m in monos]
    order = sorted(range(len(qs)), key=lambda i: len(sp.sstr(qs[i])))
    chosen = []
    for i in order:
        if sp.Matrix([vec(qs[j]) for j in chosen + [i]]).rank() == len(chosen) + 1:
            chosen.append(i)
    B = sp.Matrix([vec(qs[j]) for j in chosen])          # r x monomials
    coords = [list(B.T.solve_least_squares(sp.Matrix(vec(q)))) for q in qs]
    return [qs[j] for j in chosen], coords


def _ldl(G, basis):
    G, n, out = sp.Matrix(G), len(basis), []
    for i in range(n):
        d = G[i, i]
        if d == 0:
            continue                 # PSD: the whole row is zero as well
        out.append((d, sp.expand(sum(G[i, j] / d * basis[j]
                                     for j in range(i, n)))))
        for r in range(i + 1, n):
            for c in range(i + 1, n):
                G[r, c] -= G[r, i] * G[i, c] / d
    return out


def _length(pairs):
    return sum(len(sp.sstr(c)) + len(sp.sstr(q)) for c, q in pairs)


def merge_same_weight(terms, gens):
    """Merged terms, unless the original prints shorter (cyclic sums print
    as one  Σ_cyc  term, which merging would destroy)."""
    out = _merge(terms, gens)
    if out == terms or not search_options.symmetric:
        return out                     # plain mode: the merge as before

    def shown(ts):                     # printed length, one line per group
        return sum(len(sp.sstr(ts[g[0]].coef)) + len(sp.sstr(ts[g[0]].q))
                   for g in cyclic_groups(ts, gens))
    return out if shown(out) < shown(terms) else terms


def _merge(terms, gens):
    groups = {}
    for t in terms:
        key = tuple(sorted(sp.sstr(o) for _, o, _ in t.weights))
        groups.setdefault(key, []).append(t)
    out = []
    for group in groups.values():
        qs = [sp.expand(t.q) for t in group]
        exact = all(_rational(t.coef) for t in group) and all(
            all(_rational(c) for c in sp.Poly(q, *gens).coeffs()) for q in qs)
        if len(group) < 2 or not exact:
            out.extend(group)
            continue
        basis, coords = _basis(qs, gens)
        if len(basis) >= len(group):
            out.extend(group)
            continue
        C = sp.Matrix(coords)                              # k x r
        G = C.T * sp.diag(*[t.coef for t in group]) * C
        merged = _ldl(G, basis)
        if _length(merged) >= _length([(t.coef, q) for t, q in zip(group, qs)]):
            out.extend(group)
            continue
        out.extend(Term(d, group[0].weights, q) for d, q in merged)
    return out
