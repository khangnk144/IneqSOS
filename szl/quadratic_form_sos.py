"""Exact SOS of a degree-2 polynomial by Lagrange's completing of squares
(LDL^T of its Gram matrix).  Works over any field sympy can decide signs in,
so coefficients such as sqrt(10) stay exact.
"""
import sympy as sp


def _is_zero(x):
    return sp.simplify(x) == 0


def quadratic_sos(f, gens):
    """Return [(coef > 0, q)] with f == sum coef*q^2, or None if f is not a
    positive semidefinite quadratic (possibly non-homogeneous)."""
    poly = sp.Poly(sp.expand(f), *gens)
    if poly.total_degree() > 2:
        return None
    homogeneous = poly.is_homogeneous
    basis = list(gens) if homogeneous else list(gens) + [sp.Integer(1)]
    n = len(basis)
    G = sp.zeros(n, n)
    for mon, c in poly.terms():
        idx = [i for i, e in enumerate(mon) for _ in range(e)]
        if len(idx) == 2:
            i, j = idx
        elif len(idx) == 1:
            if homogeneous:
                return None
            i, j = idx[0], n - 1
        else:
            if homogeneous:
                return None
            i = j = n - 1
        if i == j:
            G[i, i] += c
        else:
            G[i, j] += c / 2
            G[j, i] += c / 2
    terms = []
    for i in range(n):
        d = sp.radsimp(sp.simplify(G[i, i]))
        if _is_zero(d):
            if any(not _is_zero(G[i, j]) for j in range(i + 1, n)):
                return None
            continue
        if not d.is_positive:
            return None
        q = sp.Add(*[sp.radsimp(G[i, j] / d) * basis[j] for j in range(i, n)])
        terms.append((d, sp.expand(q)))
        for r in range(i + 1, n):
            for c in range(i + 1, n):
                G[r, c] = sp.simplify(G[r, c] - G[r, i] * G[i, c] / d)
    if sp.expand(f - sum(c * q**2 for c, q in terms)) != 0 and \
            sp.simplify(f - sum(c * q**2 for c, q in terms)) != 0:
        return None
    return terms
