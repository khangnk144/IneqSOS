"""Exact side of the SOS quotient search M*P = S.

Squares are (weight, root) pairs: weight a positive Fraction, root a sparse
polynomial with rational coefficients.  Every function returns exact
squares or None; the final identity is checked again by
artin_certificate.verify_global_quotient, which shares no code with this.

  * reznick: M = (sum x_i^2)^D or (1 + sum x_i^2)^D, multinomial expansion.
  * frozen_denominators: any rational SOS close to a float Gram H is a
    valid denominator, so H is rounded (short numbers, exact LDL) or split
    by its eigenvectors (rounded; an SOS by construction).
  * absorb (Magron - Safey El Din): T - eps * sum z_a^2 has a Gram with
    margin, its float Cholesky factor is rounded to rationals, and the exact
    remainder u is paid out of the eps margin with the identity
    eps (x^2a + x^2b) + u_g x^(a+b)
        = |u_g|/2 (x^a + sgn(u_g) x^b)^2 + (eps - |u_g|/2)(x^2a + x^2b).
    Success iff every margin stays >= 0, an exact comparison.
  * rounded_numerator: the rounded Gram is corrected to satisfy the linear
    constraints exactly (exact_gram_rounding) and split by exact LDL; works
    on any basis, so also on bases cut down by the zeros of P."""
from fractions import Fraction
from math import ceil, factorial, log2, prod

import numpy as np

from . import sparse_poly as sp_
from .exact_gram_rounding import GramSystem, ldl
from .sdp_gram import NICE_DENOMS, ROUND_DENOMS

CHOL_BITS = (10, 20, 30, 40)        # rounding of the Cholesky factor
EIG_FLOOR = 1e-7                    # eigenvalues below this are dropped
EIG_DENOM = 10**4


def reznick(n, D, homog):
    """[(weight, root)] summing to (sum x_i^2)^D (forms) or
    (1 + sum x_i^2)^D: sum over |a| = D of D!/a! (x^a)^2."""
    k = n if homog else n + 1
    out = []
    for a in sp_.monomials_of_degree(k, D):
        w = Fraction(factorial(D), prod(factorial(e) for e in a))
        out.append((w, {a if homog else a[1:]: Fraction(1)}))
    return out


def square_sum(squares):
    total = {}
    for w, r in squares:
        total = sp_.add(total, sp_.scale(sp_.mul(r, r), w))
    return total


def _ldl_squares(M, Z):
    """Exact LDL^T of a rational PSD matrix M over the basis Z, or None."""
    dec = ldl(M)
    if dec is None:
        return None
    L, d = dec
    out = []
    for k, dk in enumerate(d):
        if dk > 0:
            root = {}
            for i in range(k, len(Z)):
                if L[i][k]:
                    root = sp_.add(root, sp_.scale(Z[i], L[i][k]))
            out.append((dk, root))
    return out


def frozen_denominators(H, V, nice):
    """Distinct candidate denominators from the float Gram H over the
    monomials V: H rounded to a small denominator (1, 12, 120) with an
    exact LDL first, then (not in nice mode) its rounded eigen-split."""
    Z = [{v: Fraction(1)} for v in V]
    H = np.asarray(H, dtype=float)
    H = (H + H.T) / 2 / max(np.abs(np.diag(H)).max(), 1e-300)
    seen, out = set(), []

    def keep(squares):
        key = frozenset(square_sum(squares).items()) if squares else None
        if key and key not in seen:
            seen.add(key)
            out.append(squares)
    for den in NICE_DENOMS:
        R = [[Fraction(round(v * den), den) for v in row] for row in H]
        keep(_ldl_squares(R, Z))
    if not nice:
        w, U = np.linalg.eigh(H)
        squares = []
        for lam, vec in zip(w, U.T):
            if lam > EIG_FLOOR * w.max():
                root = {V[i]: Fraction(float(c)).limit_denominator(EIG_DENOM)
                        for i, c in enumerate(vec)}
                root = {m: c for m, c in root.items() if c}
                wt = Fraction(float(lam)).limit_denominator(EIG_DENOM)
                if root and wt > 0:
                    squares.append((wt, root))
        keep(squares)
    return out


def _pairs(mons):
    """{g: [(a, b)]} over a < b in mons with a + b = g."""
    out = {}
    for i, a in enumerate(mons):
        for b in mons[i + 1:]:
            out.setdefault(tuple(x + y for x, y in zip(a, b)), []).append((a, b))
    return out


def _pay(u, eps, pairs):
    """Absorb the exact remainder u into the margins eps (updated in
    place); the binomial squares it adds, or None if some term has no
    pair or a margin goes negative."""
    extra = []
    for g, c in sorted(u.items(), key=lambda gc: -abs(gc[1])):
        half = tuple(e // 2 for e in g)
        if all(e % 2 == 0 for e in g) and half in eps:
            eps[half] += c
            continue
        if g not in pairs:
            return None
        a, b = max(pairs[g], key=lambda ab: min(eps[ab[0]], eps[ab[1]]))
        h = abs(c) / 2
        eps[a] -= h
        eps[b] -= h
        extra.append((h, {a: Fraction(1), b: Fraction(1 if c > 0 else -1)}))
    if any(v < 0 for v in eps.values()):
        return None
    return extra


def absorb(T, mons, G, t):
    """Exact squares summing to T from the float Gram G (over the
    monomials mons, margin t > 0), or None."""
    if t <= 0:
        return None
    e = Fraction(1, 2 ** ceil(-log2(t / 2)))         # a power of 2 <= t/2
    try:
        L = np.linalg.cholesky(np.asarray(G, dtype=float) - float(e) *
                               np.eye(len(mons)))
    except np.linalg.LinAlgError:
        return None
    pairs = _pairs(mons)
    base = sp_.add(T, {tuple(2 * x for x in m): e for m in mons}, -1)
    for bits in CHOL_BITS:
        scale = 2 ** bits
        squares = []
        for k in range(len(mons)):
            root = {mons[i]: Fraction(round(L[i, k] * scale), scale)
                    for i in range(k, len(mons))}
            root = {m: c for m, c in root.items() if c}
            if root:
                squares.append((Fraction(1), root))
        u = sp_.add(base, square_sum(squares), -1)
        eps = {m: e for m in mons}
        extra = _pay(u, eps, pairs)
        if extra is not None:
            diag = [(v, {m: Fraction(1)}) for m, v in eps.items() if v > 0]
            return squares + extra + diag
    return None


def rounded_numerator(T, Z, polys, kinds, vals, nice):
    """Exact squares summing to T from the float Gram point vals over the
    basis Z (rounded, corrected onto the linear constraints, exact LDL)."""
    rows = sorted({m for p in polys for m in p} | set(T))
    priority = sorted(range(len(polys)),        # diagonal absorbs the error
                      key=lambda u: kinds[u][2] != kinds[u][3])
    system = GramSystem(polys, T, rows, priority)
    denoms = NICE_DENOMS if nice else ROUND_DENOMS
    tries = [(D, system.pivot) for D in denoms]
    if not nice:
        tries.append((denoms[-1], system.project))
    for D, fix in tries:
        x0 = [Fraction(round(vals[u] * D), D) for u in range(len(polys))]
        x = x0 if system.exact(x0) else fix(x0)
        if x is None:
            continue
        M = [[Fraction(0)] * len(Z) for _ in Z]
        for u, (_, _, i, j) in enumerate(kinds):
            M[i][j] = M[j][i] = x[u]
        found = _ldl_squares(M, Z)
        if found is not None:
            return found
    return None
