"""New roots q for columns W*q^2, read off a Farkas separator y.

A column W*q^2 can enter (it breaks the separator) exactly when its price
y . coeff(W q^2) is negative.  With q = sum_a v_a z_a over an integer basis z
of the q's allowed in the block (those vanishing at every exact equality
point where W > 0) the price is v^T H v, H_ab = y . coeff(W z_a z_b).
Floats only rank and propose; a candidate is returned only after the exact
price of its column polynomial is checked negative.  An exactly PSD H proves
that no root of the block prices negatively.
"""
from fractions import Fraction
from itertools import combinations, product
from math import comb, gcd

import numpy as np
import sympy as sp

from . import gram_basis_reduction as gbr
from . import numeric_equality_points as nz
from . import sparse_poly as sp_
from .conjugate_point_kernel import rational_kernel, short_integer_basis
from .separator_eigen_directions import eigen_directions, exact_psd

MAX_BLOCK, KEEP = 40, 64
# (support size, max |coefficient|): short supports first, then wider ones
# while the work budget and time allow
LEVELS = ((1, 1), (2, 3), (3, 3), (2, 5), (3, 5), (4, 3), (4, 5), (5, 3),
          (5, 5), (6, 3), (7, 3), (8, 3))


def price(poly, y):
    """Exact y . coeff(poly); rows outside y's support count as 0."""
    return sum(c * y.get(m, 0) for m, c in poly.items())


def block_basis(gen, W):
    """(mons, ints): q = sum_a v_a sum_i ints[a][i] mons[i]; None when the
    allowed q's have no exact rational description here."""
    degs = gen._q_degrees(sp_.degree(W))
    if not degs:
        return [], []                     # no root degree fits this weight
    k = max(degs)
    mons = sp_.monomials_of_degree(gen.n, k) if gen.homog \
        else sp_.monomials_up_to(gen.n, k)
    pts = [p for p in gen.zeros if sp_.evaluate(W, p) > 0]
    # the same points as the SDP blocks: boundary-zero artefacts and points
    # where every monomial vanishes restrict nothing (then q is free)
    approx = nz.positive_points(W, gen.approx, gen.zeros, gen.homog)
    pts, approx, _ = gbr.binding(mons, pts, approx, [])
    if approx:
        ints = rational_kernel(mons, pts, approx)
    elif pts:
        V = sp.Matrix([[_rat(sp_.evaluate({m: Fraction(1)}, p))
                        for m in mons] for p in pts])
        null = V.nullspace()
        ints = short_integer_basis([list(v.T) for v in null]) if null else []
    else:
        ints = [[int(i == j) for j in range(len(mons))]
                for i in range(len(mons))]
    return None if ints is None else (mons, ints)


def _rat(x):
    return sp.Rational(x.numerator, x.denominator)


def separator_matrix(W, mons, ints, y):
    """Integer H (y and W rescaled by positive constants: signs kept)."""
    L = 1
    for v in list(y.values()) + list(W.values()):
        L = L * v.denominator // gcd(L, v.denominator)
    yi = {m: int(v * L) for m, v in y.items()}
    Wi = {m: int(c * L) for m, c in W.items()}
    nm = len(mons)
    Hm = [[0] * nm for _ in range(nm)]
    for i in range(nm):
        for j in range(i, nm):
            s = 0
            for w, c in Wi.items():
                s += c * yi.get(tuple(a + b + d for a, b, d in
                                      zip(w, mons[i], mons[j])), 0)
            Hm[i][j] = Hm[j][i] = s
    HB = [[sum(Hm[i][t] * row[t] for t in range(nm) if row[t])
           for row in ints] for i in range(nm)]
    return [[sum(ra[i] * HB[i][b] for i in range(nm) if ra[i])
             for b in range(len(ints))] for ra in ints]


def _coefficient_sets(k, h, prev_h):
    rng = [c for c in range(-h, h + 1) if c]
    out = [c for c in product(rng, repeat=k) if c[0] > 0 and
           max(map(abs, c)) > prev_h and _primitive(c)]
    return np.array(out, dtype=float).reshape(len(out), k)


def _primitive(c):
    g = 0
    for x in c:
        g = gcd(g, abs(x))
    return g == 1


def short_supports(Hf, Bf, work, stop):
    """Negative-price integer v with few nonzeros, level by level (wider
    supports and heights) while the work budget (work = [units left]) and
    time allow.  Returns ({support size: [v, most negative first]}, the
    last level searched)."""
    dim, found, prev, reached = len(Hf), {}, {}, None
    for k, h in LEVELS:
        if k > dim:
            continue
        C = _coefficient_sets(k, h, prev.get(k, 0))
        cost = comb(dim, k) * (len(C) + 50)      # 50 ~ per-support overhead
        if cost > work[0] or stop():
            break
        work[0] -= cost
        prev[k], reached = h, (k, h)
        got = found.setdefault(k, [])
        for pos in combinations(range(dim), k) if len(C) else ():
            idx = list(pos)
            prices = np.einsum('ij,jk,ik->i', C, Hf[np.ix_(idx, idx)], C)
            norms = ((C @ Bf[idx]) ** 2).sum(axis=1)
            for r in np.nonzero(prices < -1e-12 * norms)[0]:
                v = np.zeros(dim, dtype=int)
                v[idx] = C[r].astype(int)
                got.append((prices[r] / norms[r], v))
            if len(got) > 4 * KEEP:
                got[:] = sorted(got, key=lambda t: t[0])[:KEEP]
        got[:] = sorted(got, key=lambda t: t[0])[:KEEP]
    return {k: [v for _, v in got] for k, got in found.items()}, reached


def block_columns(ids, W, mons, ints, y, want, known, work, stop):
    """(new columns [(normalised price, poly, q)], psd, level) for one
    block; psd is True only when H is exactly PSD (no root can enter)."""
    H = separator_matrix(W, mons, ints, y)
    scale = max((abs(x) for row in H for x in row), default=0) or 1
    Hf = np.array(H, dtype=float) / float(scale)
    Bf = np.array(ints, dtype=float)
    longs, has_neg = eigen_directions(Hf, Bf)
    if not has_neg and exact_psd(H):
        return [], True, None
    shorts, level = short_supports(Hf, Bf, work, stop)
    out, seen, picked = [], set(), []
    for v in _round_robin([shorts[k] for k in sorted(shorts)] + [longs]):
        if len(out) >= want:
            break
        q = _root(v, mons, ints)
        poly = sp_.mul(W, sp_.mul(q, q))
        key = sp_.normal_key(poly, allow_sign_flip=False)
        if not q or key in known or key in seen or _parallel(v @ Bf, picked):
            continue
        seen.add(key)
        p = price(poly, y)
        if p < 0:
            picked.append(v @ Bf)
            out.append((p / sum(c * c for c in q.values()), poly, q))
    return out, False, level


def _round_robin(lists):
    """One proposal from each support size (and the long eigen list) in
    turn, each most negative first, so no tier starves the others."""
    for i in range(max(map(len, lists), default=0)):
        for lst in lists:
            yield from lst[i:i + 1]


def _parallel(u, picked, cos=0.98):
    """Near-duplicate of an accepted root (two roundings of one direction
    add almost nothing to the master)."""
    nu = float(np.linalg.norm(u))
    return any(abs(float(u @ w)) > cos * nu * float(np.linalg.norm(w))
               for w in picked)


def _root(v, mons, ints):
    coef = [sum(int(v[a]) * ints[a][i] for a in range(len(ints)))
            for i in range(len(mons))]
    g = 0
    for c in coef:
        g = gcd(g, abs(c))
    return {m: Fraction(c // g) for m, c in zip(mons, coef) if c} if g else {}
