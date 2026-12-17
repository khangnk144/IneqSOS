"""Symmetric SDP certificates.  When a permutation group G preserves the
problem, averaging any certificate over G gives a G-invariant one, so it is
enough to search those.  One Gram block per ORBIT of weights; its entry
(i, j) stands for the orbit sum  (1/|H|) sum_{g in G} g(W z_i z_j)  (H = the
stabiliser of W), so there are fewer blocks.  The exact Gram matrix is
averaged over H and split into orbit terms  alpha * sum_{g in G} g(W q^2),
i.e. a cyclic / symmetric sum of ONE square each, as in hand-written
solutions; the cheapest pieces (invariant q) are split off first."""
from fractions import Fraction

import sympy as sp
from sympy import QQ
from sympy.polys.matrices import DomainMatrix

from . import sparse_poly as sp_
from . import time_budget
from .column_generator import Column
from .exact_gram_rounding import ldl
from .symmetry import _index_map, act

ORBIT_SEARCH_MAX = 120   # n*|H| above this: plain LDL of the averaged Q


def _ids_image(ids, wmap):
    return tuple(sorted(wmap[i][0] for i in ids))


def _transform(Z, gZ):
    """Exact T with gZ = T Z (rows), or None if gZ leaves span(Z)."""
    mons = sorted({m for p in Z + gZ for m in p})
    A = sp.Matrix([[p.get(m, 0) for m in mons] for p in Z])
    B = sp.Matrix([[p.get(m, 0) for m in mons] for p in gZ])
    try:
        sol, params = A.T.gauss_jordan_solve(B.T)
    except ValueError:
        return None
    return None if params.shape[0] else _dm(sol.T.tolist())


def _dm(rows):
    return DomainMatrix([[QQ(int(sp.Rational(v).p), int(sp.Rational(v).q))
                          for v in r] for r in rows], (len(rows), len(rows[0])),
                        QQ)


def orbit_blocks(blocks, group, weights):
    """[(ids, W, Z, H, Ts)]: one block per weight orbit (smallest ids), its
    stabiliser H and exact maps h(Z) = T_h Z; None if a basis is not mapped
    onto itself (then the symmetric search is skipped)."""
    wmaps = {g: _index_map(weights, g, False) for g in group}
    out = []
    for ids, W, Z in blocks:
        if ids != min(_ids_image(ids, wmaps[g]) for g in group):
            continue
        H = [g for g in group if _ids_image(ids, wmaps[g]) == ids]
        Ts = [_transform(Z, [act(z, h) for z in Z]) for h in H]
        if any(T is None for T in Ts):
            return None
        out.append((ids, W, Z, H, Ts))
    return out


def orbit_poly(p, group, nH):
    tot = {}
    for g in group:
        tot = sp_.add(tot, act(p, g))
    return sp_.scale(tot, Fraction(1, nH))


def _candidates(n, Ts):
    """Pivot directions, invariant ones first: v = avg_{k in K} T_k e_i for
    K = H, then for the cyclic subgroups, then e_i itself."""
    I = DomainMatrix.eye(n, QQ)
    avgs = [sum(Ts[1:], Ts[0]) * QQ(1, len(Ts))]
    for T in Ts[1:]:
        powers, P = [I], T
        while P != I and len(powers) < len(Ts):
            powers.append(P)
            P = P * T
        avgs.append(sum(powers[1:], powers[0]) * QQ(1, len(powers)))
    avgs.append(I)
    return [A.extract(list(range(n)), [i]) for A in avgs for i in range(n)]


def orbit_terms(Q, Ts):
    """H-invariant exact Q (after averaging) as [(alpha, u)] with
    z^T Q z = sum alpha * sum_h (u^T T_h z)^2, or None if Q is not PSD."""
    n = Q.shape[0]
    Q = sum((T.transpose() * Q * T for T in Ts[1:]),
            Ts[0].transpose() * Q * Ts[0]) * QQ(1, len(Ts))
    if n * len(Ts) > ORBIT_SEARCH_MAX:      # the search costs ~ (n |H|)^2
        return _plain_terms(Q, len(Ts))
    cands, out = _candidates(n, Ts), []
    for _ in range(n + 1):
        if Q.is_zero_matrix:
            return out
        if time_budget.expired():
            return None
        step = None
        for v in cands:
            if (v.transpose() * Q * v)[0, 0].element <= 0:
                continue
            E = DomainMatrix.hstack(*[T * v for T in Ts])
            _, piv = (Q * E).rref()
            E = E.extract(list(range(n)), list(piv))
            M = E.transpose() * Q * E
            Mf = [[Fraction(int(x.numerator), int(x.denominator)) for x in r]
                  for r in M.to_list()]
            dec = ldl(Mf)
            if dec is None or min(dec[1]) <= 0:
                return None                      # Q is not PSD
            N = Q * E * M.inv() * E.transpose() * Q
            u = Q * v
            R = sum((T.transpose() * u * u.transpose() * T for T in Ts[1:]),
                    Ts[0].transpose() * u * u.transpose() * Ts[0])
            k = next(i for i in range(n) if R[i, i].element != 0)
            alpha = N[k, k].element / R[k, k].element
            if N == R * alpha:
                step = (N, [(alpha, u)])
                break
            if step is None:                     # fallback: plain LDL of N
                step = (N, None)
        if step is None:
            return None
        N, terms = step
        if terms is None:
            terms = _plain_terms(N, len(Ts))
            if terms is None:
                return None
        out += terms
        Q = Q - N
    return None


def _plain_terms(N, nH):
    """An H-invariant PSD N as orbit terms via plain LDL: N = avg_h T_h^T N
    T_h, so N = sum d_k l_k l_k^T gives the terms (d_k / |H|, l_k)."""
    n = N.shape[0]
    dec = ldl([[Fraction(int(x.numerator), int(x.denominator)) for x in r]
               for r in N.to_list()])
    if dec is None:
        return None
    L, d = dec
    return [(QQ(dk.numerator, dk.denominator) * QQ(1, nH),
             DomainMatrix([[QQ(L[i][k].numerator, L[i][k].denominator)]
                           for i in range(n)], (n, 1), QQ))
            for k, dk in enumerate(d) if dk > 0]


def orbit_columns_from(oblocks, grams, group, weights):
    """Columns + lambdas: every orbit term becomes its |G| images (merged
    where they coincide)."""
    wmaps = [(g, _index_map(weights, g, False)) for g in group]
    merged = {}
    for (ids, _, Z, _, Ts), Q in zip(oblocks, grams):
        terms = orbit_terms(_dm(Q), Ts)
        if terms is None:
            return None
        for alpha, u in terms:
            q = {}
            for c, z in zip(u.to_list(), Z):
                if c[0]:
                    q = sp_.add(q, sp_.scale(z, Fraction(int(c[0].numerator),
                                                         int(c[0].denominator))))
            lam = Fraction(int(alpha.numerator), int(alpha.denominator))
            for g, wm in wmaps:
                gq = act(q, g)
                items = sorted(gq.items())       # q and -q: same square
                if items and items[0][1] < 0:
                    gq = sp_.scale(gq, -1)
                key = (_ids_image(ids, wm), tuple(sorted(gq.items())))
                old = merged.get(key)
                merged[key] = (old[0] + lam if old else lam, key[0], gq)
    cols = [Column({}, 'sq', weight=w, q=q) for _, w, q in merged.values()]
    return cols, {i: lam for i, (lam, _, _) in enumerate(merged.values())}
