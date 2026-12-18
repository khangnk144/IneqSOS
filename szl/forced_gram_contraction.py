"""Exact facial reduction of the Gram system; needs no SDP solver.

Each certificate sum_W W z^T Q_W z + sum R h - sum mu m P0 = P satisfies the
affine coefficient system AND Q_W >= 0.  Consequences true for EVERY solution
are decided in rational arithmetic and only shrink the search:
  * forced entry: same value on the whole affine solution set (one RREF of
    [A | b]: a pivot whose row has no free column);
  * forced Q_ii = 0: PSD zeroes row/column i, so feature i is dropped;
  * forced Q_ii = d > 0, Q_jj = e, Q_ij = c, c^2 = d e: the Gram factor
    columns are proportional, so z_i + (c/d) z_j replaces z_i and z_j;
  * a row whose free unknowns have exact bounds (diagonals, mu >= 0;
    |Q_ij| <= sqrt(Q_ii Q_jj) for known diagonals) and whose target is the
    sum of the upper (or lower) bounds forces every bound to be tight; this
    catches coefficient "collisions" that rank alone does not see.
Turning the contracted blocks into squares: forced_gram_certificate."""
from fractions import Fraction

from sympy import QQ
from sympy.polys.matrices import DomainMatrix

from . import sparse_poly as sp_
from . import time_budget
from .quadric_rational_points import _rational_sqrt

MAX_FEATURES, MAX_PASSES, MAX_UNKNOWNS = 18, 8, 2000


def size(blocks):
    return sum(len(Z) for _, _, Z in blocks)


def q_index(kinds):
    """("Q", b, i, j) -> unknown (mu kinds hold a dict, so they are skipped)."""
    return {kd: u for u, kd in enumerate(kinds) if kd[0] == "Q"}


def _forced(polys, P, fixes):
    """{unknown: value} constant on all solutions of sum x_u polys_u = P plus
    x_u = fixes[u]; None when that system is inconsistent."""
    rows = sorted({m for p in polys for m in p} | set(P))
    ridx, n = {m: r for r, m in enumerate(rows)}, len(polys)
    A = {}
    for u, p in enumerate(polys):
        for m, c in p.items():
            A.setdefault(ridx[m], {})[u] = QQ(c.numerator, c.denominator)
    for m, c in P.items():
        A.setdefault(ridx[m], {})[n] = QQ(c.numerator, c.denominator)
    for k, (u, v) in enumerate(sorted(fixes.items())):
        A[len(rows) + k] = {u: QQ(1)}
        if v:
            A[len(rows) + k][n] = QQ(v.numerator, v.denominator)
    R, piv = DomainMatrix(A, (len(rows) + len(fixes), n + 1), QQ).rref()
    if n in piv:
        return None
    dod, out = R.to_dod(), {}
    for r, p in enumerate(piv):
        row = dod.get(r, {})
        if all(k in (p, n) for k in row):
            v = QQ.to_sympy(row.get(n, QQ(0)))
            out[p] = Fraction(int(v.p), int(v.q))
    return out


def _bounds(u, kd, idx, forced):
    """Exact interval (lo, hi) of unknown u over PSD solutions; None = no
    usable finite information (free sign, or irrational Cauchy bound)."""
    if kd[0] == "mu" or (kd[0] == "Q" and kd[2] == kd[3]):
        return Fraction(0), None
    if kd[0] != "Q":
        return None
    _, b, i, j = kd
    d, e = forced.get(idx[("Q", b, i, i)]), forced.get(idx[("Q", b, j, j)])
    s = _rational_sqrt(d * e) if d is not None and e is not None else None
    return None if s is None else (-s, s)


def _saturated(polys, kinds, P, forced):
    """New fixes from rows whose target sits at the end of its exact range;
    False when some row cannot be met at all."""
    idx = q_index(kinds)
    rows = {}
    for u, p in enumerate(polys):
        for m, c in p.items():
            rows.setdefault(m, []).append((u, c))
    fixes = {}
    for m, terms in rows.items():
        rhs, free = P.get(m, Fraction(0)), []
        for u, c in terms:
            if u in forced:
                rhs -= c * forced[u]
            else:
                free.append((u, c))
        ends = []
        for u, c in free:
            bd = _bounds(u, kinds[u], idx, forced)
            if bd is None:
                break
            lo, hi = bd if c > 0 else (bd[1], bd[0])
            ends.append((u, lo, hi))
        else:
            if not free:
                continue
            for side in (1, 2):
                vals = [e[side] for e in ends]
                if any(v is None for v in vals):
                    continue
                total = sum(c * v for (_, c), v in zip(free, vals))
                if (rhs - total) * (1 if side == 1 else -1) < 0:
                    return False          # target outside the exact range
                if rhs == total:
                    fixes.update((u, v) for (u, _), v in zip(free, vals))
    return fixes


def merge(blocks, b, i, j, t):
    """Replace z_i by z_i + t z_j and drop z_j in block b (t = 0: drop)."""
    out = [(ids, W, list(Z)) for ids, W, Z in blocks]
    Z = out[b][2]
    Z[i] = sp_.add(Z[i], sp_.scale(Z[j], t))
    del Z[j]
    return out


def _structural(blocks, kinds, forced):
    """Blocks after the forced deletions/merges, the same list if none apply,
    None if a forced value contradicts PSD."""
    idx = q_index(kinds)
    val = lambda b, i, j: forced.get(idx[("Q", b, min(i, j), max(i, j))])
    for b, (_, _, Z) in enumerate(blocks):
        if any(val(b, i, i) is not None and val(b, i, i) < 0
               for i in range(len(Z))):
            return None
    if any(kd[0] == "mu" and forced.get(u, 0) < 0
           for u, kd in enumerate(kinds)):
        return None
    zero = [[i for i in range(len(Z)) if val(b, i, i) == 0]
            for b, (_, _, Z) in enumerate(blocks)]
    if any(zero):
        out = [(ids, W, [z for i, z in enumerate(Z) if i not in zero[b]])
               for b, (ids, W, Z) in enumerate(blocks)]
        return [blk for blk in out if blk[2]]
    out = []
    for b, (ids, W, Z) in enumerate(blocks):
        Z, used = list(Z), set()
        for i in range(len(Z)):
            for j in range(i + 1, len(Z)):
                d, e, c = val(b, i, i), val(b, j, j), val(b, i, j)
                if None in (d, e, c):
                    continue
                if c * c > d * e:
                    return None
                # disjoint pairs only: each merge reads unmerged features
                if c * c == d * e and not used & {i, j}:
                    Z[i] = sp_.add(Z[i], sp_.scale(Z[j], c / d))
                    used |= {i, j}
                    Z[j] = None
        out.append((ids, W, [z for z in Z if z is not None]))
    return out if size(out) < size(blocks) else blocks


def contract(blocks, build, P):
    """(blocks, polys, kinds, forced) after exact contraction, or None when
    no certificate exists in these blocks or a work cap is hit.
    build(blocks) -> (polys, kinds) is the Gram/R/mu linear map."""
    if any(len(Z) > MAX_FEATURES for _, _, Z in blocks):
        return None
    fixes = {}
    for _ in range(MAX_PASSES):
        if time_budget.expired():
            return None
        polys, kinds = build(blocks)
        if len(polys) > MAX_UNKNOWNS:
            return None
        forced = _forced(polys, P, fixes)
        if forced is None:
            return None
        new = _structural(blocks, kinds, forced)
        if new is None:
            return None
        if new is not blocks:
            blocks, fixes = new, {}
            continue
        more = _saturated(polys, kinds, P, forced)
        if more is False:
            return None
        if not more:
            return blocks, polys, kinds, forced
        fixes.update(more)
    return None
