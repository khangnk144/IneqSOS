"""Build the column dictionary {W*q^2} plus equality-multiplier columns.

W ranges over products (with repetition) of the domain polynomials g_i >= 0,
q over factor_candidates.  Columns are deduplicated up to a positive factor.
"""
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations_with_replacement, islice

from . import factor_candidates as fc
from . import numeric_equality_points as nz
from . import search_options
from . import sparse_poly as sp_
from .conjugate_point_kernel import invariant_kernel
from .symmetry import act

INV_H = 6        # invariant kernels are tiny: wider coefficients are cheap


@dataclass
class Column:
    poly: dict
    kind: str                 # 'sq' (W*q^2) or 'eq' (sign*m*h)
    weight: tuple = ()        # indices of the g_i in W (with repetition)
    q: dict = None
    eq_index: int = -1
    eq_mono: tuple = None
    sign: int = 1
    rank: tuple = ()
    members: list = None      # G-images when this is a symmetry-orbit column


class ColumnGenerator:
    def __init__(self, gens, P, weights, eqs, homogeneous, zeros,
                 structure=(), approx_zeros=(), lemma_count=0, group=()):
        self.n = len(gens)
        self.group = group                 # symmetry of the problem
        self.lemma_count = lemma_count     # the last weights are lemmas
        self.approx = list(approx_zeros)   # irrational equality points
        self.structure = [a for a in structure
                          if not homogeneous or sp_.is_homogeneous(a)]
        # an equality of higher degree than P can cancel higher-degree
        # squares (3-a-b-c = sum (a-1)^2/2 - h/2 with h = a^2+b^2+c^2-3)
        self.P = P
        self.D = max([sp_.degree(P)] + [sp_.degree(h) for h in eqs])
        # y = x^3 => xy >= 0 needs cap 4: xy = (x^2)^2 + x*(y - x^3).  Only
        # equality searches are raised (they are never homogeneous); every
        # cap below (weights, q degrees, h-multiples, SDP blocks) reads self.D
        if eqs:
            self.D += search_options.extra_degree
        self.weights, self.eqs = weights, eqs
        self.homog, self.zeros = homogeneous, zeros
        self.seen, self.columns = set(), []

    def _weights(self, max_factors):
        """Products of <= max_factors hypotheses; a lemma (e.g. Schur) times
        any product of the others comes in every tier: 27abc*S is the
        point of having S, and would otherwise wait for 4-factor weights."""
        base = range(len(self.weights) - self.lemma_count)
        combos = [ids for r in range(1, max_factors + 1)
                  for ids in combinations_with_replacement(base, r)]
        for L in range(len(base), len(self.weights)):
            combos += [ids + (L,) for r in range(self.D + 1)
                       for ids in combinations_with_replacement(base, r)]
        out = [((), sp_.one(self.n))]
        for ids in combos:
            W = sp_.one(self.n)
            for i in ids:
                W = sp_.mul(W, self.weights[i])
            if sp_.degree(W) <= self.D and \
                    not (self.homog and not sp_.is_homogeneous(W)):
                out.append((ids, W))
        return out

    def _q_degrees(self, wdeg):
        rest = self.D - wdeg
        if rest < 0:
            return []
        if self.homog:
            return [rest // 2] if rest % 2 == 0 else []
        return list(range(rest // 2 + 1))

    def _add(self, col):
        key = sp_.normal_key(col.poly, allow_sign_flip=False)
        if col.poly and key not in self.seen:
            self.seen.add(key)
            self.columns.append(col)
            return True
        return False

    def add_column(self, col):
        return self._add(col)

    def add_equality_columns(self):
        for k, h in enumerate(self.eqs):
            for m in sp_.monomials_up_to(self.n, self.D - sp_.degree(h)):
                mh = sp_.mul({m: Fraction(1)}, h)
                for sign in (1, -1):
                    self._add(Column(sp_.scale(mh, sign), 'eq', eq_index=k,
                                     eq_mono=m, sign=sign, rank=(0,)))

    def add_tier(self, H, s, wf, pf, cap, gen_budget):
        atoms = fc.linear_atoms(self.n, H, min(s, 3), self.homog)
        atoms += [g for g in self.weights + self.eqs
                  if not self.homog or sp_.is_homogeneous(g)]
        added, streams = 0, {}
        weights = self._weights(wf)
        per_weight = max(cap // max(len(weights), 1), 50)
        for ids, W in weights:
            if added >= cap:
                break
            needed_pts = [p for p in self.zeros if sp_.evaluate(W, p) > 0]
            needed = 0
            for i, p in enumerate(self.zeros):
                if sp_.evaluate(W, p) > 0:
                    needed |= 1 << i
            degs = self._q_degrees(sp_.degree(W))
            approx = [p for p in self.approx if nz.positive(W, p)]
            inv = bool(self.group) and all(act(W, g) == W for g in self.group)
            key = (tuple(degs), needed, tuple(approx), inv)   # q's depend
            if key not in streams:                    # only on these: share
                streams[key] = _Shared(self._candidates(
                    degs, needed_pts, needed, atoms, H, s, pf, gen_budget,
                    per_weight // 4, approx, inv))
            count = 0
            for q in streams[key]:
                if count >= per_weight or added >= cap:
                    break
                if any(not nz.vanishes(q, p) for p in approx):
                    continue          # q must vanish where W > 0 and P = 0
                col = Column(sp_.mul(W, sp_.mul(q, q)), 'sq', ids, q,
                             rank=_rank(q, ids))
                if self._add(col):
                    count += 1
                    added += 1
        return added

    def _candidates(self, degs, needed_pts, needed, atoms, H, s, pf, budget,
                    kernel_quota, approx=(), inv=False):
        """Lazy stream of q's: consumed only until the per-weight quota.
        Kernel forms are dense, so they get a share of it, not all of it."""
        if self.structure and degs:      # how F was written: try those first
            yield from fc.product_forms(self.structure, set(degs), pf, needed,
                                        self.zeros, budget)
        for k in degs:
            mons = sp_.monomials_of_degree(self.n, k) if self.homog \
                else sp_.monomials_up_to(self.n, k)
            if inv and (needed_pts or approx):   # invariant q for invariant W
                ints = invariant_kernel(mons, needed_pts, approx, self.group)
                yield from islice(fc.kernel_forms(mons, (), max(H, INV_H),
                                                  budget, ints=ints), kernel_quota)
            ss = fc.pick_support(len(mons), H, s, budget)
            yield from islice(fc.kernel_forms(mons, needed_pts, H, budget,
                                             approx),
                              kernel_quota)
            yield from fc.direct_forms(mons, H, ss, needed_pts, budget)
        if degs and max(degs) >= 1:
            yield from fc.product_forms(atoms, set(degs), pf, needed,
                                        self.zeros, budget)

    def ordered(self):
        return sorted(self.columns, key=lambda c: c.rank)


class _Shared:
    """A lazy stream several weights read from: items already produced are
    replayed, new ones are pulled from the underlying generator on demand."""

    def __init__(self, it):
        self.it, self.items, self.done = it, [], False

    def __iter__(self):
        i = 0
        while True:
            if i == len(self.items):
                if self.done:
                    return
                try:
                    self.items.append(next(self.it))
                except StopIteration:
                    self.done = True
                    return
            yield self.items[i]
            i += 1


def _rank(q, ids):
    height = max(abs(c) for c in q.values())
    return (1, len(q), height, len(ids), sp_.degree(q))


def column_squares(col):
    """Squares a column prints (equality / multiplier columns print none)."""
    return 0 if col.kind in ('eq', 'mult') else len(col.members or [col])


def column_cost(col):
    """LP objective weight: simpler columns are cheaper."""
    return 1.0 if col.kind in ('eq', 'mult') else 1.0 + col.rank[1] + 0.1 * col.rank[2]
