"""Exact side of the SDP step: correct a rounded Gram solution so the linear
constraints hold in rational arithmetic, and certify PSD by exact LDL^T."""
from fractions import Fraction

from sympy import QQ
from sympy.polys.matrices import DomainMatrix

from . import sparse_poly as sp_
from .column_generator import Column


def _q(v):
    return QQ(v.numerator, v.denominator)


def _frac(col):
    return [Fraction(int(v.p), int(v.q)) for v in col.to_Matrix()]


def _col(vals):
    return DomainMatrix({i: {0: _q(v)} for i, v in enumerate(vals) if v},
                        (len(vals), 1), QQ)


class GramSystem:
    """sum_u x_u polys_u == P as a sparse exact system.  The pivot choice and
    the independent rows do not depend on the rounded point, so they are
    computed once and reused for every rounding."""

    def __init__(self, polys, P, rows, priority):
        ridx = {m: r for r, m in enumerate(rows)}
        A = {}
        for u, p in enumerate(polys):
            for m, c in p.items():
                A.setdefault(ridx[m], {})[u] = _q(c)
        self.n, self.allr = len(polys), list(range(len(rows)))
        self.A = DomainMatrix(A, (len(rows), len(polys)), QQ)
        self.b = _col([P.get(m, Fraction(0)) for m in rows])
        _, pv = self.A.extract(self.allr, priority).rref()
        self.piv = [priority[k] for k in pv]
        pivset = set(self.piv)
        self.rest = [u for u in range(self.n) if u not in pivset]
        self.Apiv = self.A.extract(self.allr, self.piv)
        self.Arest = self.A.extract(self.allr, self.rest)
        self._proj = None

    def exact(self, x0):
        return (self.A * _col(x0) - self.b).is_zero_matrix

    def pivot(self, x0):
        """Re-solve only the pivot unknowns (chosen in priority order); the
        others keep their rounded, short values.  None if inconsistent."""
        rhs = self.b - self.Arest * _col([x0[u] for u in self.rest])
        aug, pv = self.Apiv.hstack(rhs).rref()
        if len(self.piv) in pv:
            return None
        x = list(x0)
        for u, v in zip(self.piv, _frac(aug.extract(list(range(len(self.piv))),
                                                    [len(self.piv)]))):
            x[u] = v
        return x

    def project(self, x0):
        """Orthogonal projection onto the constraints (moves every unknown;
        long numbers).  None if the system is inconsistent."""
        if self._proj is None:
            _, prow = self.A.transpose().rref()
            Ar = self.A.extract(list(prow), list(range(self.n)))
            self._proj = (list(prow), Ar, Ar * Ar.transpose())
        prow, Ar, G = self._proj
        xv = _col(x0)
        try:
            y = G.lu_solve((self.A * xv - self.b).extract(prow, [0]))
        except Exception:            # singular: inconsistent data
            return None
        x = xv - Ar.transpose() * y
        return _frac(x) if (self.A * x - self.b).is_zero_matrix else None


def ldl(M):
    """Exact M = L diag(d) L^T for a PSD rational M, else None."""
    n = len(M)
    L = [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    d = [Fraction(0)] * n
    for k in range(n):
        d[k] = M[k][k] - sum(L[k][j] ** 2 * d[j] for j in range(k))
        if d[k] < 0:
            return None
        for i in range(k + 1, n):
            s = M[i][k] - sum(L[i][j] * L[k][j] * d[j] for j in range(k))
            if d[k] == 0:
                if s != 0:
                    return None      # zero pivot, nonzero column: not PSD
            else:
                L[i][k] = s / d[k]
    return L, d


def gram_columns(blocks, kinds, x, split=None):
    """Exact Gram values x -> (columns, {index: lambda}): R and mu as
    equality/multiplier columns, each Q_W >= 0 split into squares by LDL
    (or by split(grams) -> (columns, lambdas), None if not PSD)."""
    cols, lam = [], {}
    grams = [[[Fraction(0)] * len(Z) for _ in Z] for _, _, Z in blocks]
    for u, kd in enumerate(kinds):
        if kd[0] == "Q":
            _, b, i, j = kd
            grams[b][i][j] = grams[b][j][i] = x[u]
        elif x[u] != 0:
            col = Column({}, 'eq', eq_index=kd[1], eq_mono=kd[2],
                         sign=1 if x[u] > 0 else -1) if kd[0] == "R" \
                else Column({}, 'mult', q=kd[2])
            lam[len(cols)] = abs(x[u])
            cols.append(col)
    if split is not None:
        found = split(grams)
        if found is None:
            return None
        for i, c in enumerate(found[0]):
            lam[len(cols)] = found[1][i]
            cols.append(c)
        return cols, lam
    for (ids, _, Z), M in zip(blocks, grams):
        dec = ldl(M)
        if dec is None:
            return None
        L, d = dec
        for k, dk in enumerate(d):
            if dk > 0:
                q = {}
                for i in range(k, len(Z)):
                    if L[i][k]:
                        q = sp_.add(q, sp_.scale(Z[i], L[i][k]))
                lam[len(cols)] = dk
                cols.append(Column({}, 'sq', weight=ids, q=q))
    return cols, lam
