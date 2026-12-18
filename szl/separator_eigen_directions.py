"""Long candidate roots read off a separator matrix H (price v^T H v):
integer vectors close to its negative eigenspace, and an exact PSD test
(an exactly PSD H means no root of that block can price negatively).
Floats only propose; the caller checks every price exactly."""
from fractions import Fraction
from itertools import combinations
from math import gcd

import numpy as np
import sympy as sp
from sympy.polys.matrices import DomainMatrix
from sympy.polys.matrices.exceptions import DMError

LLL_MAX_DIM = 30
SCALES = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 30)
LATTICE_WEIGHTS = (10, 1000)      # sympy LLL: ~1 s per weight at dim 30


def exact_psd(H):
    """Symmetric elimination over Q: True iff H is positive semidefinite."""
    A = [[Fraction(x) for x in row] for row in H]
    n = len(A)
    for k in range(n):
        d = A[k][k]
        if d < 0 or (d == 0 and any(A[k][j] for j in range(k + 1, n))):
            return False
        if d == 0:
            continue
        for i in range(k + 1, n):
            f = A[i][k] / d
            if f:
                for j in range(k + 1, n):
                    A[i][j] -= f * A[k][j]
    return True


def eigen_directions(Hf, Bf):
    """Integer vectors near the negative eigenspace of Hf, most negative
    normalised price first: rounded scaled eigenvectors, LLL-short lattice
    vectors, and sums/differences of the best distinct ones."""
    dim = len(Hf)
    w, V = np.linalg.eigh(Hf)
    neg = [i for i in range(dim) if w[i] < -1e-9 * max(1.0, abs(w).max())]
    out = []
    for i in neg[:6]:
        u = V[:, i] / np.abs(V[:, i]).max()
        out += [np.rint(u * s).astype(int) for s in SCALES]
    if neg and dim <= LLL_MAX_DIM:
        comp = V[:, [i for i in range(dim) if i not in neg]]
        for wt in LATTICE_WEIGHTS:
            out += _lll_rows(np.hstack([np.eye(dim), np.rint(wt * comp)]), dim)
    out = sorted(_distinct(out), key=lambda v: score(v, Hf, Bf))
    top = out[:8]
    out += [a + s * b for a, b in combinations(top, 2) for s in (1, -1)]
    return sorted(_distinct(out), key=lambda v: score(v, Hf, Bf)), bool(neg)


def score(v, Hf, Bf):
    """Float price of v per unit squared coefficient norm of its root."""
    return float(v @ Hf @ v) / max(float(((v @ Bf) ** 2).sum()), 1e-300)


def _distinct(vs):
    out, seen = [], set()
    for v in vs:
        g = 0
        for x in v:
            g = gcd(g, abs(int(x)))
        if not g:
            continue
        v = v // g
        v = -v if v[np.nonzero(v)[0][0]] < 0 else v
        if tuple(v) not in seen:
            seen.add(tuple(v))
            out.append(v)
    return out


def _lll_rows(M, dim):
    try:
        rows = [[sp.ZZ(int(x)) for x in r] for r in M]
        R = DomainMatrix(rows, M.shape, sp.ZZ).lll().to_list()
    except (ValueError, ArithmeticError, ZeroDivisionError, AssertionError,
            DMError):                # sympy's LLL can fail its own asserts
        return []
    return [np.array([int(x) for x in r[:dim]]) for r in R]
