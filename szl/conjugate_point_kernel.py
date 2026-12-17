"""Irrational equality points often come as a full set of algebraic
conjugates: e.g. the cyclic orbit (2+2cos 20°, 2+2cos 140°, 2+2cos 260°) is
the three roots of one rational cubic.  "q vanishes at all of them" is then a
system of linear conditions with RATIONAL coefficients, so its solution space
has an exact rational basis even though the points are irrational.  Recover
that basis from the float points; give up (None) when it is not rational.
Only candidate q's come from here -- the certificate is still checked
exactly, so a wrong guess costs time, never soundness."""
from fractions import Fraction
import numpy as np
import sympy as sp
from sympy.polys.matrices import DomainMatrix

from .symmetry import _act_mono

try:
    from scipy.linalg import qr
except ImportError:          # scipy is optional
    qr = None

# a random float fits some k/MAX_DEN within FIT_TOL with chance ~MAX_DEN^2 *
# FIT_TOL: keep that tiny, or fake 'rational' kernels slip through
MAX_DEN, RANK_TOL, FIT_TOL, LLL_WEIGHT = 1000, 1e-9, 1e-8, 10**6


def _monomial_values(mons, p):
    return [float(np.prod([x ** e for x, e in zip(p, m)])) for m in mons]


def rational_kernel(mons, exact_pts, approx_pts, extra_rows=()):
    """Integer vectors c (one per basis element) with sum c_m * m(p) = 0 at
    every point (and extra_rows . c = 0), or None if that space has no small
    rational basis.  Candidates only: any numerical failure just means none."""
    if qr is None or not (approx_pts or exact_pts):
        return None
    try:
        return _rational_kernel(mons, exact_pts, approx_pts, extra_rows)
    except (ArithmeticError, ValueError, AssertionError,
            np.linalg.LinAlgError):     # e.g. sympy's LLL on a bad lattice
        return None


def _rational_kernel(mons, exact_pts, approx_pts, extra_rows):
    pts = [tuple(float(x) for x in p) for p in exact_pts] + list(approx_pts)
    V = np.array([_monomial_values(mons, p) for p in pts])
    V /= np.maximum(np.abs(V).max(axis=1, keepdims=True), 1e-300)
    if len(extra_rows):
        V = np.vstack([V, np.array(extra_rows, dtype=float)])
    _, S, Vt = np.linalg.svd(V)
    rank = int(np.sum(S > RANK_TOL * S[0])) if len(S) else 0
    K = Vt[rank:]                         # float basis of the null space
    if len(K) == 0 or len(K) == len(mons):
        return None
    _, _, piv = qr(K, pivoting=True)
    piv = piv[:len(K)]
    R = np.linalg.solve(K[:, piv], K)     # reduced form: identity on piv
    rows = []
    for row in R:
        fr = [Fraction(float(x)).limit_denominator(MAX_DEN) for x in row]
        c = np.array([float(x) for x in fr])
        if np.abs(c - row).max() > FIT_TOL * max(1.0, np.abs(row).max()) or \
                np.abs(V @ c).max() > FIT_TOL * np.abs(c).sum():
            return None                   # the space is not rational
        rows.append([sp.Rational(x.numerator, x.denominator) for x in fr])
    return short_integer_basis(rows)


def invariant_kernel(mons, exact_pts, approx_pts, group):
    """Same, restricted to G-invariant forms (q(g.x) = q(x)): for invariant
    P and W the natural q often is invariant too, e.g. sum a^2(b+c) - 15abc,
    and this space is far smaller, so wider coefficients are affordable."""
    idx = {m: i for i, m in enumerate(mons)}
    rows = []
    for g in group:
        for m, i in idx.items():
            j = idx.get(_act_mono(m, g))
            if j is not None and j != i:
                r = [0] * len(mons)
                r[i], r[j] = 1, -1
                rows.append(r)
    return rational_kernel(mons, exact_pts, approx_pts, rows)


def short_integer_basis(rows):
    """LLL-reduced basis of ALL integer vectors in the span of `rows`, so the
    q's needed are small combinations of it (a plain scaled basis can need
    fractional ones).  Lattice trick: v is in the span iff A v = 0 for A a
    basis of the orthogonal complement; LLL on [I | W A^T] puts the integer
    solutions first, with zero tail."""
    n = len(rows[0])
    comp = sp.Matrix(rows).nullspace()
    if not comp:                          # the span is everything
        return [[int(i == j) for j in range(n)] for i in range(n)]
    A = sp.Matrix.vstack(*[v.T * sp.ilcm(1, 1, *[x.q for x in v]) for v in comp])
    M = sp.Matrix.hstack(sp.eye(n), LLL_WEIGHT * A.T)
    R = DomainMatrix.from_Matrix(M).convert_to(sp.ZZ).lll().to_Matrix()
    return [[int(x) for x in R[i, :n]] for i in range(R.rows)
            if all(x == 0 for x in R[i, n:])]
