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
from sympy.polys.matrices.exceptions import DMError

from .symmetry import _act_mono

try:
    from scipy.linalg import qr
except ImportError:          # scipy is optional
    qr = None

# a random float fits some k/MAX_DEN within FIT_TOL with chance ~MAX_DEN^2 *
# FIT_TOL: keep that tiny, or fake 'rational' kernels slip through
MAX_DEN, RANK_TOL, FIT_TOL, LLL_WEIGHT = 1000, 1e-9, 1e-8, 10**6
# Approximate zeros come from minimising P ~ dist^2, so they are only about
# sqrt(machine eps) ~ 1e-8 accurate: a row below NEGLIGIBLE is pure noise,
# and a singular value can only be called zero below ZERO_CEIL and when it
# sits a clear GAP under the previous one.  FIT_TOL stays fixed on purpose:
# genuinely irrational kernels (entries like sqrt(5/6)) can come within
# ~4e-7 of a k/MAX_DEN, and the noise estimate s[rank] does not predict the
# fit error, so loosening it with the noise would admit fake kernels; too
# noisy points just give no candidate.
NEGLIGIBLE, ZERO_CEIL, GAP = 1e-6, 1e-6, 1e-3


def _monomial_values(mons, p):
    return [float(np.prod([x ** e for x, e in zip(p, m)])) for m in mons]


def scaled_row(mons, p):
    """Monomial row of an approximate point divided by s^dmax with
    s = max(1, |coordinates|): one scalar per row (so the kernel is
    unchanged even for an inhomogeneous basis), bounding every entry by ~1
    while keeping the coordinate noise at the same absolute size in every
    row.  Dividing by the row's own maximum instead would blow a point near
    the locus where every monomial vanishes (true value 0, float ~1e-11) up
    to an O(1) row of noise."""
    s = max(1.0, max(abs(float(x)) for x in p))
    dmax = max(map(sum, mons), default=0)
    return np.array(_monomial_values(mons, p)) / s ** dmax


def restricts(mons, p):
    """False when every monomial is negligible at the approximate point p:
    it is (numerically) on the locus where the whole basis vanishes, so,
    like an exact point there, it restricts nothing."""
    r = scaled_row(mons, p)
    return bool(r.size and np.abs(r).max() > NEGLIGIBLE)


def _approx_rows(mons, approx):
    return [scaled_row(mons, p) for p in approx if restricts(mons, p)]


def _rank(S, noisy):
    """Numerical rank of the stacked rows, or None when it is unclear.
    Exact points: a fixed relative threshold.  Approximate points: the
    true kernel shows up as singular values near the root accuracy
    (~1e-9 relative), so take the largest drop among the values under
    ZERO_CEIL and trust it only when it is a clear GAP."""
    s = S / S[0]
    if not noisy:
        return int(np.sum(s > RANK_TOL))
    t = s + 1e-15                           # exact zeros: no 0/0
    cand = [r for r in range(1, len(s)) if s[r] <= ZERO_CEIL]
    if not cand:
        return len(s)                       # every value is clearly nonzero
    r = min(cand, key=lambda r: t[r] / t[r - 1])
    return r if t[r] < GAP * t[r - 1] else None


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
    V = [np.array(_monomial_values(mons, [float(x) for x in p]))
         for p in exact_pts]
    V = [r / max(np.abs(r).max(), 1e-300) for r in V]
    noisy = _approx_rows(mons, approx_pts)
    V += noisy + [np.array(r, dtype=float) for r in extra_rows]
    if not V:
        return None                       # nothing restricts q
    V = np.array(V)
    _, S, Vt = np.linalg.svd(V)
    rank = _rank(S, bool(noisy))
    if rank is None:
        return None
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
    solutions first, with zero tail.  sympy's LLL can fail its own final
    asserts or reject the lattice; then the rows, scaled to integers, are
    returned unreduced: the same span, only longer vectors."""
    rows = sp.Matrix(rows)
    n = rows.cols
    comp = rows.nullspace()
    if not comp:                          # the span is everything
        return [[int(i == j) for j in range(n)] for i in range(n)]
    A = sp.Matrix.vstack(*[v.T * sp.ilcm(1, 1, *[x.q for x in v]) for v in comp])
    M = sp.Matrix.hstack(sp.eye(n), LLL_WEIGHT * A.T)
    try:
        R = DomainMatrix.from_Matrix(M).convert_to(sp.ZZ).lll().to_Matrix()
    except (AssertionError, DMError):
        return [[int(x * sp.ilcm(1, 1, *[y.q for y in r])) for x in r]
                for r in rows.tolist() if any(r)]
    return [[int(x) for x in R[i, :n]] for i in range(R.rows)
            if all(x == 0 for x in R[i, n:])]
