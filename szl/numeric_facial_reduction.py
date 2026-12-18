"""Numeric facial reduction: shrink Gram bases from a non-interior SDP point.

When the max-min-eigenvalue SDP ends with t ~ 0, every certificate in the
current blocks has singular Grams: some combination v of the basis z must
have v^T Q v = 0, i.e. no square uses it.  Typical source: a face of the
Newton polytope whose polynomial has real zeros (x(xz-1)^2 forces the
basis element xz + 1 out of the x-block), which neither Newton pruning nor
single-monomial exact contraction sees.  The float Gram shows those
kernels; when a kernel is spanned by small-denominator rational vectors,
the basis is replaced by the integer complement {c : c . v = 0} and the
SDP is solved again on the smaller blocks, where an interior point (and so
exact rounding) is possible.  A wrong rational guess can only remove
certificates, never create one: rounding and verification stay exact."""
from fractions import Fraction

import numpy as np
import sympy as sp

from .conjugate_point_kernel import short_integer_basis

try:
    from scipy.linalg import qr
except ImportError:          # scipy is optional
    qr = None

# SCS stops at ~1e-9 residuals, but Grams of a non-interior problem are
# ill-conditioned, so kernel vectors come out only ~1e-4 accurate: a loose
# fit with small denominators.  Too loose only costs certificates.
EIG_TOL, MAX_DEN, FIT = 1e-6, 60, 1e-3
ROUNDS = 4


def rational_complement(Q):
    """Integer vectors spanning {c : c . v = 0 for v in ker Q}; None when Q
    has no numerical kernel or it is not small-rational; [] when Q ~ 0."""
    w, V = np.linalg.eigh(Q)
    K = V[:, w < EIG_TOL * max(1.0, w.max())]
    if K.shape[1] == 0 or qr is None:
        return None
    if K.shape[1] == len(w):
        return []
    M = K.T                                   # rows span the kernel
    _, _, piv = qr(M, pivoting=True)
    piv = sorted(piv[:M.shape[0]])
    R = np.linalg.solve(M[:, piv], M)         # identity on the pivots
    Rq = [[Fraction(float(v)).limit_denominator(MAX_DEN) for v in row]
          for row in R]
    if max(abs(float(a) - b) for ra, rb in zip(Rq, R)
           for a, b in zip(ra, rb)) > FIT:
        return None
    ns = sp.Matrix([[sp.Rational(a.numerator, a.denominator) for a in row]
                    for row in Rq]).nullspace()
    if not ns:
        return []
    return short_integer_basis([list(v) for v in ns])


def restrict(blocks, grams):
    """Blocks with each basis cut to its Gram's rational kernel complement
    (blocks forced to zero are dropped), or None when nothing shrank."""
    out, shrunk = [], False
    for (ids, W, Z), Q in zip(blocks, grams):
        try:
            comp = rational_complement(np.asarray(Q, dtype=float))
        except (np.linalg.LinAlgError, ValueError, ArithmeticError):
            comp = None
        if comp is None:
            out.append((ids, W, Z))
            continue
        shrunk = True
        new = []
        for vec in comp:
            q = {}
            for v, z in zip(vec, Z):
                for m, a in z.items():
                    q[m] = q.get(m, 0) + int(v) * a
            q = {m: a for m, a in q.items() if a}
            if q:
                new.append(q)
        if new:
            out.append((ids, W, new))
    return out if shrunk else None
