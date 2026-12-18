"""Float side of the SOS quotient search M*P = S (M, S sums of squares).

Bases.  Every numerator square a_i u_i^2 of S = M*P has 2*supp(u_i) in the
Newton polytope of S (Reznick), and u_i vanishes wherever P does, since
a_i u_i^2 <= S; at a flat zero of S it vanishes to the matching order
(gram_basis_reduction).  These are necessary conditions: no quotient is
lost, and the SDP gets a chance at an interior point.

Two SDPs, both maximizing a margin t on the numerator Gram G (the exact
stage pays its rounding error out of that margin):
  * fixed M: T = M*P = z^T G z, one block (sdp_float_solve);
  * free M:  M = v^T H v over ALL monomials v of degree D (forms) or <= D,
    trace H = 1 (so M is not 0), P * v^T H v = w^T G w on every
    coefficient row, G - t I >= 0, H >= 0.
The float solutions only propose; nothing here is trusted."""
import warnings
from fractions import Fraction

import numpy as np
from scipy import sparse

from . import gram_basis_reduction as gbr
from . import sparse_poly as sp_
from . import time_budget
from .conjugate_point_kernel import rational_kernel
from .sdp_float_solve import FACE_T, SCS_ITERS, cp, float_solution

MAX_T = 1.0                  # the margin is capped, as in sdp_float_solve


def monomial_basis(n, k, homog):
    return sp_.monomials_of_degree(n, k) if homog \
        else sp_.monomials_up_to(n, k)


def numerator_basis(support, n, half, homog, zeros, approx, flats=()):
    """Sparse polys spanning the allowed numerator roots: Newton monomials
    of `support`, cut to those vanishing at the zeros of P (exact points,
    approximate points, flat directions).  None when nothing is allowed or
    the kernel has no small rational basis."""
    mons = gbr.newton_monomials(monomial_basis(n, half, homog), support)
    if not mons:
        return None
    rows = gbr.flat_rows(mons, list(flats), half)
    pts, apx, rows = gbr.binding(mons, list(zeros), list(approx), rows)
    if apx:
        ints = rational_kernel(mons, pts, apx, rows)
    elif pts or rows:
        ints = gbr.exact_kernel(mons, pts, rows)
    else:
        return [{m: Fraction(1)} for m in mons]
    if not ints:
        return None
    return [{m: Fraction(v) for m, v in zip(mons, vec) if v} for vec in ints]


def is_monomial_basis(Z):
    return all(len(z) == 1 and next(iter(z.values())) == 1 for z in Z)


def gram_unknowns(Z):
    """One unknown per entry i <= j of the Gram of Z, with its polynomial."""
    polys, kinds = [], []
    for i in range(len(Z)):
        for j in range(i, len(Z)):
            p = sp_.mul(Z[i], Z[j])
            polys.append(sp_.scale(p, 2) if i < j else p)
            kinds.append(("Q", 0, i, j))
    return polys, kinds


def numerator_point(Z, T):
    """(polys, kinds, vals, t, grams) of the max-margin Gram of T over Z;
    vals is None without an interior point (see float_solution)."""
    polys, kinds = gram_unknowns(Z)
    rows = sorted({m for p in polys for m in p} | set(T))
    vals, t, grams = float_solution([((), sp_.one(len(next(iter(T)))), Z)],
                                    polys, kinds, T, rows)
    return polys, kinds, vals, t, grams


def _gram_map(products, ridx, size):
    """Sparse map vec(Q) -> coefficient rows of sum_ij Q_ij products[i][j]
    (products given for i <= j; Q symmetric)."""
    A = sparse.lil_matrix((len(ridx), size * size))
    for (i, j), p in products.items():
        for m, c in p.items():
            A[ridx[m], j * size + i] += float(c)
            if i < j:
                A[ridx[m], i * size + j] += float(c)
    return A.tocsr()


def joint_point(P, V, W):
    """(H, G, t) floats for P * v^T H v = w^T G w, trace H = 1, H >= 0,
    G - t I >= 0, max t; None when the solver fails or there is no PSD
    point (t < FACE_T).  t ~ 0 still proposes H: with zeros of P the
    numerator is re-solved on a basis cut by flat zeros and faces.
    V: denominator monomials (exponent tuples), W: numerator sparse polys."""
    if cp is None:
        return None
    vprod = {(a, b): sp_.mul(P, {tuple(x + y for x, y in zip(V[a], V[b])):
                                 Fraction(1)})
             for a in range(len(V)) for b in range(a, len(V))}
    wprod = {(i, j): sp_.mul(W[i], W[j])
             for i in range(len(W)) for j in range(i, len(W))}
    rows = sorted({m for p in list(vprod.values()) + list(wprod.values())
                   for m in p})
    ridx = {m: r for r, m in enumerate(rows)}
    H = cp.Variable((len(V), len(V)), symmetric=True)
    G = cp.Variable((len(W), len(W)), symmetric=True)
    t = cp.Variable()
    lhs = _gram_map(vprod, ridx, len(V)) @ cp.vec(H, order="F") - \
        _gram_map(wprod, ridx, len(W)) @ cp.vec(G, order="F")
    cons = [lhs == 0, cp.trace(H) == 1, H >> 0, t <= MAX_T,
            G - t * np.eye(len(W)) >> 0]
    prob = cp.Problem(cp.Maximize(t), cons)
    left = time_budget.remaining()
    if left is not None and left < time_budget.MIN_SECONDS:
        return None
    opts = {"time_limit_secs": left} if left is not None else {}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prob.solve(solver=cp.SCS, eps=1e-9, max_iters=SCS_ITERS, **opts)
    except (cp.error.SolverError, ValueError, ArithmeticError):
        return None
    if prob.status not in ("optimal", "optimal_inaccurate") or \
            t.value is None or not np.isfinite(t.value) or t.value < FACE_T:
        return None
    return H.value, G.value, float(t.value)
