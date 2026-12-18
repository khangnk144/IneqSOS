"""Float side of the SDP step: the max-min-eigenvalue Gram point.

maximize t  s.t.  P = sum_W W z^T Q_W z + sum R h - sum mu m P0,
                  Q_W - t I >= 0,  mu >= 0,  t <= 1.
t > 0 means an interior point, which exact rounding needs; t ~ 0 means
every certificate in these blocks is singular, and the float Grams then
show the forced kernels (numeric_facial_reduction).  Needs cvxpy (SCS)."""
import warnings

import numpy as np
from scipy import sparse

from . import time_budget

try:                         # the one cvxpy import; sdp_gram re-exports cp
    import cvxpy as cp
except ImportError:          # optional dependency
    cp = None

# Interior problems converge in a few thousand iterations (<= 8000 on the
# olympiad set); 200000 only let SCS crawl for 30-50 s on problems with no
# interior point, which facial reduction then handles from a rougher Gram.
SCS_ITERS = 20000
MIN_T = 1e-7                 # below this the rounding has no room
# t clearly below 0: no PSD point at all, the Grams are not certificates
# and their kernels mean nothing (SCS gets t ~ 0 only to ~1e-6 there)
FACE_T = -1e-5


def float_solution(blocks, polys, kinds, P, rows):
    """(vals, t, grams): vals = {unknown index: float} at an interior point,
    else None; t = optimal min-eigenvalue and grams = the float Gram
    matrices, both None if SCS failed or no PSD point exists (t < FACE_T)."""
    ridx = {m: r for r, m in enumerate(rows)}
    b = np.array([float(P.get(m, 0)) for m in rows])
    Qs = [cp.Variable((len(Z), len(Z)), symmetric=True) for _, _, Z in blocks]
    free = [u for u, kd in enumerate(kinds) if kd[0] != "Q"]
    x = cp.Variable(len(free)) if free else None
    lhs = 0
    for bi, (_, _, Z) in enumerate(blocks):
        n = len(Z)
        A = sparse.lil_matrix((len(rows), n * n))
        for u, kd in enumerate(kinds):
            if kd[0] == "Q" and kd[1] == bi:
                _, _, i, j = kd
                for m, c in polys[u].items():   # entries (i,j) and (j,i)
                    v = float(c) / (2 if i < j else 1)
                    A[ridx[m], j * n + i] += v
                    if i < j:
                        A[ridx[m], i * n + j] += v
        lhs = lhs + A.tocsr() @ cp.vec(Qs[bi], order="F")
    if free:
        A = sparse.lil_matrix((len(rows), len(free)))
        for col, u in enumerate(free):
            for m, c in polys[u].items():
                A[ridx[m], col] += float(c)
        lhs = lhs + A.tocsr() @ x
    t = cp.Variable()
    cons = [lhs == b, t <= 1] + [Q - t * np.eye(Q.shape[0]) >> 0 for Q in Qs]
    cons += [x[col] >= 0 for col, u in enumerate(free) if kinds[u][0] == "mu"]
    prob = cp.Problem(cp.Maximize(t), cons)
    left = time_budget.remaining()
    if left is not None and left < time_budget.MIN_SECONDS:
        return None, None, None      # SCS reads a limit of 0 as "no limit"
    opts = {"time_limit_secs": left} if left is not None else {}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prob.solve(solver=cp.SCS, eps=1e-9, max_iters=SCS_ITERS, **opts)
    except (cp.error.SolverError, ValueError, ArithmeticError):
        return None, None, None
    if prob.status not in ("optimal", "optimal_inaccurate") or \
            t.value is None or not np.isfinite(t.value) or t.value < FACE_T:
        return None, None, None
    grams = [Q.value for Q in Qs]
    if t.value < MIN_T:
        return None, float(t.value), grams
    vals = {}
    for u, kd in enumerate(kinds):
        if kd[0] == "Q":
            vals[u] = float(Qs[kd[1]].value[kd[2], kd[3]])
    for col, u in enumerate(free):
        vals[u] = float(x.value[col])
    return vals, float(t.value), grams
