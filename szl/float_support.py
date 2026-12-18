"""Floating-point LP used only to *propose* a support for A lambda = b,
lambda >= 0.  Nothing it returns is trusted: the caller re-solves exactly on
the proposed columns and checks the result against the original system.
"""
import numpy as np

from . import time_budget

try:
    from scipy import sparse
    from scipy.optimize import Bounds, LinearConstraint, linprog, milp
except ImportError:          # scipy is optional
    linprog = milp = None

RESIDUAL_SECONDS = 5.0       # residual_support's own HiGHS time limit


def _dense(A, b, nrows):
    M = np.zeros((nrows, len(A)))
    for j, col in enumerate(A):
        for i, v in col.items():
            M[i, j] = float(v)
    rhs = np.array([float(b.get(i, 0)) for i in range(nrows)])
    return M, rhs


def _highs_support(M, rhs, costs, tol=1e-9):
    scale = np.abs(M).max(axis=0)
    scale[scale == 0] = 1.0
    c = np.ones(M.shape[1]) if costs is None else np.asarray(costs, float)
    res = linprog(c / scale, A_eq=M / scale, b_eq=rhs, bounds=(0, None),
                  method="highs-ds")
    if res.status == 2:
        return []                    # proven infeasible: nothing to propose
    if res.status != 0:
        return None
    return sorted(int(j) for j in np.where(res.x > tol)[0])


def _numpy_support(M, rhs, tol=1e-9, max_iter=50000):
    """Phase-I simplex (Dantzig, Bland after stalling); returns basic columns."""
    nrows, n = M.shape
    scale = np.abs(M).max(axis=0)
    scale[scale == 0] = 1.0
    M = M / scale
    sgn = np.where(rhs < 0, -1.0, 1.0)
    M, rhs = M * sgn[:, None], rhs * sgn
    T = np.hstack([M, np.eye(nrows), rhs[:, None]])
    basis = list(range(n, n + nrows))
    r = np.zeros(n + nrows + 1)
    r[:n] = -T[:, :n].sum(axis=0)
    r[-1] = -rhs.sum()
    stall = 0
    for _ in range(max_iter):
        neg = np.where(r[:-1] < -tol)[0]
        if len(neg) == 0:
            break
        enter = neg[0] if stall > 50 else neg[np.argmin(r[neg])]
        col = T[:, enter]
        ok = col > tol
        if not ok.any():
            return None
        ratios = np.full(nrows, np.inf)
        ratios[ok] = T[ok, -1] / col[ok]
        leave = int(np.argmin(ratios))
        stall = stall + 1 if ratios[leave] < tol else 0
        T[leave] /= T[leave, enter]
        others = np.arange(nrows) != leave
        T[others] -= np.outer(T[others, enter], T[leave])
        r -= r[enter] * T[leave]
        basis[leave] = enter
    if -r[-1] > 1e-7 * max(1.0, rhs.sum()):
        return None
    return sorted(j for j in basis if j < n)


def propose_support(A, b, nrows, costs=None):
    M, rhs = _dense(A, b, nrows)
    if linprog is not None:
        support = _highs_support(M, rhs, costs)
        if support is not None:
            return support
    return _numpy_support(M, rhs)


def min_support(A, b, nrows, sizes, time_limit=10.0, tol=1e-9):
    """MILP proposal of the support with the fewest squares:
    min sum sizes_j z_j  s.t.  A lam = b, 0 <= lam_j <= U z_j, z binary.
    The MILP gets at most a share of what is left of the solve: None when
    too little is left."""
    time_limit = time_budget.clip_highs(time_limit)
    if milp is None or not A or not time_limit:
        return None
    M, rhs = _dense(A, b, nrows)
    scale = np.abs(M).max(axis=0)
    scale[scale == 0] = 1.0
    M = M / scale
    lp = linprog(np.ones(M.shape[1]), A_eq=M, b_eq=rhs, bounds=(0, None),
                 method="highs-ds")
    if lp.status != 0:
        return None
    n, U = M.shape[1], max(1e2, 100 * float(lp.x.max()))
    eye = sparse.identity(n, format="csr")
    cons = [LinearConstraint(sparse.hstack([sparse.csr_matrix(M),
                                            sparse.csr_matrix((nrows, n))]),
                             rhs, rhs),
            LinearConstraint(sparse.hstack([eye, -U * eye]), -np.inf, 0)]
    res = milp(np.concatenate([np.zeros(n), np.asarray(sizes, float)]),
               constraints=cons, integrality=np.r_[np.zeros(n), np.ones(n)],
               bounds=Bounds(np.zeros(2 * n), np.r_[np.full(n, U), np.ones(n)]),
               options={"time_limit": time_limit})
    if res.x is None:
        return None
    return sorted(int(j) for j in np.where(res.x[:n] > tol)[0])


def residual_support(A, b, nrows, tol=1e-9, time_limit=RESIDUAL_SECONDS):
    """Columns of a float least-L1-residual combination: when A lam = b has
    no solution they are still the dictionary's most useful columns, a good
    seed for a small restricted master.  None without scipy, on failure or
    when the solve has too little time left."""
    time_limit = time_budget.clip_highs(time_limit)
    if linprog is None or not A or not time_limit:
        return None
    M, rhs = _dense(A, b, nrows)
    scale = np.abs(M).max(axis=0)
    scale[scale == 0] = 1.0
    n, eye = M.shape[1], np.eye(nrows)
    c = np.r_[np.zeros(n), np.ones(2 * nrows)]
    res = linprog(c, A_eq=np.hstack([M / scale, eye, -eye]), b_eq=rhs,
                  bounds=(0, None), method="highs-ds",
                  options={"time_limit": time_limit})
    if res.status != 0:
        return None
    return sorted(int(j) for j in np.where(res.x[:n] > tol)[0])
