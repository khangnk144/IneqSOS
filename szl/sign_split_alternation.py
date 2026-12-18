"""Cut proposals for the sign split by alternating SDPs (when the pool fails).

Look for a polynomial C of a fixed degree and sums of squares s0, s1, t0, t1
with
    F - g*N = s0 + s1*C   and   F - g*N = t0 - t1*C,
N a fixed positive normalizer ((sum x^2)^(d/2) for a form of degree d,
(1 + sum x^2)^(d/2) otherwise), and the lower bound g as large as possible:
g >= 0 says that both cases C >= 0 and C <= 0 hold.  Jointly this is not
convex, but with C fixed it is an SDP in (s0, s1, t0, t1, g) (step A), and
with s1, t1 fixed C enters linearly, an SDP in (C, s0, t0, g) (step B).
Each step starts from a feasible point of the other, so g never drops.
C cannot shrink to 0: step B asks <C, C_prev> = 1 and |C| <= 2 with
|C_prev| = 1, and its C is scaled back to norm 1 for the next step A
(which finds s1, t1 afresh, so the scale costs nothing).

Seeds: the pool cuts of the right degree, then a few fixed random ones.
A run stops after MAX_ITERS rounds, when g >= -GAMMA_TOL, or when g stalls;
the search stops at the first run that reaches g >= -GAMMA_TOL away from
the pool.  The float C only proposes: it is rounded to small denominators
and made a primitive integer cut (the coarsest rounding of every run, best
g first, before finer ones); the route then proves each case exactly.
Problems with hypotheses are left out (the SDP would need their
multipliers too)."""
import importlib.util
import warnings

import numpy as np
import sympy as sp

from . import sparse_poly as sp_
from . import time_budget
from .preprocess import prepare
from .sign_split_cuts import _canonical

DEGREES = (2, 4, 1)          # degrees of C tried (odd ones not for forms)
MAX_ITERS = 20
POOL_SEEDS, RANDOM_SEEDS = 2, 2
GAMMA_TOL = 1e-6             # g above -GAMMA_TOL: both cases hold in floats
STALL_TOL, STALL_GAIN, STALL_ROUNDS = 1e-7, 0.1, 3
DENOMINATORS = (1, 2, 3, 4)
MAX_CANDIDATES = 6
MAX_BASIS = 40               # larger Gram block or C: too slow for many rounds
SCS_OPTS = dict(eps_abs=1e-8, eps_rel=1e-8, max_iters=10000)


def _cvxpy():
    """cvxpy, or None when it is not installed (imported only when used)."""
    try:
        import cvxpy
    except ImportError:
        return None
    return cvxpy


def unavailable(problem):
    """Why the alternation cannot run on this problem, or None."""
    if problem.ineqs or problem.eqs or problem.neqs:
        return "chỉ cho bài không có giả thiết"
    if importlib.util.find_spec("cvxpy") is None:    # cheap: no import yet
        return "cần cvxpy"
    return None


def _basis(n, k, homog):
    return sp_.monomials_of_degree(n, k) if homog else sp_.monomials_up_to(n, k)


def _gram_map(Z, ridx):
    """Dense map vec(Q) -> coefficients of z^T Q z (Q symmetric)."""
    m = len(Z)
    A = np.zeros((len(ridx), m * m))
    for i, u in enumerate(Z):
        for j, v in enumerate(Z):
            A[ridx[tuple(a + b for a, b in zip(u, v))], j * m + i] += 1.0
    return A


class _System:
    """Coefficient maps of the two identities for one degree c of C."""

    def __init__(self, F, n, homog, dbar, c):
        self.K = _basis(n, c, homog)
        self.Z0 = _basis(n, dbar // 2, homog)
        self.Z1 = _basis(n, (dbar - c) // 2, homog)
        rows = _basis(n, dbar, homog)
        ridx = {m: r for r, m in enumerate(rows)}
        self.f = np.array([float(F.get(m, 0)) for m in rows])
        base = {(0,) * n: 1.0} if not homog else {}
        base.update({tuple(int(i == j) * 2 for j in range(n)): 1.0
                     for i in range(n)})
        N = {(0,) * n: 1.0}
        for _ in range(dbar // 2):
            N = sp_.mul(N, base)
        self.nv = np.array([float(N.get(m, 0)) for m in rows])
        self.G0 = _gram_map(self.Z0, ridx)
        m1 = len(self.Z1)
        T = np.zeros((len(rows), len(self.K), m1, m1))
        for k, a in enumerate(self.K):
            for i, u in enumerate(self.Z1):
                for j, v in enumerate(self.Z1):
                    T[ridx[tuple(x + y + z for x, y, z in zip(a, u, v))],
                      k, i, j] += 1.0
        self.T = T


def _solve(prob, cp):
    """Optimal value of a step, or None (solver failure, no time left)."""
    left = time_budget.remaining()
    if left is not None and left < time_budget.MIN_SECONDS:
        return None
    opts = dict(SCS_OPTS, **({"time_limit_secs": left} if left else {}))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prob.solve(solver=cp.SCS, **opts)
    except (cp.error.SolverError, ValueError, ArithmeticError):
        return None
    ok = prob.status in ("optimal", "optimal_inaccurate")
    return float(prob.value) if ok and np.isfinite(prob.value) else None


class _Steps:
    """The two SDPs of one system, built once with cvxpy parameters."""

    def __init__(self, sysm, cp):
        self.sysm, self.cp = sysm, cp
        R, m0, m1, k = (len(sysm.f), len(sysm.Z0), len(sysm.Z1),
                        len(sysm.K))
        psd = lambda m: cp.Variable((m, m), PSD=True)      # noqa: E731
        vec = lambda Q: cp.vec(Q, order="F")               # noqa: E731
        G0, f, nv = sysm.G0, sysm.f, sysm.nv
        g = cp.Variable()
        self.A = cp.Parameter((R, m1 * m1))
        self.s1, self.t1 = psd(m1), psd(m1)
        self.a = cp.Problem(cp.Maximize(g), [
            G0 @ vec(psd(m0)) + self.A @ vec(self.s1) + g * nv == f,
            G0 @ vec(psd(m0)) - self.A @ vec(self.t1) + g * nv == f])
        h = cp.Variable()
        self.Bp, self.Bm = cp.Parameter((R, k)), cp.Parameter((R, k))
        self.prev, self.c = cp.Parameter(k), cp.Variable(k)
        self.b = cp.Problem(cp.Maximize(h), [
            G0 @ vec(psd(m0)) + self.Bp @ self.c + h * nv == f,
            G0 @ vec(psd(m0)) - self.Bm @ self.c + h * nv == f,
            self.prev @ self.c == 1, cp.norm(self.c) <= 2])

    def step_a(self, c):
        m1 = len(self.sysm.Z1)
        self.A.value = np.einsum("rkij,k->rij", self.sysm.T, c).reshape(
            -1, m1 * m1)
        g = _solve(self.a, self.cp)
        return None if g is None else (g, self.s1.value, self.t1.value)

    def step_b(self, c, s1, t1):
        self.Bp.value = np.einsum("rkij,ij->rk", self.sysm.T, s1)
        self.Bm.value = np.einsum("rkij,ij->rk", self.sysm.T, t1)
        self.prev.value = c
        g = _solve(self.b, self.cp)
        return None if g is None or self.c.value is None else \
            (g, np.array(self.c.value))


def _stalled(history):
    """g gained less than STALL_GAIN of its distance to 0 (or STALL_TOL)
    over the last STALL_ROUNDS rounds.  A seed whose multipliers s1, t1
    come out 0 stays where it is: this drops it after a few cheap rounds."""
    if len(history) <= STALL_ROUNDS:
        return False
    old = history[-1 - STALL_ROUNDS]
    return history[-1] - old < max(STALL_TOL, STALL_GAIN * abs(old))


def alternate(steps, seed):
    """(best g, its unit C) of one alternation run from `seed`, or None."""
    c = seed / np.linalg.norm(seed)
    best, history = None, []
    for _ in range(MAX_ITERS):
        a = steps.step_a(c)
        if a is None:
            break
        g, s1, t1 = a
        if best is None or g > best[0]:
            best = (g, c)
        history.append(g)
        if g >= -GAMMA_TOL or _stalled(history):
            break
        b = steps.step_b(c, s1, t1)
        if b is None or not np.linalg.norm(b[1]):
            break
        c = b[1] / np.linalg.norm(b[1])
    return best


def exact_cut(c, K, gens, den):
    """The primitive integer cut of a float C with its coefficients over
    the largest one rounded to multiples of 1/den; None when that leaves a
    constant."""
    v = np.asarray(c, dtype=float)
    v = v / np.max(np.abs(v))
    expr = sp.Add(*[sp.Rational(int(round(x * den)), den) *
                    sp.Mul(*[g**e for g, e in zip(gens, m)])
                    for x, m in zip(v, K)])
    return None if expr.is_number else _canonical(expr, gens)


def _seeds(sysm, pool, gens, rng):
    kidx = {m: k for k, m in enumerate(sysm.K)}
    out = []
    for cut in pool:
        vec = np.zeros(len(sysm.K))
        terms = sp.Poly(cut, *gens).terms()
        if all(m in kidx for m, _ in terms):
            for m, v in terms:
                vec[kidx[m]] = float(v)
            out.append(vec)
    out = out[:POOL_SEEDS]
    return out + [rng.standard_normal(len(sysm.K)) for _ in range(RANDOM_SEEDS)]


def _target(problem):
    """(F as floats scaled to largest coefficient 1, homogeneous, even
    degree), or None when F has non-rational coefficients."""
    try:
        F = sp_.from_sympy(prepare(problem).P, problem.gens)
    except (ValueError, sp.PolynomialError):
        return None
    if not F:
        return None
    top = max(abs(v) for v in F.values())
    d = sp_.degree(F)
    return {m: float(v / top) for m, v in F.items()}, \
        sp_.is_homogeneous(F) and d % 2 == 0, d + d % 2


def _runs(F, homog, dbar, gens, pool, cp, log):
    """(g, C basis, unit C) of every finished run, until one reaches
    g >= -GAMMA_TOL with a cut not in `pool`, or the clock runs out."""
    rng = np.random.default_rng(0)       # fixed: the same proposals each time
    runs, n = [], len(gens)
    for deg in DEGREES:
        if (homog and deg % 2) or deg > dbar - 2:
            continue
        sizes = [len(_basis(n, k, homog)) for k in (dbar // 2, deg)]
        if max(sizes) > MAX_BASIS:       # checked before any map is built
            log(f"  C bậc {deg}: khối Gram quá lớn, bỏ qua")
            continue
        steps = _Steps(_System(F, n, homog, dbar, deg), cp)
        sysm = steps.sysm
        for seed in _seeds(sysm, pool, gens, rng):
            if time_budget.expired():
                return runs
            best = alternate(steps, seed)
            if best is None:
                continue
            log(f"  C bậc {deg}: cận dưới g = {best[0]:.2e}")
            runs.append((best[0], sysm.K, best[1]))
            # a run back at a pool cut (which failed already) is no reason
            # to stop looking
            if best[0] >= -GAMMA_TOL and \
                    exact_cut(best[1], sysm.K, gens, 1) not in pool:
                return runs
    return runs


def propose_cuts(problem, pool, log):
    """Up to MAX_CANDIDATES exact cuts, best bound g first, none of them in
    `pool`; [] without cvxpy, for a problem with hypotheses, or without
    time left (then no SDP is solved)."""
    if time_budget.expired():
        return []
    reason = unavailable(problem)
    cp = None if reason else _cvxpy()
    if cp is None:
        log(f"Đề xuất C bằng SDP xen kẽ: {reason or 'cần cvxpy'}")
        return []
    target = _target(problem)
    if target is None:
        log("Đề xuất C bằng SDP xen kẽ: F không có hệ số hữu tỉ")
        return []
    F, homog, dbar = target
    gens = problem.gens
    log(f"Đề xuất C bằng SDP xen kẽ (F - g·N = s0 + s1·C = t0 - t1·C, "
        f"tối đa {MAX_ITERS} vòng mỗi lần chạy)")
    runs = _runs(F, homog, dbar, gens, pool, cp, log)
    runs.sort(key=lambda r: -r[0])
    out = []                 # coarse roundings of every run before finer ones
    for den in DENOMINATORS:
        for _, K, c in runs:
            cut = exact_cut(c, K, gens, den)
            if cut is not None and cut not in pool and cut not in out:
                out.append(cut)
    out = out[:MAX_CANDIDATES]
    log(f"  đề xuất {len(out)} nhát cắt: "
        f"{', '.join(sp.sstr(c).replace('**', '^') for c in out) or '-'}")
    return out
