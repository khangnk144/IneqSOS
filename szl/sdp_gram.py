"""SDP step: when no list of candidate squares works, search ALL of them.

For each weight W (product of hypotheses) take a basis z of the q's allowed
at the equality points (kernel basis, LLL-reduced) and look for Gram
matrices Q_W >= 0 with  P = sum_W W * z^T Q_W z + sum R_k h_k - sum mu_j m_j P0.
The float SDP solution is pushed to the interior (max min-eigenvalue), then
rounded to rationals and projected EXACTLY onto the linear constraints; an
exact LDL^T shows each Q_W >= 0 and turns it into squares.  The result is
handed back as ordinary columns + lambdas, so the usual assembly and the
independent exact verification still decide.  Optional: needs cvxpy.
"""
import warnings
from fractions import Fraction

import numpy as np
from scipy import sparse

from . import gram_basis_reduction as gbr
from . import numeric_equality_points as nz
from . import sparse_poly as sp_
from . import search_options, time_budget
from .conjugate_point_kernel import rational_kernel
from .exact_gram_rounding import GramSystem, gram_columns
from .symmetric_gram import orbit_blocks, orbit_columns_from, orbit_poly

try:
    import cvxpy as cp
except ImportError:          # optional dependency
    cp = None

SDP_WF, MAX_BLOCK, MAX_UNKNOWNS = 3, 40, 6000
ROUND_DENOMS = (1, 12, 120, 10**4, 10**6)
NICE_DENOMS = (1, 12, 120)     # bigger denominators never give nice squares


def _blocks(gen, extra=()):
    """[(ids, W, basis)] with basis = sparse polys spanning the allowed q's."""
    out = []
    pure = not gen.eqs              # T = sum W z^T Q z exactly: see gbr
    inner = [p for p in gen.zeros
             if all(sp_.evaluate(w, p) > 0 for w in gen.weights)]
    flats = gbr.flat_directions(gen.P, inner, gen.n) if pure else []
    support = set(gen.P).union(*[set(p) for _, p in extra])
    for ids, W in gen._weights(SDP_WF):
        degs = gen._q_degrees(sp_.degree(W))
        if not degs:
            continue
        k = max(degs)
        mons = sp_.monomials_of_degree(gen.n, k) if gen.homog \
            else sp_.monomials_up_to(gen.n, k)
        if pure and not gen.weights:
            mons = gbr.newton_monomials(mons, support)
        pts = [p for p in gen.zeros if sp_.evaluate(W, p) > 0]
        approx = [p for p in gen.approx if nz.positive(W, p)]
        rows = gbr.flat_rows(mons, [f for f in flats if f[0] in pts], k)
        # after Newton pruning every kept monomial may vanish at a point
        # (the origin, a vertex e_i): that point restricts nothing
        pts, approx, rows = gbr.binding(mons, pts, approx, rows)
        if approx:
            ints = rational_kernel(mons, pts, approx, rows)
        elif pts or rows:
            ints = gbr.exact_kernel(mons, pts, rows)
        else:
            ints = [[int(i == j) for j in range(len(mons))]
                    for i in range(len(mons))]
        if not ints or len(ints) > MAX_BLOCK:
            continue
        basis = [{m: Fraction(v) for m, v in zip(mons, vec) if v}
                 for vec in ints]
        out.append((ids, W, basis))
    return out


def _unknowns(gen, blocks, hs, extra, orbit=None):
    """Exact linear map: one unknown per Gram entry (i <= j), per free
    coefficient of R_k, per multiplier mu_j; each with its polynomial.
    orbit(b, p): the orbit sum an entry of block b stands for."""
    polys, kinds = [], []
    for b, (_, W, Z) in enumerate(blocks):
        for i in range(len(Z)):
            for j in range(i, len(Z)):
                p = sp_.mul(W, sp_.mul(Z[i], Z[j]))
                p = orbit(b, p) if orbit else p
                polys.append(sp_.scale(p, 2) if i < j else p)
                kinds.append(("Q", b, i, j))
    for k, h in enumerate(hs):
        for m in sp_.monomials_up_to(gen.n, gen.D - sp_.degree(h)):
            polys.append(sp_.mul({m: Fraction(1)}, h))
            kinds.append(("R", k, m))
    for j, (m, poly) in enumerate(extra):
        polys.append(poly)
        kinds.append(("mu", j, m))
    return polys, kinds


def _float_solution(blocks, polys, kinds, P, rows):
    """Interior SDP point as {unknown index: float}, or None."""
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
    opts = {"time_limit_secs": left} if left is not None else {}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prob.solve(solver=cp.SCS, eps=1e-9, max_iters=200000, **opts)
    except (cp.error.SolverError, ValueError, ArithmeticError):
        return None
    if prob.status not in ("optimal", "optimal_inaccurate") or \
            not np.isfinite(t.value) or t.value < 1e-7:
        return None                  # no strictly feasible point: rounding fails
    vals = {}
    for u, kd in enumerate(kinds):
        if kd[0] == "Q":
            vals[u] = float(Qs[kd[1]].value[kd[2], kd[3]])
    for col, u in enumerate(free):
        vals[u] = float(x.value[col])
    return vals


def sdp_columns(gen, P, hs, extra, log, nice=False):
    """(columns, {index: lambda}) for Search._terms, or None.  With a
    symmetry group, a G-invariant certificate (orbit sums) is tried first."""
    if cp is None:
        return None
    blocks = _blocks(gen, extra)
    if not blocks:
        return None
    ob = orbit_blocks(blocks, gen.group, gen.weights) \
        if len(gen.group) > 1 and search_options.symmetric else None
    if ob:
        G = gen.group
        found = _solve(gen, [b[:3] for b in ob], P, hs, extra, log, nice,
                       lambda b, p: orbit_poly(p, G, len(ob[b][3])),
                       lambda grams: orbit_columns_from(ob, grams, G,
                                                        gen.weights))
        if found:
            return found
    return _solve(gen, blocks, P, hs, extra, log, nice)


def _solve(gen, blocks, P, hs, extra, log, nice, orbit=None, split=None):
    polys, kinds = _unknowns(gen, blocks, hs, extra, orbit)
    if len(polys) > MAX_UNKNOWNS or time_budget.expired():
        return None
    rows = sorted({m for p in polys for m in p} | set(P))
    log(f"  SDP{' đối xứng' if orbit else ''}: {len(blocks)} khối Gram, "
        f"{len(polys)} ẩn")
    vals = _float_solution(blocks, polys, kinds, P, rows)
    if vals is None or time_budget.expired():
        return None
    rank = {"R": 0, "Q": 1, "mu": 3}       # who absorbs the rounding error
    priority = sorted(range(len(polys)), key=lambda u: rank[kinds[u][0]] + (
        kinds[u][0] == "Q" and kinds[u][2] != kinds[u][3]))
    system = GramSystem(polys, P, rows, priority)
    denoms = NICE_DENOMS if nice else ROUND_DENOMS
    tries = [(D, system.pivot) for D in denoms]       # short numbers first
    if not nice:
        tries.append((denoms[-1], system.project))
    for D, fix in tries:
        if time_budget.expired():
            return None
        x0 = [Fraction(round(vals[u] * D), D) for u in range(len(polys))]
        x = x0 if system.exact(x0) else fix(x0)
        if x is None or any(x[u] < 0 for u, kd in enumerate(kinds)
                            if kd[0] == "mu"):
            continue
        found = gram_columns(blocks, kinds, x, split)
        if found is not None:
            log(f"  SDP: chứng chỉ chính xác (làm tròn mẫu {D})")
            return found
    return None
