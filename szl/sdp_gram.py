"""SDP step: when no list of candidate squares works, search ALL of them.

For each weight W (product of hypotheses) take a basis z of the q's allowed
at the equality points (kernel basis, LLL-reduced) and look for Gram
matrices Q_W >= 0 with  P = sum_W W * z^T Q_W z + sum R_k h_k - sum mu_j m_j P0.
The float SDP solution is pushed to the interior (max min-eigenvalue), then
rounded to rationals and projected EXACTLY onto the linear constraints; an
exact LDL^T shows each Q_W >= 0 and turns it into squares.  The result is
handed back as ordinary columns + lambdas, so the usual assembly and the
independent exact verification still decide.  The float SDP needs cvxpy;
the exact contraction fallback (forced_gram_certificate) does not.
Order when there is no interior point: numeric facial reduction first (it
sees kernels that are combinations of features, and reuses the Grams the
SDP just paid for), then the exact contraction of the original blocks,
which can also finish without any float solver.
"""
from fractions import Fraction

from . import gram_basis_reduction as gbr
from . import numeric_equality_points as nz
from . import numeric_facial_reduction as nfr
from . import sparse_poly as sp_
from . import search_options, time_budget
from .conjugate_point_kernel import rational_kernel
from .exact_gram_rounding import GramSystem, gram_columns
from .forced_gram_certificate import fallback
from .forced_gram_contraction import size
from .sdp_float_solve import cp, float_solution   # cp: None without cvxpy
from .symmetric_gram import orbit_blocks, orbit_columns_from, orbit_poly

SDP_WF, MAX_BLOCK, MAX_UNKNOWNS = 3, 40, 6000
ROUND_DENOMS = (1, 12, 120, 10**4, 10**6)
NICE_DENOMS = (1, 12, 120)     # bigger denominators never give nice squares


def _blocks(gen, extra=(), log=None):
    """[(ids, W, basis)] with basis = sparse polys spanning the allowed q's.
    A block whose approximate-point kernel is not rational is dropped
    (log says how many: otherwise the SDP silently has fewer blocks)."""
    out, dropped = [], 0
    pure = not gen.eqs              # T = sum W z^T Q z exactly: see gbr
    inner = [p for p in gen.zeros
             if all(sp_.evaluate(w, p) > 0 for w in gen.weights)]
    flats = gbr.flat_directions(gen.P, inner, gen.n) if pure else []
    support = set(gen.P).union(*[set(p) for _, p in extra])
    weights = gen._weights(SDP_WF)
    # Newton pruning: sum_W W q^2 = P - sum mu_j extra_j, so its support
    # lies in `support`.  For a generic direction c the c-leading
    # term of W q^2 is lead(W) lead(q)^2; when EVERY weight that can enter
    # the certificate has only positive coefficients these leading terms
    # are all positive and cannot cancel, hence w + 2m in Newt(support) for
    # w in supp W, m in supp q.  One mixed-sign weight (3 - a, a lemma) can
    # cancel the others' extreme terms, and R h columns can cancel anything:
    # then no pruning at all.
    prune = pure and all(c > 0 for _, W in weights for c in W.values())
    memo = {}                       # hull tests shared by all blocks
    for ids, W in weights:
        degs = gen._q_degrees(sp_.degree(W))
        if not degs:
            continue
        k = max(degs)
        mons = sp_.monomials_of_degree(gen.n, k) if gen.homog \
            else sp_.monomials_up_to(gen.n, k)
        if prune:
            mons = gbr.newton_monomials(mons, support, W, memo)
        pts = [p for p in gen.zeros if sp_.evaluate(W, p) > 0]
        approx = nz.positive_points(W, gen.approx, gen.zeros, gen.homog)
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
            dropped += bool(approx) and ints is None
            continue
        basis = [{m: Fraction(v) for m, v in zip(mons, vec) if v}
                 for vec in ints]
        out.append((ids, W, basis))
    if dropped and log:
        log(f"  SDP: bỏ {dropped} khối (không có cơ sở hữu tỉ)")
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


def sdp_columns(gen, P, hs, extra, log, nice=False):
    """(columns, {index: lambda}) for Search._terms, or None.  With a
    symmetry group, a G-invariant certificate (orbit sums) is tried first."""
    blocks = _blocks(gen, extra, log)
    if not blocks:
        return None
    if cp is None:
        return _contracted(gen, blocks, P, hs, extra, log, nice)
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
    found = _solve(gen, blocks, P, hs, extra, log, nice)
    if found is not None or time_budget.expired():
        return found
    return _contracted(gen, blocks, P, hs, extra, log, nice)


def _contracted(gen, blocks, P, hs, extra, log, nice):
    """Exact facial reduction (no float solver needed); with cvxpy the SDP
    retries on the smaller blocks, where an interior point is likelier."""
    resolve = (lambda bl: _solve(gen, bl, P, hs, extra, log, nice)) \
        if cp is not None else None
    return fallback(blocks, lambda bl: _unknowns(gen, bl, hs, extra), P, log,
                    resolve)


def _solve(gen, blocks, P, hs, extra, log, nice, orbit=None, split=None):
    """Float SDP + exact rounding.  When the SDP has no interior point the
    float Grams' rational kernels shrink the blocks and it is solved again
    (not for orbit blocks: their columns are rebuilt from the fixed orbits)."""
    for _ in range(nfr.ROUNDS + 1):
        polys, kinds = _unknowns(gen, blocks, hs, extra, orbit)
        if len(polys) > MAX_UNKNOWNS or time_budget.expired():
            return None
        rows = sorted({m for p in polys for m in p} | set(P))
        log(f"  SDP{' đối xứng' if orbit else ''}: {len(blocks)} khối Gram, "
            f"{len(polys)} ẩn")
        vals, t, grams = float_solution(blocks, polys, kinds, P, rows)
        if vals is not None:
            return _rounded(blocks, polys, kinds, P, rows, vals, nice, log,
                            split)
        if t is None or orbit is not None or time_budget.expired():
            return None
        smaller = nfr.restrict(blocks, grams)
        if not smaller:              # nothing shrank, or no square left
            return None
        log(f"  khử mặt số: {size(blocks)} -> {size(smaller)} đặc trưng")
        blocks = smaller
    return None


def _rounded(blocks, polys, kinds, P, rows, vals, nice, log, split):
    """Exact certificate columns from the rounded float point, or None."""
    if time_budget.expired():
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
