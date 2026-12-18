"""Bounded search for an SOS quotient M*F = S (opt-in route,
search_options.artin).

Contract of try_artin(problem, max_tier, log, nice) -> Result | None:
  - returns None when no proof was found, the problem is not global
    (artin_certificate.check_global_problem) or time ran out;
  - otherwise a PROVED Result whose proof is an SOSQuotient that passes
    artin_certificate.verify_global_quotient(proof, problem); certificate
    and branches stay empty; message is the verifier's message;
  - with nice=True only quotients passing artin_certificate.quotient_is_nice.

Two rungs, denominator degree 2D with D <= MAX_D (a fixed cap: no theorem
bounds the D a nonnegative F needs, so the search is incomplete by design):
  1. fixed Reznick denominators M = (sum x_i^2)^D, or (1 + sum x_i^2)^D
     when F is not a form, D = 0, 1, 2: a plain SOS problem for M*F;
  2. a free denominator: one SDP for M = v^T H v and S = w^T G w together
     (artin_gram_system), then M is FROZEN as an exact rational SOS near
     H and the numerator is solved again for that exact M.
For a fixed M the numerator Gram is found with a margin and made exact by
absorbing the rounding error into the margin (only possible when F has no
real zeros, so the Gram can be interior), else by exact rounding on a basis
cut down by the zeros of F, with numeric facial reduction.  Float results
only propose; the exact verifier decides.  Needs cvxpy."""
import sympy as sp

from . import artin_exact_recovery as rec
from . import artin_gram_system as ags
from . import gram_basis_reduction as gbr
from . import numeric_facial_reduction as nfr
from . import sparse_poly as sp_
from . import time_budget
from .artin_certificate import (SOSQuotient, check_global_problem,
                                quotient_is_nice, square_list,
                                verify_global_quotient)
from .numeric_equality_points import complete_permutations, numeric_zeros
from .solve_result import Result
from .zero_search import find_zero_points

MAX_D = 2                   # denominator degree <= 2 * MAX_D
MAX_NUMERATOR, MAX_DENOMINATOR = 70, 30      # Gram sizes
MAX_FROZEN = 4              # exact denominators tried per free-M solve
ROUTE_SECONDS = 120.0       # this route's own cap when solve() has no limit


def try_artin(problem, max_tier, log, nice):
    if not check_global_problem(problem)[0] or time_budget.expired():
        return None
    try:
        P = sp_.from_sympy(problem.target, list(problem.gens))
    except (ValueError, sp.PolynomialError):
        return None
    if not P or sp_.degree(P) % 2:     # odd degree: F takes negative values
        return None
    if ags.cp is None:
        log("Thương SOS: cần cvxpy cho SDP, bỏ qua")
        return None
    state = time_budget.snapshot()
    if time_budget.remaining() is None:    # never extends an outer limit
        time_budget.start(ROUTE_SECONDS)
    try:
        return _search(problem, P, log, nice)
    finally:
        time_budget.restore(state)


def _expired(log):
    if time_budget.expired():
        log("  hết thời gian cho phép")
        return True
    return False


def _search(problem, P, log, nice):
    gens, n = list(problem.gens), len(problem.gens)
    homog = sp_.is_homogeneous(P)
    zeros, neg = find_zero_points(gens, P, [], [], homog)
    if neg is not None:
        log(f"Thương SOS: F < 0 tại {neg}, không có chứng chỉ")
        return None
    approx = complete_permutations(
        gens, P, [], [], homog, zeros,
        numeric_zeros(gens, P, [], [], homog, zeros))
    log(f"Thương SOS M·F = S (D <= {MAX_D}): điểm dấu bằng {len(zeros)} "
        f"hữu tỉ, {len(approx)} vô tỉ")
    ctx = (problem, n, homog, zeros, approx)
    return _reznick_denominators(P, ctx, nice, log) or \
        _free_denominators(P, ctx, nice, log)


def _reznick_denominators(P, ctx, nice, log):
    _, n, homog, _, _ = ctx
    for D in range(MAX_D + 1):
        if _expired(log):
            return None
        M = rec.reznick(n, D, homog)
        log(f"  bậc 1 (mẫu Reznick), D = {D}: M = "
            f"{sp.sstr(sp.factor(_sympy(rec.square_sum(M), ctx[0].gens)))}")
        found = _with_denominator(P, M, ctx, nice, log)
        if found:
            return found
    return None


def _free_denominators(P, ctx, nice, log):
    for D in range(1, MAX_D + 1):
        if _expired(log):
            return None
        found = _free_denominator(P, D, ctx, nice, log)
        if found:
            return found
    return None


def _free_denominator(P, D, ctx, nice, log):
    _, n, homog, zeros, approx = ctx
    V = ags.monomial_basis(n, D, homog)
    support = {tuple(a + b for a, b in zip(m, v)) for m in P
               for v in ags.monomial_basis(n, 2 * D, homog)}
    W = ags.numerator_basis(support, n, sp_.degree(P) // 2 + D, homog,
                            zeros, approx)
    size = len(W) if W else 0
    log(f"  bậc 2 (mẫu tự do), D = {D}: Gram mẫu {len(V)}, Gram tử {size}")
    if not W or size > MAX_NUMERATOR or len(V) > MAX_DENOMINATOR:
        log("    bỏ qua: không có cơ sở tử hoặc ma trận quá lớn")
        return None
    c = max(abs(v) for v in P.values())
    point = ags.joint_point(sp_.scale(P, 1 / c), V, W)
    if point is None:
        log("    đề xuất số thất bại (SDP hai khối không có điểm nửa xác "
            "định)")
        return None
    H, _, t = point
    log(f"    SDP hai khối: biên t = {t:.2e}")
    for M in rec.frozen_denominators(H, V, nice)[:MAX_FROZEN]:
        if _expired(log):
            return None
        log(f"    cố định M ({len(M)} bình phương)")
        found = _with_denominator(P, M, ctx, nice, log)
        if found:
            return found
    return None


def _with_denominator(P, M, ctx, nice, log):
    squares = _numerator(sp_.mul(rec.square_sum(M), P), ctx, nice, log)
    return None if squares is None else _result(ctx[0], M, squares, nice, log)


def _numerator(T, ctx, nice, log):
    """Exact squares summing to T, or None."""
    _, n, homog, zeros, approx = ctx
    c = max(abs(v) for v in T.values())
    T = sp_.scale(T, 1 / c)               # the margin is relative to T
    flats = gbr.flat_directions(T, zeros, n) if zeros else []
    Z = ags.numerator_basis(set(T), n, sp_.degree(T) // 2, homog, zeros,
                            approx, flats)
    if not Z or len(Z) > MAX_NUMERATOR:
        log("    tử: không có cơ sở hoặc ma trận quá lớn")
        return None
    for _ in range(nfr.ROUNDS + 1):
        if _expired(log):
            return None
        polys, kinds, vals, t, grams = ags.numerator_point(Z, T)
        if vals is None and t is None:
            log(f"    tử: Gram {len(Z)}, đề xuất số thất bại (SDP không có "
                "điểm nửa xác định)")
            return None
        log(f"    tử: Gram {len(Z)}, biên t = {t:.2e}")
        if vals is not None:
            found = None
            if not nice and ags.is_monomial_basis(Z):
                found = rec.absorb(T, [next(iter(z)) for z in Z], grams[0], t)
                log(f"    tử chính xác: hấp thụ sai số vào biên "
                    f"{'thành công' if found else 'thất bại'}")
            if found is None:
                found = rec.rounded_numerator(T, Z, polys, kinds, vals, nice)
                log(f"    tử chính xác: làm tròn Gram + LDL "
                    f"{'thành công' if found else 'thất bại'}")
            if found is None:
                log("    kiểm chính xác từ chối")
                return None
            return [(w * c, r) for w, r in found]
        smaller = nfr.restrict([((), None, Z)], grams)
        if not smaller:
            log("    đề xuất số thất bại (Gram suy biến, không khử mặt được)")
            return None
        log(f"    khử mặt số: {len(Z)} -> {len(smaller[0][2])}")
        Z = smaller[0][2]
    return None


def _sympy(p, gens):
    return sp_.to_sympy(p, gens)


def _squares(pairs, gens):
    return square_list([(sp.Rational(w.numerator, w.denominator),
                         _sympy(r, gens)) for w, r in pairs])


def _result(problem, M, squares, nice, log):
    gens = list(problem.gens)
    proof = SOSQuotient(_squares(M, gens), _squares(squares, gens))
    ok, msg = verify_global_quotient(proof, problem)
    if not ok:
        log(f"    bộ kiểm từ chối: {msg}")
        return None
    if nice and not quotient_is_nice(proof, gens):
        log("    chứng chỉ đúng nhưng hệ số không đẹp: bỏ qua (chế độ đẹp)")
        return None
    log(f"  thương SOS: M có {len(proof.den)} bình phương, S có "
        f"{len(proof.num)} bình phương")
    return Result("PROVED", proof=proof, message=msg)
