"""Search for a binary sign-split proof (opt-in route, search_options.split).

Contract of try_sign_split(problem, max_tier, log, nice) -> Result | None:
  - returns None when no proof was found (or time ran out);
  - otherwise a PROVED Result whose proof is either a SignSplit that passes
    disjunctive_certificate.verify_sign_split(proof, problem), or -- when
    disjunctive_certificate.fuse worked -- an SOSQuotient that passes
    artin_certificate.verify_global_quotient(proof, problem), or -- on a
    problem that is not global, when conditional_fusion.fuse_conditional
    worked -- a ConditionalQuotient that passes
    conditional_quotient.verify_conditional_quotient(proof, problem);
    the Result's certificate and branches then stay empty;
  - otherwise, when fused_legacy_certificate.fuse_to_certificate worked
    (any domain, the fused denominator shown positive by the ordinary
    verifier), an ordinary Result: certificate set, proof None, passing
    certificate.verify(certificate, problem);
  - message is the verifier's message;
  - with nice=True only proofs whose numbers pass the nice test.

Search: for each cut C of sign_split_cuts.cut_pool (best first), prove the
case C >= 0, then C <= 0 (by an exact mirror image of the first case when
one exists, else by its own search), each with solve_core and then the
positive-multiplier schedule; a cut is dropped as soon as one case fails.
All cuts share one budget: what is left of the solve's limit, at most
ROUTE_SECONDS, and one cut may use at most 1/CUT_SHARE of what is left
(the last ones split it evenly), so the outer deadline never moves.

When every pool cut fails (or the pool is empty), sign_split_alternation
proposes new cuts by alternating SDPs, and they are tried the same way.
Where that tier can run (no hypotheses, cvxpy installed), the pool keeps
1 - ALT_SHARE of the route and the tier gets the rest, plus anything the
pool did not use; the proposals take at most PROPOSE_SHARE of that, the
proofs of the proposed cuts the remainder.  Elsewhere the pool keeps the
whole route as before.

Fusion is kept only when it is not much bigger than the two cases: at most
FUSED_SQUARE_FACTOR times their squares, and coefficients of at most
FUSED_BIT_FACTOR times their bit length plus FUSED_BIT_SLACK bits."""
import time

import sympy as sp

from . import time_budget
from .artin_certificate import (check_global_problem, quotient_is_nice,
                                verify_global_quotient)
from .certificate import verify
from .conditional_fusion import fuse_conditional
from .fused_legacy_certificate import fuse_to_certificate
from .conditional_quotient import (conditional_quotient_is_nice,
                                   verify_conditional_quotient)
from .disjunctive_certificate import (SignSplit, branch_problems, fuse,
                                      verify_sign_split)
from .multiplier_schedule import try_multipliers
from .nice_solution import is_nice
from .radical_variables import has_radicals
from .sign_split_alternation import propose_cuts, unavailable
from .sign_split_cuts import cut_pool, mirror, mirror_certificate
from .sos_solver import Result, solve_core

ROUTE_SECONDS = 120.0       # the route's own cap (also without a limit)
MIN_CUT_SECONDS = 1.0       # less than this left: stop trying cuts
CUT_SHARE = 3
ALT_SHARE, PROPOSE_SHARE = 0.25, 0.5
FUSED_SQUARE_FACTOR, FUSED_BIT_FACTOR, FUSED_BIT_SLACK = 2, 2, 8


def _text(cut):
    return sp.sstr(cut).replace("**", "^")


def _prove_case(sub, max_tier, log, nice):
    """A verified certificate for one case problem, or None."""
    res = solve_core(sub, max_tier, log, nice=nice)
    if res.status != "PROVED" and not time_budget.expired():
        res = try_multipliers(sub, max_tier, log, nice)
    return res.certificate if res is not None and res.status == "PROVED" \
        else None


def _mirrored(problem, cut, cert, minus_problem, log):
    """The C <= 0 certificate as the image of the C >= 0 one, if the
    problem has such a symmetry and the image passes the verifier."""
    sub = mirror(problem, cut)
    if sub is None or cert.lemmas:
        return None
    moved = mirror_certificate(cert, sub, minus_problem)
    if not verify(moved, minus_problem)[0]:
        return None
    pairs = ", ".join(f"{a} -> {b}" for a, b in sub.items())
    log(f"  trường hợp C ≤ 0 là ảnh của C ≥ 0 qua phép thế {pairs} "
        "(F và giả thiết bất biến, đã kiểm)")
    return moved


def _prove_cut(problem, cut, max_tier, log, nice):
    """SignSplit for this cut, or None as soon as one case fails."""
    plus_problem, minus_problem = branch_problems(problem, cut)
    log(f"  trường hợp {_text(cut)} ≥ 0")
    plus = _prove_case(plus_problem, max_tier, log, nice)
    if plus is None:
        return None
    minus = _mirrored(problem, cut, plus, minus_problem, log)
    if minus is None:
        log(f"  trường hợp {_text(cut)} ≤ 0")
        minus = _prove_case(minus_problem, max_tier, log, nice)
    return None if minus is None else SignSplit(cut, plus, minus)


def _bits(numbers):
    """Largest bit length of a numerator or denominator among the rational
    numbers (others, e.g. radicals in a nice leaf, are not counted)."""
    out = 0
    for v in map(sp.sympify, numbers):
        if v.is_Rational:
            out = max(out, abs(v.p).bit_length(), v.q.bit_length())
    return out


def _coefficients(expr, gens):
    expr = sp.expand(expr)
    return sp.Poly(expr, *gens).coeffs() if expr.free_symbols else [expr]


def _leaf_size(cert, gens):
    nums = [t.coef for t in cert.terms] + _coefficients(cert.den, gens) + \
        [c for t in cert.terms for c in _coefficients(t.q, gens)]
    return len(cert.terms), _bits(nums)


def _quotient_size(quot, gens):
    squares = list(quot.den) + list(quot.num)
    nums = [s.coef for s in squares] + \
        [c for s in squares for c in _coefficients(s.root, gens)]
    return len(squares), _bits(nums)


def _compact_enough(size, split, gens):
    (n1, b1), (n2, b2) = (_leaf_size(c, gens) for c in (split.plus,
                                                       split.minus))
    n, b = size
    return n <= FUSED_SQUARE_FACTOR * (n1 + n2) and \
        b <= FUSED_BIT_FACTOR * max(b1, b2) + FUSED_BIT_SLACK


def _keeps_cases(fused_nice, split, nice, gens):
    """Nice cases beat an ugly fusion, also in an ordinary search whose
    proof nice mode may still promote."""
    return not fused_nice and (nice or (is_nice(split.plus, gens)
                                        and is_nice(split.minus, gens)))


def _legacy_fusion(split, problem, nice, log):
    """The split as one ordinary certificate whose denominator verify shows
    positive on the domain, as a PROVED Result, or None."""
    gens = problem.gens
    cert = fuse_to_certificate(split, problem)
    if cert is None:
        log("  không gộp được thành một chứng chỉ: giữ hai trường hợp")
        return None
    ok, msg = verify(cert, problem)
    note = f"{len(cert.terms)} số hạng, mẫu {_text(cert.den)}"
    if not ok or not _compact_enough(_leaf_size(cert, gens), split, gens):
        log(f"  bản gộp thành chứng chỉ thường ({note}) lớn hơn nhiều: "
            "giữ hai trường hợp")
    elif _keeps_cases(is_nice(cert, gens), split, nice, gens):
        log(f"  bản gộp thành chứng chỉ thường ({note}) không đẹp: giữ hai "
            "trường hợp")
    else:
        log("  gộp hai trường hợp thành một chứng chỉ thường với mẫu M > 0 "
            f"trên miền: {note}")
        return Result("PROVED", certificate=cert, message=msg)
    return None


def finish_split(split, problem, nice, log):
    """The PROVED Result for a found split (fused when that is allowed),
    or None when the split fails the verifier or, in nice mode, the nice
    test."""
    gens = problem.gens
    ok, msg = verify_sign_split(split, problem)
    if not ok:
        log(f"  bộ kiểm từ chối chia dấu: {msg}")
        return None
    if nice and not (is_nice(split.plus, gens) and is_nice(split.minus, gens)):
        log("  chia dấu đúng nhưng hệ số không đẹp: bỏ qua (chế độ đẹp)")
        return None
    if problem.ineqs or not check_global_problem(problem)[0]:
        fuser, check, quot_nice = fuse_conditional, \
            verify_conditional_quotient, conditional_quotient_is_nice
    else:
        fuser, check, quot_nice = fuse, verify_global_quotient, \
            quotient_is_nice
    # a fusion is only a nicer form of an already verified split: if it
    # fails in any way, the split still stands
    try:
        quot = fuser(split, problem)     # weights are hypotheses
    except Exception as exc:             # noqa: BLE001
        log(f"  lỗi khi gộp thành thương SOS ({exc}): bỏ qua")
        quot = None
    if quot is not None:
        qok, qmsg = check(quot, problem)
        note = f"M có {len(quot.den)} bình phương, S có {len(quot.num)}"
        if not qok or not _compact_enough(_quotient_size(quot, gens), split,
                                          gens):
            log(f"  bản gộp M·F = S ({note}) lớn hơn nhiều")
        elif _keeps_cases(quot_nice(quot, gens), split, nice, gens):
            log(f"  bản gộp M·F = S ({note}) không đẹp")
        else:
            log(f"  gộp hai trường hợp thành M·F = S: {note}")
            return Result("PROVED", proof=quot, message=qmsg)
    try:                       # one ordinary certificate, if verify agrees
        found = _legacy_fusion(split, problem, nice, log)
    except Exception as exc:             # noqa: BLE001
        log(f"  lỗi khi gộp thành chứng chỉ thường ({exc}): bỏ qua")
        found = None
    return found or Result("PROVED", proof=split, message=msg)


def _search_cuts(problem, cuts, route_end, max_tier, log, nice):
    for k, cut in enumerate(cuts):
        now = time.monotonic()
        share = (route_end - now) / min(len(cuts) - k, CUT_SHARE)
        if share < MIN_CUT_SECONDS:
            log("  hết thời gian cho phép")
            return None
        time_budget.restore((now + share, time_budget.pricing_left()))
        log(f"Chia dấu theo C = {_text(cut)} (tối đa {share:.1f}s)")
        split = _prove_cut(problem, cut, max_tier, log, nice)
        took = time.monotonic() - now
        if split is None:
            log(f"  C = {_text(cut)}: không chứng minh được cả hai trường "
                f"hợp ({took:.1f}s)")
            continue
        log(f"  C = {_text(cut)}: đã chứng minh cả hai trường hợp "
            f"({took:.1f}s)")
        found = finish_split(split, problem, nice, log)
        if found is not None:
            return found
    return None


def _alternation_tier(problem, pool, route_end, max_tier, log, nice):
    """Cuts proposed by the alternating SDPs, tried like pool cuts, until
    route_end."""
    now = time.monotonic()
    left = route_end - now
    if left < MIN_CUT_SECONDS:
        log("  hết thời gian cho phép")
        return None
    time_budget.restore((now + PROPOSE_SHARE * left,
                         time_budget.pricing_left()))
    cuts = propose_cuts(problem, pool, log)
    return _search_cuts(problem, cuts, route_end, max_tier, log, nice) \
        if cuts else None


def try_sign_split(problem, max_tier, log, nice):
    if time_budget.expired():
        return None
    if has_radicals(problem):
        log("Chia dấu: bỏ qua (biểu thức có căn)")
        return None
    cuts = cut_pool(problem)
    why_not = unavailable(problem)
    if not cuts and why_not is not None:
        log("Chia dấu: không có nhát cắt C nào để thử")
        return None
    outer_deadline = time_budget.snapshot()[0]
    start = time.monotonic()
    route_end = start + ROUTE_SECONDS
    if outer_deadline is not None:
        route_end = min(route_end, outer_deadline)
    pool_end = route_end if why_not is not None else \
        route_end - ALT_SHARE * (route_end - start)
    if cuts:
        log(f"Chia dấu C ≥ 0 / C ≤ 0: thử {len(cuts)} nhát cắt "
            f"({', '.join(_text(c) for c in cuts)}), tổng tối đa "
            f"{pool_end - time.monotonic():.1f}s")
    try:
        found = _search_cuts(problem, cuts, pool_end, max_tier, log, nice)
        if found is None and why_not is not None:
            log(f"Đề xuất C bằng SDP xen kẽ: {why_not}")
        elif found is None:
            found = _alternation_tier(problem, cuts, route_end, max_tier,
                                      log, nice)
        return found
    finally:                     # pricing spent here stays spent
        time_budget.restore((outer_deadline, time_budget.pricing_left()))
