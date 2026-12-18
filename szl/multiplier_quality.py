"""Shorter proof after a proof is found (opt-in pass, search_options.shorter).

Contract of try_shorter_multiplier(problem, res, max_tier, log, nice)
-> Result | None:
  - res is a PROVED Result holding a legacy proof (certificate or
    branches); it is never modified;
  - returns a PROVED legacy Result whose certificate passes
    certificate.verify(cert, problem) and has fewer terms than res, else
    None (time ran out or nothing shorter);
  - with nice=True the new certificate must also pass nice_solution.is_nice.

The search: for a few small bases B > 0 (one variable, a sum of two, the sum
of all), prove B*F = SOS with that fixed B (no extra multiplier columns, LP
tier 1 then the SDP) and keep the verified certificate with the fewest
terms (tie: smaller numbers).  A B is tried only when the verifier itself
accepts Den*B as a denominator, so y + z is used with y, z > 0 but not
with y, z >= 0 (it vanishes on the x-axis).  When F and every hypothesis
are invariant under a variable permutation, one B per orbit is enough: the
permuted certificate proves the permuted B."""
from itertools import combinations
import time

import sympy as sp

from . import time_budget
from .certificate import Certificate, _check_den, verify
from .multiplier_schedule import _origin_ok
from .nice_solution import is_nice
from .preprocess import prepare
from .sos_solver import Result, solve_core
from .strategies import MAX_SPLIT_VARS, _group

SHORTER_SECONDS = 60.0     # the whole pass, also under a longer time limit
SHORTER_TIER = 1           # LP tiers per candidate before its SDP


def _term_count(res):
    certs = ([res.certificate] if res.certificate is not None else []) + \
        [c for _, c in res.branches]
    return sum(len(c.terms) for c in certs)


def _height(cert, gens):
    """Largest numerator or denominator among the certificate's numbers."""
    nums = [t.coef for t in cert.terms]
    for e in [t.q for t in cert.terms] + [cert.den] + \
            [R for _, R in cert.eq_parts]:
        nums += sp.Poly(sp.expand(e), *gens).coeffs()
    return max((max(abs(sp.Rational(c).p), sp.Rational(c).q)
                for c in nums if sp.sympify(c).is_Rational), default=0)


def _image(B, gens, perm):
    sub = dict(zip(gens, [gens[j] for j in perm]))
    return sp.expand(B.subs(sub, simultaneous=True))


def candidate_bases(problem, res):
    """Small B, in order of size: variables assumed >= 0, sums of two of
    them, the sum of all.  Kept only when Den*B passes the verifier's own
    denominator test and B is not (a constant times) the multiplier res
    already used; one B per orbit of the symmetry group of the problem
    (looked for only up to MAX_SPLIT_VARS variables: the scan tries all n!
    permutations)."""
    gens = problem.gens
    hyps = {sp.expand(i.poly) for i in problem.ineqs}
    xs = [g for g in gens if g in hyps]
    raw = list(xs) + [a + b for a, b in combinations(xs, 2)]
    if len(xs) > 2:
        raw.append(sp.Add(*xs))
    prep = prepare(problem)
    den0 = sp.fraction(sp.together(problem.target))[1]
    used = res.certificate.den if res.certificate is not None else None
    group = _group(problem) if len(gens) <= MAX_SPLIT_VARS else []
    out, seen = [], set()
    for B in raw:
        if sp.expand(B) in seen:
            continue
        seen |= {_image(B, gens, p) for p in group} | {sp.expand(B)}
        den = sp.factor(prep.den * B)
        if used is not None and sp.cancel(used / den).is_number:
            continue
        if not _check_den(Certificate([], den=den), problem, den0)[0] or \
                not _origin_ok(problem, B):
            continue
        out.append(B)
    return out


def _better(cert, best, gens):
    if best is None:
        return True
    key = (len(cert.terms), _height(cert, gens))
    return key < (len(best.terms), _height(best, gens))


def _search(problem, bases, bound, max_tier, log, nice):
    gens, best = problem.gens, None
    for B in bases:
        if time_budget.expired():
            log("  hết thời gian cho phép (tìm lời giải ngắn hơn)")
            break
        t0 = time.monotonic()
        log(f"Thử nhân với M = {sp.sstr(B)} (cố định, tìm lời giải ngắn hơn)")
        got = solve_core(problem, min(max_tier, SHORTER_TIER), log,
                         multiplier=(B, []), nice=nice)
        cert = got.certificate if got.status == "PROVED" else None
        ok = cert is not None and verify(cert, problem)[0] and \
            (not nice or is_nice(cert, gens))
        n = len(cert.terms) if ok else None
        log(f"  M = {sp.sstr(B)}: " +
            (f"{n} số hạng" if ok else "không được") +
            f" ({time.monotonic() - t0:.1f}s)")
        if ok and n < bound and _better(cert, best, gens):
            best = cert
            if n <= 1:                    # nothing shorter exists
                break
    return best


def try_shorter_multiplier(problem, res, max_tier, log, nice):
    bound = _term_count(res)
    if bound <= 1:
        return None
    outer = time_budget.snapshot()     # the pass takes at most SHORTER_SECONDS
    left = time_budget.remaining()
    if left is None:
        time_budget.start(SHORTER_SECONDS)
    else:                              # never past the outer deadline
        time_budget.restore((outer[0] - left + min(left, SHORTER_SECONDS),
                             outer[1]))
    try:
        bases = candidate_bases(problem, res)
        if not bases:
            return None
        log(f"Tìm lời giải ngắn hơn ({bound} số hạng): thử {len(bases)} "
            "nhân tử M = " + ", ".join(sp.sstr(B) for B in bases))
        best = _search(problem, bases, bound, max_tier, log, nice)
    finally:
        time_budget.restore(outer if left is None else
                            (outer[0], time_budget.pricing_left()))
    if best is None:
        log("  không có lời giải ngắn hơn")
        return None
    msg = verify(best, problem)[1]
    log(f"  lời giải ngắn hơn: {len(best.terms)} số hạng (trước: {bound})")
    return Result("PROVED", certificate=best, message=msg)
