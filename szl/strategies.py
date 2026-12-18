"""Top-level strategy schedule (spec sections 04 and 26):

  1. counterexample search;
  2. direct search (solve_core);
  3. multiply by M = B + sum mu_i m_i > 0, the mu_i found by the same LP
     (B > 0 off the origin, m_i >= 0 on the domain), so F = [SOS]/M;
  4. split the domain by variable order, one representative per orbit of a
     symmetry group G (checked exactly on F and on the hypotheses);
  5. last: M = 1 + sum mu_i m_i with a tiny low-degree pool (see
     multiplier_schedule), so no earlier result can change;
  6. only when the user asked (search_options): sign split, then SOS
     quotient; and after any ordinary proof, a search for a shorter one.
"""
from dataclasses import replace
from itertools import permutations

import sympy as sp

from .preprocess import prepare
from .problem_parser import Inequality
from . import ordinary_incumbent, search_options, time_budget
from .certificate import verify
from .bernstein_interval import try_bernstein
from .degree_ladder import try_degree_ladder
from .equality_elimination import try_eliminations_and_multipliers
from .lemma_route import try_lemmas
from .ordinary_fallback import add_ordinary_proof
# re-exported: callers and tests import the multiplier routes from here
from .multiplier_schedule import (  # noqa: F401
    try_multipliers, try_small_multipliers)
from .radical_variables import as_variables, has_radicals, map_back
from .sos_solver import Result, TIERS, check_counterexample, solve_core
from .solve_result import proof_kind

MAX_SPLIT_VARS = 4
OPT_IN_SHARE = 0.4        # of a time limit kept for --split / --artin


def _invariant(problem, perm):
    sub = dict(zip(problem.gens, [problem.gens[j] for j in perm]))

    def img(e):
        return sp.expand(e.subs(sub, simultaneous=True))
    if sp.cancel(sp.together(img(problem.target) - problem.target)) != 0:
        return False
    ineqs = {(sp.expand(i.poly), i.strict) for i in problem.ineqs}
    if {(img(p), s) for p, s in ineqs} != ineqs:
        return False
    for group in (problem.eqs, problem.neqs):
        base = {sp.expand(e) for e in group} | {sp.expand(-e) for e in group}
        if not all(img(e) in base for e in group):
            return False
    return True


def _group(problem):
    n = len(problem.gens)
    perms = [p for p in permutations(range(n)) if _invariant(problem, p)]
    return perms


def try_case_split(problem, max_tier, log, nice=False):
    n = len(problem.gens)
    if n < 2 or n > MAX_SPLIT_VARS or time_budget.expired():
        return None
    group = _group(problem)
    reps = sorted({min(tuple(g[i] for i in order) for g in group)
                   for order in permutations(range(n))})
    log(f"Chia trường hợp theo thứ tự biến: {len(reps)} nhánh "
        f"(nhóm đối xứng cấp {len(group)})")
    branches = []
    for order in reps:
        if time_budget.expired():      # every branch must be proved
            log("  hết thời gian cho phép")
            return None
        xs = [problem.gens[i] for i in order]
        label = " >= ".join(str(x) for x in xs)
        extra = [Inequality(xs[k] - xs[k + 1], False, f"{xs[k]}>={xs[k + 1]}")
                 for k in range(n - 1)]
        sub = replace(problem, ineqs=list(problem.ineqs) + extra)
        log(f"Nhánh {label}")
        res = solve_core(sub, max_tier, log, nice=nice)
        if res.status != "PROVED":
            res = try_multipliers(sub, max_tier, log, nice)
        if res is None or res.status != "PROVED":
            return None
        branches.append((label, res.certificate))
    note = "" if len(reps) == len(list(permutations(range(n)))) else \
        " Các thứ tự còn lại suy ra bằng hoán vị biến (F và giả thiết bất biến, đã kiểm)."
    return Result("PROVED", branches=branches,
                  message="Mọi nhánh đã kiểm chứng." + note)


def _via_radical_variables(problem, max_tier, log, nice):
    """sqrt(21) etc. -> new variable s (s > 0, s^2 = 21); solve; map back and
    re-verify on the original problem.  No case split (it would order s)."""
    aug, back = as_variables(problem)
    log("Coi căn là biến mới: " + ", ".join(f"{s} = {r}" for s, r in back.items()))
    res = solve_core(aug, max_tier, log, nice=nice)
    if res.status != "PROVED":
        res = try_multipliers(aug, max_tier, log, nice)
    if res is None or res.status != "PROVED":
        return None
    cert = map_back(res.certificate, back)
    ok, msg = verify(cert, problem)
    if not ok:
        log(f"  bộ kiểm từ chối sau khi thay căn trở lại: {msg}")
        return None
    return Result("PROVED", certificate=cert, message=msg)


def solve(problem, max_tier=len(TIERS), log=print, nice=False,
          time_limit=None, lemmas=False, symmetric=False, split=False,
          artin=False, shorter=False):
    """nice=True: only certificates with small rational numbers (k/D with a
    small D); may give UNKNOWN where the default mode finds an ugly proof.
    If so, Result.ordinary may carry a verified ordinary (not nice) proof
    found within the same time limit; one that passes is_nice makes the
    result PROVED.
    time_limit (seconds): stop searching after it and answer UNKNOWN.
    lemmas / symmetric / split / artin / shorter: see search_options."""
    ordinary_incumbent.reset(problem if nice else None)
    try:
        res = _search(problem, max_tier, log, nice, time_limit, lemmas,
                      symmetric, split, artin, shorter)
        if nice and res.status == "UNKNOWN":    # inside the same time limit
            add_ordinary_proof(
                res, lambda limit: _search(problem, max_tier, log, False,
                                           limit, lemmas, symmetric, split,
                                           artin, shorter),
                problem.gens, log)
        return res
    finally:                    # no state leaks into the next solve()
        ordinary_incumbent.reset()
        time_budget.start(None)


def _opt_in_routes(problem, max_tier, log, nice):
    """Routes the user asked for, after every default route failed; each
    module is imported only when its flag is on."""
    if search_options.split and not time_budget.expired():
        from .sign_split_search import try_sign_split
        found = try_sign_split(problem, max_tier, log, nice)
        if found:
            return found
    if search_options.artin and not time_budget.expired():
        from .artin_search import try_artin
        return try_artin(problem, max_tier, log, nice)
    return None


def _opt_in_seconds(problem):
    """Seconds the opt-in routes the user turned on can spend on this
    problem (each stops at its own cap); 0 when none of them applies."""
    total = 0.0
    if search_options.split and not has_radicals(problem):
        from .sign_split_search import ROUTE_SECONDS
        total += ROUTE_SECONDS
    if search_options.artin:
        from .artin_certificate import check_global_problem
        if check_global_problem(problem)[0]:
            from .artin_search import ROUTE_SECONDS
            total += ROUTE_SECONDS
    return total


def _term_count(res):
    certs = ([res.certificate] if res.certificate is not None else []) + \
        [c for _, c in res.branches]
    return sum(len(c.terms) for c in certs)


def _search(problem, max_tier, log, nice, time_limit, lemmas, symmetric,
            split=False, artin=False, shorter=False):
    time_budget.start(time_limit)
    search_options.set_options(lemmas, symmetric, split, artin, shorter)
    res = _search_routes(problem, max_tier, log, nice, time_limit)
    if search_options.shorter and res.status == "PROVED" \
            and proof_kind(res) == "legacy" and not time_budget.expired():
        from .multiplier_quality import try_shorter_multiplier
        alt = try_shorter_multiplier(problem, res, max_tier, log, nice)
        if alt and alt.status == "PROVED" and \
                _term_count(alt) < _term_count(res):
            return alt
    return res


def _search_routes(problem, max_tier, log, nice, time_limit):
    """Under a time limit the default routes would use all of it, so when
    the user turned on an opt-in route that can run on this problem,
    OPT_IN_SHARE of what is left (at most what those routes can use) is
    kept for it.  Otherwise the schedule is unchanged."""
    full = time_budget.snapshot()
    left = time_budget.remaining()
    keep = 0.0 if left is None else \
        min(OPT_IN_SHARE * left, _opt_in_seconds(problem))
    cut_short = False
    if keep:
        time_budget.restore((full[0] - keep, full[1]))
    try:
        found, res = _default_routes(problem, max_tier, log, nice)
    finally:
        if keep:
            cut_short = time_budget.expired()
            time_budget.restore((full[0], time_budget.pricing_left()))
    found = found or _opt_in_routes(problem, max_tier, log, nice)
    if found:
        return found
    if cut_short or time_budget.expired():
        res.message = (f"Hết thời gian ({time_limit:g}s) mà chưa tìm được; "
                       "thử --time-limit lớn hơn. " + res.message)
    return res


def _default_routes(problem, max_tier, log, nice):
    """Every default route in order: (found, res) with found the first
    result (counterexample or proof) or None, res the direct search's."""
    cex = check_counterexample(problem, prepare(problem), log)
    if cex is not None:
        return cex, cex
    res = solve_core(problem, max_tier, log, nice=nice)
    if res.status == "PROVED":
        if nice and not has_radicals(problem):   # shorter with a lemma?
            alt = try_lemmas(problem, max_tier, log, nice, try_multipliers)
            if alt and len(alt.certificate.terms) < len(res.certificate.terms):
                return alt, res
        return res, res
    if has_radicals(problem):     # the rational LP cannot run on this form
        found = _via_radical_variables(problem, max_tier, log, nice)
    else:
        found = try_eliminations_and_multipliers(
            problem, max_tier, log, nice, try_multipliers) \
            or try_degree_ladder(problem, max_tier, log, nice) \
            or try_bernstein(problem, max_tier, log, nice) \
            or try_lemmas(problem, max_tier, log, nice, try_multipliers) \
            or try_case_split(problem, max_tier, log, nice) \
            or try_small_multipliers(problem, max_tier, log, nice)
    return found, res
