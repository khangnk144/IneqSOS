"""Degree ladder for problems with equality hypotheses.

The search caps every column at D = max(deg P, deg h).  With an equality
h = 0 a certificate may need terms of higher degree that cancel only modulo
h: from y = x^3, xy = (x^2)^2 + x*(y - x^3) has degree 4 > D = 3.  The
ladder re-runs the search with the cap raised by a few steps (squares give
even degrees, weights shift the parity, so +1 and +2 both matter; +4 is a
last, larger jump).  Each run is bounded by the global time budget.
"""
from . import search_options, time_budget
from .certificate import verify

STEPS = (1, 2, 4)


def try_degree_ladder(problem, max_tier, log, nice=False):
    """First PROVED Result with a raised degree cap, or None.  Only for
    problems with equalities; the raise is always undone afterwards."""
    if not problem.eqs:
        return None
    # imported here: strategies.solve calls this function, so importing
    # strategies at module level would be circular
    from .sos_solver import solve_core
    from .strategies import try_multipliers
    try:
        for step in STEPS:
            if time_budget.expired():
                return None
            search_options.extra_degree = step
            log(f"  tăng bậc: thử bậc tối đa D+{step}")
            res = solve_core(problem, max_tier, log, nice=nice)
            if res.status != "PROVED" and not time_budget.expired():
                res = try_multipliers(problem, max_tier, log, nice)
            if res is None or res.status != "PROVED":
                continue
            ok, msg = verify(res.certificate, problem)   # final exact gate
            if ok:
                log(f"  tăng bậc: thành công với bậc D+{step}")
                return res
            log(f"  tăng bậc: bộ kiểm từ chối ({msg})")
    finally:
        search_options.extra_degree = 0
    return None
