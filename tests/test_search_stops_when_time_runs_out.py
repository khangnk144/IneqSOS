"""Once the solve's deadline has passed, the search stops at the next
cooperative check instead of starting more work (zero search, another
formulation, another case branch, multiplier pools, pricing set-up)."""
import time
import unittest
from fractions import Fraction as Fr
from types import SimpleNamespace
from unittest import mock

from szl import multiplier_schedule, sos_solver, strategies, time_budget
from szl import separator_pricing as spr
from szl.problem_parser import build_problem
from szl.solve_result import Result

EXPIRED = mock.patch.object(time_budget, "expired", return_value=True)


def must_not_run(*_args, **_kw):
    raise AssertionError("ran after the deadline")


class SolveCoreStops(unittest.TestCase):

    def test_lp_terms_returns_before_the_zero_search(self):
        problem = build_problem("x,y", "", "x^2+y^2")
        lines = []
        with EXPIRED, mock.patch.object(sos_solver, "find_zero_points",
                                        must_not_run):
            found = sos_solver.Search(problem, lines.append).lp_terms(
                problem.target, None, 1)
        self.assertIsNone(found)
        self.assertIn("  hết thời gian cho phép", lines)

    def test_no_formulation_starts_after_the_deadline(self):
        problem = build_problem("x,y", "", "x^2+y^2")
        lines = []
        with EXPIRED, \
                mock.patch.object(sos_solver, "factor_terms", must_not_run), \
                mock.patch.object(sos_solver.Search, "lp_terms", must_not_run):
            res = sos_solver.solve_core(problem, log=lines.append)
        self.assertEqual(res.status, "UNKNOWN")
        self.assertFalse(any(line.startswith("Dạng") for line in lines))


class RoutesStop(unittest.TestCase):

    def test_case_split_stops_between_branches(self):
        problem = build_problem("x,y", "", "x^2+2*y^2")   # two branches
        proved = Result("PROVED", certificate=object())
        with mock.patch.object(time_budget, "expired",
                               side_effect=[False, False, True]), \
                mock.patch.object(strategies, "solve_core",
                                  return_value=proved) as core:
            res = strategies.try_case_split(problem, 1, lambda *_: None)
        self.assertIsNone(res)
        self.assertEqual(core.call_count, 1)

    def test_small_multipliers_do_not_build_pools(self):
        problem = build_problem("x,z", "", "x^4+x^2+z^6-3*x^2*z^2")
        with EXPIRED, mock.patch.object(
                multiplier_schedule, "small_multiplier_pools", must_not_run):
            self.assertIsNone(multiplier_schedule.try_small_multipliers(
                problem, 1, lambda *_: None))


class PricingStops(unittest.TestCase):

    def test_no_seed_lp_once_the_pricing_clock_ran_out(self):
        gen = SimpleNamespace(n=2)
        with mock.patch.object(spr, "_seed_order", must_not_run):
            res = spr._price(gen, {}, [], lambda *_: None, False, 2,
                             time.monotonic() - 1, lambda: True)
        self.assertEqual(res.status, "CUTOFF")

    def test_nice_polish_skipped_without_pricing_time(self):
        lam = {0: Fr(3)}
        with mock.patch.object(spr, "solve_feasibility", must_not_run):
            res = spr._finish(spr.PricingResult("CUTOFF"), [],
                              [{0: Fr(1)}], {0: Fr(3)}, 1, lam, True,
                              time.monotonic() - 1)
        self.assertEqual(res.status, "CUTOFF")

    def test_ordinary_master_keeps_its_exact_solution(self):
        lam = {0: Fr(3)}
        with mock.patch.object(spr, "solve_feasibility", must_not_run):
            res = spr._finish(spr.PricingResult("CUTOFF"), ["col"],
                              [{0: Fr(1)}], {0: Fr(3)}, 1, lam, False,
                              time.monotonic() - 1)
        self.assertEqual((res.status, res.lam), ("FEASIBLE", lam))


if __name__ == "__main__":
    unittest.main()
