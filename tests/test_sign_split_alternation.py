"""Cut proposals by alternating SDPs: with an empty pool they still find a
cut that proves Motzkin, proposals are exact primitive cuts not in the pool,
and nothing is solved without cvxpy, without time or with the flag off."""
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import sympy as sp

from szl import sign_split_alternation as alt
from szl import sign_split_search, time_budget
from szl.artin_certificate import verify_global_quotient
from szl.disjunctive_certificate import SignSplit, verify_sign_split
from szl.problem_parser import build_problem
from szl.sign_split_cuts import cut_pool
from szl.sos_solver import TIERS
from tests.test_sign_split_search import MOTZKIN, QUIET, SLOW

ROOT = Path(__file__).resolve().parent.parent
MOTZKIN_FORM = ("x y z", "", "x^4*y^2 + x^2*y^4 - 3*x^2*y^2*z^2 + z^6")
STENGLE_1 = ("a b c", "", "-2*a*b^2*c^3 + a^2*c^4 - 2*a^3*b^2*c + a^3*c^3"
             " + 2*a^4*c^2 + a^6 + b^4*c^2")


def assert_exact_cuts(test, cuts, gens, pool=()):
    """Integer coefficients with gcd 1, positive leading coefficient, not
    constant, no repeats, none of `pool`."""
    test.assertEqual(len(cuts), len(set(cuts)))
    for cut in cuts:
        poly = sp.Poly(cut, *gens)
        test.assertGreater(poly.total_degree(), 0)
        test.assertTrue(all(c.is_Integer for c in poly.coeffs()), cut)
        test.assertEqual(poly.content(), 1, cut)
        test.assertGreater(poly.LC(), 0, cut)
        test.assertNotIn(cut, pool)


def route_without_pool(spec, log=QUIET):
    """(problem, result, cut lists proposed) of the route with no pool."""
    time_budget.start(None)
    problem = build_problem(*spec)
    proposed = []

    def spy(*args):
        proposed.append(alt.propose_cuts(*args))
        return proposed[-1]
    with mock.patch.object(sign_split_search, "cut_pool", return_value=[]), \
            mock.patch.object(sign_split_search, "propose_cuts", spy):
        return problem, sign_split_search.try_sign_split(
            problem, len(TIERS), log, False), proposed


def assert_verified(test, problem, res):
    test.assertIsNotNone(res)
    test.assertEqual(res.status, "PROVED")
    check = verify_sign_split if isinstance(res.proof, SignSplit) \
        else verify_global_quotient
    test.assertTrue(check(res.proof, problem)[0])


class Rounding(unittest.TestCase):
    x, y = sp.symbols("x y", real=True)
    K = [(1, 0), (0, 1), (0, 0)]

    def test_float_cut_becomes_primitive_integer_cut(self):
        c = -1.7 * np.array([3.1, -2.05, 0.02])      # sign and scale do not matter
        x, y = self.x, self.y
        self.assertEqual([alt.exact_cut(c, self.K, [x, y], d)
                          for d in (1, 2, 3)], [x - y, 2 * x - y, 3 * x - 2 * y])

    def test_constant_cut_is_dropped(self):
        self.assertIsNone(alt.exact_cut(np.array([0.01, 0.0, 1.0]), self.K,
                                        [self.x, self.y], 1))

    def test_proposals_are_ranked_deduplicated_and_new(self):
        x, y = self.x, self.y
        problem = build_problem("x y", "", "x^2 + y^2")
        runs = [(-1e-3, self.K, np.array([1.0, 0.0, 0.0])),     # x (pool)
                (-1e-6, self.K, np.array([1.0, 1.02, 0.0])),    # x + y
                (-1e-4, self.K, np.array([-2.0, -1.98, 0.01]))]  # x + y again
        with mock.patch.object(alt, "_runs", return_value=runs):
            cuts = alt.propose_cuts(problem, [x], QUIET)
        self.assertEqual(cuts[0], x + y)
        self.assertNotIn(x, cuts)
        assert_exact_cuts(self, cuts, [x, y], pool=[x])


class NothingToSolve(unittest.TestCase):
    problem = build_problem(*MOTZKIN)

    def tearDown(self):
        time_budget.start(None)

    def test_without_cvxpy_no_candidates_and_no_sdp(self):
        logged = []
        time_budget.start(None)
        with mock.patch.dict(sys.modules, {"cvxpy": None}), \
                mock.patch.object(alt, "_solve") as solve:
            self.assertEqual(alt.unavailable(self.problem), "cần cvxpy")
            self.assertEqual(alt.propose_cuts(self.problem, [],
                                              logged.append), [])
            with mock.patch.object(sign_split_search, "cut_pool",
                                   return_value=[]):
                self.assertIsNone(sign_split_search.try_sign_split(
                    self.problem, len(TIERS), logged.append, False))
        solve.assert_not_called()
        self.assertTrue(any("cần cvxpy" in m for m in logged), logged)

    def test_expired_clock_runs_no_sdp(self):
        with mock.patch.object(alt, "_solve") as solve:
            time_budget.start(1e-6)
            time.sleep(0.01)
            self.assertEqual(alt.propose_cuts(self.problem, [], QUIET), [])
            self.assertIsNone(sign_split_search._alternation_tier(
                self.problem, [], time.monotonic(), len(TIERS), QUIET, False))
            time_budget.start(None)
            self.assertIsNone(sign_split_search._alternation_tier(
                self.problem, [], time.monotonic() + 0.5, len(TIERS), QUIET,
                False))
        solve.assert_not_called()

    def test_problem_with_hypotheses_is_left_to_the_pool(self):
        problem = build_problem("x y", "x >= 0", "x^2 + y^2")
        self.assertIsNotNone(alt.unavailable(problem))
        with mock.patch.object(alt, "_solve") as solve:
            self.assertEqual(alt.propose_cuts(problem, [], QUIET), [])
        solve.assert_not_called()

    def test_flag_off_imports_nothing(self):
        code = ("import sys\nfrom szl.problem_parser import build_problem\n"
                "from szl.strategies import solve\n"
                "solve(build_problem('x', '', 'x^2'), log=lambda *_: None)\n"
                "print('szl.sign_split_alternation' in sys.modules)")
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                             stdin=subprocess.DEVNULL, capture_output=True,
                             text=True)
        self.assertEqual(out.stdout.strip(), "False", out.stderr)


class EmptyPool(unittest.TestCase):
    def test_motzkin_proved_from_a_proposed_cut(self):
        logged = []
        problem, res, proposed = route_without_pool(MOTZKIN, logged.append)
        assert_verified(self, problem, res)
        self.assertEqual(len(proposed), 1)
        self.assertTrue(proposed[0])
        assert_exact_cuts(self, proposed[0], problem.gens)
        tried = [m for m in logged if m.startswith("Chia dấu theo C = ")]
        first = sp.sstr(proposed[0][0]).replace("**", "^")
        self.assertTrue(tried[0].startswith(f"Chia dấu theo C = {first} ("),
                        tried)

    @unittest.skipUnless(SLOW, "~25 s: SOS_SLOW_TESTS=1")
    def test_motzkin_form_proved_from_a_proposed_cut(self):
        problem, res, proposed = route_without_pool(MOTZKIN_FORM)
        assert_verified(self, problem, res)
        assert_exact_cuts(self, proposed[0], problem.gens)

    @unittest.skipUnless(SLOW, "~20 s: SOS_SLOW_TESTS=1")
    def test_proposals_from_pool_seeds_leave_the_pool_out(self):
        time_budget.start(None)
        problem = build_problem(*MOTZKIN_FORM)
        pool = cut_pool(problem)
        cuts = alt.propose_cuts(problem, pool, QUIET)
        self.assertTrue(cuts)
        assert_exact_cuts(self, cuts, problem.gens, pool)


class Stengle(unittest.TestCase):
    @unittest.skipUnless(SLOW, "the whole route, ~120 s: SOS_SLOW_TESTS=1")
    def test_stengle_1_gets_the_alternation_tier(self):
        """The alternation runs after the pool and its float bound reaches
        0 at C = a*c, but neither a*c nor the proposed cuts get both cases
        proved exactly in the time; only a verified proof may come back."""
        logged = []
        time_budget.start(None)
        problem = build_problem(*STENGLE_1)
        res = sign_split_search.try_sign_split(problem, len(TIERS),
                                               logged.append, False)
        self.assertTrue(any("Đề xuất C bằng SDP xen kẽ" in m for m in logged))
        if res is not None:
            assert_verified(self, problem, res)


if __name__ == "__main__":
    unittest.main()
