"""try_artin: finds SOS quotients M*F = S for global polynomials (fixed
Reznick denominators and free ones), returns only quotients the exact
checker accepts, stays inside the time budget, and declines everything
that is not a global polynomial problem."""
import os
import unittest
from unittest import mock

import sympy as sp

from szl import artin_gram_system, artin_search, strategies, time_budget
from szl.artin_certificate import (quotient_is_nice, sos_value,
                                   verify_global_quotient)
from szl.problem_parser import build_problem
from szl.sdp_float_solve import cp
from szl.solve_result import proof_kind

QUIET = lambda *_: None
SLOW = os.environ.get("SOS_SLOW_TESTS") == "1"
PERTURBED_MOTZKIN = ("x,y,z", "(1+2^-20)*(z^6+x^4*y^2+x^2*y^4)"
                              " - 3*x^2*y^2*z^2")
MOTZKIN = ("x,y,z", "z^6+x^4*y^2+x^2*y^4 - 3*x^2*y^2*z^2")
# Delzell's form at d = 1: every default route fails on it (UNKNOWN after
# ~3 min), and no (1 + a^2 + b^2 + c^2)^D with D <= 2 works either
DELZELL_SLICE = ("a,b,c", "a^4*b^2 + b^4*c^2 + a^2*c^4 - 3*a^2*b^2*c^2"
                          " + c^8")


def _problem(case, hyps=""):
    return build_problem(case[0], hyps, case[1])


@unittest.skipIf(cp is None, "cvxpy not installed")
class FoundQuotients(unittest.TestCase):
    def _proved(self, case, nice=False):
        problem = _problem(case)
        res = artin_search.try_artin(problem, 4, QUIET, nice)
        self.assertIsNotNone(res)
        self.assertEqual(res.status, "PROVED")
        self.assertIsNone(res.certificate)
        self.assertEqual(res.branches, [])
        ok, msg = verify_global_quotient(res.proof, problem)
        self.assertTrue(ok, msg)
        self.assertEqual(res.message, msg)
        return res.proof, problem.gens

    def test_sos_polynomial_needs_no_denominator(self):
        proof, _ = self._proved(("x,y", "x^2 - x*y + y^2 + 1"))
        self.assertEqual(sos_value(proof.den), 1)

    def test_perturbed_motzkin_with_reznick_denominator(self):
        # not SOS itself; (x^2 + y^2 + z^2) F is, with a margin of ~2^-20
        proof, (x, y, z) = self._proved(PERTURBED_MOTZKIN)
        self.assertEqual(sos_value(proof.den), x**2 + y**2 + z**2)

    def test_motzkin_with_real_zeros(self):
        # zeros at |x| = |y| = |z|: no interior Gram, the numerator basis
        # is cut down by the zeros and the Gram rounded exactly
        proof, (x, y, z) = self._proved(MOTZKIN)
        self.assertEqual(sos_value(proof.den), x**2 + y**2 + z**2)

    def test_free_denominator(self):
        with mock.patch.object(artin_search, "_reznick_denominators",
                               return_value=None) as reznick:
            proof, (x, y, z) = self._proved(MOTZKIN)
        reznick.assert_called_once()
        M = sp.Poly(sos_value(proof.den), x, y, z)
        self.assertEqual(M.total_degree(), 2)

    def test_free_denominator_where_reznick_fails(self):
        proof, (a, b, c) = self._proved(DELZELL_SLICE)
        self.assertEqual(sos_value(proof.den), a**2 + b**2 + c**2)

    @unittest.skipUnless(SLOW, "every default route runs first (~3 min): "
                               "SOS_SLOW_TESTS=1")
    def test_solve_reaches_the_route_after_default_routes_fail(self):
        problem = _problem(DELZELL_SLICE)
        res = strategies.solve(problem, log=QUIET, artin=True)
        self.assertEqual((res.status, proof_kind(res)),
                         ("PROVED", "artin_quotient"))
        self.assertTrue(verify_global_quotient(res.proof, problem)[0])

    def test_nice_mode_returns_only_nice_quotients(self):
        proof, gens = self._proved(MOTZKIN, nice=True)
        self.assertTrue(quotient_is_nice(proof, gens))
        with mock.patch.object(artin_search, "quotient_is_nice",
                               return_value=False):
            self.assertIsNone(artin_search.try_artin(_problem(MOTZKIN), 4,
                                                     QUIET, True))


class Declined(unittest.TestCase):
    def test_not_a_global_polynomial_problem(self):
        for case, hyps in ((("x,y", "x^2 + y^2"), "x >= 0"),
                           (("x,y", "x^2 + y^2"), "x*y = 1"),
                           (("x", "1/(x^2 + 1)"), ""),
                           (("x", "x^3"), ""),         # odd degree
                           (("x", "x^2 - 1"), "")):    # negative at x = 0
            with mock.patch.object(artin_gram_system, "joint_point") as joint, \
                    mock.patch.object(artin_gram_system,
                                      "numerator_point") as num:
                res = artin_search.try_artin(_problem(case, hyps), 4, QUIET,
                                             False)
            self.assertIsNone(res, case)
            joint.assert_not_called()
            num.assert_not_called()

    def test_without_cvxpy(self):
        lines = []
        with mock.patch.object(artin_gram_system, "cp", None):
            res = artin_search.try_artin(_problem(MOTZKIN), 4, lines.append,
                                         False)
        self.assertIsNone(res)
        self.assertTrue(any("cvxpy" in s for s in lines))


class Budget(unittest.TestCase):
    def tearDown(self):
        time_budget.start(None)

    def _deadline_inside(self, limit):
        """Seconds left as seen by the search, and after the route."""
        seen = []
        time_budget.start(limit)
        with mock.patch.object(artin_search, "_search",
                               side_effect=lambda *a: seen.append(
                                   time_budget.remaining())):
            artin_search.try_artin(_problem(MOTZKIN), 4, QUIET, False)
        return seen[0], time_budget.remaining()

    @unittest.skipIf(cp is None, "cvxpy not installed")
    def test_own_cap_without_a_limit_then_restored(self):
        inside, after = self._deadline_inside(None)
        self.assertAlmostEqual(inside, artin_search.ROUTE_SECONDS, delta=1)
        self.assertIsNone(after)

    @unittest.skipIf(cp is None, "cvxpy not installed")
    def test_outer_limit_never_extended(self):
        inside, after = self._deadline_inside(5)
        self.assertLessEqual(inside, 5)
        self.assertLessEqual(after, 5)

    def test_expired_clock_stops_before_any_sdp(self):
        time_budget.start(10)
        late = time_budget.time.monotonic() + 1000
        with mock.patch.object(time_budget.time, "monotonic",
                               return_value=late), \
                mock.patch.object(artin_gram_system,
                                  "numerator_point") as num:
            self.assertIsNone(artin_search.try_artin(
                _problem(PERTURBED_MOTZKIN), 4, QUIET, False))
        num.assert_not_called()

    @unittest.skipIf(cp is None, "cvxpy not installed")
    def test_clock_running_out_between_rungs(self):
        time_budget.start(10)
        late = time_budget.time.monotonic() + 1000
        clock = mock.patch.object(time_budget.time, "monotonic",
                                  return_value=late)

        def first_rung_uses_all_time(*_):
            clock.start()
            return None
        try:
            with mock.patch.object(artin_search, "_with_denominator",
                                   side_effect=first_rung_uses_all_time) \
                    as rung:
                self.assertIsNone(artin_search.try_artin(
                    _problem(PERTURBED_MOTZKIN), 4, QUIET, False))
        finally:
            clock.stop()
        self.assertEqual(rung.call_count, 1)


if __name__ == "__main__":
    unittest.main()
