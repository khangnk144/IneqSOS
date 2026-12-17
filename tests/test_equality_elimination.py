"""Equality elimination: substitute y = b/a from an equality linear in y,
solve the reduced problem, lift the certificate back and re-verify it."""
import unittest

import sympy as sp

from szl import time_budget
from szl.certificate import verify
from szl.equality_elimination import try_equality_elimination
from szl.problem_parser import build_problem
from szl.strategies import solve, try_multipliers

QUIET = lambda *_: None    # noqa: E731


def solved(vars_, cond, expr):
    problem = build_problem(vars_, cond, expr)
    return problem, solve(problem, log=QUIET, time_limit=60)


def eliminated(vars_, cond, expr, monic=True):
    """Run the elimination route alone, so the test exercises the lift."""
    problem = build_problem(vars_, cond, expr)
    time_budget.start(60)
    return problem, try_equality_elimination(problem, 4, QUIET, False,
                                             try_multipliers, monic)


class EqualityEliminationTests(unittest.TestCase):
    def assertVerified(self, problem, res):
        self.assertIsNotNone(res)
        self.assertEqual(res.status, "PROVED", res.message)
        ok, msg = verify(res.certificate, problem)
        self.assertTrue(ok, msg)
        return res.certificate

    def test_monic_cubic_substitution(self):
        # x*y = (x^2)^2 + x*(y - x^3)
        problem, res = solved("x,y", "y=x^3", "x*y")
        cert = self.assertVerified(problem, res)
        self.assertIn(problem.eqs[0], [sp.expand(h) for h, _ in cert.eq_parts])

    def test_non_monic_reciprocal(self):
        # x = y*x^2 - x*(x*y - 1): a = x is nonzero because x*y = 1
        problem, res = solved("x,y", "x*y=1, y>=0", "x")
        cert = self.assertVerified(problem, res)
        self.assertTrue(any(w[0] == problem.ineqs[0].poly
                            for t in cert.terms for w in t.weights))

    def test_monic_with_weight_on_eliminated_variable(self):
        # x + 1 = y - (y - x - 1): the weight y must survive the lift
        problem, res = eliminated("x,y", "y=x+1, y>=0", "x+1")
        cert = self.assertVerified(problem, res)
        y = problem.gens[1]
        self.assertTrue(any(w[0] == y for t in cert.terms for w in t.weights))
        self.assertEqual(solved("x,y", "y=x+1, y>=0", "x+1")[1].status,
                         "PROVED")

    def test_non_monic_target_depends_on_eliminated_variable(self):
        # x + y - 2 = y*(x*y - x)^2 + R*(x*y - 1) on x*y = 1, y >= 0
        self.assertVerified(*eliminated("x,y", "x*y=1, y>=0", "x+y-2",
                                       monic=False))

    def test_rational_target_lifts_with_squared_denominator(self):
        self.assertVerified(*eliminated("x,y", "y=x^2+1", "1/y"))

    def test_false_claim_is_not_proved(self):
        problem, res = solved("x,y", "y=x^3", "x*y - 1")
        self.assertNotEqual(res.status, "PROVED")
        self.assertIsNone(eliminated("x,y", "y=x^3", "x*y - 1")[1])

    def test_empty_domain_after_substitution_claims_nothing(self):
        self.assertIsNone(eliminated("x,y", "y=x^3, y-x^3-1>=0", "x")[1])

    def test_route_skipped_without_equalities(self):
        self.assertIsNone(eliminated("x,y", "y>=0", "x*y")[1])


if __name__ == "__main__":
    unittest.main()
