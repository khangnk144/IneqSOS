"""Certificate shape rules (polynomial parts, no repeated weight printed as a
fraction inside a square) and guards on the newer proof routes."""
import unittest

import sympy as sp

from szl import time_budget
from szl.bernstein_interval import try_bernstein
from szl.certificate import Certificate, verify
from szl.problem_parser import build_problem
from szl.strategies import solve

QUIET = dict(log=lambda *_: None, time_limit=30)


class CertificateShape(unittest.TestCase):
    def test_rational_equality_cofactor_is_rejected(self):
        # x*y - 1 is false at the origin; R = F/h would cancel to a fake identity
        problem = build_problem("x,y", "y=x^3", "x*y-1")
        h = problem.eqs[0]
        cert = Certificate([], [(h, problem.target / h)])
        ok, msg = verify(cert, problem)
        self.assertFalse(ok)
        self.assertIn("đa thức", msg)

    def test_repeated_weight_is_moved_into_the_square(self):
        problem = build_problem("x,y", "x>=1/3, y>=1/2",
                                "(x-1/3)^2*(y-1/2)^2+(x-1/3)*(y-1/2)")
        res = solve(problem, nice=True, **QUIET)
        self.assertEqual(res.status, "PROVED")
        for t in res.certificate.terms:
            origs = [sp.expand(o) for _, o, _ in t.weights]
            self.assertEqual(len(origs), len(set(origs)))
        self.assertTrue(verify(res.certificate, problem)[0])


class RouteGuards(unittest.TestCase):
    def test_bernstein_respects_nice_mode(self):
        problem = build_problem("x", "x>=0, x<=7", "x^3-7*x^2+15*x+1/7")
        time_budget.start(30)
        self.assertIsNone(try_bernstein(problem, 4, lambda *_: None, nice=True))
        res = try_bernstein(problem, 4, lambda *_: None, nice=False)
        self.assertEqual(res.status, "PROVED")

    def test_trivial_equality_does_not_hide_a_counterexample(self):
        res = solve(build_problem("x", "x-x=0", "x"), **QUIET)
        self.assertEqual(res.status, "DISPROVED")
        self.assertLess(res.counterexample[0], 0)

    def test_sum_constraint_keeps_the_homogenised_proof(self):
        # eliminating a = 3-b-c first would lose the a+b+c denominator form
        problem = build_problem("a,b,c", "a>=0,b>=0,c>=0,a+b+c=3",
                                "4-a^2*b-b^2*c-c^2*a-a*b*c")
        res = solve(problem, **QUIET)
        self.assertEqual(res.status, "PROVED")
        self.assertNotIn("khử", res.certificate.formulation)


if __name__ == "__main__":
    unittest.main()
