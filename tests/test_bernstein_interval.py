"""Bernstein-basis route: exact certificates for one-variable interval problems."""
import unittest

import sympy as sp

from szl import time_budget
from szl.bernstein_interval import try_bernstein
from szl.certificate import verify
from szl.problem_parser import build_problem

R = sp.Rational
quiet = lambda *_: None


def attempt(vars_, cond, expr):
    time_budget.start(60)
    problem = build_problem(vars_, cond, expr)
    return problem, try_bernstein(problem, 2, quiet)


class BernsteinInterval(unittest.TestCase):
    def test_cubic_needs_degree_seven(self):
        problem, res = attempt("x", "x>=0, x<=1", "3/10 - x + x^2 - x^3/10 >= 0")
        self.assertEqual(res.status, "PROVED")
        cert = res.certificate
        self.assertEqual(cert.formulation, "Bernstein bậc 7")
        self.assertEqual([t.coef for t in cert.terms],
                         [R(3, 10), R(11, 10), R(13, 10), R(2, 5), R(1, 10),
                          R(7, 10), R(7, 10), R(1, 5)])
        ok, msg = verify(cert, problem)
        self.assertTrue(ok, msg)

    def test_scaled_interval_degree_two(self):
        problem, res = attempt("x", "x>=2, x<=5", "(x-2)*(7-x) >= 0")
        self.assertEqual(res.status, "PROVED")
        cert = res.certificate
        self.assertEqual(cert.formulation, "Bernstein bậc 2")
        x = problem.gens[0]
        # (5/3)(x-2)(5-x) + (2/3)(x-2)^2 ; the (x-2)(5-x) term has weights g1*g2
        self.assertEqual(sorted(t.coef for t in cert.terms),
                         [R(2, 3), R(5, 3)])
        total = sum(t.coef * sp.Mul(*[p for p, _, _ in t.weights]) * t.q**2
                    for t in cert.terms)
        self.assertEqual(sp.expand(total - (x - 2) * (7 - x)), 0)
        self.assertTrue(verify(cert, problem)[0])

    def test_scaled_hypotheses_and_rational_target(self):
        problem, res = attempt("x", "2*x-1>=0, 3-3*x>=0", "(x-1/2)*(1-x)/(x+1) >= 0")
        self.assertEqual(res.status, "PROVED")
        self.assertTrue(verify(res.certificate, problem)[0])

    def test_missing_upper_bound(self):
        self.assertIsNone(attempt("x", "x>=0", "x >= 0")[1])

    def test_false_statement_never_proved(self):
        self.assertIsNone(attempt("x", "x>=0, x<=1", "x - 10 >= 0")[1])

    def test_two_variables(self):
        self.assertIsNone(attempt("x,y", "x>=0, x<=1", "x*(1-x) + y^2 >= 0")[1])


if __name__ == "__main__":
    unittest.main()
