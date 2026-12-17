"""Verifier hardening and domain edge cases (one-variable equalities, huge
coefficients, undefined points of a rational target)."""
import unittest

import sympy as sp

from szl import sparse_poly as sp_
from szl.certificate import Certificate, Term, verify
from szl.problem_parser import build_problem
from szl.strategies import solve

QUIET = dict(log=lambda *_: None, time_limit=20)


def run(vars_, cond, expr, **kw):
    problem = build_problem(vars_, cond, expr)
    return problem, solve(problem, **QUIET, **kw)



class VerifierRejectsInexactCertificates(unittest.TestCase):
    # problem generators are real symbols: certificates must be built from them
    def test_float_coefficient_in_q_is_rejected(self):
        # 4(x-1)^2 = (2.0*(x-1))^2 holds numerically, but a Float is never exact
        problem = build_problem("x", "", "4*(x-1)^2")
        x, = problem.gens
        cert = Certificate([Term(sp.Integer(1), [], sp.Float(2) * (x - 1))])
        ok, msg = verify(cert, problem)
        self.assertFalse(ok)
        self.assertIn("Float", msg)

    def test_float_in_lambda_is_rejected(self):
        problem = build_problem("x", "", "4*(x-1)^2")
        x, = problem.gens
        cert = Certificate([Term(sp.Float(4), [], x - 1)])
        self.assertFalse(verify(cert, problem)[0])

    def test_exact_version_of_the_same_certificate_is_accepted(self):
        problem = build_problem("x", "", "4*(x-1)^2")
        x, = problem.gens
        cert = Certificate([Term(sp.Integer(4), [], x - 1)])
        ok, msg = verify(cert, problem)
        self.assertTrue(ok, msg)

    def test_negative_value_at_origin_with_vanishing_denominator(self):
        # F = -1/10^40 with Den = x^2+y^2 vanishing only at the origin, where
        # the equalities x=0, y=0 leave the origin as the sole (defined) point
        problem = build_problem("x,y", "x=0,y=0", "-1/10^40")
        x, y = problem.gens
        F = problem.target
        cert = Certificate([], eq_parts=[(x, x * F), (y, y * F)],
                           den=x ** 2 + y ** 2)
        ok, msg = verify(cert, problem)
        self.assertFalse(ok)
        self.assertIn("F(gốc) < 0", msg)

    def test_origin_exception_accepts_den_x_on_nonnegative_x(self):
        problem = build_problem("x", "x>=0", "x")
        x, = problem.gens
        cert = Certificate([Term(sp.Integer(1), [], x)],
                           den=x)
        ok, msg = verify(cert, problem)
        self.assertTrue(ok, msg)

    def test_origin_exception_proved_end_to_end(self):
        problem, res = run("x", "x>=0", "x")
        self.assertEqual(res.status, "PROVED", res.message)
        self.assertTrue(verify(res.certificate, problem)[0])


class OneVariableEqualities(unittest.TestCase):
    def test_x_on_x_squared_eq_1_disproved_at_minus_one(self):
        _, res = run("x", "x^2=1", "x")
        self.assertEqual(res.status, "DISPROVED")
        self.assertEqual(res.counterexample, (-1,))

    def test_minus_x_on_x_squared_eq_1_disproved_at_one(self):
        _, res = run("x", "x^2=1", "-x")
        self.assertEqual(res.status, "DISPROVED")
        self.assertEqual(res.counterexample, (1,))

    def test_zero_variable_sparse_polynomial_is_a_constant_map(self):
        self.assertEqual(sp_.from_sympy(sp.Rational(3, 2), []),
                         {(): sp_.Fraction(3, 2)})
        self.assertEqual(sp_.from_sympy(sp.Integer(0), []), {})


class HugeCoefficients(unittest.TestCase):
    def test_float_prefilter_survives_coefficients_beyond_float_range(self):
        _, res = run("x", "", "10^400*(x^2-1)")
        self.assertEqual(res.status, "DISPROVED")
        self.assertEqual(res.counterexample, (0,))


class UndefinedPointsAreNotCounterexamples(unittest.TestCase):
    def test_removable_singularity_counterexample_is_not_x_equal_1(self):
        _, res = run("x", "", "(x^2-1)/(x-1)-2")
        self.assertEqual(res.status, "DISPROVED")
        self.assertNotEqual(res.counterexample[0], 1)

    def test_x_over_x_counterexample_is_not_zero(self):
        _, res = run("x", "", "x/x+x^2-2")
        self.assertEqual(res.status, "DISPROVED")
        self.assertNotEqual(res.counterexample[0], 0)

    def test_one_over_x_with_x_nonzero_has_negative_counterexample(self):
        _, res = run("x", "x!=0", "1/x")
        self.assertEqual(res.status, "DISPROVED")
        self.assertLess(res.counterexample[0], 0)


if __name__ == "__main__":
    unittest.main()
