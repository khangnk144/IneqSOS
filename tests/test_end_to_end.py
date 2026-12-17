"""End-to-end: parse -> search -> independently verified certificate."""
import unittest

import sympy as sp

from szl.certificate import Certificate, Term, verify
from szl.problem_parser import build_problem
from szl.strategies import solve

QUIET = dict(log=lambda *_: None)


def run(vars_, cond, expr, **kw):
    problem = build_problem(vars_, cond, expr)
    return problem, solve(problem, **QUIET, **kw)


class ProvedCases(unittest.TestCase):
    def assertProved(self, vars_, cond, expr):
        problem, res = run(vars_, cond, expr)
        self.assertEqual(res.status, "PROVED", res.message)
        ok, msg = verify(res.certificate, problem)
        self.assertTrue(ok, msg)
        return res

    def test_user_example_vasc(self):
        self.assertProved("a,b,c", "", "(a^2+b^2+c^2)^2 - 3*(a^3*b+b^3*c+c^3*a)")

    def test_equality_constraint_homogenised(self):
        res = self.assertProved("a,b,c", "a>=0,b>=0,c>=0,a+b+c==1",
                                "a*b+b*c+c*a <= 1/3")
        self.assertTrue(res.certificate.eq_parts)

    def test_inequality_constraint_as_weight(self):
        self.assertProved("a,b,c", "a+b+c>=3", "a^2+b^2+c^2 >= 3")

    def test_paper_quartic_page_183(self):
        self.assertProved("x,y,z", "", "(x-y)^4+(y-z)^4+(z-x)^4+9/2*y*z*(y-z)^2")

    def test_cyclic_cubic_nonneg_vars(self):
        self.assertProved("a,b,c", "a>=0,b>=0,c>=0", "a^3+b^3+c^3-a^2*b-b^2*c-c^2*a")

    def test_rational_nesbitt(self):
        self.assertProved("a,b,c", "a>0,b>0,c>0", "a/(b+c)+b/(c+a)+c/(a+b) >= 3/2")

    def test_factor_with_constraint_example_2(self):
        self.assertProved("a,b", "a>0,b>0,a*b>=1", "1/(1+a^2)+1/(1+b^2)-2/(1+a*b)")

    def test_factor_recursive_example_7(self):
        self.assertProved("a,b,c", "a+b+c>=0",
                          "a^3*b^2+b^3*c^2+c^3*a^2+a^2*b^3+b^2*c^3+c^2*a^3"
                          "-(a^3*b*c+b^3*c*a+c^3*a*b)-(a^2*b^2*c+b^2*c^2*a+c^2*a^2*b)")

    def test_sqrt_coefficients_example_5(self):
        res = self.assertProved("a,b", "a+b==1", "a*b*(a^4+b^4) <= (5*sqrt(10)-14)/27")
        self.assertTrue(any(t.coef.has(sp.sqrt(10)) for t in res.certificate.terms))

    def test_chain_condition_and_le_form(self):
        self.assertProved("x", "0<=x<=1", "x*(1-x) >= 0")


class OtherVerdicts(unittest.TestCase):
    def test_counterexample(self):
        _, res = run("a,b", "", "a-b")
        self.assertEqual(res.status, "DISPROVED")

    def test_motzkin_only_via_multiplier(self):
        # Motzkin is not a polynomial SOS (spec section 26): the direct search
        # must fail, and only the multiplier strategy may prove it.
        problem, res = run("x,y", "", "x^4*y^2+x^2*y^4+1-3*x^2*y^2", max_tier=1)
        self.assertEqual(res.status, "PROVED", res.message)
        self.assertFalse(res.certificate.den.is_number)
        self.assertTrue(verify(res.certificate, problem)[0])

    def test_parser_rejects_unknown_symbol(self):
        with self.assertRaises(ValueError):
            build_problem("a,b", "", "a+k")


class InputDomain(unittest.TestCase):
    def test_strict_target_rejected(self):
        with self.assertRaises(ValueError):
            build_problem("x", "", "x^2 > 0")

    def test_complex_and_radicals_rejected(self):
        for expr in ("x^2 + 2*I*x - 1", "sqrt(x)^2", "x^2 + sqrt(-1)"):
            with self.assertRaises(ValueError):
                build_problem("x", "", expr)

    def test_rational_condition_rejected(self):
        with self.assertRaises(ValueError):
            build_problem("x,y", "1/x >= 0, x+y==1", "x")

    def test_cancelled_denominator_stays_excluded(self):
        problem, res = run("x", "", "x^2/x - 1")
        self.assertEqual(res.status, "DISPROVED")
        self.assertNotEqual(res.counterexample[0], 0)


class Multipliers(unittest.TestCase):
    def test_cubic_needs_multiplier(self):
        problem, res = run("a,b,c", "a>=0,b>=0,c>=0",
                           "4*(a+b+c)^3 - 27*(a^2*b+b^2*c+c^2*a+a*b*c)")
        self.assertEqual(res.status, "PROVED", res.message)
        self.assertFalse(res.certificate.den.is_number)
        self.assertTrue(verify(res.certificate, problem)[0])

    def test_homogeneous_motzkin_real_multiplier(self):
        problem, res = run("x,y,z", "", "x^4*y^2+x^2*y^4+z^6-3*x^2*y^2*z^2")
        self.assertEqual(res.status, "PROVED", res.message)
        self.assertTrue(verify(res.certificate, problem)[0])

    def test_fewest_squares_selection(self):
        problem, res = run("a,b,c", "a>0,b>0,c>0", "a*(b^2+c^2)+2*b*(c^2+a^2)"
                           "+c*(a^2+b^2)+2-4*b*(c+a)")
        self.assertEqual(res.status, "PROVED", res.message)
        self.assertLessEqual(len(res.certificate.terms), 10)
        self.assertTrue(verify(res.certificate, problem)[0])

    def test_homogenised_weights_printed_literally(self):
        problem, res = run("a,b", "a>=0, a<=1, a+b==1", "a*b")
        self.assertEqual(res.status, "PROVED", res.message)
        for t in res.certificate.terms:
            for used, orig, _ in t.weights:
                self.assertEqual(sp.expand(used - orig), 0)


class CheckerRejects(unittest.TestCase):
    """Spec section 22: the checker must refuse tampered certificates."""

    def setUp(self):
        self.problem = build_problem("x,y", "", "x^2+y^2")
        self.x, self.y = self.problem.gens

    def check(self, terms):
        return verify(Certificate(terms), self.problem)[0]

    def test_accepts_cancelling_cross_terms(self):
        x, y = self.x, self.y
        half = sp.Rational(1, 2)
        self.assertTrue(self.check([Term(half, [], x + y), Term(half, [], x - y)]))

    def test_rejects_negative_lambda(self):
        x, y = self.x, self.y
        self.assertFalse(self.check([Term(sp.Integer(2), [], x),
                                     Term(sp.Integer(-1), [], x),
                                     Term(sp.Integer(1), [], y)]))

    def test_rejects_residual(self):
        self.assertFalse(self.check([Term(sp.Integer(1), [], self.x)]))

    def test_rejects_weight_that_is_not_a_hypothesis(self):
        p = build_problem("x", "", "-x")
        x = p.gens[0]
        cert = Certificate([Term(sp.Integer(1), [(-x, -x, "-x>=0")], 1)])
        self.assertFalse(verify(cert, p)[0])

    def test_rejects_complex_q(self):
        p = build_problem("x", "", "-1")
        self.assertFalse(verify(Certificate([Term(sp.Integer(1), [], sp.I)]), p)[0])

    def test_rejects_negative_denominator(self):
        p = build_problem("x", "x>=0", "-x")
        x = p.gens[0]
        cert = Certificate([Term(sp.Integer(1), [(x, x, "x>=0")], 1)],
                           den=sp.Integer(-1))
        self.assertFalse(verify(cert, p)[0])


if __name__ == "__main__":
    unittest.main()
