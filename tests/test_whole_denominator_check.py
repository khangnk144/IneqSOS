"""The verifier accepts a denominator that is positive as a whole even when
sympy factors it into pieces that the syntactic positivity test rejects."""
import unittest

import sympy as sp

from szl.certificate import Certificate, Term, verify
from szl.problem_parser import build_problem

R = sp.Rational


def term(coef, weight_polys, q):
    return Term(sp.sympify(coef), [(g, g, str(g)) for g in weight_polys], q)


class WholeDenominator(unittest.TestCase):
    def test_factorable_positive_denominator_is_accepted(self):
        # M = (x + 1)(x^2 - x + y^3 + 1): the second factor has a negative
        # coefficient, but M itself has positive coefficients and x, y >= 0
        problem = build_problem("x,y", "x>=0, y>=0", "1")
        x, y = problem.gens
        den = 1 + x**3 + y**3 + x * y**3
        self.assertNotEqual(sp.factor_list(den)[1][0][0], sp.expand(den))
        cert = Certificate([term(1, [], sp.Integer(1)), term(1, [x], x),
                            term(1, [y], y), term(1, [x, y], y)], den=den)
        ok, msg = verify(cert, problem)
        self.assertTrue(ok, msg)

    def test_unprovable_denominator_still_rejected(self):
        # x^3 - x + 1 > 0 for x >= 0, but no syntactic test shows it, whole
        # or factored: the exact identity holds and the den check must fail
        problem = build_problem("x", "x>=0", "1")
        x, = problem.gens
        cert = Certificate([term(1, [x], x - 1), term(2, [], x - R(1, 2)),
                            term(R(1, 2), [], sp.Integer(1))],
                           den=x**3 - x + 1)
        ok, msg = verify(cert, problem)
        self.assertFalse(ok)
        self.assertIn("mẫu dương", msg)


if __name__ == "__main__":
    unittest.main()
