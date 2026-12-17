"""Radical constants (sqrt(21), 2^(1/3)) are solved as new variables and the
certificate is mapped back and re-verified on the original problem."""
import unittest

import sympy as sp

from szl import time_budget
from szl.certificate import verify
from szl.problem_parser import build_problem
from szl.radical_variables import as_variables, has_radicals
from szl.strategies import _via_radical_variables


class RadicalConstants(unittest.TestCase):

    def test_augmented_problem_is_rational(self):
        problem = build_problem("x", "x>=0", "x^3-6*x+4*sqrt(2)+cbrt(3)*x")
        self.assertTrue(has_radicals(problem))
        aug, back = as_variables(problem)
        self.assertEqual(set(back.values()),
                         {sp.sqrt(2), sp.Integer(3) ** sp.Rational(1, 3)})
        self.assertFalse(has_radicals(aug))
        s = {v: k for k, v in back.items()}[sp.sqrt(2)]
        self.assertIn(s**2 - 2, aug.eqs)

    def test_certificate_mapped_back_and_verified(self):
        time_budget.start(None)    # solve() normally resets the clock
        problem = build_problem("x", "x>=0", "x^3-6*x+4*sqrt(2)")
        res = _via_radical_variables(problem, 4, lambda *a: None, False)
        self.assertIsNotNone(res)
        self.assertEqual(res.status, "PROVED")
        ok, msg = verify(res.certificate, problem)
        self.assertTrue(ok, msg)
        names = {str(g) for t in res.certificate.terms
                 for g in sp.sympify(t.q).free_symbols}
        self.assertEqual(names, {"x"})


if __name__ == "__main__":
    unittest.main()
