"""Output modes: Maple-ready text and the nice (small numbers) mode."""
import unittest

import sympy as sp

from szl.certificate import verify
from szl.maple_export import maple_text
from szl.nice_solution import _nice_number, is_nice
from tests.test_end_to_end import run


class MapleExport(unittest.TestCase):
    """The pasted Maple text must itself be a valid identity F - G = 0."""

    def check(self, vars_, cond, expr):
        problem, res = run(vars_, cond, expr)
        self.assertEqual(res.status, "PROVED", res.message)
        lines = maple_text(res.certificate, problem).replace("^", "**")
        F, G = [sp.sympify(l.split(":=")[1].rstrip(";"),
                           locals={g.name: g for g in problem.gens})
                for l in lines.splitlines()[:2]]
        self.assertEqual(sp.simplify(F - G), 0)

    def test_fraction(self):
        self.check("a,b,c", "a>0,b>0,c>0", "a/(b+c)+b/(c+a)+c/(a+b) >= 3/2")

    def test_sqrt_with_equality(self):
        self.check("a,b", "a+b==1", "a*b*(a^4+b^4) <= (5*sqrt(10)-14)/27")


class NiceMode(unittest.TestCase):
    def assertNiceProof(self, vars_, cond, expr):
        problem, res = run(vars_, cond, expr, nice=True)
        self.assertEqual(res.status, "PROVED", res.message)
        self.assertTrue(verify(res.certificate, problem)[0])
        self.assertTrue(is_nice(res.certificate, problem.gens))
        return res

    def test_cubic_with_multiplier_is_nice(self):
        self.assertNiceProof("a,b,c", "a>=0,b>=0,c>=0",
                             "4*(a+b+c)^3 - 27*(a^2*b+b^2*c+c^2*a+a*b*c)")

    def test_simple_radicals_count_as_nice(self):
        res = self.assertNiceProof("a,b", "a+b==1",
                                   "a*b*(a^4+b^4) <= (5*sqrt(10)-14)/27")
        self.assertTrue(any(t.coef.has(sp.sqrt(10))
                            for t in res.certificate.terms))

    def test_time_limit_stops_with_unknown(self):
        _, res = run("a,b,c", "a>=0,b>=0,c>=0,a*b*c=1",
                     "a^2+b^2+c^2+18*(a*b+b*c+c*a)-18*(a+b+c)-3",
                     nice=True, time_limit=0.01)
        self.assertEqual(res.status, "UNKNOWN")
        self.assertIn("Hết thời gian", res.message)

    def test_huge_fractions_are_not_nice(self):
        self.assertFalse(_nice_number(sp.Rational(10**40 + 1, 3 * 10**39)))


if __name__ == "__main__":
    unittest.main()
