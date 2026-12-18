"""Exact replay of hand-built reference certificates through the independent
verifier, mutation rejection, and end-to-end solve on the same fixtures."""
import unittest

import sympy as sp

from szl.certificate import Certificate, Term, verify
from szl.problem_parser import build_problem
from szl.strategies import solve

QUIET = dict(log=lambda *_: None, time_limit=25)
R = sp.Rational


def term(coef, weight_polys, q):
    """weight_polys: hypotheses g used as weights (identity uses g itself)."""
    return Term(sp.Integer(coef) if not isinstance(coef, sp.Basic) else coef,
                [(g, g, str(g)) for g in weight_polys], q)


class WeightedReplay(unittest.TestCase):
    TARGET = ("x^3*z^2+2*x^2*z^3-12*x*y^3*z+4*x*y^2*z^2-4*x*y*z^3+x*z^4"
              "+9*y^5")

    def setUp(self):
        self.problem = build_problem("x,y,z", "x>=0, y>=0", self.TARGET)
        self.x, self.y, self.z = self.problem.gens

    def cert(self, w1=None, w2=None, c2=1):
        x, y, z = self.x, self.y, self.z
        return Certificate([
            term(1, [x if w1 is None else w1], z * (x - 2 * y + z)),
            term(c2, [y if w2 is None else w2], 2 * x * z - 3 * y ** 2)])

    def test_reference_certificate_verifies(self):
        ok, msg = verify(self.cert(), self.problem)
        self.assertTrue(ok, msg)

    def test_weight_that_is_not_a_hypothesis_is_rejected(self):
        ok, _ = verify(self.cert(w1=self.z), self.problem)
        self.assertFalse(ok)

    def test_dropping_a_guard_invalidates_the_certificate(self):
        weaker = build_problem("x,y,z", "x>=0", self.TARGET)
        ok, _ = verify(self.cert(), weaker)
        self.assertFalse(ok)

    def test_changed_coefficient_is_rejected(self):
        ok, msg = verify(self.cert(c2=2), self.problem)
        self.assertFalse(ok)
        self.assertIn("Khai triển", msg)

    def test_solver_finds_a_two_term_certificate(self):
        res = solve(self.problem, **QUIET)
        self.assertEqual(res.status, "PROVED", res.message)
        self.assertEqual(len(res.certificate.terms), 2)
        self.assertTrue(verify(res.certificate, self.problem)[0])


class MultiplierReplay(unittest.TestCase):
    def setUp(self):
        self.problem = build_problem("x,z", "", "x^4+x^2+z^6-3*x^2*z^2")
        self.x, self.z = self.problem.gens

    def cert(self, den):
        x, z = self.x, self.z
        return Certificate([
            term(1, [], x * (x ** 2 + 1 - 2 * z ** 2)),
            term(1, [], z * (x ** 2 - z ** 2)),
            term(1, [], x * z * (1 - z ** 2))], den=den)

    def test_reference_certificate_verifies(self):
        ok, msg = verify(self.cert(1 + self.x ** 2), self.problem)
        self.assertTrue(ok, msg)

    def test_wrong_denominator_breaks_the_identity(self):
        ok, msg = verify(self.cert(1 + 2 * self.x ** 2), self.problem)
        self.assertFalse(ok)
        self.assertIn("Khai triển", msg)

    def test_denominator_vanishing_off_origin_is_rejected(self):
        # z^2 * x^2 = (x*z)^2 is an exact identity, but Den = x^2 vanishes on
        # the whole line x = 0 where F is defined, so the proof covers x != 0 only
        problem = build_problem("x,z", "", "z^2")
        x, z = problem.gens
        cert = Certificate([term(1, [], x * z)], den=x ** 2)
        ok, msg = verify(cert, problem)
        self.assertFalse(ok)
        self.assertIn("mẫu", msg)

    def test_motzkin_identity_with_den_x_squared_fails_the_identity(self):
        ok, msg = verify(self.cert(self.x ** 2), self.problem)
        self.assertFalse(ok)
        self.assertIn("Khai triển", msg)


class RationalTargetReplay(unittest.TestCase):
    """Iran 1996: 4*D*F is a weighted sum of squares."""
    TARGET = ("(a*b+b*c+c*a)*(1/(a+b)^2+1/(b+c)^2+1/(c+a)^2)-9/4")

    def setUp(self):
        self.problem = build_problem("a,b,c", "a>0,b>0,c>0", self.TARGET)

    def cert(self, k=11):
        a, b, c = self.problem.gens
        u, v, w = a * b * (a - b), b * c * (b - c), c * a * (c - a)
        den = (a + b) ** 2 * (b + c) ** 2 * (c + a) ** 2
        return Certificate([
            term(1, [a, b], (a - b) ** 2),
            term(1, [b, c], (b - c) ** 2 + 2 * a * (c - a)),
            term(1, [c, a], (c - a) ** 2 + 2 * b * (c - b)),
            term(R(k, 4), [], u + v + w),
            term(1, [], u - v - w)], den=den)

    def test_reference_certificate_verifies(self):
        ok, msg = verify(self.cert(), self.problem)
        self.assertTrue(ok, msg)

    def test_changed_coefficient_is_rejected(self):
        ok, msg = verify(self.cert(k=12), self.problem)
        self.assertFalse(ok)
        self.assertIn("Khai triển", msg)

    def test_solver_proves_it(self):
        res = solve(self.problem, **QUIET)
        self.assertEqual(res.status, "PROVED", res.message)
        self.assertTrue(verify(res.certificate, self.problem)[0])


class CountAndPolishFixtures(unittest.TestCase):
    def test_four_variable_identity_has_three_terms(self):
        problem = build_problem("a,b,c,d", "",
                                "4*(a^2+b^2+c^2+d^2)-(a+b+c+d)^2")
        for nice in (False, True):
            with self.subTest(nice=nice):
                res = solve(problem, nice=nice, **QUIET)
                self.assertEqual(res.status, "PROVED", res.message)
                self.assertEqual(len(res.certificate.terms), 3)

    def test_polished_roots_have_integer_coefficients(self):
        problem = build_problem("x,y", "", "10001*x^2+2*x*y+y^2")
        res = solve(problem, nice=True, **QUIET)
        self.assertEqual(res.status, "PROVED", res.message)
        for t in res.certificate.terms:
            q = sp.expand(t.q)
            self.assertTrue(all(c.is_Integer
                                for c in sp.Poly(q, *problem.gens).coeffs()), q)


if __name__ == "__main__":
    unittest.main()
