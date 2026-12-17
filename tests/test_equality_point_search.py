"""Equality points beyond the rational grid: irrational ones (numeric) and
rational points on a quadratic equality (lines through a known point)."""
import unittest

import sympy as sp

from szl import sparse_poly as sp_
from szl.certificate import verify
from szl.numeric_equality_points import numeric_zeros
from szl.zero_search import find_zero_points, sample_points
from tests.test_end_to_end import run


class IrrationalEqualityPoints(unittest.TestCase):
    def test_vasc_irrational_zeros_found(self):
        a, b, c = gens = sp.symbols("a b c")
        P = sp_.from_sympy((a**2 + b**2 + c**2)**2
                           - 3 * (a**3 * b + b**3 * c + c**3 * a), gens)
        exact, _ = find_zero_points(gens, P, [], [], True)
        approx = numeric_zeros(gens, P, [], [], True, exact)
        self.assertTrue(approx)
        for p in approx:     # genuinely zero, and not one of the rays a=b=c
            self.assertLess(abs(float(sp_.evaluate(P, p))), 1e-9)
            self.assertGreater(max(p) - min(p), 0.1)

    def test_no_fake_points_when_all_zeros_are_rational(self):
        x, y, z = gens = sp.symbols("x y z")
        P = sp_.from_sympy(x**4 * y**2 + x**2 * y**4 + z**6
                           - 3 * x**2 * y**2 * z**2, gens)
        exact, _ = find_zero_points(gens, P, [], [], True)
        self.assertEqual(numeric_zeros(gens, P, [], [], True, exact), [])


class QuadricEqualities(unittest.TestCase):
    def test_points_lie_exactly_on_the_sphere(self):
        a, b, c = sp.symbols("a b c", real=True)
        pts = sample_points([a, b, c], [a**2 + b**2 + c**2 - 3])
        self.assertGreater(len(pts), 1000)
        self.assertTrue(all(x * x + y * y + z * z == 3 for x, y, z in pts))

    def test_counterexample_on_sphere(self):
        _, res = run("a,b,c", "a^2+b^2+c^2=3", "a+b+c-2")
        self.assertEqual(res.status, "DISPROVED")
        x, y, z = res.counterexample
        self.assertEqual(x * x + y * y + z * z, 3)

    def test_equality_of_higher_degree_than_target(self):
        problem, res = run("a,b,c", "a^2+b^2+c^2=3", "3-a-b-c")
        self.assertEqual(res.status, "PROVED", res.message)
        self.assertTrue(res.certificate.den.is_number)
        self.assertTrue(verify(res.certificate, problem)[0])


if __name__ == "__main__":
    unittest.main()
