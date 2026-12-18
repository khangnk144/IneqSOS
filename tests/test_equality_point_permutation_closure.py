"""complete_permutations: coordinate-permutation images of approximate
equality points are added only when they are zeros themselves."""
import unittest

import sympy as sp

from szl import sparse_poly as sp_
from szl.numeric_equality_points import complete_permutations

R = (3 - 5 ** 0.5) / 2          # irrational: a root of t^2 - 3t + 1
FULL_S3 = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]


class PermutationClosure(unittest.TestCase):
    def setUp(self):
        self.gens = x, y, z = sp.symbols("x y z")
        self.ws = [sp_.from_sympy(g, self.gens) for g in self.gens]
        # Q >= 0 vanishes on the ray (1, R, R); its x<->y image Q2 on (R, 1, R).
        # Neither vanishes at the third permutation (R, R, 1).
        self.Q = (x**2 - 3*x*y + y**2)**2 + x**2 * (y - z)**2
        self.Q2 = self.Q.subs({x: y, y: x}, simultaneous=True)

    def complete(self, expr, points, group=()):
        P = sp_.from_sympy(sp.expand(expr), self.gens)
        return complete_permutations(self.gens, P, self.ws, [], True, [],
                                     points, group)

    def test_image_that_is_a_zero_is_added(self):
        out = self.complete(self.Q * self.Q2, [(1.0, R, R)])
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0], (1.0, R, R))
        for a, b in zip(out[1], (R, 1.0, R)):
            self.assertAlmostEqual(a, b, places=12)

    def test_image_that_is_not_a_zero_is_not_added(self):
        self.assertEqual(self.complete(self.Q, [(1.0, R, R)]), [(1.0, R, R)])

    def test_image_outside_the_domain_is_not_added(self):
        x, y, z = self.gens
        P = sp_.from_sympy(sp.expand(self.Q * self.Q2), self.gens)
        ws = [sp_.from_sympy(x - y, self.gens)]     # (R, 1, R) has x < y
        out = complete_permutations(self.gens, P, ws, [], True, [],
                                    [(1.0, R, R)])
        self.assertEqual(out, [(1.0, R, R)])

    def test_full_symmetric_group_closed_the_orbit_already(self):
        out = self.complete(self.Q * self.Q2, [(1.0, R, R)], FULL_S3)
        self.assertEqual(out, [(1.0, R, R)])

    def test_too_many_variables_is_skipped(self):
        gens = sp.symbols("a b c d e f")
        P = sp_.from_sympy(sp.expand(sum((g - gens[0])**2 for g in gens)),
                           gens)
        self.assertEqual(complete_permutations(
            gens, P, [], [], True, [], [(1.0,) * 6]), [(1.0,) * 6])


if __name__ == "__main__":
    unittest.main()
