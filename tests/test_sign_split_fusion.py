"""Fusing the two sign cases of a global polynomial into one SOS quotient
M*F = S, and the result always passing the global quotient check."""
import unittest

import sympy as sp

from szl.artin_certificate import sos_value, verify_global_quotient
from szl.disjunctive_certificate import SignSplit, fuse, verify_sign_split
from tests.test_sign_split_certificate import (MOTZKIN, glob, leaf,
                                               motzkin_split, term)

x, y, z = sp.symbols("x y z", real=True)


def fused(split, problem):
    ok, msg = verify_sign_split(split, problem)
    assert ok, msg
    quot = fuse(split, problem)
    assert quot is not None
    ok, msg = verify_global_quotient(quot, problem)
    assert ok, msg
    M, S = sos_value(quot.den), sos_value(quot.num)
    assert sp.expand(M * problem.target - S) == 0
    return quot, M


class Fusion(unittest.TestCase):
    def test_constant_example(self):
        # x^2 + y^2 = (x-y)^2 + C = (x+y)^2 - C with C = 2xy
        C = 2 * x * y
        split = SignSplit(C, leaf(term(1, x - y), term(1, 1, C)),
                          leaf(term(1, x + y), term(1, 1, -C)))
        quot, M = fused(split, glob(x**2 + y**2))
        self.assertTrue(M.is_number)          # an ordinary SOS, no division

    def test_motzkin_gives_two_square_denominator(self):
        quot, M = fused(motzkin_split(), glob(MOTZKIN))
        self.assertEqual(sp.expand(M - 2 * (1 + (x * y)**2)), 0)
        self.assertEqual(len(quot.den), 2)
        self.assertEqual(len(quot.num), 3)

    def test_fused_motzkin_mutations_rejected(self):
        problem = glob(MOTZKIN)
        quot, _ = fused(motzkin_split(), problem)
        bumped = type(quot)(quot.den, [type(s)(s.coef + 1, s.root) if i == 0
                                       else s for i, s in enumerate(quot.num)])
        self.assertFalse(verify_global_quotient(bumped, problem)[0])
        flipped = type(quot)(quot.den, [type(s)(s.coef, s.root.subs(x, -x))
                                        if i == 1 else s
                                        for i, s in enumerate(quot.num)])
        self.assertFalse(verify_global_quotient(flipped, problem)[0])

    def test_proportional_multipliers_scale_by_constants(self):
        # F = (x^2+y^2) z^2, C = xy, U = 2z^2 and V = 3z^2 (T = z^2):
        # 3*D+ + 2*D- is constant where V*D+ + U*D- = 6 z^2 is not
        C = x * y
        P = (x**2 + y**2) * z**2
        plus = leaf(term(1, (x - y) * z), term(2, z, C))
        minus = leaf(term(sp.Rational(3, 2), (x + y) * z), term(3, z, -C),
                     den=sp.Rational(3, 2))
        quot, M = fused(SignSplit(C, plus, minus), glob(P, (x, y, z)))
        self.assertTrue(M.is_number)

    def test_one_case_without_the_cut_is_global(self):
        C = 2 * x * y
        split = SignSplit(C, leaf(term(1, x), term(1, y)),
                          leaf(term(1, x + y), term(1, 1, -C)))
        quot, M = fused(split, glob(x**2 + y**2))
        self.assertTrue(M.is_number)
        self.assertEqual(len(quot.num), 2)

    def test_sos_leaf_denominator_is_expanded(self):
        # (x^2+1)(x^2+y^2) = (x^2+1)(x-y)^2 + C(x^2+1), C = 2xy
        C = 2 * x * y
        plus = leaf(term(1, x * (x - y)), term(1, x - y), term(1, x, C),
                    term(1, 1, C), den=x**2 + 1)
        minus = leaf(term(1, x + y), term(1, 1, -C))
        quot, M = fused(SignSplit(C, plus, minus), glob(x**2 + y**2))
        ratio = sp.cancel(M / (x**2 + 1))      # V*D+ + U*D- = 2(x^2+1)
        self.assertTrue(ratio.is_number and ratio > 0)

    def test_unrecognized_leaf_denominator_gives_no_fusion(self):
        # (1+x) is positive only on part of the plane
        split = SignSplit(x, leaf(term(1, 1, x), den=1 + x),
                          leaf(term(1, 1, -x), den=1 + x))
        self.assertIsNone(fuse(split, glob(1, (x,))))

    def test_leaf_with_other_weight_gives_no_fusion(self):
        # 2 * (-C/2) = -C makes the identity hold, but -C/2 is not the cut
        C = 2 * x * y
        split = SignSplit(C, leaf(term(1, x - y), term(1, 1, C)),
                          leaf(term(1, x + y), term(2, 1, -C / 2)))
        self.assertIsNone(fuse(split, glob(x**2 + y**2)))

    def test_choi_lam_one(self):
        x1, x2, x3, x4 = sp.symbols("x1:5", real=True)
        P = (-4 * x1 * x2 * x3 * x4 + x1**2 * x2**2 + x1**2 * x3**2
             + x2**2 * x3**2 + x4**4)
        h = x1 * x2
        plus = leaf(term(1, x1 * x3 - x2 * x3), term(1, x1 * x2 - x4**2),
                    term(2, x4 - x3, h))
        minus = leaf(term(1, x1 * x3 + x2 * x3), term(1, x1 * x2 + x4**2),
                     term(2, x3 + x4, -h))
        quot, M = fused(SignSplit(h, plus, minus), glob(P, (x1, x2, x3, x4)))
        ratio = sp.cancel(M / (x3**2 + x4**2))
        self.assertTrue(ratio.is_number and ratio > 0)


if __name__ == "__main__":
    unittest.main()
