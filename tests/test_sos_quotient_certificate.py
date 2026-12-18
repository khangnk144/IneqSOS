"""The global SOS quotient check M*F = S: accepted only for a polynomial F on
the whole space, with M a nonzero sum of squares; every malformed witness and
every guarded or rational target is rejected."""
import unittest

import sympy as sp

from szl.artin_certificate import (SOSQuotient, WeightedSquare,
                                   quotient_is_nice, square_list,
                                   verify_global_quotient)
from szl.problem_parser import Problem, build_problem

x, y = sp.symbols("x y", real=True)


def quot(den, num):
    return SOSQuotient(square_list(den), square_list(num))


def glob(target, gens=(x, y)):
    return Problem(gens=list(gens), target=sp.sympify(target))


class AcceptedIdentities(unittest.TestCase):
    def test_constant_denominator(self):
        q = quot([(2, 1)], [(1, x - y), (1, x + y)])
        ok, msg = verify_global_quotient(q, glob(x**2 + y**2))
        self.assertTrue(ok, msg)
        self.assertIn("liên tục", msg)

    def test_denominator_vanishing_on_a_line(self):
        # M = x^2 is 0 on x = 0; F = y^2 >= 0 there by continuity
        ok, msg = verify_global_quotient(quot([(1, x)], [(1, x * y)]),
                                         glob(y**2))
        self.assertTrue(ok, msg)

    def test_motzkin_fused_quotient(self):
        t = x * y
        P = x**4 * y**2 + x**2 * y**4 - 3 * x**2 * y**2 + 1
        q = quot([(1, 1 + t), (1, 1 - t)],
                 [(2, 1 - t**2), (1, t * (1 + t) * (x - y)),
                  (1, t * (1 - t) * (x + y))])
        ok, msg = verify_global_quotient(q, glob(P))
        self.assertTrue(ok, msg)

    def test_parsed_problem_without_conditions(self):
        problem = build_problem("x, y", "", "x^2 + y^2 - 2*x*y")
        g = problem.gens
        q = quot([(3, 1)], [(3, g[0] - g[1])])
        self.assertTrue(verify_global_quotient(q, problem)[0])

    def test_zero_roots_are_dropped(self):
        self.assertEqual(len(square_list([(1, x - x), (2, y)])), 1)


class RejectedIdentities(unittest.TestCase):
    def test_zero_denominator(self):
        # P = -1, M = S = 0: 0 * P = 0 holds and proves nothing
        for den in ([], [WeightedSquare(sp.Integer(1), sp.Integer(0))],
                    [WeightedSquare(sp.Integer(1), x - x)]):
            ok, msg = verify_global_quotient(SOSQuotient(den, []), glob(-1))
            self.assertFalse(ok)
            self.assertIn("0", msg)

    def test_wrong_coefficient(self):
        q = quot([(2, 1)], [(1, x - y), (1, x + 2 * y)])
        self.assertFalse(verify_global_quotient(q, glob(x**2 + y**2))[0])

    def test_bad_weights(self):
        target = glob(x**2)
        for c in (-1, 0, sp.Float(1.0), sp.sqrt(2), sp.I):
            q = SOSQuotient([WeightedSquare(c, sp.Integer(1))],
                            [WeightedSquare(c, x)])
            self.assertFalse(verify_global_quotient(q, target)[0], c)

    def test_bad_roots(self):
        z = sp.Symbol("z", real=True)
        target = glob(x**2)
        for root in (sp.Float(1.0) * x, z * x, 1 / x, sp.sqrt(2) * x,
                     sp.sqrt(x), (x**2 - 1) / (x - 1)):
            q = SOSQuotient([WeightedSquare(sp.Integer(1), sp.Integer(1))],
                            [WeightedSquare(sp.Integer(1), root)])
            self.assertFalse(verify_global_quotient(q, target)[0], root)

    def test_target_mutated(self):
        q = quot([(1, x)], [(1, x * y)])
        self.assertFalse(verify_global_quotient(q, glob(2 * y**2))[0])

    def test_any_hypothesis_rejects(self):
        q = quot([(1, x)], [(1, x * y)])
        for cond in ("x >= 0", "x > 0", "x = 1", "x != 0"):
            problem = build_problem("x, y", cond, "y^2")
            self.assertFalse(verify_global_quotient(q, problem)[0], cond)

    def test_identity_only_on_the_constrained_set(self):
        # (-1) * x^2 = -x^2 holds, but -1 >= 0 is false even on x = 0
        problem = Problem(gens=[x, y], target=sp.Integer(-1), eqs=[x])
        q = SOSQuotient(square_list([(1, x)]), [])
        self.assertFalse(verify_global_quotient(q, problem)[0])

    def test_rational_target_with_a_pole(self):
        parsed = build_problem("x", "", "(x^4 - 1)/(x^2 - 1)")
        xs = parsed.gens[0]
        q = quot([(1, 1)], [(1, xs), (1, 1)])
        self.assertFalse(verify_global_quotient(q, parsed)[0])
        bare = Problem(gens=[x], target=(x**4 - 1) / (x**2 - 1))
        self.assertFalse(verify_global_quotient(
            quot([(1, 1)], [(1, x), (1, 1)]), bare)[0])

    def test_float_or_irrational_target(self):
        # 2 * 0.5x^2 - x^2 may expand to 0: the target class is checked first
        ok, msg = verify_global_quotient(quot([(2, 1)], [(1, x)]),
                                         glob(sp.Float(0.5) * x**2))
        self.assertFalse(ok)
        self.assertIn("F là đa thức", msg)
        q = SOSQuotient(square_list([(1, 1)]),
                        [WeightedSquare(sp.sqrt(2), x)])
        ok, msg = verify_global_quotient(q, glob(sp.sqrt(2) * x**2))
        self.assertFalse(ok)
        self.assertIn("F là đa thức", msg)

    def test_undeclared_symbol_in_target(self):
        z = sp.Symbol("z", real=True)
        q = quot([(1, 1)], [(1, z)])
        self.assertFalse(verify_global_quotient(q, glob(z**2))[0])


class NiceQuotient(unittest.TestCase):
    def test_small_and_huge_numbers(self):
        small = quot([(1, 1 + x * y)], [(2, 1 - x), (1, 3 * x + y)])
        self.assertTrue(quotient_is_nice(small, [x, y]))
        huge = quot([(sp.Rational(10**9, 7), 1)], [(1, x)])
        self.assertFalse(quotient_is_nice(huge, [x, y]))
        root = quot([(1, 1)], [(1, x + sp.Rational(1, 10**7) * y)])
        self.assertFalse(quotient_is_nice(root, [x, y]))


if __name__ == "__main__":
    unittest.main()
