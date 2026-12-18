"""Conditional SOS quotient M*F = S under linear conditions: the verifier
refuses everything outside its theorem, fusion of a sign split builds one
that passes it, and the split route returns it where it applies."""
import importlib
import os
import sys
import time
import unittest
from pathlib import Path

import sympy as sp

from szl import time_budget
from szl.certificate import verify
from szl.certificate_text import (format_conditional_quotient,
                                  quotient_equality_condition)
from szl.conditional_fusion import fuse_conditional
from szl.conditional_quotient import (ConditionalQuotient, ConditionalSquare,
                                      check_conditional_problem,
                                      conditional_quotient_is_nice,
                                      conditional_value,
                                      verify_conditional_quotient)
from szl.conditional_witness import interior_point
from szl.disjunctive_certificate import SignSplit, verify_sign_split
from szl.latex_export import quotient_latex
from szl.maple_export import maple_quotient_text
from szl.ordinary_fallback import _proof_is_nice
from szl.problem_parser import Inequality, Problem, build_problem
from szl.sign_split_search import try_sign_split
from szl.solve_result import Result, proof_kind
from szl.sos_solver import TIERS
from tests.test_sign_split_certificate import leaf, term

SLOW = os.environ.get("SOS_SLOW_TESTS") == "1"
QUIET = lambda *_: None          # noqa: E731
ROOT = Path(__file__).resolve().parent.parent
x, y = sp.symbols("x y", real=True)
F = x**3 - x**2 * y - x * y**2 + y**3          # = (x + y)(x - y)^2


def problem(target=F, conds=(x, y), **extra):
    return Problem(gens=[x, y], target=sp.sympify(target),
                   ineqs=[Inequality(sp.sympify(g), False, f"{g} >= 0")
                          for g in conds], **extra)


def sq(coef, root, *weights):
    return ConditionalSquare(sp.sympify(coef), tuple(map(sp.sympify, weights)),
                             sp.sympify(root))


def valid():
    """1 * F = x (x - y)^2 + y (x - y)^2, interior point (1, 1)."""
    return ConditionalQuotient([sq(1, 1)], [sq(1, x - y, x), sq(1, x - y, y)],
                               (sp.Integer(1), sp.Integer(1)))


def replaced(**parts):
    q = valid()
    return ConditionalQuotient(parts.get("den", q.den), parts.get("num", q.num),
                               parts.get("witness", q.witness))


class Verifier(unittest.TestCase):
    def assert_rejected(self, cert, prob):
        ok, msg = verify_conditional_quotient(cert, prob)
        self.assertFalse(ok)
        self.assertTrue(msg)

    def test_accepts_hand_built_example(self):
        ok, msg = verify_conditional_quotient(valid(), problem())
        self.assertTrue(ok, msg)
        self.assertIn("(1, 1)", msg)

    def test_accepts_the_widened_domains(self):
        # concave quadratic condition, affine equality through the witness,
        # a != condition: the density argument still holds
        for name, prob in {"concave": problem(conds=(x, y, 4 - x**2 - y**2)),
                           "equality": problem(eqs=[x + y - 2]),
                           "not equal": problem(neqs=[x])}.items():
            with self.subTest(name):
                ok, msg = verify_conditional_quotient(valid(), prob)
                self.assertTrue(ok, msg)

    def test_rejects_problems_outside_the_theorem(self):
        cases = {
            "not concave": problem(conds=(x, y, x * y)),
            "cubic": problem(conds=(x, y, 4 - x**3)),
            "nonlinear equality": problem(eqs=[x * y - 1]),
            "no common solution": problem(eqs=[x - 1, x - 2]),
            "zero not-equal": problem(neqs=[sp.Integer(0)]),
            "lemma": problem(lemma_count=1),
            "no condition": problem(conds=()),
            "float condition": problem(conds=(sp.Float(1.0) * x, y)),
            "radical condition": problem(conds=(sp.sqrt(2) * x, y)),
            "radical target": problem(target=sp.sqrt(x) * F),
            "float target": problem(target=sp.Float(1.5) * F),
        }
        for name, prob in cases.items():
            with self.subTest(name):
                self.assert_rejected(valid(), prob)

    def test_rational_target_is_inside_the_theorem_but_needs_its_identity(self):
        prob = problem(target=F / (x + 1))
        self.assertTrue(check_conditional_problem(prob)[0])
        self.assert_rejected(valid(), prob)   # M*F = S holds for F, not F/(x+1)

    def test_rejects_missing_or_bad_witness(self):
        for w in ((), (1,), (0, 1), (1, -1), (sp.Float(0.5), 1), None,
                  (sp.sqrt(2), 1)):
            with self.subTest(w):
                self.assert_rejected(replaced(witness=w), problem())

    def test_rejects_weight_that_is_not_a_hypothesis(self):
        # each identity holds; x + y >= 0 holds on the domain, but none of
        # these weights is a stated condition
        half = sp.Rational(1, 2)
        for num in ([sq(1, x - y, x + y)],
                    [sq(half, x - y, 2 * x), sq(1, x - y, y)],
                    [sq(1, x - y, sp.Float(1.0) * x), sq(1, x - y, y)]):
            with self.subTest(num[0].weights):
                self.assert_rejected(replaced(num=num), problem())

    def test_rejects_bad_coefficients_and_roots(self):
        good = valid().num
        cases = {
            "negative": good + [sq(-1, 1), sq(1, 1)],
            "zero": good + [sq(0, 1)],
            "float coef": [sq(sp.Float(1.0), x - y, x), good[1]],
            "float root": [sq(1, sp.Float(1.0) * x - y, x), good[1]],
            "radical root": [sq(sp.Rational(1, 2), sp.sqrt(2) * (x - y), x),
                             good[1]],
        }
        for name, num in cases.items():
            with self.subTest(name):
                self.assert_rejected(replaced(num=num), problem())

    def test_rejects_zero_denominator_and_wrong_identity(self):
        self.assert_rejected(replaced(den=[], num=[]), problem())
        self.assert_rejected(replaced(den=[sq(1, x - x)], num=[]), problem())
        self.assert_rejected(replaced(num=valid().num[:1]), problem())
        self.assert_rejected(valid(), problem(target=F + 1))

    def test_rejects_other_proof_types(self):
        self.assert_rejected(SignSplit(x - y, None, None), problem())


def product_split():
    """x >= 0, F = x (x^2 + y^2), C = 2xy, with an SOS leaf denominator:
    (x^2+1) F = x (x^2+1)(x-y)^2 + C x (x^2+1),  F = x (x+y)^2 - C x."""
    C = 2 * x * y
    plus = leaf(term(1, x * (x - y), x), term(1, x - y, x), term(1, x, x, C),
                term(1, 1, x, C), den=x**2 + 1)
    minus = leaf(term(1, x + y, x), term(1, 1, x, -C))
    return SignSplit(C, plus, minus), problem(x * (x**2 + y**2), conds=(x,))


class Fusion(unittest.TestCase):
    def test_product_of_cases_verifies(self):
        split, prob = product_split()
        self.assertTrue(verify_sign_split(split, prob)[0])
        quot = fuse_conditional(split, prob)
        self.assertIsNotNone(quot)
        ok, msg = verify_conditional_quotient(quot, prob)
        self.assertTrue(ok, msg)
        M = conditional_value(quot.den)       # V D+ + U D- = 2x(x^2+1)
        ratio = sp.cancel(M / (x * (x**2 + 1)))
        self.assertTrue(ratio.is_number and ratio > 0)
        self.assertTrue(all(w == x for s in quot.den for w in s.weights))

    def test_case_alone_covering_the_domain(self):
        prob = problem()
        split = SignSplit(x - y, leaf(term(1, x - y, x), term(1, x - y, y)),
                          leaf(term(1, y - x, y), term(1, y - x, x)))
        quot = fuse_conditional(split, prob)
        self.assertEqual(conditional_value(quot.den), 1)
        self.assertEqual(len(quot.num), 2)

    def test_denominator_not_nonnegative_on_domain_gives_no_fusion(self):
        # 1 + x - y > 0 is not known on the whole domain x, y >= 0
        split = SignSplit(x - y, leaf(term(1, 1, x - y), den=1 + x - y),
                          leaf(term(1, 1, y - x), den=1 + x - y))
        self.assertIsNone(fuse_conditional(split, problem(1 + x - y)))

    def test_foreign_weight_gives_no_fusion(self):
        split = SignSplit(x - y, leaf(term(1, x - y, x + y)),
                          leaf(term(1, x - y, x + y)))
        self.assertIsNone(fuse_conditional(split, problem()))

    def test_no_interior_point_gives_no_fusion(self):
        prob = problem(conds=(x, -x, y))
        self.assertIsNone(interior_point(prob))
        split = SignSplit(x - y, leaf(term(1, x - y, y)),
                          leaf(term(1, x - y, y)))
        self.assertIsNone(fuse_conditional(split, problem(y * (x - y)**2,
                                                          conds=(x, -x, y))))

    def test_interior_point_is_exact_and_small(self):
        prob = problem(conds=(x - y, 2 - x - y, y))
        p = interior_point(prob)
        at = dict(zip(prob.gens, p))
        self.assertTrue(all(v.is_Rational for v in p))
        self.assertTrue(all(i.poly.subs(at) > 0 for i in prob.ineqs))
        self.assertTrue(all(v.q <= 100 for v in p))

    def test_global_problem_is_not_fused_here(self):
        split, _ = product_split()
        self.assertIsNone(fuse_conditional(split, Problem(
            gens=[x, y], target=x * (x**2 + y**2))))


class Rendering(unittest.TestCase):
    def test_text_maple_latex_and_kind(self):
        quot, prob = valid(), problem()
        text = format_conditional_quotient(quot, prob.gens)
        self.assertIn("(x)*(x - y)^2", text)
        self.assertIn("(x, y) = (1, 1)", text)
        self.assertIn("liên tục", text)
        maple = maple_quotient_text(quot, prob)
        self.assertTrue(maple.endswith("simplify(M*P - S);"))
        self.assertIn("S := (x)*(x - y)^2 + (y)*(x - y)^2", maple)
        self.assertIn("x \\left(x - y\\right)^{2}", quotient_latex(quot))
        self.assertIn("x = 0 hoặc x - y = 0", quotient_equality_condition(quot))
        res = Result("PROVED", proof=quot)
        self.assertEqual(proof_kind(res), "conditional_quotient")
        self.assertTrue(conditional_quotient_is_nice(quot, prob.gens))
        self.assertTrue(_proof_is_nice(res, prob.gens))

    def test_benchmark_replay(self):
        sys.path.insert(0, str(ROOT / "benchmarks"))
        worker = importlib.import_module("solve_worker")
        out = worker._replay(Result("PROVED", proof=valid()), problem(), None)
        self.assertEqual((out["terms"], out["verified"]), (3, True))


def route(spec, nice=False):
    time_budget.start(None)
    prob = build_problem(*spec)
    return prob, try_sign_split(prob, len(TIERS), QUIET, nice)


def assert_conditional(test, prob, res):
    test.assertEqual(res.status, "PROVED")
    test.assertEqual(proof_kind(res), "conditional_quotient")
    ok, msg = verify_conditional_quotient(res.proof, prob)
    test.assertTrue(ok, msg)
    test.assertEqual(res.message, msg)


class Route(unittest.TestCase):
    TWO = ("x y", "x >= 0, y >= 0", "x^3 - x^2*y - x*y^2 + y^3")

    def test_two_variable_cubic_fuses(self):
        t0 = time.monotonic()
        prob, res = route(self.TWO)
        assert_conditional(self, prob, res)
        self.assertLess(time.monotonic() - t0, 60)

    def test_nice_mode_keeps_a_nice_fusion(self):
        prob, res = route(self.TWO, nice=True)
        assert_conditional(self, prob, res)
        self.assertTrue(conditional_quotient_is_nice(res.proof, prob.gens))

    def test_nonlinear_hypothesis_fuses_into_an_ordinary_certificate(self):
        # x*y >= 0 is outside the conditional quotient; the fused
        # denominator is 1, so the ordinary verifier accepts one certificate
        prob, res = route(("x y", "x >= 0, y >= 0, x*y >= 0",
                           "x^3 - x^2*y - x*y^2 + y^3"))
        self.assertEqual(res.status, "PROVED")
        self.assertEqual(proof_kind(res), "legacy")
        self.assertFalse(verify_conditional_quotient(valid(), prob)[0])
        ok, msg = verify(res.certificate, prob)
        self.assertTrue(ok, msg)
        self.assertEqual(res.message, msg)

    @unittest.skipUnless(SLOW, "Schur's cases take ~20 s: SOS_SLOW_TESTS=1")
    def test_schur_degree_three_fuses(self):
        prob, res = route(("a b c", "a >= 0, b >= 0, c >= 0",
                           "a^3 + b^3 + c^3 + 3*a*b*c - a^2*b - a^2*c"
                           " - b^2*a - b^2*c - c^2*a - c^2*b"))
        assert_conditional(self, prob, res)


if __name__ == "__main__":
    unittest.main()
