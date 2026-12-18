"""Sign-split fusion beyond affine conditions: the conditional quotient on
!= conditions, a rational F, affine equalities and concave quadratic
conditions; one ordinary certificate (checked by the unchanged verify) for
everything else; and the verifiers refusing what the arguments do not
cover."""
import importlib
import sys
import unittest
import unittest.mock
from pathlib import Path

import sympy as sp

from szl import time_budget
from szl.certificate import Certificate, Term, verify
from szl.certificate_text import format_conditional_quotient
from szl.conditional_domain import (MAX_CONCAVE_VARS, affine_solution,
                                    is_concave_quadratic, on_subspace)
from szl.conditional_fusion import fuse_conditional
from szl.conditional_quotient import (ConditionalQuotient, ConditionalSquare,
                                      check_conditional_problem,
                                      verify_conditional_quotient)
from szl.disjunctive_certificate import SignSplit, verify_sign_split
from szl.fused_legacy_certificate import fuse_to_certificate
from szl.latex_export import quotient_latex
from szl.lemma_library import Lemma
from szl.maple_export import maple_quotient_text
from szl.problem_parser import Inequality, Problem, build_problem
from szl.sign_split_search import finish_split, try_sign_split
from szl.solve_result import Result, proof_kind
from szl.sos_solver import TIERS
from tests.test_sign_split_certificate import (MOTZKIN, glob, leaf,
                                               motzkin_split, term)

QUIET = lambda *_: None          # noqa: E731
ROOT = Path(__file__).resolve().parent.parent
x, y, z = sp.symbols("x y z", real=True)
LIFTED = x**4 * y**2 + x**2 * y**4 - 3 * x**2 * y**2 * z**2 + z**6


def lifted(h):
    """Motzkin's two cases with z: F = MOTZKIN + h*R exactly, so each case
    certificate carries the equality part (h, R)."""
    R = sp.cancel((LIFTED - MOTZKIN) / h)
    s = motzkin_split()
    split = SignSplit(s.cut, *[Certificate(c.terms, [(h, R)], c.den)
                               for c in (s.plus, s.minus)])
    prob = Problem(gens=[x, y, z], target=LIFTED, eqs=[h])
    assert verify_sign_split(split, prob)[0]
    return split, prob


def route(spec):
    time_budget.start(None)
    prob = build_problem(*spec)
    return prob, try_sign_split(prob, len(TIERS), QUIET, False)


def cond(*polys):
    return [Inequality(sp.sympify(g), False, f"{g} >= 0") for g in polys]


class Searched(unittest.TestCase):
    def assert_conditional(self, spec):
        prob, res = route(spec)
        self.assertEqual(res.status, "PROVED")
        self.assertEqual(proof_kind(res), "conditional_quotient")
        ok, msg = verify_conditional_quotient(res.proof, prob)
        self.assertTrue(ok, msg)
        self.assertEqual(res.message, msg)
        return prob, res

    def test_not_equal_condition(self):
        self.assert_conditional(("x y", "x != y",
                                 "x^4*y^2+x^2*y^4-3*x^2*y^2+1"))

    def test_rational_target(self):
        prob, res = self.assert_conditional(
            ("x y", "", "(x^4*y^2+x^2*y^4-3*x^2*y^2+1)/x^2"))
        self.assertIn("F xác định", res.message)

    def test_linear_equality(self):
        prob, res = self.assert_conditional(
            ("x y", "x >= 0, y >= 0, x + y = 2", "x^3 - x^2*y - x*y^2 + y^3"))
        self.assertEqual(sum(res.proof.witness), 2)
        self.assertIn("đẳng thức", res.message)

    def test_rejected_quotient_falls_back_to_an_ordinary_certificate(self):
        refuse = unittest.mock.Mock(return_value=(False, "từ chối"))
        with unittest.mock.patch(
                "szl.sign_split_search.verify_conditional_quotient", refuse):
            prob, res = route(("x y", "x >= 0, y >= 0, x + y = 2",
                               "x^3 - x^2*y - x*y^2 + y^3"))
        self.assertTrue(refuse.called)
        self.assertEqual(res.status, "PROVED")
        self.assertEqual(proof_kind(res), "legacy")
        self.assertTrue(verify(res.certificate, prob)[0])

    def test_concave_quadratic_condition(self):
        self.assert_conditional(("x y", "x >= 0, y >= 0, 1 - x^2 - y^2 >= 0",
                                 "x^3 - x^2*y - x*y^2 + y^3"))


class EqualityParts(unittest.TestCase):
    def test_linear_equality_parts_fuse_into_a_quotient(self):
        split, prob = lifted(z - 1)
        quot = fuse_conditional(split, prob)
        self.assertIsNotNone(quot)
        self.assertEqual(quot.witness[2], 1)
        text = format_conditional_quotient(quot, prob.gens, problem=prob)
        self.assertIn("z - 1 = 0", text)
        self.assertIn("subs({z = 1}, M*P - S)", maple_quotient_text(quot, prob))
        self.assertIn("trên các đẳng thức", quotient_latex(quot, "F", prob.eqs))
        res = Result("PROVED", proof=quot)
        self.assertTrue(_replay(res, prob)["verified"])
        found = finish_split(split, prob, False, QUIET)
        self.assertEqual(proof_kind(found), "conditional_quotient")

    def test_nonlinear_equality_gives_one_ordinary_certificate(self):
        split, prob = lifted(z**2 - 1)
        self.assertIsNone(fuse_conditional(split, prob))
        cert = fuse_to_certificate(split, prob)
        self.assertIsNotNone(cert)
        self.assertEqual([h for h, _ in cert.eq_parts], [z**2 - 1])
        self.assertTrue(verify(cert, prob)[0])
        found = finish_split(split, prob, False, QUIET)
        self.assertEqual(proof_kind(found), "legacy")
        self.assertTrue(_replay(found, prob)["verified"])


class OrdinaryCertificate(unittest.TestCase):
    def test_lemma_weight_is_carried_and_rechecked(self):
        sub = Problem(gens=[x, y], target=x * y, ineqs=cond(x, y))
        L = Lemma(x * y, "L1", "L1 = x*y >= 0", leaf(term(1, 1, x, y)), sub)
        prob = Problem(gens=[x, y], target=x * y + (x - y)**2,
                       ineqs=cond(x, y))
        one = Certificate([Term(1, [(x * y, x * y, "L1")], 1),
                           Term(1, [], x - y)], lemmas=[L])
        split = SignSplit(x - y, one, one)
        self.assertIsNone(fuse_conditional(split, prob))     # lemmas refused
        cert = fuse_to_certificate(split, prob)
        self.assertEqual(cert.lemmas, [L])
        self.assertTrue(verify(cert, prob)[0])
        bare = Certificate(cert.terms, cert.eq_parts, cert.den)
        self.assertFalse(verify(bare, prob)[0])

    def test_denominator_not_shown_positive_keeps_the_cases(self):
        # x + 1 >= 0 and x*y >= 0 (not convex): the fused M = 1 + x is only
        # positive on the C >= 0 case, so verify refuses it
        prob = Problem(gens=[x, y], target=1 + x, ineqs=cond(x + 1, x * y))
        split = SignSplit(x, leaf(term(1, 1 + x), den=1 + x),
                          leaf(term(1, 1, x + 1)))
        self.assertTrue(verify_sign_split(split, prob)[0])
        self.assertIsNone(fuse_to_certificate(split, prob))
        self.assertEqual(proof_kind(finish_split(split, prob, False, QUIET)),
                         "sign_split")

    def test_forged_certificate_with_indefinite_denominator_rejected(self):
        # (x - y) * F = (x - y)^2 holds for F = x - y, false at (0, 1)
        prob = Problem(gens=[x, y], target=x - y, ineqs=cond(x, y, x * y))
        forged = Certificate([Term(sp.Integer(1), [], x - y)], den=x - y)
        self.assertFalse(verify(forged, prob)[0])


def sq(coef, root, *weights):
    return ConditionalSquare(sp.sympify(coef), tuple(map(sp.sympify, weights)),
                             sp.sympify(root))


class QuotientSoundness(unittest.TestCase):
    def test_denominator_vanishing_on_the_subspace_rejected(self):
        # M = (x - y)^2 is not the zero polynomial but is 0 on x = y, and
        # 0 * F = 0 there for any F
        prob = Problem(gens=[x, y], target=-sp.Integer(1), eqs=[x - y])
        quot = ConditionalQuotient([sq(1, x - y)], [], (sp.Integer(1),) * 2)
        ok, msg = verify_conditional_quotient(quot, prob)
        self.assertFalse(ok)
        self.assertIn("không gian các đẳng thức", msg)

    def test_quadratic_condition_that_is_not_concave_rejected(self):
        prob = Problem(gens=[x, y], target=x * y - 1, ineqs=cond(x * y - 1))
        quot = ConditionalQuotient([sq(1, 1)], [sq(1, 1, x * y - 1)],
                                   (sp.Integer(2), sp.Integer(2)))
        self.assertFalse(check_conditional_problem(prob)[0])
        self.assertFalse(verify_conditional_quotient(quot, prob)[0])

    def test_witness_off_the_subspace_or_not_strict_rejected(self):
        prob = Problem(gens=[x, y], target=x * y, ineqs=cond(x, y),
                       eqs=[x + y - 2])
        good = ConditionalQuotient([sq(1, 1)], [sq(1, 1, x, y)],
                                   (sp.Integer(1), sp.Integer(1)))
        self.assertTrue(verify_conditional_quotient(good, prob)[0])
        for w in ((1, 2), (2, 0), (sp.Rational(1, 2), sp.Rational(1, 2))):
            with self.subTest(w):
                bad = ConditionalQuotient(good.den, good.num,
                                          tuple(map(sp.sympify, w)))
                self.assertFalse(verify_conditional_quotient(bad, prob)[0])

    def test_identity_only_off_the_subspace_rejected(self):
        # F = x*y - 1 is false at (2, 0) on x + y = 2; S = x*y is wrong
        prob = Problem(gens=[x, y], target=x * y - 1, ineqs=cond(x, y),
                       eqs=[x + y - 2])
        quot = ConditionalQuotient([sq(1, 1)], [sq(1, 1, x, y)],
                                   (sp.Integer(1), sp.Integer(1)))
        self.assertFalse(verify_conditional_quotient(quot, prob)[0])

    def test_equality_solution_solves_every_equality(self):
        eqs = [x + y - 2, 2 * x + 2 * y - 4, x - z]
        sol = affine_solution(eqs, [x, y, z])
        self.assertTrue(all(on_subspace(e, sol) == 0 for e in eqs))
        self.assertIsNone(affine_solution([x - 1, x - 2], [x, y]))

    def test_concavity_is_not_tested_on_too_many_variables(self):
        gens = sp.symbols(f"v0:{MAX_CONCAVE_VARS + 1}", real=True)
        fewer = gens[:-1]
        self.assertTrue(is_concave_quadratic(1 - sum(v**2 for v in fewer),
                                             fewer))
        self.assertFalse(is_concave_quadratic(1 - sum(v**2 for v in gens),
                                              gens))   # refused, not tested

    def test_a_failing_fusion_keeps_the_verified_split(self):
        prob, split = glob(MOTZKIN), motzkin_split()
        self.assertTrue(verify_sign_split(split, prob)[0])
        boom = unittest.mock.Mock(side_effect=RuntimeError("boom"))
        with unittest.mock.patch("szl.sign_split_search.fuse", boom), \
                unittest.mock.patch(
                    "szl.sign_split_search.fuse_to_certificate", boom):
            res = finish_split(split, prob, False, QUIET)
        self.assertEqual(res.status, "PROVED")
        self.assertIsInstance(res.proof, SignSplit)


def _replay(res, prob):
    sys.path.insert(0, str(ROOT / "benchmarks"))
    worker = importlib.import_module("solve_worker")
    return worker._replay(res, prob, verify)


if __name__ == "__main__":
    unittest.main()
