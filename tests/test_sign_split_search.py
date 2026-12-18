"""Sign-split search: cuts from the negative monomials, both cases proved by
the ordinary solver, fused into one SOS quotient for a global polynomial,
kept as two cases otherwise; nice mode, the time limit and the full solve."""
import os
import time
import unittest

import sympy as sp

from szl import time_budget
from szl.artin_certificate import quotient_is_nice, verify_global_quotient
from szl.certificate import Certificate, Term
from szl.conditional_quotient import verify_conditional_quotient
from szl.disjunctive_certificate import SignSplit
from szl.nice_solution import is_nice
from szl.problem_parser import build_problem
from szl.sign_split_cuts import cut_pool
from szl.sign_split_search import finish_split, try_sign_split
from szl.solve_result import proof_kind
from szl.sos_solver import TIERS
from szl.strategies import solve
from tests.test_sign_split_certificate import motzkin_split

SLOW = os.environ.get("SOS_SLOW_TESTS") == "1"
QUIET = lambda *_: None          # noqa: E731
MOTZKIN = ("x y", "", "x^4*y^2+x^2*y^4-3*x^2*y^2+1")
CHOI_LAM_1 = ("a b c d", "", "-4*a*b*c*d + a^2*b^2 + a^2*c^2 + b^2*c^2 + d^4")
CHOI_LAM_2 = ("a b c", "", "-3*a^2*b^2*c^2 + a^2*c^4 + a^4*b^2 + b^4*c^2")
DELZELL = ("a b c d", "", "a^4*b^2*d^2 + b^4*c^2*d^2 + a^2*c^4*d^2"
           " - 3*a^2*b^2*c^2*d^2 + c^8")


def route(spec, nice=False):
    time_budget.start(None)
    problem = build_problem(*spec)
    return problem, try_sign_split(problem, len(TIERS), QUIET, nice)


class CutPool(unittest.TestCase):
    def test_products_dividing_negative_terms_come_first(self):
        x, y = sp.symbols("x y", real=True)
        self.assertEqual(cut_pool(build_problem(*MOTZKIN)),
                         [x * y, x, y, x - y])

    def test_odd_exponents_rank_first_and_pool_is_capped(self):
        a, b, c = sp.symbols("a b c", real=True)
        stengle = build_problem("a b c", "", "-2*a*b^2*c^3 + a^2*c^4"
                                " - 2*a^3*b^2*c + a^3*c^3 + 2*a^4*c^2 + a^6"
                                " + b^4*c^2")
        pool = cut_pool(stengle)
        self.assertEqual(pool[0], a * c)
        self.assertEqual(len(pool), 8)

    def test_cuts_of_known_sign_are_skipped(self):
        x, y = sp.symbols("x y", real=True)
        problem = build_problem("x y", "x >= 0, y >= 0",
                                "x^3 - x^2*y - x*y^2 + y^3")
        self.assertEqual(cut_pool(problem), [x - y])


def assert_fused(test, problem, res):
    test.assertEqual(res.status, "PROVED")
    test.assertEqual(proof_kind(res), "artin_quotient")
    test.assertTrue(verify_global_quotient(res.proof, problem)[0])
    test.assertIsNone(res.certificate)
    test.assertEqual(res.branches, [])


class GlobalFixtures(unittest.TestCase):
    def test_motzkin_fuses_into_one_quotient(self):
        t0 = time.monotonic()
        problem, res = route(MOTZKIN)
        assert_fused(self, problem, res)
        self.assertLess(time.monotonic() - t0, 60)
        self.assertLessEqual((len(res.proof.den), len(res.proof.num)), (3, 6))

    def test_choi_lam_forms_fuse(self):
        for spec in (CHOI_LAM_1, CHOI_LAM_2):
            problem, res = route(spec)
            assert_fused(self, problem, res)

    @unittest.skipUnless(SLOW, "Delzell cases take ~30 s: SOS_SLOW_TESTS=1")
    def test_delzell_fuses(self):
        problem, res = route(DELZELL)
        assert_fused(self, problem, res)


class GuardedAndNice(unittest.TestCase):
    def test_guarded_problem_fuses_into_a_conditional_quotient(self):
        problem, res = route(("x y", "x >= 0, y >= 0",
                              "x^3 - x^2*y - x*y^2 + y^3"))
        self.assertEqual(res.status, "PROVED")
        self.assertEqual(proof_kind(res), "conditional_quotient")
        ok, msg = verify_conditional_quotient(res.proof, problem)
        self.assertTrue(ok, msg)
        self.assertEqual(res.message, msg)

    def test_case_that_is_not_nice_is_not_returned(self):
        r = sp.Rational(12347, 9871)       # same identities, ugly numbers
        split = motzkin_split()
        ugly = SignSplit(split.cut, *[Certificate(
            [Term(t.coef * r, t.weights, t.q) for t in c.terms], den=r)
            for c in (split.plus, split.minus)])
        problem = build_problem(*MOTZKIN)
        self.assertFalse(is_nice(ugly.plus, problem.gens))
        self.assertIsNone(finish_split(ugly, problem, True, QUIET))
        self.assertEqual(finish_split(ugly, problem, False, QUIET).status,
                         "PROVED")

    def test_nice_mode_result_is_nice(self):
        problem, res = route(MOTZKIN, nice=True)
        assert_fused(self, problem, res)
        self.assertTrue(quotient_is_nice(res.proof, problem.gens))


class Budget(unittest.TestCase):
    def tearDown(self):
        time_budget.start(None)

    def test_near_expiry_returns_none_promptly(self):
        problem = build_problem(*MOTZKIN)
        for limit in (0.5, 1e-6):
            time_budget.start(limit)
            before = time_budget.snapshot()[0]
            t0 = time.monotonic()
            self.assertIsNone(try_sign_split(problem, len(TIERS), QUIET,
                                             False))
            self.assertLess(time.monotonic() - t0, 1.0)
            self.assertEqual(time_budget.snapshot()[0], before)

    def test_outer_deadline_is_put_back(self):
        problem = build_problem(*MOTZKIN)
        for limit in (100, None):
            time_budget.start(limit)
            before = time_budget.snapshot()[0]
            self.assertIsNotNone(try_sign_split(problem, len(TIERS), QUIET,
                                                False))
            self.assertEqual(time_budget.snapshot()[0], before)


class EndToEnd(unittest.TestCase):
    def test_default_routes_still_win_on_motzkin(self):
        problem = build_problem(*MOTZKIN)
        plain = solve(problem, log=QUIET)
        flagged = solve(problem, log=QUIET, split=True)
        self.assertEqual((plain.status, proof_kind(plain)),
                         (flagged.status, proof_kind(flagged)))
        self.assertEqual(proof_kind(flagged), "legacy")
        self.assertEqual(len(plain.certificate.terms),
                         len(flagged.certificate.terms))

    @unittest.skipUnless(SLOW, "default routes fail on Delzell after ~200 s:"
                         " SOS_SLOW_TESTS=1")
    def test_split_proves_what_default_routes_cannot(self):
        problem = build_problem(*DELZELL)
        res = solve(problem, log=QUIET, split=True)
        assert_fused(self, problem, res)


if __name__ == "__main__":
    unittest.main()
