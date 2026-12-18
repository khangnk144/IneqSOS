"""Adaptive pricing: an exact Farkas separator of the restricted LP proposes
new roots (negative price), the FULL rebuilt master decides, caps are
reported as CUTOFF (distinct from an exact absence) and a separator is
never turned into a disproof."""
import unittest
from fractions import Fraction as Fr
from unittest import mock

import sympy as sp

from szl import sdp_gram, sos_solver
from szl import separator_pricing as spr
from szl import sparse_poly as sp_
from szl import time_budget
from szl.certificate import Certificate, sum_of_terms
from szl.column_generator import Column, ColumnGenerator
from szl.lp_feasibility import build_system, exact_status, system_rows
from szl.preprocess import prepare
from szl.problem_parser import build_problem
from szl.separator_root_proposals import price
from szl.sos_solver import Search, solve_core

X, Y, Z = GENS = sp.symbols("x y z")


def poly(expr, gens=GENS):
    return sp_.from_sympy(sp.expand(expr), gens)


def square(expr, gens=GENS):
    q = poly(expr, gens)
    height = max(abs(c) for c in q.values())
    return Column(sp_.mul(q, q), 'sq', (), q,
                  rank=(1, len(q), height, 0, sp_.degree(q)))


def plain_generator(P, gens=GENS):
    """W = 1 only, homogeneous, no equality points: the bare root block."""
    return ColumnGenerator(gens, P, [], [], True, [])


def combination(cols, lam):
    total = {}
    for j, v in lam.items():
        total = sp_.add(total, sp_.scale(cols[j].poly, v))
    return total


SEED = [X, Y, Z, X + Y, X - Y, Y + Z, Y - Z, X + Z, X - Z]


class FreshBudget(unittest.TestCase):
    """Each test is its own solve: a full pricing allowance, as start()
    gives every real search."""

    def setUp(self):
        time_budget.start(None)


class ThreeMonomialRoot(FreshBudget):

    def test_separator_prices_missing_root_and_resolve_proves(self):
        P = poly((X + Y + Z) ** 2)
        seed = [square(e) for e in SEED]
        A, b, nrows = build_system(P, seed)
        status, y = exact_status(A, b, nrows)
        self.assertEqual(status, "INFEASIBLE")
        rows = system_rows(P, seed)
        y = {rows[i]: v for i, v in y.items()}
        self.assertLess(price(square(X + Y + Z).poly, y), 0)
        res = spr.price_and_resolve(plain_generator(P), P, seed,
                                    log=lambda *_: None)
        self.assertEqual(res.status, "FEASIBLE")
        self.assertGreaterEqual(res.rounds, 1)
        self.assertEqual(combination(res.columns, res.lam), P)
        used = [sp_.normal_key(res.columns[j].q, True) for j in res.lam]
        self.assertIn(sp_.normal_key(poly(X + Y + Z), True), used)


class StaleRows(FreshBudget):

    def test_zero_extended_price_is_not_a_proof(self):
        P, old = poly(X ** 2), [square(Y)]
        A, b, nrows = build_system(P, old)
        self.assertEqual(exact_status(A, b, nrows)[0], "INFEASIBLE")
        sep = {(2, 0, 0): Fr(-1), (0, 2, 0): Fr(0)}
        cand = square(X + Z)
        self.assertLess(price(cand.poly, sep), 0)    # rows xz, z^2: y = 0
        A, b, nrows = build_system(P, old + [cand])   # full rebuilt rows
        self.assertEqual(len(system_rows(P, old + [cand])), 4)
        self.assertEqual(exact_status(A, b, nrows)[0], "INFEASIBLE")

    def test_pricing_loop_only_returns_balanced_solutions(self):
        P = poly(X ** 2)
        res = spr.price_and_resolve(plain_generator(P), P, [square(Y)],
                                    log=lambda *_: None)
        self.assertEqual(res.status, "FEASIBLE")
        self.assertEqual(combination(res.columns, res.lam), P)


class PlantedDegreeFour(FreshBudget):
    EXPR = sp.expand((X**2 - 5*Y*Z + 2*X*Y)**2 + (Y**2 - 4*X*Z)**2
                     + (Z**2 + 3*X*Y)**2)

    def test_tiers_fail_and_pricing_proves_without_cvxpy(self):
        problem = build_problem("x,y,z", "", str(self.EXPR))
        form = prepare(problem).formulations[-1]
        quiet = lambda *_: None                          # noqa: E731
        self.assertIsNone(Search(problem, quiet).lp_terms(
            form.P, form, 1, sdp=False))                 # tiers only
        lines = []
        with mock.patch.object(sdp_gram, "cp", None), \
                mock.patch.object(sos_solver, "sdp_columns",
                                  side_effect=AssertionError("SDP ran")):
            found = Search(problem, lines.append).lp_terms(form.P, form, 1)
        self.assertIsNotNone(found)
        self.assertTrue(any("FEASIBLE" in s for s in lines))
        terms = found[0]
        self.assertEqual(sp.expand(sum_of_terms(Certificate(terms)) - form.P),
                         0)
        # the needed root was not in the tier-1 dictionary (|coef| <= 1)
        self.assertTrue(any(max(abs(c) for c in
                                poly(t.q, problem.gens).values()) > 1
                            for t in terms))

    def test_full_solve_core_is_proved(self):
        problem = build_problem("x,y,z", "", str(self.EXPR))
        with mock.patch.object(sdp_gram, "cp", None):
            res = solve_core(problem, max_tier=1, log=lambda *_: None)
        self.assertEqual(res.status, "PROVED")


class SignedEqualityColumns(FreshBudget):

    def test_equality_pairs_stay_free_and_new_root_enters(self):
        # 1 - xy = (x-y)^2/4 - (x+y+2)(x+y-2)/4 on x + y = 2
        G = (X, Y)
        P, h = poly(1 - X * Y, G), poly(X + Y - 2, G)
        gen = ColumnGenerator(G, P, [], [h], False, [])
        gen.add_equality_columns()
        for e in (X, Y, sp.Integer(1)):
            gen.add_column(square(e, G))
        res = spr.price_and_resolve(gen, P, gen.ordered(),
                                    log=lambda *_: None)
        self.assertEqual(res.status, "FEASIBLE")
        self.assertEqual(combination(res.columns, res.lam), P)
        self.assertTrue(any(res.columns[j].kind == 'eq' for j in res.lam))


class CutoffVersusAbsence(FreshBudget):

    def test_round_cap_is_cutoff(self):
        P = poly((X + Y + Z) ** 2)
        res = spr.price_and_resolve(plain_generator(P), P,
                                    [square(e) for e in SEED],
                                    log=lambda *_: None, rounds=0)
        self.assertEqual(res.status, "CUTOFF")
        self.assertTrue(res.reason)

    def test_psd_separator_is_exact_absence(self):
        P = poly(-X ** 2)                  # no square can ever enter
        res = spr.price_and_resolve(plain_generator(P), P, [square(X)],
                                    log=lambda *_: None)
        self.assertEqual(res.status, "NO_NEGATIVE_COLUMN")

    def test_separator_never_disproves(self):
        motzkin = "x^4*y^2 + x^2*y^4 + z^6 - 3*x^2*y^2*z^2"
        lines = []
        with mock.patch.object(sdp_gram, "cp", None):
            res = solve_core(build_problem("x,y,z", "", motzkin),
                             max_tier=1, log=lines.append)
        self.assertEqual(res.status, "UNKNOWN")
        self.assertTrue(any("định giá đối ngẫu" in s for s in lines))


if __name__ == "__main__":
    unittest.main()
