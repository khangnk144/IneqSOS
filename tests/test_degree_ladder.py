"""Degree ladder: equality problems whose certificate needs a degree above
max(deg P, deg h), proved by raising the cap, and the cap restored after."""
import unittest

import sympy as sp

from szl import search_options, sparse_poly as sp_, time_budget
from szl.certificate import verify
from szl.column_generator import ColumnGenerator
from szl.degree_ladder import try_degree_ladder
from szl.problem_parser import build_problem

QUIET = lambda *_: None


def ladder(vars_, cond, expr, seconds=60):
    problem = build_problem(vars_, cond, expr)
    time_budget.start(seconds)            # what strategies.solve sets up
    search_options.set_options()
    return problem, try_degree_ladder(problem, 4, QUIET)


class DegreeLadder(unittest.TestCase):
    def tearDown(self):
        time_budget.start(None)

    def assertProved(self, cond, expr):
        problem, res = ladder("x,y", cond, expr)
        self.assertIsNotNone(res)
        self.assertEqual(res.status, "PROVED", res.message)
        ok, msg = verify(res.certificate, problem)
        self.assertTrue(ok, msg)
        self.assertEqual(search_options.extra_degree, 0)
        return res

    def test_cubic_equality_needs_degree_four(self):
        # xy = (x^2)^2 + x*(y - x^3)
        self.assertProved("y==x^3", "x*y")

    def test_quintic_equality_needs_degree_six(self):
        # xy = (x^3)^2 + x*(y - x^5)
        self.assertProved("y==x^5", "x*y")

    def test_without_equalities_returns_none(self):
        _, res = ladder("x,y", "x>=0", "x^2+y^2")
        self.assertIsNone(res)
        self.assertEqual(search_options.extra_degree, 0)

    def test_false_statement_not_proved(self):
        _, res = ladder("x,y", "y==x^3", "x*y-1")   # x = y = 0 gives -1
        self.assertTrue(res is None or res.status != "PROVED")
        self.assertEqual(search_options.extra_degree, 0)


class DegreeCap(unittest.TestCase):
    def setUp(self):
        x, y = self.gens = sp.symbols("x y")
        self.P = sp_.from_sympy(x * y, self.gens)
        self.h = sp_.from_sympy(y - x**3, self.gens)

    def tearDown(self):
        search_options.extra_degree = 0

    def cap(self, eqs):
        return ColumnGenerator(self.gens, self.P, [], eqs, False, []).D

    def test_default_cap_unchanged(self):
        self.assertEqual(self.cap([self.h]), 3)
        self.assertEqual(self.cap([]), 2)

    def test_raise_applies_only_with_equalities(self):
        search_options.extra_degree = 2
        self.assertEqual(self.cap([self.h]), 5)
        self.assertEqual(self.cap([]), 2)


if __name__ == "__main__":
    unittest.main()
