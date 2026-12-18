"""Columns sharing a weight and a root up to a rational factor (q, 2q, -3q)
are merged into one certificate term; the LP coefficient of each must be
rescaled by the square of that factor or the exact identity breaks."""
import unittest
from fractions import Fraction as Fr
from types import SimpleNamespace

import sympy as sp

from szl import sparse_poly as sp_
from szl.certificate import Certificate, sum_of_terms
from szl.column_generator import Column
from szl.sos_solver import Search

X, Y = sp.symbols("x y")
GENS = (X, Y)


def poly(expr):
    return sp_.from_sympy(expr, GENS)


def sq_column(weight_ids, w_expr, q_expr, members=None):
    q = poly(q_expr)
    col = Column(sp_.mul(poly(w_expr), sp_.mul(q, q)), 'sq', weight_ids, q)
    col.members = members
    return col


def search_with_weight_x():
    problem = SimpleNamespace(gens=GENS, ineqs=[SimpleNamespace(poly=X)])
    form = SimpleNamespace(weights=[(X, "x >= 0")])
    return Search(problem, lambda *_: None), form


def expected(cols, lam):
    return sp.expand(sum(sp.Rational(v.numerator, v.denominator)
                         * sp_.to_sympy(cols[j].poly, GENS)
                         for j, v in lam.items()))


class ScaleAwareMergeTest(unittest.TestCase):
    def test_proportional_roots_are_rescaled(self):
        search, form = search_with_weight_x()
        cols = [sq_column((0,), X, X + Y),
                sq_column((0,), X, 2 * (X + Y)),
                sq_column((0,), X, -3 * (X + Y))]
        lam = {0: Fr(1, 2), 1: Fr(1, 3), 2: Fr(2, 5)}
        terms, R, mextra = search._terms(cols, lam, form, [])
        self.assertEqual(len(terms), 1)
        self.assertEqual(terms[0].coef,
                         sp.Rational(1, 2) + 4 * sp.Rational(1, 3)
                         + 9 * sp.Rational(2, 5))
        self.assertEqual(sum_of_terms(Certificate(terms)), expected(cols, lam))
        self.assertEqual((R, mextra), ({}, 0))

    def test_rescaling_is_relative_to_the_first_column(self):
        # the representative keeps its own q, whichever column comes first
        search, form = search_with_weight_x()
        cols = [sq_column((0,), X, 2 * (X + Y)),
                sq_column((0,), X, X + Y)]
        lam = {0: Fr(1), 1: Fr(1)}
        terms, _, _ = search._terms(cols, lam, form, [])
        self.assertEqual(len(terms), 1)
        self.assertEqual(terms[0].coef, sp.Rational(5, 4))   # 1 + 1/4
        self.assertEqual(sum_of_terms(Certificate(terms)), expected(cols, lam))

    def test_different_roots_or_weights_stay_separate(self):
        search, form = search_with_weight_x()
        cols = [sq_column((0,), X, X + Y),
                sq_column((0,), X, X - Y),
                sq_column((), 1, 2 * (X + Y))]
        lam = {0: Fr(1), 1: Fr(2), 2: Fr(3)}
        terms, _, _ = search._terms(cols, lam, form, [])
        self.assertEqual(sorted(t.coef for t in terms), [1, 2, 3])   # own q printed: no rescale
        self.assertEqual(sum_of_terms(Certificate(terms)), expected(cols, lam))

    def test_orbit_members_are_rescaled(self):
        # an orbit column contributes every member with the same lambda
        search, form = search_with_weight_x()
        m1, m2 = sq_column((0,), X, X + Y), sq_column((0,), X, 2 * (X + Y))
        total = sp_.add(m1.poly, m2.poly)
        orbit = Column(total, 'sq', (0,), m1.q, members=[m1, m2])
        lam = {0: Fr(3)}
        terms, _, _ = search._terms([orbit], lam, form, [])
        self.assertEqual(len(terms), 1)
        self.assertEqual(terms[0].coef, 15)                  # 3 * (1 + 4)
        self.assertEqual(sum_of_terms(Certificate(terms)), expected([orbit], lam))


class NormalFormTest(unittest.TestCase):
    P = poly(-sp.Rational(1, 2) * X**2 + sp.Rational(3, 4) * X * Y)

    @staticmethod
    def decode(key):
        return {m: Fr(v) for m, v in key}

    def test_scale_reconstructs_polynomial(self):
        for flip in (True, False):
            key, s = sp_.normal_form(self.P, flip)
            self.assertEqual(sp_.scale(self.decode(key), s), self.P)

    def test_sign_flip_makes_leading_coefficient_positive(self):
        key, s = sp_.normal_form(self.P, True)
        self.assertEqual(self.decode(key), poly(2 * X**2 - 3 * X * Y))
        self.assertEqual(s, Fr(-1, 4))
        key, s = sp_.normal_form(self.P, False)
        self.assertEqual(self.decode(key), poly(-2 * X**2 + 3 * X * Y))
        self.assertEqual(s, Fr(1, 4))

    def test_normal_key_ignores_magnitude_and_sign(self):
        k = sp_.normal_key(self.P, True)
        self.assertEqual(k, sp_.normal_key(sp_.scale(self.P, Fr(-7, 3)), True))
        self.assertNotEqual(sp_.normal_key(self.P, False),
                            sp_.normal_key(sp_.scale(self.P, -1), False))

    def test_square_ratio(self):
        q = poly(X + Y)
        self.assertEqual(sp_.square_ratio(sp_.scale(q, 2), q), 4)
        self.assertEqual(sp_.square_ratio(sp_.scale(q, -3), q), 9)
        self.assertEqual(sp_.square_ratio(q, sp_.scale(q, Fr(-2, 3))),
                         sp.Rational(9, 4))
        self.assertEqual(sp_.square_ratio(self.P, sp_.scale(self.P, Fr(5, 2))),
                         sp.Rational(4, 25))


if __name__ == "__main__":
    unittest.main()
