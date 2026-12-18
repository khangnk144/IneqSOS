import unittest

import sympy as sp

from szl import sparse_poly as sp_, time_budget
from szl.gram_basis_reduction import flat_directions, flat_rows, newton_monomials
from szl.numeric_equality_points import numeric_zeros
from szl.problem_parser import build_problem
from szl.sos_solver import solve_core
from szl.strategies import solve

a, b = sp.symbols("a b")
FLAT = (1 - a * b) ** 2 * (a ** 2 + b ** 2 - 2) + (2 - a - b) ** 2


class BasisReduction(unittest.TestCase):
    def setUp(self):
        time_budget.start(None)     # no deadline left over from another test

    def test_newton_polytope_drops_monomials_outside(self):
        # a^4 + b^4 + 1: half Newton polytope = triangle (0,0),(2,0),(0,2)
        P = sp_.from_sympy(a ** 4 + b ** 4 + 1, [a, b])
        kept = newton_monomials(sp_.monomials_up_to(2, 3), set(P))
        self.assertEqual(max(sum(m) for m in kept), 2)
        self.assertIn((1, 1), kept)

    def test_flat_zero_gives_higher_order_conditions(self):
        P = sp_.from_sympy(sp.expand(FLAT), [a, b])
        flats = flat_directions(P, [(1, 1), (0, 1)], 2)
        self.assertEqual(len(flats), 1)            # only (1,1) is flat
        p, v, m = flats[0]
        self.assertEqual((p, m), ((1, 1), 3))      # F(1+s,1-s) = 2 s^6
        self.assertEqual(v[0] + v[1], 0)
        # q = a - b vanishes at (1,1) but not to order 3 along (-1, 1)
        mons = [(1, 0), (0, 1)]
        rows = flat_rows(mons, flats, 1)
        self.assertTrue(any(r[0] - r[1] != 0 for r in rows))

    def test_no_numeric_zeros_in_the_flat_valley(self):
        P = sp_.from_sympy(sp.expand(FLAT), [a, b])
        self.assertEqual(numeric_zeros([a, b], P, [], [], False,
                                       [(0, 1), (1, 0), (1, 1)]), [])

    def test_origin_only_zero_keeps_the_gram_block(self):
        # Newton drops the constant, every kept monomial vanishes at the
        # origin: the block must stay (all q allowed), not be discarded
        prob = build_problem("a,b", "", "a^2+b^2-a*b+a^4+b^4-a^3*b")
        self.assertEqual(solve_core(prob, max_tier=0, log=lambda *_: None)
                         .status, "PROVED")

    def test_vertex_zeros_of_a_form_keep_the_gram_block(self):
        prob = build_problem("a,b,c", "", "a^2*b^2+b^2*c^2+c^2*a^2")
        self.assertEqual(solve_core(prob, max_tier=0, log=lambda *_: None)
                         .status, "PROVED")

    def test_flat_valley_far_from_the_origin(self):
        # same valley, coordinates x4: the spurious points sit further away
        x, y = sp.symbols("x y")
        P = sp_.from_sympy(sp.expand(FLAT.subs({a: x / 4, b: y / 4},
                                               simultaneous=True)), [x, y])
        for seed in range(3):
            self.assertEqual(numeric_zeros([x, y], P, [], [], False,
                                           [(0, 4), (4, 0), (4, 4)], seed), [])

    def test_flat_valley_problem_is_proved(self):
        res = solve(build_problem("a,b", "", str(FLAT)), log=lambda *_: None)
        self.assertEqual(res.status, "PROVED")


if __name__ == "__main__":
    unittest.main()
