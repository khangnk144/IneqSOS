"""Weighted SDP blocks: Newton pruning with positive-coefficient weights,
the absolute floor of positive() at approximate zeros, and numeric facial
reduction of Gram bases when the SDP has no interior point."""
import unittest
from fractions import Fraction as Fr

import numpy as np
import sympy as sp

from szl import numeric_facial_reduction as nfr
from szl import sdp_gram
from szl import sparse_poly as sp_
from szl.certificate import verify
from szl.column_generator import ColumnGenerator
from szl.numeric_equality_points import positive, positive_points
from szl.problem_parser import build_problem
from szl.sos_solver import TIERS
from szl.strategies import solve

X, Y = sp.symbols("x y")


def blocks_of(P, weights, eqs=()):
    """{weight ids: set of basis monomials} of the SDP blocks (no zeros)."""
    G = (X, Y)
    gen = ColumnGenerator(G, sp_.from_sympy(sp.sympify(P), G),
                          [sp_.from_sympy(sp.sympify(w), G) for w in weights],
                          [sp_.from_sympy(sp.sympify(h), G) for h in eqs],
                          False, [])
    return {ids: {m for z in Z for m in z}
            for ids, _, Z in sdp_gram._blocks(gen)}


class WeightedNewtonPruning(unittest.TestCase):

    def test_positive_weights_prune_each_block_by_its_weight(self):
        # Newt(x^3 + 1) is the segment [0, 3] on the x-axis: y never fits
        got = blocks_of("x^3 + 1", ["x"])
        self.assertEqual(got[()], {(0, 0), (1, 0)})
        self.assertEqual(got[(0,)], {(0, 0), (1, 0)})     # x + 2m in [0, 3]
        self.assertEqual(got[(0, 0)], {(0, 0)})

    def test_weight_exponents_shift_the_hull_test(self):
        # Newt(x^4 + y + 1) = triangle (0,0), (4,0), (0,1): 2*(1,0) is in
        # it, but y*x^2 needs (0,1) + 2*(1,0) = (2,1), which is not
        got = blocks_of("x^4 + y + 1", ["y"])
        self.assertIn((1, 0), got[()])
        self.assertEqual(got[(0,)], {(0, 0)})

    def test_mixed_sign_weight_disables_pruning(self):
        # (3 - x) q^2 can cancel the leading terms of other blocks
        got = blocks_of("x^3 + 1", ["x", "3 - x"])
        self.assertIn((0, 1), got[()])
        self.assertIn((0, 1), got[(0,)])

    def test_equality_multipliers_disable_pruning(self):
        got = blocks_of("x^3 + 1", ["x"], eqs=["y - x"])
        self.assertIn((0, 1), got[()])


class PositiveFloor(unittest.TestCase):

    def test_rounding_noise_on_the_boundary_is_not_positive(self):
        W = {(0, 1, 0): Fr(1)}                             # W = y
        self.assertFalse(positive(W, (0.97, 4e-15, 0.12)))
        self.assertFalse(positive(W, (0.3, 5e-7, 0.1)))
        self.assertTrue(positive(W, (0.3, 0.5, 0.1)))

    def test_floor_scales_with_the_point_and_the_degree(self):
        W = {(1, 1): Fr(1)}                                # W = xy
        self.assertFalse(positive(W, (100.0, 1e-5)))       # 1e-3 < 1e-6*1e4
        self.assertTrue(positive(W, (1.0, 1e-5)))
        self.assertTrue(positive({(0, 0): Fr(2)}, (1e3, 1e3)))

    def test_point_next_to_a_boundary_zero_does_not_count(self):
        # zeros fill the z-axis; the minimiser stops at y ~ 1e-5 (P ~ y^3)
        # next to the exact zero 0, where W = y vanishes
        W, p = {(0, 1, 0): Fr(1)}, (-1e-17, 1.2e-5, 5.3e-4)
        zeros = [(Fr(0), Fr(0), Fr(0)), (Fr(0), Fr(0), Fr(1))]
        self.assertTrue(positive(W, p))
        self.assertEqual(positive_points(W, [p], zeros, False), [])
        far = (0.5, 0.4, 0.3)
        self.assertEqual(positive_points(W, [far], zeros, False), [far])
        # an exact zero where W > 0 keeps the point (old behaviour)
        self.assertEqual(positive_points(W, [p], [(Fr(0), Fr(1, 10**6), Fr(0))],
                                         False), [p])


class NumericFacialReduction(unittest.TestCase):
    Z = [{(0,): Fr(1)}, {(1,): Fr(1)}, {(2,): Fr(1)}]       # 1, x, x^2

    def test_rational_kernel_restricts_the_basis(self):
        # Q = (1, -1, 0)(1, -1, 0)^T + noise: kernel (1,1,0), (0,0,1)
        u = np.array([1.0, -1.0, 0.0])
        Q = np.outer(u, u) + 1e-9 * np.eye(3)
        out = nfr.restrict([((), {(0,): Fr(1)}, self.Z)], [Q])
        self.assertEqual(len(out), 1)
        (basis,) = [Z for _, _, Z in out]
        self.assertEqual(len(basis), 1)
        q = basis[0]
        self.assertEqual(set(q), {(0,), (1,)})
        self.assertEqual(q[(0,)], -q[(1,)])               # +-(1 - x)

    def test_interior_gram_is_left_alone_and_zero_gram_dropped(self):
        blk = [((), {(0,): Fr(1)}, self.Z)]
        self.assertIsNone(nfr.restrict(blk, [np.eye(3)]))
        self.assertEqual(nfr.restrict(blk, [np.zeros((3, 3))]), [])


WO = {   # benchmark family weighted_orthant: planted W*q^2 certificates
    "wo1": ("x, y, z", "x>=0, y>=0",
            "9*x**3*y*z**2 + 18*x**3*y*z + 9*x**3*y + x**3*z**2 - 2*x**2*y**2*z"
            " - 18*x**2*y*z**2 - 18*x**2*y*z - 2*x**2*z + x*y**4 + 2*x*y**2"
            " + 9*x*y*z**2 + x + 4*z**4 + 12*z**2 + 9"),
    "wo3": ("x, y, z, t", "z>=0, t>=0",
            "t**2 + 9*t*x**4 + 6*t*x**2*z + 6*t*x**2 - 6*t*x + t*z**2 + 2*t*z"
            " + t + 9*x**2*z**3 + 6*x**2*z**2 + x**2*z + 9*x**2 - 6*x*z**2"
            " - 2*x*z + z"),
}


def run(vars_, cond, expr, limit=120):
    pr = build_problem(vars_, cond, expr)
    res = solve(pr, max_tier=len(TIERS), log=lambda *_: None, nice=False,
                time_limit=limit, lemmas=False, symmetric=False)
    return pr, res


@unittest.skipIf(sdp_gram.cp is None, "cvxpy not installed")
class WeightedOrthantEndToEnd(unittest.TestCase):

    def check(self, key):
        pr, res = run(*WO[key])
        self.assertEqual(res.status, "PROVED")
        self.assertTrue(verify(res.certificate, pr)[0])

    def test_face_zeros_need_facial_reduction(self):
        self.check("wo1")

    def test_boundary_noise_points_are_ignored(self):
        self.check("wo3")

    def test_mixed_sign_hypothesis_still_solves(self):
        # 3 - a >= 0 has a negative coefficient: no weighted pruning
        pr, res = run("a, b", "a>=0, 3-a>=0",
                      "a*(3-a)*(a-b)^2 + (a*b-1)^2 + a*(3-a)")
        self.assertEqual(res.status, "PROVED")
        self.assertTrue(verify(res.certificate, pr)[0])


if __name__ == "__main__":
    unittest.main()
