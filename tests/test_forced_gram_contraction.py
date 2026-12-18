"""Exact forced Gram contraction: forced zeros, proportional features and
Cauchy saturation decide small SOS certificates with no SDP solver."""
import unittest
from fractions import Fraction as Fr
from types import SimpleNamespace
from unittest import mock

import sympy as sp

from szl import sdp_gram, time_budget
from szl import sparse_poly as sp_
from szl.certificate import verify
from szl.column_generator import ColumnGenerator
from szl import forced_gram_certificate as fgcert
from szl.forced_gram_certificate import exact_columns, fallback
from szl.forced_gram_contraction import contract, size
from szl.problem_parser import build_problem
from szl.sos_solver import solve_core
from szl.zero_search import find_zero_points


def mono(*e):
    return {tuple(e): Fr(1)}


def poly(expr, gens):
    return sp_.from_sympy(sp.sympify(expr), gens)


def setup(n, D, blocks, P):
    gen = SimpleNamespace(n=n, D=D)
    build = lambda bl: sdp_gram._unknowns(gen, bl, [], [])
    return build, contract(blocks, build, P)


def squares(found, weights):
    """{(weight ids, lambda * q^2 as a sparse poly)} and their exact sum."""
    cols, lam = found
    total, parts = {}, []
    for k, c in enumerate(cols):
        sq = sp_.scale(sp_.mul(c.q, c.q), lam[k])
        parts.append(sq)
        term = sq
        for i in c.weight:
            term = sp_.mul(term, weights[i])
        total = sp_.add(total, term)
    return parts, total


X, Y, Z, T = sp.symbols("x y z t")
G4 = (X, Y, Z, T)
COLLISION = "4*x^2*y^2+9*z^2*t^2+16*x^2*z^2+25*y^2*t^2+{}*x*y*z*t"
NEWTON = [mono(1, 1, 0, 0), mono(1, 0, 1, 0), mono(0, 1, 0, 1),
          mono(0, 0, 1, 1)]                 # xy, xz, yt, zt


class Collision(unittest.TestCase):

    def setUp(self):
        time_budget.start(None)     # no deadline left over from another test

    def test_saturated_cross_term_gives_two_exact_squares(self):
        P = poly(COLLISION.format(52), G4)
        build, state = setup(4, 4, [((), mono(0, 0, 0, 0), NEWTON)], P)
        self.assertEqual(size(state[0]), 2)
        parts, total = squares(exact_columns(state, build, P), [])
        self.assertEqual(total, P)
        want = [poly("(2*x*y+3*z*t)^2", G4), poly("(4*x*z+5*y*t)^2", G4)]
        self.assertCountEqual(parts, want)

    def test_unsaturated_row_forces_nothing(self):
        # 2*23/4 + 2*79/4 = 51 < 2*6 + 2*20: the cross entries stay free, so
        # nothing is contracted; a guessed singular minor may still give an
        # exact certificate, which must then be a true identity
        P = poly(COLLISION.format(51), G4)
        build, state = setup(4, 4, [((), mono(0, 0, 0, 0), NEWTON)], P)
        self.assertEqual(size(state[0]), 4)
        self.assertEqual(len(state[3]), 8)      # 4 diagonals, 4 zeros
        found = exact_columns(state, build, P)
        if found is not None:
            self.assertEqual(squares(found, [])[1], P)
        with mock.patch.object(fgcert, "MAX_GUESSES", 0):
            self.assertIsNone(exact_columns(state, build, P))

    def test_target_beyond_cauchy_bounds_is_infeasible(self):
        P = poly(COLLISION.format(53), G4)
        self.assertIsNone(setup(4, 4, [((), mono(0, 0, 0, 0), NEWTON)],
                                P)[1])

    def test_no_cvxpy_route_solves_collision_end_to_end(self):
        problem = build_problem("x,y,z,t", "", COLLISION.format(52))
        lines = []
        with mock.patch.object(sdp_gram, "cp", None):
            res = solve_core(problem, max_tier=0, log=lines.append)
        self.assertEqual(res.status, "PROVED", res.message)
        self.assertTrue(verify(res.certificate, problem)[0])
        self.assertTrue(any("co Gram chính xác" in l for l in lines))


class Rules(unittest.TestCase):
    G2 = (X, Y)

    def test_forced_zero_diagonal_drops_the_feature(self):
        # x^2 z^2 is absent from P and only (xz)^2 makes it: xz is dropped
        P = poly("(x^2+y^2)^2", G4)
        basis = [mono(2, 0, 0, 0), mono(1, 1, 0, 0), mono(0, 2, 0, 0),
                 mono(1, 0, 1, 0)]
        build, state = setup(4, 4, [((), mono(0, 0, 0, 0), basis)], P)
        self.assertNotIn(mono(1, 0, 1, 0), state[0][0][2])
        parts, total = squares(exact_columns(state, build, P), [])
        self.assertEqual(total, P)

    def test_singular_forced_minor_merges_proportional_features(self):
        P = poly("(x^2+x*y)^2", self.G2)
        build, state = setup(2, 4, [((), mono(0, 0),
                                     [mono(2, 0), mono(1, 1)])], P)
        self.assertEqual(state[0][0][2], [poly("x^2+x*y", self.G2)])
        parts, total = squares(exact_columns(state, build, P), [])
        self.assertEqual(parts, [P])

    def test_monomial_weight_block(self):
        # W = x (hypothesis x >= 0): x*(x+y)^2 + x*(x-2*y)^2 has a 2x2 Gram
        # that is fully forced; with x*(x+y)^2 alone it has rank 1
        W = poly("x", self.G2)
        for expr, n_sq in (("x*(x+y)^2", 1), ("x*(x+y)^2+x*(x-2*y)^2", 2)):
            P = poly(expr, self.G2)
            build, state = setup(2, 3, [((0,), W, [mono(1, 0), mono(0, 1)])],
                                 P)
            found = exact_columns(state, build, P)
            parts, total = squares(found, [W])
            self.assertEqual(total, P)
            self.assertEqual(len(parts), n_sq)
            self.assertTrue(all(c.weight == (0,) for c in found[0]))

    def test_multiplier_unknowns_are_bounded_below(self):
        # (1 + mu*y^2) * x^4 = SOS over [x^2, x^2*y]: mu enters the linear
        # map with a polynomial in its kind; the low-rank guess gives mu = 0
        P, m = poly("x^4", self.G2), poly("y^2", self.G2)
        gen = SimpleNamespace(n=2, D=6)
        build = lambda bl: sdp_gram._unknowns(
            gen, bl, [], [(m, sp_.scale(sp_.mul(m, P), -1))])
        state = contract([((), mono(0, 0), [mono(2, 0), mono(2, 1)])],
                         build, P)
        cols, lam = exact_columns(state, build, P)
        self.assertEqual([c.kind for c in cols], ["sq"])
        self.assertEqual(sp_.scale(sp_.mul(cols[0].q, cols[0].q), lam[0]), P)

    def test_shrunk_blocks_go_back_to_the_sdp(self):
        # x^4 + 3x^2y^2 + y^4: xz is dropped exactly, the rest stays free;
        # with guessing off the smaller blocks go to the SDP
        P = poly("x^4+3*x^2*y^2+y^4", G4)
        basis = [mono(2, 0, 0, 0), mono(1, 1, 0, 0), mono(0, 2, 0, 0),
                 mono(1, 0, 1, 0)]
        build, _ = setup(4, 4, [], P)
        seen = []
        with mock.patch.object(fgcert, "MAX_GUESSES", 0):
            fallback([((), mono(0, 0, 0, 0), basis)], build, P,
                     lambda s: None, lambda bl: seen.append(size(bl)))
        self.assertEqual(seen, [3])


def generator(names, expr):
    gens = sp.symbols(names)
    P = poly(expr, gens)
    zeros, _ = find_zero_points(gens, P, [], [], True)
    return ColumnGenerator(gens, P, [], [], True, zeros), P


class LowRankWithoutCvxpy(unittest.TestCase):

    def setUp(self):
        time_budget.start(None)     # no deadline left over from another test

    def check(self, expr):
        gen, P = generator("x y z", expr)
        with mock.patch.object(sdp_gram, "cp", None):
            found = sdp_gram.sdp_columns(gen, P, [], [], lambda s: None)
        self.assertIsNotNone(found, expr)
        self.assertEqual(squares(found, [])[1], P)

    def test_square_of_the_schur_quadric(self):
        self.check("expand((x^2+y^2+z^2-x*y-y*z-z*x)^2)")

    def test_two_squares_sharing_the_zero_x_y_z(self):
        self.check("expand((x^2+y^2+z^2-x*y-y*z-z*x)^2"
                   "+(x*y+y*z+z*x-x^2-y^2-z^2+(x-y)*(y-z))^2)")

    def test_end_to_end_without_cvxpy(self):
        problem = build_problem(
            "x,y,z", "", "(x^2+y^2+z^2-x*y-y*z-z*x)^2+(x*y+y*z+z*x-x^2)^2")
        with mock.patch.object(sdp_gram, "cp", None):
            res = solve_core(problem, max_tier=0, log=lambda s: None)
        self.assertEqual(res.status, "PROVED", res.message)
        self.assertTrue(verify(res.certificate, problem)[0])


if __name__ == "__main__":
    unittest.main()
