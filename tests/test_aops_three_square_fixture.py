"""AoPS c6h2694804 (post #9): x,y,z > 0,
F = x(x/y-y/z)(x/y-y/z-3) + y(y/z-z/x)(y/z-z/x-3) + z(z/x-x/y)(z/x-x/y-3).

With D = x^2 y^2 z^2 and P = D (y+z) F (a polynomial of degree 8):
    P = x*y*B^2 + x*z*C^2 + H^2.
The reference certificate is used here only for exact replay through the
independent verifier; it is never handed to the search.  The irrational
equality points of F (one cyclic orbit, the three Galois conjugates of a
cubic) are found only 2 of 3 by the minimiser for the non-cyclic P; the
rational kernel at 2 conjugates does not exist, so the missing one is
recovered as a coordinate permutation that is itself a zero of P.

The slow baseline run for F runs only with SOS_SLOW_TESTS=1."""
import os
import unittest

import sympy as sp

from szl.certificate import Certificate, Term, verify
from szl.problem_parser import build_problem

F_TEXT = ("x*(x/y-y/z)*(x/y-y/z-3) + y*(y/z-z/x)*(y/z-z/x-3)"
          " + z*(z/x-x/y)*(z/x-x/y-3)")
DOMAIN = "x>0, y>0, z>0"
SLOW = os.environ.get("SOS_SLOW_TESTS") == "1"


def _parts(x, y, z):
    B = x**2*z - x*y**2 - x*y*z - x*z**2 + 2*y*z**2
    C = x**2*z - 2*x*y**2 + x*y*z + y**2*z - y*z**2
    H = (x**2*y*z - x**2*z**2 - x*y**3 + x*y**2*z - 2*x*y*z**2
         + y**2*z**2 + y*z**3)
    return B, C, H


def _term(weights, q, coef=1):
    return Term(sp.Integer(coef), [(g, g, str(g)) for g in weights], q)


def _reference(problem, den, coefs=(1, 1, 1), b_weight=None):
    x, y, z = problem.gens
    B, C, H = _parts(x, y, z)
    return Certificate([_term(b_weight or [x, y], B, coefs[0]),
                        _term([x, z], C, coefs[1]),
                        _term([], H, coefs[2])], den=den)


def _expanded_P():
    x, y, z = sp.symbols("x y z")
    F = sp.sympify(F_TEXT)
    return sp.expand(sp.cancel(x**2 * y**2 * z**2 * (y + z) * F))


class AopsIdentity(unittest.TestCase):
    def test_three_square_identity_is_exact(self):
        x, y, z = sp.symbols("x y z")
        B, C, H = _parts(x, y, z)
        self.assertEqual(
            sp.expand(_expanded_P() - (x*y*B**2 + x*z*C**2 + H**2)), 0)


class AopsVerifierReplay(unittest.TestCase):
    """The same three squares prove each way of entering the problem; only
    the denominator Den of F = [sum]/Den changes."""

    def check(self, text, den_of):
        problem = build_problem("x,y,z", DOMAIN, text)
        x, y, z = problem.gens
        ok, msg = verify(_reference(problem, den_of(x, y, z)), problem)
        self.assertTrue(ok, msg)
        return problem

    def test_F_with_denominator_D_times_y_plus_z(self):
        self.check(F_TEXT, lambda x, y, z: x**2 * y**2 * z**2 * (y + z))

    def test_y_plus_z_times_F_with_denominator_D(self):
        self.check(f"(y+z)*({F_TEXT})", lambda x, y, z: x**2 * y**2 * z**2)

    def test_expanded_P_with_denominator_one(self):
        self.check(str(_expanded_P()), lambda x, y, z: sp.Integer(1))

    def test_changed_coefficient_is_rejected(self):
        problem = build_problem("x,y,z", DOMAIN, str(_expanded_P()))
        ok, msg = verify(_reference(problem, 1, coefs=(1, 1, 2)), problem)
        self.assertFalse(ok)
        self.assertIn("Khai triển", msg)

    def test_wrong_weight_is_rejected(self):
        problem = build_problem("x,y,z", DOMAIN, str(_expanded_P()))
        x, y, z = problem.gens
        ok, _ = verify(_reference(problem, 1, b_weight=[y, z]), problem)
        self.assertFalse(ok)

    def test_weight_without_its_hypothesis_is_rejected(self):
        problem = build_problem("x,y,z", "x>0, z>0", str(_expanded_P()))
        ok, msg = verify(_reference(problem, 1), problem)
        self.assertFalse(ok)
        self.assertIn("Trọng số", msg)


def _sdp_blocks_of_P():
    """The Gram blocks sdp_gram builds for P, set up as Search.lp_terms does."""
    from szl import sparse_poly as sp_
    from szl.column_generator import ColumnGenerator
    from szl.numeric_equality_points import (close_under,
                                             complete_permutations,
                                             numeric_zeros)
    from szl.sdp_gram import _blocks
    from szl.symmetry import find_group
    from szl.zero_search import find_zero_points
    problem = build_problem("x,y,z", DOMAIN, str(_expanded_P()))
    gens = problem.gens
    P = sp_.from_sympy(_expanded_P().subs(
        dict(zip(sp.symbols("x y z"), gens))), gens)
    ws = [sp_.from_sympy(g, gens) for g in gens]
    zeros, neg = find_zero_points(gens, P, ws, [], True)
    assert neg is None
    group = find_group(3, P, ws, [])
    approx = close_under(numeric_zeros(gens, P, ws, [], True, zeros),
                         group, True)
    approx = complete_permutations(gens, P, ws, [], True, zeros, approx, group)
    gen = ColumnGenerator(gens, P, ws, [], True, zeros, (), approx, 0, group)
    return problem, _blocks(gen)


class AopsGramModel(unittest.TestCase):
    def test_xy_block_of_P_represents_B(self):
        """With only 2 of the 3 conjugate equality points rational_kernel
        returns None and sdp_gram._blocks drops every Gram block; with the
        permutation-completed points the x*y block keeps B."""
        problem, blocks = _sdp_blocks_of_P()
        x, y, z = problem.gens
        B = sp.Poly(_parts(x, y, z)[0], *problem.gens)
        xy = next((Z for ids, _, Z in blocks if ids == (0, 1)), None)
        self.assertIsNotNone(xy, "no Gram block for weight x*y")
        mons = sorted({m for v in xy for m in v} | set(B.monoms()))
        M = sp.Matrix([[sp.Rational(v.get(m, 0)) for v in xy] for m in mons])
        rhs = sp.Matrix([B.coeff_monomial(m) for m in mons])
        M.gauss_jordan_solve(rhs)        # raises ValueError if B not in span


@unittest.skipUnless(SLOW, "whole solver run (~30-60 s): SOS_SLOW_TESTS=1")
class AopsSolverBaseline(unittest.TestCase):
    def test_F_is_proved_in_nice_mode(self):
        from szl.strategies import solve
        problem = build_problem("x,y,z", DOMAIN, F_TEXT)
        res = solve(problem, log=lambda *_: None, nice=True, time_limit=300,
                    lemmas=False, symmetric=False)
        self.assertEqual(res.status, "PROVED", res.message)
        self.assertTrue(verify(res.certificate, problem)[0])
        # baseline at the time of writing: 5 squares, Den = 2 D (x+y+z)
        self.assertLessEqual(len(res.certificate.terms), 5)


class AopsSolverThreeSquares(unittest.TestCase):
    """Whole solver run, ~25 s: the direct search finds the three squares."""

    def test_expanded_P_is_proved_in_nice_mode(self):
        from szl.strategies import solve
        problem = build_problem("x,y,z", DOMAIN, str(_expanded_P()))
        res = solve(problem, log=lambda *_: None, nice=True, time_limit=300,
                    lemmas=False, symmetric=False)
        self.assertEqual(res.status, "PROVED", res.message)
        self.assertTrue(verify(res.certificate, problem)[0])
        self.assertLessEqual(len(res.certificate.terms), 3)


if __name__ == "__main__":
    unittest.main()
