"""Irrational (conjugate) equality points, invariant kernels, the Schur lemma
library, and integer scaling of the homogenised target."""
import unittest

import numpy as np
import sympy as sp

from szl.certificate import verify
from szl.conjugate_point_kernel import invariant_kernel, rational_kernel
from szl.nice_solution import is_nice
from szl.problem_parser import build_problem
from szl import sparse_poly as sp_, time_budget
from tests.test_end_to_end import run

a, b, c = sp.symbols("a b c", real=True)
_x = 2 + 2 * np.cos(np.deg2rad([20, 140, 260]))      # roots of one cubic
ORBIT = [(_x[2], _x[1], _x[0]), (_x[1], _x[0], _x[2]), (_x[0], _x[2], _x[1])]


def _poly(vec, mons):
    return sum(k * a**m[0] * b**m[1] * c**m[2] for k, m in zip(vec, mons))


class ConjugateKernel(unittest.TestCase):

    def test_kernel_of_irrational_orbit_is_rational_and_short(self):
        mons = sp_.monomials_of_degree(3, 2)
        basis = rational_kernel(mons, [], ORBIT)
        self.assertEqual(len(basis), 3)
        self.assertTrue(all(max(map(abs, v)) <= 3 for v in basis))  # LLL
        q = a*b - 4*a*c + b**2 - 3*b*c + 2*c**2    # vanishes on the orbit
        span = sp.Matrix([[sp.Poly(_poly(v, mons), a, b, c).coeff_monomial(
            a**m[0] * b**m[1] * c**m[2]) for m in mons] for v in basis])
        qv = sp.Matrix([[sp.Poly(q, a, b, c).coeff_monomial(
            a**m[0] * b**m[1] * c**m[2]) for m in mons]])
        self.assertEqual(span.col_join(qv).rank(), 3)

    def test_single_point_gives_no_fake_rational_kernel(self):
        mons = sp_.monomials_of_degree(3, 2)
        self.assertIsNone(rational_kernel(mons, [], ORBIT[:1]))

    def test_invariant_kernel_is_small(self):
        mons = sp_.monomials_of_degree(3, 3)
        corners = [(6, 0, 0), (0, 6, 0), (0, 0, 6)]
        basis = invariant_kernel(mons, corners, ORBIT, [(0, 1, 2), (1, 2, 0),
                                                        (2, 0, 1)])
        self.assertEqual(len(basis), 2)


class EndToEnd(unittest.TestCase):

    def setUp(self):
        time_budget.start(None)     # no deadline left over from another test

    def test_cyclic_inequality_with_irrational_equality(self):
        problem, res = run("a,b,c", "a>=0,b>=0,c>=0,a+b+c=6",
                           "a/b+b/c+c/a+2*a*b*c-a*b-b*c-c*a-3")
        self.assertEqual(res.status, "PROVED", res.message)
        self.assertTrue(verify(res.certificate, problem)[0])
        self.assertTrue(is_nice(res.certificate, problem.gens))

    def test_nice_mode_uses_schur_lemma(self):
        problem, res = run("a,b,c", "a>=0,b>=0,c>=0,a+b+c=3",
                           "(a^2-b*c+4)*(b^2-c*a+4)*(c^2-a*b+4)-64"
                           "-4*(a-b)^2*(b-c)^2*(c-a)^2", nice=True,
                           lemmas=True)
        self.assertEqual(res.status, "PROVED", res.message)
        cert = res.certificate
        self.assertTrue(cert.lemmas)
        self.assertTrue(is_nice(cert, problem.gens))
        self.assertTrue(verify(cert, problem)[0])
        cert.lemmas = []                 # without its proof S1 is not allowed
        self.assertFalse(verify(cert, problem)[0])

    def test_lemmas_only_when_asked(self):
        from szl import search_options
        from szl.lemma_route import try_lemmas
        problem = build_problem("a,b,c", "a>=0,b>=0,c>=0", "a+b+c")
        search_options.set_options(use_lemmas=False)
        boom = lambda *a: self.fail("lemma proofs must not run")
        self.assertIsNone(try_lemmas(problem, 1, boom, False, boom))


if __name__ == "__main__":
    unittest.main()
