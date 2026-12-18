"""Kernels from approximate (float) equality points: points next to the
locus where every basis monomial vanishes must not turn into O(1) noise
rows, and the rank must be read at the root accuracy (~1e-9), not 1e-9 of
the largest singular value."""
import unittest

import numpy as np
import sympy as sp

from szl.certificate import verify
from szl.conjugate_point_kernel import rational_kernel, restricts
from szl import sdp_gram
from tests.test_end_to_end import run

x, y, z, t = sp.symbols("x y z t", real=True)
MONS = [(1, 1, 0, 0), (1, 0, 1, 0), (0, 1, 0, 1), (0, 0, 1, 1)]  # xy xz yt zt
SQUARES = [2*x*y + 3*z*t, 4*x*z + 5*y*t]
TARGET = "4*x^2*y^2+9*z^2*t^2+16*x^2*z^2+25*y^2*t^2+{}*x*y*z*t"


def _common_zeros(rng, count, noise):
    """Float points where 2xy+3zt = 4xz+5yt = 0 (y^2 = 6/5 z^2, irrational),
    scaled to max |coordinate| 1 and perturbed like a numerical minimiser."""
    out = []
    for _ in range(count):
        zz, tt = 1.0, rng.uniform(-2, 2)
        yy = rng.choice([-1, 1]) * np.sqrt(1.2) * zz
        p = np.array([-3 * zz * tt / (2 * yy), yy, zz, tt])
        p /= np.abs(p).max()
        out.append(tuple(p + rng.normal(0, noise, 4)))
    return out


def _near_vanishing_locus(rng, count):
    """Points with x, t ~ 1e-11 (true value 0): every basis monomial is
    ~1e-11 there, so the point restricts nothing."""
    return [(rng.normal(0, 3e-11), rng.uniform(-1, 1), 1.0,
             rng.normal(0, 3e-11)) for _ in range(count)]


class NoisyKernel(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(7)

    def test_noise_rows_near_vanishing_locus_are_ignored(self):
        good = _common_zeros(self.rng, 8, 1e-10)
        bad = _near_vanishing_locus(self.rng, 4)
        self.assertFalse(any(restricts(MONS, p) for p in bad))
        self.assertTrue(all(restricts(MONS, p) for p in good))
        basis = rational_kernel(MONS, [], good + bad)
        self.assertIsNotNone(basis)
        self.assertEqual(len(basis), 2)
        want = sp.Matrix([[2, 0, 0, 3], [0, 4, 5, 0]])
        self.assertEqual(sp.Matrix(basis).col_join(want).rank(), 2)

    def test_only_negligible_points_give_no_kernel(self):
        self.assertIsNone(rational_kernel(
            MONS, [], _near_vanishing_locus(self.rng, 6)))

    def test_noisy_generic_points_give_no_fake_kernel(self):
        pts = [tuple(self.rng.uniform(-1, 1, 4)) for _ in range(3)]
        self.assertIsNone(rational_kernel(MONS, [], pts))


@unittest.skipIf(sdp_gram.cp is None, "cvxpy not installed")
class EndToEnd(unittest.TestCase):

    def _proved(self, k):
        problem, res = run("x,y,z,t", "", TARGET.format(k), time_limit=120)
        self.assertEqual(res.status, "PROVED", res.message)
        ok, msg = verify(res.certificate, problem)
        self.assertTrue(ok, msg)
        return res.certificate

    def test_two_square_identity_is_found(self):
        cert = self._proved(52)
        self.assertEqual(len(cert.terms), 2)
        for term in cert.terms:
            ratios = [sp.cancel(term.q / s) for s in SQUARES]
            self.assertTrue(any(r.is_number and r != 0 for r in ratios),
                            term.q)

    def test_positive_definite_neighbour_is_not_forced_into_two_squares(self):
        # Gram on xy, xz, yt, zt: entries a (xy,zt) + b (xz,yt) = 51/2 with
        # a <= 6, b <= 20, so at least one 2x2 block is nonsingular: rank >= 3
        cert = self._proved(51)
        self.assertTrue(cert.den.is_number)
        self.assertGreaterEqual(len(cert.terms), 3)


if __name__ == "__main__":
    unittest.main()
