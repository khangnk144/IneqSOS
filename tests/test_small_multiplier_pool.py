"""Small positive multipliers M = 1 + sum mu_i m_i: root-degree propagation
for multiplier columns, the B = 1 pool, and verifier replay/guards on the
dehomogenised Motzkin polynomial P = x^4 + x^2 + z^6 - 3x^2z^2."""
import importlib.util
import unittest
from unittest import mock

import sympy as sp

from szl import search_options, sparse_poly as sp_, time_budget
from szl.certificate import Certificate, Term, _check_den, verify
from szl.column_generator import Column, ColumnGenerator
from szl.multiplier_schedule import (multiplier_schedule,
                                     small_multiplier_pools,
                                     try_small_multipliers)
from szl.problem_parser import build_problem
from szl.sos_solver import solve_core

QUIET = lambda *_: None
MOTZKIN_X_Z = "x^4+x^2+z^6-3*x^2*z^2"


def mult_column(m, P, gens):
    return Column(sp_.from_sympy(sp.expand(-m * P), gens), 'mult',
                  q=sp_.from_sympy(m, gens), rank=(0,))


class DegreePropagation(unittest.TestCase):
    def setUp(self):
        self.x, self.z = sp.symbols("x z")

    def generator(self, P, homog, eqs=()):
        gens = [self.x, self.z]
        hs = [sp_.from_sympy(h, gens) for h in eqs]
        return ColumnGenerator(gens, sp_.from_sympy(P, gens), [], hs, homog,
                               [])

    def test_unit_base_raises_root_degree_to_m_times_p(self):
        P = self.x**4 + self.x**2 + self.z**6 - 3 * self.x**2 * self.z**2
        gen = self.generator(P, False)
        self.assertEqual(gen.D, 6)
        gen.add_column(mult_column(self.x**2, P, [self.x, self.z]))
        self.assertEqual(gen.D, 8)              # deg(x^2 * P), not deg(P)

    def test_mixed_degrees_turn_off_homogeneous_roots(self):
        P = self.x**2 * self.z**2 + self.z**4      # a form
        gen = self.generator(P, True)
        gen.add_column(mult_column(self.x**2, P, [self.x, self.z]))
        self.assertEqual(gen.D, 6)
        self.assertFalse(gen.homog)
        self.assertEqual(gen._q_degrees(0), [0, 1, 2, 3])

    def test_degree_matched_multiplier_keeps_legacy_layout(self):
        # B = x^2 + z^2 with m = x^2: deg(m*P) = deg(B*P), as every
        # pre-existing schedule produces
        P = self.x**2 * self.z**2 + self.z**4
        BP = sp.expand((self.x**2 + self.z**2) * P)
        gen = self.generator(BP, True)
        gen.add_column(mult_column(self.x**2, P, [self.x, self.z]))
        self.assertEqual((gen.D, gen.homog), (6, True))

    def test_equality_multiples_follow_the_raised_degree(self):
        P, h = self.x**2 + 1, self.x * self.z - 1
        search_options.extra_degree = 1
        try:
            gen = self.generator(P, False, [h])
            self.assertEqual(gen.D, 3)
            gen.add_column(mult_column(self.z**4, P, [self.x, self.z]))
            self.assertEqual(gen.D, 7)          # 6 + the same ladder raise
        finally:
            search_options.extra_degree = 0
        top = max(sum(c.eq_mono) for c in gen.columns if c.kind == 'eq')
        self.assertEqual(top, 5)                # monomial * h reaches D


class SmallPool(unittest.TestCase):
    def test_real_space_pool_is_variable_squares(self):
        prob = build_problem("x,z", "", MOTZKIN_X_Z)
        x, z = prob.gens
        pools = dict(small_multiplier_pools(prob))
        self.assertEqual(pools[2], [x**2, z**2])
        self.assertIn(x**2 * z**2, pools[4])

    def test_orthant_pool_has_coordinates_and_hypothesis_products(self):
        prob = build_problem("a,b", "a>=0,b>=0", "a^2-a*b+1")
        a, b = prob.gens
        pool = dict(small_multiplier_pools(prob))[2]
        for m in (a, b, a * b, a**2):
            self.assertIn(m, pool)

    def test_no_pool_for_forms_on_cones(self):
        # the lowest-degree part of (1 + ...)*P = SOS already proves P
        prob = build_problem("x,y,z", "",
                             "x^4*y^2+x^2*y^4+z^6-3*x^2*y^2*z^2")
        self.assertEqual(small_multiplier_pools(prob), [])

    def test_every_pool_denominator_passes_the_verifier(self):
        # 1 + sum mu_i m_i must pass the verifier's own denominator test for
        # any mu_i >= 0, so mixing x (x >= 0) with z^4 or using 1 - x is out
        for hyps in ("", "x>=0", "x>=0,1-x>=0", "x-y>=0,y>=0"):
            prob = build_problem("x,y,z", hyps, MOTZKIN_X_Z + "+y^2+x")
            pools = small_multiplier_pools(prob)
            self.assertTrue(pools, hyps)
            for cap, pool in pools:
                for M in [1 + sp.Add(*pool)] + [1 + m for m in pool]:
                    ok, _ = _check_den(Certificate([], den=M), prob,
                                       sp.Integer(1))
                    self.assertTrue(ok, (hyps, cap, M))

    def test_mixed_entries_go_to_separate_pools(self):
        prob = build_problem("x,z", "x>=0,1-x>=0", MOTZKIN_X_Z)
        x, z = prob.gens
        cap2 = [pool for cap, pool in small_multiplier_pools(prob) if cap == 2]
        self.assertEqual(cap2, [[x**2, z**2], [x**2, x]])
        self.assertNotIn(1 - x, sum(cap2, []))


class MotzkinChart(unittest.TestCase):
    def setUp(self):
        self.prob = build_problem("x,z", "", MOTZKIN_X_Z)
        self.x, self.z = self.prob.gens
        time_budget.start(120)

    def tearDown(self):
        time_budget.start(None)

    def reference(self, den, scale=1):
        x, z = self.x, self.z
        qs = [x * (x**2 + 1 - 2 * z**2), z * (x**2 - z**2), x * z * (1 - z**2)]
        return Certificate([Term(sp.Integer(1), [], sp.expand(scale * q))
                            for q in qs], den=den)

    def test_unit_base_finds_one_plus_x_squared(self):
        with mock.patch("szl.sdp_gram.cp", None):     # exact LP, no CVXPY
            res = solve_core(self.prob, log=QUIET,
                             multiplier=(sp.Integer(1), [self.x**2]))
        self.assertEqual(res.status, "PROVED", res.message)
        self.assertEqual(sp.expand(res.certificate.den - 1 - self.x**2), 0)
        self.assertTrue(verify(res.certificate, self.prob)[0])

    def test_route_picks_a_one_variable_multiplier(self):
        # the B = 1 + x^2 + z^2 schedule cannot drop a variable; here the LP
        # may (1 + z^2 also works: (1 + z^2)P is SOS too)
        res = try_small_multipliers(self.prob, 4, QUIET)
        self.assertEqual(res.status, "PROVED", res.message)
        den = sp.Poly(res.certificate.den, self.x, self.z)
        self.assertEqual((den.total_degree(), len(den.terms())), (2, 2))
        self.assertTrue(verify(res.certificate, self.prob)[0])

    def test_without_degree_propagation_the_same_search_fails(self):
        # LP only: with roots capped at deg P = 6 no column can balance the
        # degree-8 part of x^2*P, in any tier
        with mock.patch.object(ColumnGenerator, "cover_multiplier",
                               lambda self, poly: None), \
                mock.patch("szl.sos_solver.sdp_columns", return_value=None):
            res = solve_core(self.prob, max_tier=2, log=QUIET,
                             multiplier=(sp.Integer(1), [self.x**2]))
        self.assertEqual(res.status, "UNKNOWN")

    def test_reference_identity_replays(self):
        ok, msg = verify(self.reference(1 + self.x**2), self.prob)
        self.assertTrue(ok, msg)

    def test_mutated_denominator_is_rejected(self):
        ok, _ = verify(self.reference(1 + 2 * self.x**2), self.prob)
        self.assertFalse(ok)                    # identity no longer holds

    def test_denominator_vanishing_on_a_line_is_rejected(self):
        # x^2 (1 + x^2) P = sum (x q)^2 is a true identity, but the
        # denominator is 0 on the whole line x = 0
        ok, msg = verify(self.reference(self.x**2 * (1 + self.x**2), self.x),
                         self.prob)
        self.assertFalse(ok)
        self.assertIn("mẫu", msg)

    def test_denominator_zero_only_at_origin_uses_the_origin_guard(self):
        x, z = self.x, self.z
        cert = self.reference(sp.expand((x**2 + z**2) * (1 + x**2)))
        cert.terms = [Term(t.coef, [], sp.expand(v * t.q))
                      for t in cert.terms for v in (x, z)]
        ok, msg = verify(cert, self.prob)
        self.assertTrue(ok, msg)
        self.assertIn("gốc", msg)               # F(0) checked directly


HAVE_CVXPY = importlib.util.find_spec("cvxpy") is not None
# P(x - 1, z - 1) for the chart above: zeros moved off the origin.  The
# full pre-existing schedule ends UNKNOWN on it (every route exhausted,
# about 130 s); the B = 1 pool of degree <= 4 proves it.
SHIFTED = ("x^4-4*x^3-3*x^2*z^2+6*x^2*z+4*x^2+6*x*z^2-12*x*z+z^6-6*z^5"
           "+15*z^4-20*z^3+12*z^2")


@unittest.skipUnless(HAVE_CVXPY, "the Gram step that finds it needs cvxpy")
class ShiftedChartCoverage(unittest.TestCase):
    def setUp(self):
        self.prob = build_problem("x,z", "", SHIFTED)
        time_budget.start(300)

    def tearDown(self):
        time_budget.start(None)

    def test_unit_base_quartic_pool_proves_it(self):
        pool = dict(small_multiplier_pools(self.prob))[4]
        res = solve_core(self.prob, max_tier=1, log=QUIET,
                         multiplier=(sp.Integer(1), pool))
        self.assertEqual(res.status, "PROVED", res.message)
        self.assertTrue(verify(res.certificate, self.prob)[0])

    def test_half_plane_quartic_pool_proves_it(self):
        # with x >= 0 a single cap-4 pool held x*z^2 and x^3 next to z^4: the
        # LP picked a mix whose 1 + sum mu_i m_i the verifier cannot prove
        # positive, so the attempt was rejected; the even-exponent pool alone
        # gives a certificate it accepts
        prob = build_problem("x,z", "x>=0", SHIFTED)
        x, z = prob.gens
        pool = [p for cap, p in small_multiplier_pools(prob) if cap == 4][0]
        self.assertNotIn(x * z**2, pool)
        res = solve_core(prob, max_tier=4, log=QUIET,
                         multiplier=(sp.Integer(1), pool))
        self.assertEqual(res.status, "PROVED", res.message)
        self.assertTrue(verify(res.certificate, prob)[0])

    def test_same_degree_legacy_multiplier_proves_it_too(self):
        # it used to end UNKNOWN: SCS run to 200000 iterations drifted to
        # t = -415 on this SDP; stopped at 20000 it gives an interior point
        # (t ~ 0.2) that rounds to an exact certificate
        B, ms = multiplier_schedule(self.prob)[1]      # (1 + x^2 + z^2)^2
        res = solve_core(self.prob, max_tier=1, log=QUIET, multiplier=(B, ms))
        self.assertEqual(res.status, "PROVED", res.message)
        self.assertTrue(verify(res.certificate, self.prob)[0])


if __name__ == "__main__":
    unittest.main()
