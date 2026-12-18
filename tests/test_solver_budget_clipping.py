"""Float solvers obey the solve's remaining time, pricing shares one
allowance per solve, and numerical failures (sympy LLL) or ignorable points
never cost a block."""
import math
import time
import unittest
from fractions import Fraction as Fr
from types import SimpleNamespace
from unittest import mock

import sympy as sp
from sympy.polys.matrices import DomainMatrix
from sympy.polys.matrices.exceptions import DMRankError

from szl import float_support, nice_solution, sdp_float_solve, sdp_gram
from szl import separator_pricing as spr
from szl import separator_root_proposals as srp
from szl import time_budget
from szl.conjugate_point_kernel import short_integer_basis

# lam_0 * 1 + lam_1 * 2 = 3: feasible, integer solutions exist
A, B, NROWS = [{0: Fr(1)}, {0: Fr(2)}], {0: Fr(3)}, 1


def limits(mocked):
    return [c.kwargs["options"]["time_limit"] for c in mocked.call_args_list]


class HighsLimitsFollowTheBudget(unittest.TestCase):

    def tearDown(self):
        time_budget.start(None)

    def test_without_a_limit_the_own_limits_are_unchanged(self):
        time_budget.start(None)
        with mock.patch.object(nice_solution, "milp",
                               wraps=nice_solution.milp) as m:
            nice_solution.nice_solution(A, B, NROWS, lambda lam: False)
        self.assertEqual(limits(m), [4.0])
        with mock.patch.object(float_support, "milp",
                               wraps=float_support.milp) as m:
            float_support.min_support(A, B, NROWS, [1, 1])
        self.assertEqual(limits(m), [10.0])
        with mock.patch.object(float_support, "linprog",
                               wraps=float_support.linprog) as m:
            float_support.residual_support(A, B, NROWS)
        self.assertEqual(limits(m), [5.0])

    def test_limits_are_a_share_of_the_remaining_time(self):
        with mock.patch.object(time_budget, "remaining", return_value=6.0):
            with mock.patch.object(nice_solution, "milp",
                                   wraps=nice_solution.milp) as m:
                self.assertIsNotNone(nice_solution.nice_solution(
                    A, B, NROWS, lambda lam: True))
            self.assertTrue(limits(m))
            self.assertTrue(all(t <= 2.0 for t in limits(m)))
            with mock.patch.object(float_support, "milp",
                                   wraps=float_support.milp) as m:
                float_support.min_support(A, B, NROWS, [1, 1])
            self.assertEqual(limits(m), [2.0])
            with mock.patch.object(float_support, "linprog",
                                   wraps=float_support.linprog) as m:
                float_support.residual_support(A, B, NROWS)
            self.assertEqual(limits(m), [2.0])

    def test_highs_is_skipped_with_little_time_left(self):
        # an overshoot of HiGHS past a small own limit would end the solve
        # late, so below HIGHS_FLOOR nothing starts
        with mock.patch.object(time_budget, "remaining", return_value=1.0), \
                mock.patch.object(float_support, "milp") as fm, \
                mock.patch.object(float_support, "linprog") as fl, \
                mock.patch.object(nice_solution, "milp") as nm:
            self.assertIsNone(float_support.min_support(A, B, NROWS, [1, 1]))
            self.assertIsNone(float_support.residual_support(A, B, NROWS))
            self.assertIsNone(nice_solution.nice_solution(
                A, B, NROWS, lambda lam: True))
        for m in (fm, fl, nm):
            m.assert_not_called()

    def test_nice_lp_gets_a_time_limit_only_under_a_limit(self):
        def lp_options(left):
            with mock.patch.object(time_budget, "remaining",
                                   return_value=left), \
                    mock.patch.object(nice_solution, "linprog",
                                      wraps=nice_solution.linprog) as m:
                nice_solution.nice_solution(A, B, NROWS, lambda lam: True)
            return m.call_args.kwargs.get("options")
        self.assertIsNone(lp_options(None))
        self.assertEqual(lp_options(6.0), {"time_limit": 2.0})

    def test_denominator_loop_stops_when_the_budget_runs_out(self):
        left = iter([5.0] * 3 + [0.0] * 20)      # gone after the first MILP
        with mock.patch.object(time_budget, "remaining",
                               side_effect=lambda: next(left)), \
                mock.patch.object(nice_solution, "milp",
                                  wraps=nice_solution.milp) as m:
            lam = nice_solution.nice_solution(A, B, NROWS, lambda lam: True)
        self.assertEqual(m.call_count, 1)        # only the 1/720 grid MILP
        self.assertEqual(sum(v * A[j][0] for j, v in lam.items()), 3)

    def test_no_time_left_skips_every_solver(self):
        with mock.patch.object(time_budget, "remaining", return_value=0.0), \
                mock.patch.object(float_support, "milp") as fm, \
                mock.patch.object(float_support, "linprog") as fl, \
                mock.patch.object(nice_solution, "milp") as nm:
            self.assertIsNone(float_support.min_support(A, B, NROWS, [1, 1]))
            self.assertIsNone(float_support.residual_support(A, B, NROWS))
            self.assertIsNone(nice_solution.nice_solution(
                A, B, NROWS, lambda lam: True))
        for m in (fm, fl, nm):
            m.assert_not_called()


@unittest.skipIf(sdp_float_solve.cp is None, "cvxpy not installed")
class ScsZeroTime(unittest.TestCase):

    def test_expired_deadline_skips_scs(self):
        blocks = [((), {(0,): Fr(1)}, [{(1,): Fr(1)}])]
        polys, kinds = [{(2,): Fr(1)}], [("Q", 0, 0, 0)]
        P, rows = {(2,): Fr(1)}, [(2,)]
        with mock.patch.object(time_budget, "remaining", return_value=0.0), \
                mock.patch.object(sdp_float_solve.cp.Problem, "solve") as s:
            out = sdp_float_solve.float_solution(blocks, polys, kinds, P, rows)
        self.assertEqual(out, (None, None, None))
        s.assert_not_called()

    def test_cvxpy_has_one_import_source(self):
        self.assertIs(sdp_gram.cp, sdp_float_solve.cp)


class ClipShareAndFloor(unittest.TestCase):

    def test_no_limit_keeps_the_own_limit(self):
        with mock.patch.object(time_budget, "remaining", return_value=None):
            self.assertEqual(time_budget.clip(4.0, 0.25, 3.0), 4.0)
            self.assertEqual(time_budget.clip_highs(10.0), 10.0)

    def test_share_of_what_is_left(self):
        with mock.patch.object(time_budget, "remaining", return_value=12.0):
            self.assertEqual(time_budget.clip(4.0), 4.0)
            self.assertEqual(time_budget.clip(4.0, 0.25), 3.0)
            self.assertEqual(time_budget.clip_highs(10.0), 4.0)

    def test_floor_on_what_is_left(self):
        with mock.patch.object(time_budget, "remaining", return_value=1.2):
            self.assertEqual(time_budget.clip(4.0), 1.2)
            self.assertEqual(time_budget.clip(4.0, 1.0, 1.5), 0.0)
            self.assertEqual(time_budget.clip_highs(4.0), 0.0)
        with mock.patch.object(time_budget, "remaining", return_value=0.04):
            self.assertEqual(time_budget.clip(4.0), 0.0)   # below MIN_SECONDS


class PricingAllowance(unittest.TestCase):

    def tearDown(self):
        time_budget.start(None)

    def test_allowance_never_shrinks_when_the_limit_grows(self):
        for limit, allowance in ((None, 30.0), (0, 30.0), (60, 9.0),
                                 (200, 30.0), (600, 30.0)):
            time_budget.start(limit)
            self.assertAlmostEqual(time_budget.pricing_left(), allowance,
                                   msg=f"limit {limit}")

    def test_one_call_gets_at_most_eight_seconds_and_a_share_left(self):
        time_budget.start(None)
        self.assertEqual(time_budget.pricing_cap(), 8.0)
        time_budget.charge_pricing(25.0)
        self.assertAlmostEqual(time_budget.pricing_cap(), 5.0)
        time_budget.start(600)
        with mock.patch.object(time_budget, "remaining", return_value=20.0):
            self.assertAlmostEqual(time_budget.pricing_cap(), 3.0)

    def test_start_sets_and_resets_the_allowance(self):
        time_budget.start(None)
        self.assertEqual(time_budget.pricing_left(), time_budget.PRICING_SECONDS)
        time_budget.charge_pricing(3.0)
        self.assertEqual(time_budget.pricing_left(),
                         time_budget.PRICING_SECONDS - 3.0)
        time_budget.start(100)
        self.assertAlmostEqual(time_budget.pricing_left(),
                               100 * time_budget.PRICING_SHARE)

    def test_snapshot_restores_deadline_and_allowance(self):
        time_budget.start(100)
        time_budget.charge_pricing(1.0)
        outer = time_budget.snapshot()
        time_budget.start(5)                  # a nested search
        time_budget.charge_pricing(0.5)
        time_budget.restore(outer)
        self.assertEqual(time_budget.snapshot(), outer)
        self.assertAlmostEqual(time_budget.pricing_left(),
                               100 * time_budget.PRICING_SHARE - 1.0)

    def test_calls_share_the_allowance_and_stop_at_it(self):
        time_budget.start(None)
        time_budget.charge_pricing(time_budget.PRICING_SECONDS - 0.3)

        def busy(*args):                       # works until its clock stops
            while not args[-1]():
                time.sleep(0.01)
            return spr.PricingResult("CUTOFF")
        quiet = lambda *_: None                # noqa: E731
        with mock.patch.object(spr, "_price", side_effect=busy) as body:
            t0 = time.monotonic()
            spr.price_and_resolve(None, {}, [], quiet)
            used = time.monotonic() - t0
            self.assertLess(used, 2.0)         # the 0.3 s left, not 8 s
            self.assertLess(time_budget.pricing_left(), 0.05)
            res = spr.price_and_resolve(None, {}, [], quiet)
        self.assertEqual(res.status, "SKIPPED")
        self.assertEqual(body.call_count, 1)   # the second call did no work


class LllFailureFallsBack(unittest.TestCase):

    def check(self, error):
        rows = [[1, sp.Rational(1, 2), 0], [0, 0, 1]]
        with mock.patch.object(DomainMatrix, "lll", side_effect=error):
            basis = short_integer_basis(rows)
        self.assertTrue(all(isinstance(x, int) for r in basis for x in r))
        span = sp.Matrix(rows).rowspace()
        self.assertEqual(sp.Matrix(basis).rank(), len(span))
        self.assertEqual(sp.Matrix(rows + basis).rank(), len(span))

    def test_assertion_error(self):
        self.check(AssertionError)

    def test_rank_error(self):
        self.check(DMRankError("linearly dependent"))


class PricingBlockPoints(unittest.TestCase):

    def test_point_next_to_a_boundary_zero_leaves_q_free(self):
        # W = x vanishes at the exact zero (0, 1); the float point next to
        # it is that zero reached imprecisely and forces nothing
        gen = SimpleNamespace(_q_degrees=lambda d: [1], n=2, homog=False,
                              zeros=[(0, 1)], approx=[(1e-3, 1.0)])
        mons, ints = srp.block_basis(gen, {(1, 0): Fr(1)})
        self.assertEqual(len(mons), 3)
        self.assertEqual(ints, [[int(i == j) for j in range(3)]
                                for i in range(3)])


class DroppedBlocksAreLogged(unittest.TestCase):

    def test_irrational_kernel_block_is_reported(self):
        one = {(0, 0): Fr(1)}
        gen = SimpleNamespace(
            eqs=[], zeros=[], weights=[one], n=2, homog=True,
            P={(2, 0): Fr(1), (0, 2): Fr(1)}, approx=[(1.0, math.sqrt(2))],
            _weights=lambda wf: [((), one)], _q_degrees=lambda d: [1])
        lines = []
        self.assertEqual(sdp_gram._blocks(gen, (), lines.append), [])
        self.assertEqual(lines, ["  SDP: bỏ 1 khối (không có cơ sở hữu tỉ)"])


if __name__ == "__main__":
    unittest.main()
