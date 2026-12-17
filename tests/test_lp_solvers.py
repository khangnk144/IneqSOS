"""LP layer regression tests, taken from the hand traces in the spec PDF."""
import unittest
from fractions import Fraction as Fr

from szl.exact_phase_one import phase_one
from szl.lpsolve_heuristic import CYCLE, FEASIBLE, lpsolve


class LpsolvePortTest(unittest.TestCase):
    def test_trace_page_17(self):
        # u+2v=1, u+3v+2w=2 ; vars u=0, v=1, w=2  -> (0, 1/2, 1/4)
        rows = [(-1, {0: 1, 1: 2}), (-2, {0: 1, 1: 3, 2: 2})]
        status, sol = lpsolve(rows)
        self.assertEqual(status, FEASIBLE)
        full = [sol.get(i, 0) for i in range(3)]
        self.assertEqual(full, [0, Fr(1, 2), Fr(1, 4)])

    def test_cycle_page_26_detected(self):
        t = Fr(1, 10)
        rows = [
            (-44, {0: 1, 2: 2, 4: 3, 5: -6, 6: 44 * t}),
            (-45, {1: 1, 2: 2, 4: Fr(7, 2), 5: -10, 6: 45 * t}),
            (-55, {3: 1, 2: 2, 4: Fr(9, 2), 5: -13, 6: 55 * t}),
            (-26, {2: 1, 4: 2, 5: -6, 6: 26 * t}),
        ]
        status, _ = lpsolve(rows, max_iter=100)
        self.assertEqual(status, CYCLE)

    def test_phase_one_solves_cycle_example(self):
        t = Fr(1, 10)
        cols = [{0: 1}, {1: 1}, {0: 2, 1: 2, 2: 2, 3: 1}, {2: 1},
                {0: 3, 1: Fr(7, 2), 2: Fr(9, 2), 3: 2}, {0: -6, 1: -10, 2: -13, 3: -6},
                {0: 44 * t, 1: 45 * t, 2: 55 * t, 3: 26 * t}]
        b = {0: Fr(44), 1: Fr(45), 2: Fr(55), 3: Fr(26)}
        status, x = phase_one(cols, b, 4)
        self.assertEqual(status, "FEASIBLE")
        for i in range(4):
            self.assertEqual(sum(c.get(i, 0) * v for c, v in zip(cols, x)), b[i])


class FarkasTest(unittest.TestCase):
    def test_infeasible_then_feasible_page_19(self):
        b = {0: Fr(1), 1: Fr(2)}
        cols = [{0: Fr(1), 1: Fr(1)}, {0: Fr(2), 1: Fr(3)}]
        status, y = phase_one(cols, b, 2)
        self.assertEqual(status, "INFEASIBLE")
        self.assertLess(y[0] * 1 + y[1] * 2, 0)
        status, x = phase_one(cols + [{1: Fr(2)}], b, 2)
        self.assertEqual(status, "FEASIBLE")
        self.assertEqual(x[0] + 2 * x[1], 1)
        self.assertEqual(x[0] + 3 * x[1] + 2 * x[2], 2)


if __name__ == "__main__":
    unittest.main()
