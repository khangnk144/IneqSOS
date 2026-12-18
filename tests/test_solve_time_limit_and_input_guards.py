"""solve() keeps to the user's time limit (the extra ordinary search in nice
mode included), leaves no global state behind even when it fails, and
duplicate variable names and a bad --time-limit are clean input errors."""
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

from szl import ordinary_incumbent, strategies, time_budget
from szl.problem_parser import build_problem
from szl.strategies import solve

QUIET = dict(log=lambda *_: None)
# nice mode cannot finish this one in a few seconds
SLOW_NICE = ("x,y", "", "x^4+y^4-x*y+1/7")
ROOT = Path(__file__).resolve().parent.parent


class TimeLimitCoversOrdinaryFallback(unittest.TestCase):
    def test_nice_unknown_ends_near_the_limit(self):
        problem = build_problem(*SLOW_NICE)
        starts = []                    # (start, time_limit) of each search
        real = strategies._search

        def search(*args):
            starts.append((time.monotonic(), args[4]))
            return real(*args)
        t0 = time.monotonic()
        with mock.patch.object(strategies, "_search", search):
            res = solve(problem, nice=True, time_limit=5, **QUIET)
        elapsed = time.monotonic() - t0
        if res.status != "UNKNOWN":
            self.skipTest(f"nice search finished: {res.status}")
        # The extra ordinary search must end by the nice search's deadline.
        # Giving it a fresh min(60, T) budget of its own ended the solve near
        # 2T.  That is checked on the limit it gets, exactly; the wall time
        # depends on the machine's load (HiGHS can overshoot its own limit),
        # so the bound on it is loose and only catches gross overruns.
        deadline = starts[0][0] + 5
        for start, limit in starts[1:]:
            self.assertLessEqual(start + limit, deadline + 0.05)
        self.assertLess(elapsed, 15)
        self.assertIsNone(time_budget.remaining())


class NoStateLeaksAfterSolve(unittest.TestCase):
    def test_budget_and_incumbent_cleared_after_an_exception(self):
        problem = build_problem("x", "", "x^2")

        def failing_search(*_):
            time_budget.start(100)
            ordinary_incumbent.offer(object(), problem)
            raise RuntimeError("boom")
        with mock.patch.object(strategies, "_search", failing_search):
            with self.assertRaises(RuntimeError):
                solve(problem, nice=True, time_limit=100, **QUIET)
        self.assertIsNone(time_budget.remaining())
        self.assertIsNone(ordinary_incumbent.take())

    def test_budget_cleared_after_a_normal_solve(self):
        solve(build_problem("x", "", "x^2"), time_limit=100, **QUIET)
        self.assertIsNone(time_budget.remaining())


class CommandLineTimeLimit(unittest.TestCase):
    def run_cli(self, limit):
        return subprocess.run(
            [sys.executable, str(ROOT / "sui-sos.py"), "--quiet", "--vars", "x",
             "--cond", "", "--expr", "x^2", f"--time-limit={limit}"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True,
            encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"})

    def test_non_finite_or_negative_limit_is_an_input_error(self):
        for limit in ("nan", "inf", "-5"):
            out = self.run_cli(limit)
            self.assertEqual(out.returncode, 2, limit)
            self.assertIn("Lỗi đầu vào: thời gian giới hạn", out.stdout)
            self.assertNotIn("Đã lưu", out.stdout)


class DuplicateVariableNames(unittest.TestCase):
    def test_duplicate_names_are_an_input_error(self):
        with self.assertRaisesRegex(ValueError, "Biến bị lặp: x"):
            build_problem("x, y, x", "", "x^2+y^2")


if __name__ == "__main__":
    unittest.main()
