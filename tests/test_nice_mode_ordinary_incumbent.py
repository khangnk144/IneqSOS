"""Nice mode that ends UNKNOWN still shows a verified ordinary proof, clearly
separate from the nice contract (status, exit code, never relabelled nice)."""
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import sympy as sp

from szl import (ordinary_fallback, ordinary_incumbent, strategies,
                 time_budget)
from szl.certificate import Certificate, Term, verify
from szl.nice_solution import is_nice
from szl.problem_parser import build_problem
from szl.strategies import solve

NOLOG = lambda *_: None                      # noqa: E731
QUIET = dict(log=NOLOG)
# the user's deadline has already passed when the fallback starts
NO_TIME_LEFT = mock.patch.object(time_budget, "remaining", return_value=0.0)
ROOT = Path(__file__).resolve().parent.parent
# Every square needs a coefficient with a 5-digit prime, so no small-number
# certificate exists, yet the ordinary search finds one at once.
UGLY = ("x,y", "", "(x-10007*y)^2+(x-y)^2/7919")


class OrdinaryProofAfterNiceUnknown(unittest.TestCase):
    def test_unknown_carries_verified_not_nice_proof(self):
        problem = build_problem(*UGLY)
        res = solve(problem, nice=True, time_limit=30, **QUIET)
        self.assertEqual(res.status, "UNKNOWN")
        self.assertIsNone(res.certificate)
        self.assertEqual(res.ordinary.status, "PROVED")
        cert = res.ordinary.certificate
        self.assertTrue(verify(cert, problem)[0])
        self.assertFalse(is_nice(cert, problem.gens))

    def test_nice_proved_runs_no_fallback(self):
        problem = build_problem("x,y", "", "x^2+2*x*y+y^2")
        with mock.patch.object(strategies, "add_ordinary_proof") as spy:
            res = solve(problem, nice=True, **QUIET)
        self.assertEqual(res.status, "PROVED")
        self.assertIsNone(res.ordinary)
        spy.assert_not_called()

    def test_disproved_runs_no_fallback(self):
        problem = build_problem("x", "", "x^2-1")
        with mock.patch.object(strategies, "add_ordinary_proof") as spy:
            res = solve(problem, nice=True, **QUIET)
        self.assertEqual(res.status, "DISPROVED")
        self.assertIsNone(res.ordinary)
        spy.assert_not_called()

    def test_normal_mode_unaffected(self):
        problem = build_problem(*UGLY)
        with mock.patch.object(strategies, "add_ordinary_proof") as spy:
            res = solve(problem, time_limit=30, **QUIET)
        self.assertEqual(res.status, "PROVED")
        self.assertIsNone(res.ordinary)
        spy.assert_not_called()

    def test_extra_search_uses_only_the_time_left(self):
        ordinary_incumbent.reset()               # nothing kept: must search
        seen = []

        def search(limit):
            seen.append(limit)
            time_budget.start(limit)             # what a real search does
            return strategies.Result("UNKNOWN")
        try:
            for user_limit, expect in ((None, 60), (1000, 60), (20, 20)):
                time_budget.start(user_limit)    # the nice search's deadline
                outer = time_budget.snapshot()
                res = strategies.Result("UNKNOWN")
                ordinary_fallback.add_ordinary_proof(res, search, [], NOLOG)
                self.assertAlmostEqual(seen[-1], expect, delta=1)
                self.assertEqual(time_budget.snapshot(), outer)
                self.assertIsNone(res.ordinary)
        finally:
            time_budget.start(None)

    def test_no_new_search_once_the_limit_has_passed(self):
        ordinary_incumbent.reset()
        search = mock.Mock()
        res = strategies.Result("UNKNOWN")
        with NO_TIME_LEFT:
            ordinary_fallback.add_ordinary_proof(res, search, [], NOLOG)
        search.assert_not_called()
        self.assertEqual(res.status, "UNKNOWN")
        self.assertIsNone(res.ordinary)

    def test_error_in_extra_search_keeps_the_unknown_result(self):
        ordinary_incumbent.reset()
        time_budget.start(None)
        res = strategies.Result("UNKNOWN", message="m")
        search = mock.Mock(side_effect=RuntimeError("boom"))
        ordinary_fallback.add_ordinary_proof(res, search, [], NOLOG)
        search.assert_called_once()
        self.assertEqual((res.status, res.message), ("UNKNOWN", "m"))
        self.assertIsNone(res.ordinary)
        self.assertIsNone(time_budget.remaining())

    def test_unknown_stays_unknown_when_ordinary_fails(self):
        problem = build_problem(*UGLY)
        unknown = strategies.Result("UNKNOWN", message="m")
        with mock.patch.object(strategies, "_search", return_value=unknown):
            res = solve(problem, nice=True, **QUIET)
        self.assertEqual(res.status, "UNKNOWN")
        self.assertIsNone(res.ordinary)


class IncumbentHolder(unittest.TestCase):
    def setUp(self):
        self.problem = build_problem("x", "", "x^2")
        sq = Term(sp.Integer(1), [], self.problem.gens[0])
        self.short = Certificate([sq], den=1)
        self.long = Certificate([sq, Term(sp.Integer(0), [], sp.Integer(0))],
                                den=1)

    def tearDown(self):
        ordinary_incumbent.reset()

    def test_keeps_fewest_terms_and_ignores_other_problems(self):
        ordinary_incumbent.reset(self.problem)
        ordinary_incumbent.offer(self.long, build_problem("x", "", "x^2"))
        self.assertIsNone(ordinary_incumbent.take())      # not the root problem
        ordinary_incumbent.reset(self.problem)
        ordinary_incumbent.offer(self.long, self.problem)
        ordinary_incumbent.offer(self.short, self.problem)
        ordinary_incumbent.offer(self.long, self.problem)
        cert, _ = ordinary_incumbent.take()
        self.assertIs(cert, self.short)

    def test_take_clears_and_no_leak_between_solves(self):
        ordinary_incumbent.reset(self.problem)
        ordinary_incumbent.offer(self.short, self.problem)
        self.assertIsNotNone(ordinary_incumbent.take())
        self.assertIsNone(ordinary_incumbent.take())
        ordinary_incumbent.offer(self.short, self.problem)  # no root now
        self.assertIsNone(ordinary_incumbent.take())

    def test_unverified_certificate_is_dropped(self):
        ordinary_incumbent.reset(self.problem)
        ordinary_incumbent.offer(Certificate([], den=1), self.problem)
        self.assertIsNone(ordinary_incumbent.take())

    def test_incumbent_used_without_a_second_search(self):
        big = sp.Integer(1000003)        # x^2 = big*x^2/big: too large for nice
        ugly = Certificate([Term(big, [], self.problem.gens[0])], den=big)
        ordinary_incumbent.reset(self.problem)
        ordinary_incumbent.offer(ugly, self.problem)
        res = strategies.Result("UNKNOWN")
        search = mock.Mock()
        with NO_TIME_LEFT:
            ordinary_fallback.add_ordinary_proof(res, search,
                                                 self.problem.gens, NOLOG)
        search.assert_not_called()
        self.assertEqual(res.status, "UNKNOWN")
        self.assertIs(res.ordinary.certificate, ugly)


class NiceOrdinaryProofIsPromoted(unittest.TestCase):
    """An ordinary proof that passes is_nice is a nice proof: PROVED."""
    def setUp(self):
        self.problem = build_problem("x,y", "", "x^2+x*y+y^2")
        x, y = self.problem.gens
        self.nice = Certificate([Term(sp.Integer(1), [], x + y / 2),
                                 Term(sp.Rational(3, 4), [], y)],
                                den=sp.Integer(1))
        self.assertTrue(verify(self.nice, self.problem)[0])
        self.assertTrue(is_nice(self.nice, self.problem.gens))

    def tearDown(self):
        ordinary_incumbent.reset()
        time_budget.start(None)

    def check_promoted(self, res):
        self.assertEqual(res.status, "PROVED")
        self.assertIs(res.certificate, self.nice)
        self.assertIsNone(res.ordinary)

    def test_extra_search_result_with_nice_numbers(self):
        ordinary_incumbent.reset()
        found = strategies.Result("PROVED", certificate=self.nice, message="ok")
        res = strategies.Result("UNKNOWN")
        ordinary_fallback.add_ordinary_proof(
            res, lambda limit: found, self.problem.gens, NOLOG)
        self.check_promoted(res)
        self.assertEqual(res.message, "ok")

    def test_kept_incumbent_with_nice_numbers(self):
        ordinary_incumbent.reset(self.problem)
        ordinary_incumbent.offer(self.nice, self.problem)
        res = strategies.Result("UNKNOWN")
        ordinary_fallback.add_ordinary_proof(res, mock.Mock(),
                                             self.problem.gens, NOLOG)
        self.check_promoted(res)


class CommandLine(unittest.TestCase):
    def run_cli(self, *extra):
        out = subprocess.run(
            [sys.executable, str(ROOT / "sui-sos.py"), "--quiet", "--vars", "x,y",
             "--cond", "", "--expr", UGLY[2], "--time-limit", "30", *extra],
            stdin=subprocess.DEVNULL, capture_output=True, text=True,
            encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        # only this run's exports, read from its own "saved" lines: other
        # processes may write into ket-qua at the same time
        stems = re.findall(r"Đã lưu đầy đủ: (.+?)\.txt", out.stdout)
        files = [Path(st + ext) for st in stems for ext in (".txt", ".tex", ".mpl")]
        for f in files:
            if f.exists():
                f.unlink()
        return out, sorted(f.name for f in files)

    def test_nice_unknown_prints_labelled_ordinary_section(self):
        out, files = self.run_cli("--nice")
        self.assertEqual(out.returncode, 1)
        text = out.stdout
        self.assertIn("Kết quả: UNKNOWN", text)
        self.assertIn("Chế độ: đẹp", text)
        head, _, tail = text.partition("Không tìm được lời giải đẹp. Lời giải thường")
        self.assertIn("Kết quả: UNKNOWN", head)
        self.assertNotIn("Dán vào Maple", head)       # nothing before the label
        self.assertIn("F = ", tail)
        self.assertIn("simplify(F - G);", tail)
        self.assertTrue(files and all("-thuong" in f for f in files), files)

    def test_normal_mode_output_has_no_ordinary_section(self):
        out, files = self.run_cli()
        self.assertEqual(out.returncode, 0)
        self.assertNotIn("Lời giải thường", out.stdout)
        self.assertTrue(files and not any("-thuong" in f for f in files))


if __name__ == "__main__":
    unittest.main()
