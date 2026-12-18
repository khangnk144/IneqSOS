"""Shorter proof by a small fixed multiplier (szl.multiplier_quality) and the
benchmark runner's opt-in flags.

The AoPS run (x,y,z > 0, cyclic F with fractions) takes ~30 s here: the
default search proves F with 5 squares, the shorter pass finds 3 without
being told which multiplier or which equality points to use."""
import importlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import sympy as sp

from szl import multiplier_quality as mq
from szl import time_budget
from szl.certificate import Certificate, Term, verify
from szl.problem_parser import build_problem
from szl.solve_result import Result

ROOT = Path(__file__).resolve().parents[1]
QUIET = dict(log=lambda *_: None)
AOPS = ("x*(x/y-y/z)*(x/y-y/z-3) + y*(y/z-z/x)*(y/z-z/x-3)"
        " + z*(z/x-x/y)*(z/x-x/y-3)")
UNKNOWN = Result("UNKNOWN")


def _fake(n, den=1):
    """A PROVED legacy result with n (unchecked) terms."""
    one = Term(sp.Integer(1), [], sp.Integer(1))
    return Result("PROVED", certificate=Certificate([one] * n, den=den))


def _times_x(problem, split):
    """x*(x^2 + y^2) = x*x^2 + x*y^2 with weight x; split=True writes the
    first square as two pieces with ugly coefficients (valid, not nice)."""
    x, y = problem.gens
    w = [(x, x, "x")]
    first = [Term(sp.Rational(1234567, 1234568), w, x),
             Term(sp.Rational(1, 1234568), w, x)] if split else \
        [Term(sp.Integer(1), w, x)]
    return Certificate(first + [Term(sp.Integer(1), w, y)], den=x)


class CandidateBases(unittest.TestCase):
    def test_strict_guards_allow_pairs_one_per_orbit(self):
        problem = build_problem("x,y,z", "x>0, y>0, z>0", AOPS)
        x, y, z = problem.gens
        legacy = _fake(5, den=2 * x**2 * y**2 * z**2 * (x + y + z))
        # cyclic F: x ~ y ~ z and x+y ~ y+z ~ z+x; x+y+z is what res used
        self.assertEqual(mq.candidate_bases(problem, legacy), [x, x + y])

    def test_nonstrict_guards_keep_only_what_the_verifier_accepts(self):
        problem = build_problem("x,y,z", "x>=0, y>=0, z>=0",
                                "x^3+2*y^3+3*z^3-x*y*z")
        x, y, z = problem.gens
        # y + z vanishes on the x-axis: the verifier rejects it as Den
        self.assertEqual(mq.candidate_bases(problem, _fake(4)), [x + y + z])

    def test_many_variables_skip_the_symmetry_scan(self):
        problem = build_problem("a,b,c,d,e", "a>0,b>0,c>0,d>0,e>0",
                                "a+b+c+d+e")
        with mock.patch.object(mq, "_group") as group:
            bases = mq.candidate_bases(problem, _fake(4))
        group.assert_not_called()                 # 5! permutations
        self.assertIn(sum(problem.gens), bases)

    def test_no_sign_hypotheses_no_candidate(self):
        problem = build_problem("x,y", "", "x^2+y^2-2*x*y")
        with mock.patch.object(mq, "solve_core") as core:
            self.assertIsNone(mq.try_shorter_multiplier(
                problem, _fake(3), 4, QUIET["log"], False))
            core.assert_not_called()


class ShorterSearch(unittest.TestCase):
    def setUp(self):
        self.problem = build_problem("x,y", "x>0, y>0", "x^2+y^2")
        self.x = self.problem.gens[0]

    def _run(self, by_base, nice, bound=5):
        def core(problem, max_tier, log, multiplier, nice):
            got = by_base.get(sp.expand(multiplier[0]))
            return Result("PROVED", certificate=got) if got else UNKNOWN
        with mock.patch.object(mq, "solve_core", side_effect=core):
            return mq.try_shorter_multiplier(
                self.problem, _fake(bound), 4, QUIET["log"], nice)

    def test_certificate_that_does_not_verify_is_never_returned(self):
        wrong = Certificate([Term(sp.Integer(1), [(self.x, self.x, "x")],
                                  self.x)], den=self.x)
        self.assertFalse(verify(wrong, self.problem)[0])
        self.assertIsNone(self._run({self.x: wrong}, nice=False))

    def test_verified_shorter_certificate_is_returned(self):
        good = _times_x(self.problem, split=False)
        res = self._run({self.x: good}, nice=True)
        self.assertEqual(res.status, "PROVED")
        self.assertIs(res.certificate, good)
        self.assertTrue(verify(res.certificate, self.problem)[0])

    def test_not_shorter_than_the_incumbent_is_dropped(self):
        good = _times_x(self.problem, split=False)
        self.assertIsNone(self._run({self.x: good}, nice=False, bound=2))

    def test_nice_mode_rejects_ugly_coefficients(self):
        ugly = _times_x(self.problem, split=True)
        self.assertTrue(verify(ugly, self.problem)[0])
        self.assertIsNone(self._run({self.x: ugly}, nice=True))
        self.assertIs(self._run({self.x: ugly}, nice=False).certificate, ugly)

    def test_fewest_terms_wins(self):
        x, y = self.problem.gens
        ugly = _times_x(self.problem, split=True)            # 3 terms
        four = Certificate([Term(sp.Integer(1), [(g, g, str(g))], q)
                            for g in (x, y) for q in (x, y)], den=x + y)
        self.assertTrue(verify(four, self.problem)[0])
        res = self._run({x: ugly, x + y: four}, nice=False)
        self.assertIs(res.certificate, ugly)


class Budget(unittest.TestCase):
    """Each candidate costs 40 fake seconds; checks run between them."""

    def setUp(self):
        self.problem = build_problem("x,y,z", "x>0, y>0, z>0", "x+2*y+3*z")
        self.now, self.calls = [0.0], []

    def _core(self, problem, max_tier, log, multiplier, nice):
        self.calls.append(multiplier[0])
        self.now[0] += 40
        return UNKNOWN

    def _run(self):
        with mock.patch.object(mq, "solve_core", side_effect=self._core), \
                mock.patch("time.monotonic", side_effect=lambda: self.now[0]):
            out = mq.try_shorter_multiplier(self.problem, _fake(5), 4,
                                            QUIET["log"], False)
            return out, time_budget.snapshot()

    def tearDown(self):
        time_budget.start(None)

    def test_no_limit_caps_the_pass_and_restores_the_budget(self):
        time_budget.start(None)
        self.assertGreater(len(mq.candidate_bases(self.problem, _fake(5))), 2)
        out, after = self._run()
        self.assertIsNone(out)
        self.assertEqual(len(self.calls), 2)       # 0 s and 40 s < 60 s cap
        self.assertIsNone(after[0])                # still no deadline

    def test_long_limit_still_caps_the_pass_and_keeps_the_deadline(self):
        with mock.patch("time.monotonic", return_value=0.0):
            time_budget.start(100)
        before = time_budget.snapshot()
        out, after = self._run()
        self.assertIsNone(out)
        self.assertEqual(len(self.calls), 2)       # 0 s and 40 s < 60 s cap
        self.assertEqual(after, before)

    def test_short_limit_is_not_extended(self):
        with mock.patch("time.monotonic", return_value=0.0):
            time_budget.start(50)
        before = time_budget.snapshot()
        out, after = self._run()
        self.assertIsNone(out)
        self.assertEqual(len(self.calls), 2)       # 0 s and 40 s < 50 s
        self.assertEqual(after, before)


class AopsThreeSquares(unittest.TestCase):
    def test_raw_F_reaches_three_squares(self):
        from szl.strategies import solve
        problem = build_problem("x,y,z", "x>0, y>0, z>0", AOPS)
        res = solve(problem, nice=True, time_limit=300, lemmas=False,
                    symmetric=False, shorter=True, **QUIET)
        self.assertEqual(res.status, "PROVED", res.message)
        self.assertTrue(verify(res.certificate, problem)[0])
        self.assertEqual(len(res.certificate.terms), 3)


class BenchmarkFlags(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "benchmarks"))
        cls.runner = importlib.import_module("run_benchmark")
        cls.worker = importlib.import_module("solve_worker")

    def _worker_kwargs(self, *extra):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "problem.json"
            path.write_text(json.dumps({"vars": "x,y", "cond": "",
                                        "expr": "x^2+y^2"}))
            argv = ["solve_worker.py", str(ROOT), "normal", "5", str(path),
                    *extra]
            with mock.patch.object(sys, "argv", argv), \
                    mock.patch("szl.strategies.solve",
                               return_value=UNKNOWN) as solve, \
                    redirect_stdout(io.StringIO()):
                self.worker.main()
        return solve.call_args.kwargs

    def test_worker_default_passes_no_route_flag(self):
        kw = self._worker_kwargs()       # so it also runs on an older repo
        self.assertFalse({"split", "artin", "shorter"} & set(kw))

    def test_worker_passes_flags_through(self):
        kw = self._worker_kwargs("shorter,split")
        self.assertEqual((kw.get("split"), kw.get("artin"), kw.get("shorter")),
                         (True, None, True))

    def test_runner_command_unchanged_without_flags(self):
        prob = dict(family="f", name="n", vars="x", cond="", expr="x^2",
                    expected="PROVED")
        cmds = []

        class Proc:
            def __init__(self, cmd, **_):
                cmds.append(cmd)
                self.pid = 0

            def communicate(self, timeout=None):
                return '@@RESULT@@ {"status": "UNKNOWN", "solver_time": 1}', ""
        with mock.patch.object(self.runner.subprocess, "Popen", Proc), \
                tempfile.TemporaryDirectory() as tmp:
            self.runner.run_one(prob, "normal", str(ROOT), 5, tmp)
            self.runner.run_one(prob, "normal", str(ROOT), 5, tmp,
                                ["split", "shorter"])
        self.assertTrue(cmds[0][-1].endswith("f-n.json"))
        self.assertEqual(cmds[1][:-1], cmds[0])
        self.assertEqual(cmds[1][-1], "split,shorter")

    def test_unknown_flag_is_rejected(self):
        self.assertEqual(self.runner.parse_flags(""), [])
        self.assertEqual(self.runner.parse_flags("shorter,split"),
                         ["split", "shorter"])
        with self.assertRaises(ValueError):
            self.runner.parse_flags("faster")


if __name__ == "__main__":
    unittest.main()
