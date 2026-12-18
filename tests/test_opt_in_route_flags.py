"""--split / --artin / --shorter: off by default and then nothing changes (not
even an import); on, each route runs only where it should, and the command
line and its ask mode pass the choices through."""
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import sympy as sp

from szl import strategies
from szl.artin_certificate import SOSQuotient, square_list
from szl.certificate import Certificate, Term, format_certificate
from szl.problem_parser import build_problem
from szl.solve_result import Result
from szl.strategies import solve

QUIET = dict(log=lambda *_: None)
ROOT = Path(__file__).resolve().parent.parent
NEW_MODULES = ("szl.sign_split_search", "szl.artin_search",
               "szl.multiplier_quality", "szl.artin_certificate",
               "szl.disjunctive_certificate", "szl.sign_split_cuts",
               "szl.sign_split_alternation", "szl.artin_gram_system",
               "szl.artin_exact_recovery")
DEFAULT_ROUTES = ("try_eliminations_and_multipliers", "try_degree_ladder",
                  "try_bernstein", "try_lemmas", "try_case_split",
                  "try_small_multipliers")


def _no_default_route():
    """Every default route fails at once."""
    patches = {name: mock.Mock(return_value=None) for name in DEFAULT_ROUTES}
    patches["check_counterexample"] = mock.Mock(return_value=None)
    patches["solve_core"] = mock.Mock(return_value=Result("UNKNOWN"))
    return mock.patch.multiple(strategies, **patches)


class RouteWiring(unittest.TestCase):
    problem = build_problem("x", "", "x^2")

    def test_flags_off_import_nothing_new(self):
        code = ("import sys\nfrom szl.problem_parser import build_problem\n"
                "from szl.strategies import solve\n"
                "solve(build_problem('x', '', 'x^2'), log=lambda *_: None)\n"
                f"print([m for m in {NEW_MODULES!r} if m in sys.modules])")
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                             stdin=subprocess.DEVNULL, capture_output=True,
                             text=True)
        self.assertEqual(out.stdout.strip(), "[]", out.stderr)

    def _left_seen(self, problem=None, time_limit=100, **flags):
        """Seconds left that the default routes and the split route see."""
        seen = {}

        def default(*_):
            seen["default"] = strategies.time_budget.remaining()
            return None, Result("UNKNOWN")

        def split(*_):
            seen["split"] = strategies.time_budget.remaining()
        with mock.patch.object(strategies, "_default_routes", default), \
                mock.patch("szl.sign_split_search.try_sign_split", split):
            with mock.patch("szl.artin_search.try_artin", return_value=None):
                solve(problem or self.problem, time_limit=time_limit,
                      **flags, **QUIET)
        return seen

    def test_limit_keeps_a_share_for_the_route_turned_on(self):
        seen = self._left_seen(split=True)
        self.assertAlmostEqual(seen["default"], 60, delta=1)
        self.assertAlmostEqual(seen["split"], 100, delta=1)

    def test_no_opt_in_flag_leaves_the_whole_limit_to_the_defaults(self):
        seen = self._left_seen(shorter=True)
        self.assertAlmostEqual(seen["default"], 100, delta=1)
        self.assertNotIn("split", seen)

    def test_keeps_no_more_than_the_route_can_use(self):
        seen = self._left_seen(split=True, time_limit=600)
        self.assertAlmostEqual(seen["default"], 480, delta=1)  # split: 120 s

    def test_keeps_nothing_for_a_route_that_cannot_run(self):
        problem = build_problem("x", "x>=0", "x^2")     # artin: global only
        seen = self._left_seen(problem, artin=True)
        self.assertAlmostEqual(seen["default"], 100, delta=1)

    def test_split_then_artin_only_after_every_route_failed(self):
        quot = SOSQuotient(square_list([(1, 1)]), square_list([(1, sp.Symbol("x"))]))
        with _no_default_route(), \
                mock.patch("szl.sign_split_search.try_sign_split",
                           return_value=None) as split, \
                mock.patch("szl.artin_search.try_artin",
                           return_value=Result("PROVED", proof=quot)) as artin:
            res = solve(self.problem, split=True, artin=True, **QUIET)
            self.assertEqual((split.call_count, artin.call_count), (1, 1))
            self.assertIs(res.proof, quot)
            res = solve(self.problem, **QUIET)
            self.assertEqual((split.call_count, artin.call_count), (1, 1))
            self.assertEqual(res.status, "UNKNOWN")
            for name in DEFAULT_ROUTES:
                self.assertEqual(getattr(strategies, name).call_count, 2, name)

    def test_routes_skipped_when_a_default_route_proves(self):
        proved = Result("PROVED", certificate=Certificate([]))
        with mock.patch.object(strategies, "solve_core",
                               return_value=proved), \
                mock.patch("szl.sign_split_search.try_sign_split") as split:
            self.assertIs(solve(self.problem, split=True, **QUIET), proved)
            split.assert_not_called()

    def test_shorter_keeps_only_a_shorter_proof(self):
        x = self.problem.gens[0]
        two = Result("PROVED", certificate=Certificate(
            [Term(sp.Integer(1), [], x), Term(sp.Integer(1), [], x)]))
        one = Result("PROVED", certificate=Certificate(
            [Term(sp.Integer(2), [], x)]))
        with mock.patch.object(strategies, "solve_core", return_value=two), \
                mock.patch("szl.multiplier_quality.try_shorter_multiplier",
                           return_value=one) as shorter:
            self.assertIs(solve(self.problem, shorter=True, **QUIET), one)
            self.assertIs(solve(self.problem, **QUIET), two)
            self.assertEqual(shorter.call_count, 1)
            shorter.return_value = two
            self.assertIs(solve(self.problem, shorter=True, **QUIET), two)

    def test_routes_keep_proofs_the_defaults_already_find(self):
        for case in (("x,y", "", "x^2+y^2-2*x*y"),
                     ("a,b,c", "a>=0,b>=0,c>=0", "a^3+b^3+c^3-a^2*b-b^2*c-c^2*a")):
            problem = build_problem(*case)
            plain = solve(problem, **QUIET)
            flagged = solve(problem, split=True, artin=True, shorter=True,
                            **QUIET)
            self.assertEqual(plain.status, flagged.status)
            self.assertEqual(format_certificate(plain.certificate),
                             format_certificate(flagged.certificate))


def _cli(*args, stdin=None):
    out = subprocess.run(
        [sys.executable, str(ROOT / "sui-sos.py"), "--quiet", *args],
        input=stdin, stdin=None if stdin is not None else subprocess.DEVNULL,
        capture_output=True, text=True, encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    saved = re.search(r"Đã lưu đầy đủ: (.*)\.txt", out.stdout)
    if saved:                  # remove what this run wrote to ket-qua/
        stem = saved.group(1).strip()
        for ext in (".txt", ".tex", ".mpl"):
            Path(stem + ext).unlink(missing_ok=True)
    return out.stdout


def _report(text):
    """From 'Biến:' up to the saved-file note, without the timing."""
    body = text[text.index("Biến:"):text.index("Đã lưu")]
    return re.sub(r"\(\d+\.\d+s\)", "", body)


class CommandLine(unittest.TestCase):
    ARGS = ("--vars", "x,y", "--cond", "", "--expr", "x^2+y^2-2*x*y")

    def test_ask_mode_enter_means_no(self):
        direct = _cli(*self.ARGS)
        asked = _cli("--ask-mode", stdin="x,y\n\nx^2+y^2-2*x*y\n" + "\n" * 7)
        for question in ("Thử chia dấu", "Thử chứng chỉ Artin",
                         "tìm multiplier cho lời giải ngắn hơn"):
            self.assertIn(question, asked)
        self.assertEqual(_report(direct), _report(asked))

    def test_ask_mode_yes_turns_a_route_on(self):
        asked = _cli("--ask-mode",
                     stdin="x,y\n\nx^2+y^2-2*x*y\n\n\n\n\ny\n\n\n")
        self.assertIn("Σ_cyc: không; chia dấu: có\n", asked)
        self.assertIn("Kết quả: PROVED", asked)

    def test_split_flag_same_result_when_the_defaults_prove(self):
        drop_mode = lambda s: re.sub(r"Chế độ:.*\n", "", _report(s))
        self.assertEqual(drop_mode(_cli(*self.ARGS)),
                         drop_mode(_cli("--split", *self.ARGS)))


if __name__ == "__main__":
    unittest.main()
