"""Binary sign split C >= 0 / C <= 0: each case is replayed by the ordinary
verifier on a case problem the split verifier builds itself, so no case can
carry a hypothesis the root problem does not have."""
import unittest

import sympy as sp

from szl.certificate import Certificate, Term
from szl.disjunctive_certificate import (SignSplit, branch_problems, fuse,
                                         verify_sign_split)
from szl.problem_parser import Problem, build_problem

x, y = sp.symbols("x y", real=True)
T = x * y
MOTZKIN = x**4 * y**2 + x**2 * y**4 - 3 * x**2 * y**2 + 1


def term(coef, q, *weights):
    return Term(sp.Rational(coef), [(w, w, "") for w in weights], sp.sympify(q))


def leaf(*terms, den=1):
    return Certificate(list(terms), den=sp.sympify(den))


def motzkin_split(sign_plus=1, coef_minus=2, root=x**2 * y - x * y**2):
    """Identity (3) of Ahmadi-Dash-Hua-Stellato with t = xy:
    P = (1-t)^2 + t^2(x-y)^2 + 2t(1-t)^2 = (1+t)^2 + t^2(x+y)^2 - 2t(1+t)^2."""
    plus = leaf(term(1, 1 - sign_plus * T), term(1, root),
                term(2, 1 - T, T))
    minus = leaf(term(1, 1 + T), term(1, x**2 * y + x * y**2),
                 term(coef_minus, 1 + T, -T))
    return SignSplit(T, plus, minus)


def glob(target, gens=(x, y)):
    return Problem(gens=list(gens), target=sp.sympify(target))


class SplitVerifier(unittest.TestCase):
    def test_motzkin_cases_replay(self):
        ok, msg = verify_sign_split(motzkin_split(), glob(MOTZKIN))
        self.assertTrue(ok, msg)

    def test_mutations_rejected(self):
        problem = glob(MOTZKIN)
        cases = {"sign": motzkin_split(sign_plus=-1),
                 "weight": motzkin_split(coef_minus=3),
                 "coefficient": motzkin_split(root=x**2 * y - 2 * x * y**2)}
        for name, split in cases.items():
            self.assertFalse(verify_sign_split(split, problem)[0], name)
            self.assertIsNone(fuse(split, problem), name)
        wrong_target = glob(MOTZKIN + x**2 * y**2)
        self.assertFalse(verify_sign_split(motzkin_split(), wrong_target)[0])
        self.assertIsNone(fuse(motzkin_split(), wrong_target))

    def test_zero_cut_rejected(self):
        split = motzkin_split()
        zero = SignSplit(x - x, split.plus, split.minus)
        ok, msg = verify_sign_split(zero, glob(MOTZKIN))
        self.assertFalse(ok)
        self.assertIn("C = 0", msg)
        self.assertIsNone(fuse(zero, glob(MOTZKIN)))

    def test_bad_cut_rejected(self):
        split = motzkin_split()
        for cut in (sp.Float(1.0) * T, sp.sqrt(2) * T, T / x**2,
                    sp.Symbol("z") * x):
            bad = SignSplit(cut, split.plus, split.minus)
            self.assertFalse(verify_sign_split(bad, glob(MOTZKIN))[0], cut)
            self.assertIsNone(fuse(bad, glob(MOTZKIN)), cut)

    def test_missing_case_rejected(self):
        split = motzkin_split()
        self.assertFalse(verify_sign_split(
            SignSplit(T, split.plus, None), glob(MOTZKIN))[0])

    def test_case_cannot_use_a_foreign_hypothesis(self):
        # x >= 0 is false globally; the C <= 0 case "proves" it with the
        # weight x, a hypothesis only the other case has
        both = leaf(term(1, 1, x))
        ok, msg = verify_sign_split(SignSplit(x, both, both), glob(x, [x]))
        self.assertFalse(ok)
        self.assertIn("C ≤ 0", msg)

    def test_branch_problems_add_exactly_the_cut(self):
        root = build_problem("x, y", "y >= 0, x + y = 1", "x^2*y")
        plus, minus = branch_problems(root, root.gens[0])
        for sub, poly in ((plus, root.gens[0]), (minus, -root.gens[0])):
            self.assertEqual(sub.target, root.target)
            self.assertEqual(sub.gens, root.gens)
            self.assertEqual(sub.eqs, root.eqs)
            self.assertEqual(sub.neqs, root.neqs)
            self.assertEqual(sub.ineqs[:-1], root.ineqs)
            self.assertEqual(sp.expand(sub.ineqs[-1].poly - poly), 0)
            self.assertFalse(sub.ineqs[-1].strict)
        self.assertEqual(len(root.ineqs), 1)      # root left untouched

    def test_guarded_root_is_allowed(self):
        root = build_problem("x, y", "y >= 0", "x^2*y")
        gx, gy = root.gens
        case = leaf(term(1, gx, gy))
        ok, msg = verify_sign_split(SignSplit(gx, case, case), root)
        self.assertTrue(ok, msg)
        self.assertIsNone(fuse(SignSplit(gx, case, case), root))  # not global


if __name__ == "__main__":
    unittest.main()
