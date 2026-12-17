"""SDP step: exact rounding helpers and an inequality that the candidate
lists alone could not prove with the multiplier a+b+c."""
import unittest
from fractions import Fraction as Fr

from szl.certificate import verify
from szl.exact_gram_rounding import GramSystem, ldl
from szl import sdp_gram
from szl.problem_parser import build_problem
from szl.strategies import solve


class ExactRounding(unittest.TestCase):

    def test_ldl_accepts_psd_and_rejects_indefinite(self):
        L, d = ldl([[Fr(4), Fr(2)], [Fr(2), Fr(1)]])        # rank 1
        self.assertEqual(d, [Fr(4), Fr(0)])
        self.assertIsNone(ldl([[Fr(1), Fr(2)], [Fr(2), Fr(1)]]))
        self.assertIsNone(ldl([[Fr(0), Fr(1)], [Fr(1), Fr(1)]]))

    def test_corrections_hit_the_constraint_exactly(self):
        # unknowns x0*(a^2) + x1*(2ab) + x2*(b^2) must equal a^2 + 3ab + b^2
        polys = [{(2, 0): Fr(1)}, {(1, 1): Fr(2)}, {(0, 2): Fr(1)}]
        P = {(2, 0): Fr(1), (1, 1): Fr(3), (0, 2): Fr(1)}
        rows = sorted(P)
        system = GramSystem(polys, P, rows, [1, 0, 2])
        self.assertFalse(system.exact([Fr(1), Fr(1), Fr(1)]))
        x = system.pivot([Fr(1), Fr(1), Fr(1)])
        self.assertEqual(x, [Fr(1), Fr(3, 2), Fr(1)])
        x = system.project([Fr(2), Fr(1), Fr(1)])   # nearest exact point
        self.assertEqual(x, [Fr(1), Fr(3, 2), Fr(1)])

    def test_inconsistent_system_gives_none(self):
        # x0*(a^2) can never equal a^2 + b^2
        system = GramSystem([{(2, 0): Fr(1)}], {(2, 0): Fr(1), (0, 2): Fr(1)},
                            [(0, 2), (2, 0)], [0])
        self.assertIsNone(system.pivot([Fr(1)]))
        self.assertIsNone(system.project([Fr(1)]))


class CyclicDisplay(unittest.TestCase):

    def test_cyclic_groups_need_all_shifts_with_equal_coefficients(self):
        import sympy as sp
        from szl.certificate import Term
        from szl.certificate_text import cyclic_groups
        a, b, c = sp.symbols("a b c")
        sq = lambda k, q: Term(sp.Rational(k), [], q)
        full = [sq(1, a - b), sq(1, b - c), sq(1, c - a), sq(2, a + b + c)]
        self.assertEqual(sorted(map(len, cyclic_groups(full, [a, b, c]))),
                         [1, 3])
        broken = [sq(1, a - b), sq(2, b - c), sq(1, c - a)]
        self.assertEqual(sorted(map(len, cyclic_groups(broken, [a, b, c]))),
                         [1, 1, 1])


@unittest.skipIf(sdp_gram.cp is None, "cvxpy not installed")
class EndToEnd(unittest.TestCase):

    def test_cyclic_inequality_with_abc_denominator(self):
        problem = build_problem(
            "a,b,c", "a>0,b>0,c>0",
            "9*(a^2*b+b^2*c+c^2*a)+(a^2+b^2+c^2-a*b-b*c-c*a)^3/(27*a*b*c)"
            "-(a+2*b)*(b+2*c)*(c+2*a)")
        lines = []
        res = solve(problem, log=lines.append)
        self.assertEqual(res.status, "PROVED", res.message)
        self.assertTrue(verify(res.certificate, problem)[0])
        self.assertTrue(any("SDP: chứng chỉ chính xác" in l for l in lines))

    def test_cyclic_problem_gives_cyclic_sums(self):
        # only equality x=y=z: the symmetric SDP must give an invariant
        # certificate that prints as Σ_cyc terms, and Maple keeps every term
        from szl.certificate import format_certificate
        from szl.maple_export import maple_text
        problem = build_problem(
            "x,y,z", "", "2*(x^6+y^6+z^6)+x*y*z*(x^3+y^3+z^3)"
            "-3*(x^5*y+y^5*z+z^5*x)")
        lines = []
        res = solve(problem, log=lines.append, symmetric=True)
        self.assertEqual(res.status, "PROVED", res.message)
        self.assertTrue(verify(res.certificate, problem)[0])
        self.assertTrue(any("SDP đối xứng" in l for l in lines))
        plain = []                       # default: the plain SDP, no orbits
        res2 = solve(problem, log=plain.append)
        self.assertEqual(res2.status, "PROVED", res2.message)
        self.assertFalse(any("SDP đối xứng" in l for l in plain))
        text = format_certificate(res.certificate, gens=problem.gens)
        self.assertIn("Σ_cyc", text)
        self.assertNotIn("Σ", maple_text(res.certificate, problem))


if __name__ == "__main__":
    unittest.main()
