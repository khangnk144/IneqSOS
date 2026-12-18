"""Term-count reduction: exact Caratheodory moves across all terms."""
import unittest
from unittest import mock

import sympy as sp

from szl import search_options, sos_solver, time_budget
from szl.certificate import Certificate, Term, verify
from szl.nice_solution import is_nice
from szl.problem_parser import build_problem
from szl.strategies import solve
from szl.term_count_reduction import reduce_term_count

R = sp.Rational
x, y, z, t = sp.symbols("x y z t", real=True)   # as build_problem creates them
a, b, c, d = sp.symbols("a b c d", real=True)


def _w(g, text):
    return [(g, g, text)]


def _verified(vars_text, cond, target, terms):
    problem = build_problem(vars_text, cond, target)
    cert = Certificate(terms)
    ok, msg = verify(cert, problem)
    assert ok, msg
    return problem, cert


def _three_weights(c1, c2, c3):
    """c1*(x+1) + c2*x + c3*1: three single-term weight groups (nothing for
    a same-weight merge to do), linearly dependent since x+1 = x + 1."""
    target = sp.expand(c1 * (x + 1) + c2 * x + c3)
    return _verified("x", "x>=0,x+1>=0", sp.sstr(target),
                     [Term(c1, _w(x + 1, "x+1>=0"), sp.Integer(1)),
                      Term(c2, _w(x, "x>=0"), sp.Integer(1)),
                      Term(c3, [], sp.Integer(1))])


class Reduction(unittest.TestCase):
    def setUp(self):
        time_budget.start(None)
        search_options.set_options(False, False)

    def test_dependent_terms_across_weights_are_dropped(self):
        problem, cert = _three_weights(R(1), R(1), R(1))
        new = reduce_term_count(cert, problem)
        self.assertLess(len(new.terms), len(cert.terms))
        self.assertEqual(len(new.terms), 1)            # 2*(x+1)
        ok, msg = verify(new, problem)
        self.assertTrue(ok, msg)
        self.assertEqual(len(cert.terms), 3)           # input not mutated
        self.assertEqual([tm.coef for tm in cert.terms], [1, 1, 1])

    def test_dependent_squares_are_dropped(self):
        terms = [Term(R(1), [], x + y), Term(R(1), [], x - y),
                 Term(R(1), [], x), Term(R(1), [], y)]
        problem, cert = _verified("x,y", "", "3*x^2+3*y^2", terms)
        new = reduce_term_count(cert, problem)
        self.assertLessEqual(len(new.terms), 2)
        self.assertTrue(verify(new, problem)[0])

    def test_independent_terms_unchanged(self):
        terms = [Term(R(1), [], 2 * x * y + 3 * z * t),
                 Term(R(1), [], 4 * x * z + 5 * y * t)]
        problem, cert = _verified(
            "x,y,z,t", "", "(2*x*y+3*z*t)^2+(4*x*z+5*y*t)^2", terms)
        self.assertIs(reduce_term_count(cert, problem), cert)
        terms = [Term(R(2), [], a - b), Term(R(2), [], c - d),
                 Term(R(1), [], a + b - c - d)]
        problem, cert = _verified(
            "a,b,c,d", "", "2*(a-b)^2+2*(c-d)^2+(a+b-c-d)^2", terms)
        self.assertIs(reduce_term_count(cert, problem, nice=True), cert)

    def test_nice_mode_rejects_non_nice_coefficients(self):
        # every move makes a denominator like 2450 or 2350: still within the
        # plain-mode height cap, but not a nice (denominator <= 1000) number
        problem, cert = _three_weights(R(1, 50), R(1, 49), R(1, 47))
        self.assertTrue(is_nice(cert, problem.gens))
        self.assertIs(reduce_term_count(cert, problem, nice=True), cert)
        plain = reduce_term_count(cert, problem)
        self.assertLess(len(plain.terms), 3)
        self.assertTrue(verify(plain, problem)[0])

    def test_plain_mode_rejects_height_blowup(self):
        # every move needs a denominator near 10^6, above the height cap
        problem, cert = _three_weights(R(1, 1000), R(1, 999), R(1, 997))
        self.assertIs(reduce_term_count(cert, problem), cert)

    def test_symmetric_mode_unchanged(self):
        problem, cert = _three_weights(R(1), R(1), R(1))
        search_options.set_options(False, True)
        try:
            self.assertIs(reduce_term_count(cert, problem), cert)
        finally:
            search_options.set_options(False, False)

    def test_expired_budget_unchanged(self):
        problem, cert = _three_weights(R(1), R(1), R(1))
        time_budget.start(1e-9)
        while not time_budget.expired():
            pass
        try:
            self.assertIs(reduce_term_count(cert, problem), cert)
        finally:
            time_budget.start(None)

    def test_end_to_end_vmf_nice(self):
        problem = build_problem(
            "a,b,c", "a>=0,b>=0,c>=0,a+b+c=3",
            "(a^2-b*c+4)*(b^2-c*a+4)*(c^2-a*b+4)-64"
            "-4*(a-b)^2*(b-c)^2*(c-a)^2")
        # the solver already reduces its own output: switch that off to see
        # the raw certificate this pass has to improve on
        with mock.patch.object(sos_solver, "reduce_term_count",
                               lambda cert, *_: cert):
            res = solve(problem, log=lambda *_: None, nice=True,
                        time_limit=120)
        self.assertEqual(res.status, "PROVED", res.message)
        time_budget.start(None)
        cert = res.certificate
        new = reduce_term_count(cert, problem, nice=True)
        # the raw certificate depends on the time-limited MILP and so on
        # machine load (27 or 44 terms when idle, reduced to 12; once only 12
        # raw terms in a loaded full run): never grow, shrink when not minimal
        raw, out = len(cert.terms), len(new.terms)
        self.assertLessEqual(out, raw)
        if raw > 12:
            self.assertLess(out, raw)
        ok, msg = verify(new, problem)
        self.assertTrue(ok, msg)
        self.assertTrue(is_nice(new, problem.gens))


if __name__ == "__main__":
    unittest.main()
