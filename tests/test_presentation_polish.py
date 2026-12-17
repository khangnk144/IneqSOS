"""Presentation polish: exact rewrites that print fewer / smaller numbers."""
import unittest

import sympy as sp

from szl.certificate import Certificate, Term, verify
from szl.presentation_polish import polish_certificate
from szl.problem_parser import build_problem
from szl.strategies import solve

x, y = sp.symbols("x y", real=True)   # as build_problem creates them


def _height(cert):
    """Largest printed number: outer coefficient (content of q moved out)
    and the integer coefficients of the primitive root."""
    out = 1
    for t in cert.terms:
        content, prim = sp.Poly(t.q, x, y).primitive()
        c = sp.Rational(t.coef) * content**2
        out = max([out, abs(c.p), c.q] + [abs(v) for v in prim.coeffs()])
    return out


def _polish(terms, target):
    problem = build_problem("x,y", "", target)
    cert = Certificate(terms)
    ok, msg = verify(cert, problem)
    assert ok, msg
    new = polish_certificate(cert, problem)
    ok, msg = verify(new, problem)
    return cert, new, ok, msg


class PolishMoves(unittest.TestCase):
    def test_pivot_turns_big_pair_into_small_pair(self):
        R = sp.Rational
        u = (201 * x + 40400 * y) / R(20201)
        v = (-20200 * x + 402 * y) / R(20201)
        _, new, ok, msg = _polish([Term(R(1), [], u), Term(R(1), [], v)],
                                  "x^2+4*y^2")
        self.assertTrue(ok, msg)
        self.assertEqual(len(new.terms), 2)
        self.assertLessEqual(_height(new), 4)

    def test_pivot_then_coalesce_drops_a_square(self):
        R = sp.Rational
        terms = [Term(R(1), [], x + R(3, 5) * y),
                 Term(R(1), [], x - R(3, 5) * y),
                 Term(R(7, 25), [], y)]
        _, new, ok, msg = _polish(terms, "2*x^2+y^2")
        self.assertTrue(ok, msg)
        self.assertEqual(len(new.terms), 2)
        self.assertLessEqual(_height(new), 2)

    def test_proportional_squares_coalesce_scale_aware(self):
        terms = [Term(sp.Integer(1), [], x), Term(sp.Integer(1), [], 2 * x)]
        _, new, ok, msg = _polish(terms, "5*x^2")
        self.assertTrue(ok, msg)
        self.assertEqual(len(new.terms), 1)
        t = new.terms[0]
        self.assertEqual(sp.expand(t.coef * t.q**2), 5 * x**2)

    def test_nothing_to_improve_returns_same_object(self):
        terms = [Term(sp.Integer(1), [], x + y), Term(sp.Integer(1), [], x - y)]
        cert, new, ok, msg = _polish(terms, "2*x^2+2*y^2")
        self.assertIs(new, cert)

    def test_end_to_end_small_coefficients(self):
        problem = build_problem("x,y", "", "10001*x^2+2*x*y+y^2")
        res = solve(problem, log=lambda *_: None, time_limit=60)
        self.assertEqual(res.status, "PROVED", res.message)
        ok, msg = verify(res.certificate, problem)
        self.assertTrue(ok, msg)
        self.assertEqual(len(res.certificate.terms), 2)
        self.assertLessEqual(_height(res.certificate), 10000)   # unpolished: 10001


if __name__ == "__main__":
    unittest.main()
