"""Equality elimination: from h = a*y - b = 0 (linear in y) substitute
y = b/a, solve the reduced problem, lift and re-verify the certificate.

Monic (a a nonzero rational): plain substitution.  Non-monic (a a polynomial,
b a nonzero rational): a*y = b != 0 forces a != 0, so p becomes a^e*p(b/a),
e even >= deg_y p (a^e > 0 keeps signs and zero sets).
Lift: modulo h, a^e*p = p~ and u = (y/b)^e has u*a^e = 1, so original weights
with squares (a^(E/2) * (y/b)^(e_F/2) * q)^2 reproduce the reduced terms; the
rest is an exact multiple of h and becomes the cofactor of h.
"""
from dataclasses import dataclass

import sympy as sp

from . import ordinary_incumbent, search_options, time_budget
from .preprocess import prepare
from .certificate import Certificate, Term, sum_of_terms, verify
from .nice_solution import is_nice
from .problem_parser import Inequality, Problem
from .sos_solver import Result, solve_core


@dataclass
class _Elimination:
    index: int          # position of h in problem.eqs
    y: sp.Symbol
    a: sp.Expr
    b: sp.Expr          # h = a*y - b
    monic: bool         # a is a nonzero rational


def _candidates(problem, monic):
    """Equalities linear in some y, of the requested kind; low-degree b first."""
    out = []
    for k, h in enumerate(problem.eqs):
        for y in problem.gens:
            poly = sp.Poly(h, y)
            a, b = poly.nth(1), -poly.nth(0)
            if poly.degree() != 1 or a.is_number != monic or not (
                    monic or (b.is_number and b != 0)):
                continue    # non-monic needs b != 0 constant so that a != 0
            deg = sp.Poly(b, *problem.gens).total_degree() if b != 0 else 0
            out.append((deg, _Elimination(k, y, a, b, monic)))
    return [el for _, el in sorted(out, key=lambda t: t[0])]


def _clear(p, el):
    """(p~, e): p~ = a^e * p(y = b/a), a polynomial without y."""
    if el.monic:
        return sp.expand(sp.expand(p).subs(el.y, el.b / el.a)), 0
    poly = sp.Poly(p, el.y)
    k = max(poly.degree(), 0)
    e = k + k % 2
    return sp.expand(sum(c * el.a**(e - j) * el.b**j
                         for (j,), c in poly.terms())), e


def _reduce(problem, el):
    """Reduced problem and the maps back, or None (domain empty or the
    target denominator depends on y in the non-monic case)."""
    num, den0 = sp.fraction(sp.together(problem.target))
    if not el.monic and den0.has(el.y):
        return None
    tnum, e_target = _clear(num, el)
    tden = _clear(den0, el)[0] if el.monic else den0
    if tden == 0:
        return None
    ineqs, imap = [], {}
    for i in problem.ineqs:
        g, e = _clear(i.poly, el)
        if g.is_number:
            if g > 0 or (g == 0 and not i.strict):
                continue                     # always true: drop it
            return None                      # empty domain: claim nothing
        ineqs.append(Inequality(g, i.strict, i.text))
        imap.setdefault(g, (sp.expand(i.poly), e, i.text))
    eqs, emap = [], {}
    for k, h in enumerate(problem.eqs):
        if k == el.index:
            continue
        g, e = _clear(h, el)
        if g == 0:
            continue
        if g.is_number:
            return None
        eqs.append(g)
        emap.setdefault(g, (h, e))
    neqs = []
    for n in problem.neqs:
        g = _clear(n, el)[0]
        if g == 0:
            return None
        if not g.is_number:
            neqs.append(g)
    gens = [g for g in problem.gens if g != el.y]
    red = Problem(gens, tnum / tden, ineqs, eqs, neqs, problem.target_text)
    return red, imap, emap, e_target, num, den0


def _lift(cert, problem, el, imap, emap, e_target, num, den0):
    """Certificate for the original problem, or None."""
    if cert.lemmas:
        return None
    u = (el.y / el.b) ** e_target if e_target else sp.Integer(1)
    u_half = (el.y / el.b) ** (e_target // 2) if e_target else sp.Integer(1)
    terms = []
    for t in cert.terms:
        ws, E = [], 0
        for _, orig, _ in t.weights:
            if sp.expand(orig) not in imap:
                return None
            g, e, text = imap[sp.expand(orig)]
            ws.append((g, g, text))
            E += e
        terms.append(Term(t.coef, ws, sp.expand(t.q * el.a**(E // 2) * u_half)))
    eq_parts = []
    for hk, R in cert.eq_parts:
        if sp.expand(hk) not in emap:
            return None
        h0, e = emap[sp.expand(hk)]
        eq_parts.append((h0, sp.expand(R * el.a**e * u)))
    lifted = Certificate(terms, eq_parts, cert.den, cert.formulation)
    h, gens = problem.eqs[el.index], problem.gens
    rest = sp.expand(num * cert.den - den0 * (
        sum_of_terms(lifted) + sum(R * hk for hk, R in eq_parts)))
    Q, r = sp.div(rest, h, *gens)
    if r != 0:
        return None
    R, r = sp.div(Q, den0, *gens)
    if r == 0:
        if R != 0:
            lifted.eq_parts.append((h, sp.expand(R)))
        return lifted
    # Q need not be a multiple of den0; scaling the identity by den0^2 (even
    # power of a factor of F's own denominator, > 0 where F is defined)
    # makes the h-cofactor den0*Q a polynomial.
    terms = [Term(t.coef, t.weights, sp.expand(t.q * den0)) for t in terms]
    eq_parts = [(hk, sp.expand(R * den0**2)) for hk, R in eq_parts]
    return Certificate(terms, eq_parts + [(h, sp.expand(den0 * Q))],
                       sp.factor(cert.den * den0**2), cert.formulation)


def try_eliminations_and_multipliers(problem, max_tier, log, nice,
                                     try_multipliers):
    """Monic elimination first (it lowers the variable count and keeps
    degrees), then multipliers, then non-monic elimination (clearing a^e
    raises degrees, so it is only worth its time when multipliers fail)."""
    def eliminate(monic):
        return try_equality_elimination(problem, max_tier, log, nice,
                                        try_multipliers, monic)
    if search_options.symmetric or any(
            f.slice_eq is not None for f in prepare(problem).formulations):
        # a+b+c=k: homogenising keeps symmetry and wins; eliminating breaks it
        return try_multipliers(problem, max_tier, log, nice) \
            or eliminate(True) or eliminate(False)
    return eliminate(True) or try_multipliers(problem, max_tier, log, nice) \
        or eliminate(False)


def _solve_reduced(red, max_tier, log, nice, try_multipliers):
    res = solve_core(red, max_tier, log, nice=nice)
    if res.status == "PROVED" or time_budget.expired():
        return res
    return try_eliminations_and_multipliers(red, max_tier, log, nice,
                                            try_multipliers)


def try_equality_elimination(problem, max_tier, log, nice, try_multipliers,
                             monic):
    """Eliminate one equality (monic or non-monic candidates only), solve
    the rest (recursively: depth is bounded by the number of equalities),
    lift and re-verify.  Only the first candidate with a non-degenerate
    reduction is tried, to bound the cost."""
    if not problem.eqs or len(problem.gens) < 2 or time_budget.expired():
        return None
    for el in _candidates(problem, monic):
        reduced = _reduce(problem, el)
        if reduced is not None:
            break
    else:
        return None
    red, imap, emap, e_target, num, den0 = reduced
    if el.monic:
        log(f"  khử đẳng thức: thế {el.y} = {sp.sstr(el.b / el.a)}")
    else:
        log(f"  khử đẳng thức: thế {el.y} = {sp.sstr(el.b)}/({sp.sstr(el.a)}),"
            f" {sp.sstr(el.a)} != 0 vì {sp.sstr(el.a * el.y)} = {sp.sstr(el.b)};"
            f" nhân lũy thừa chẵn của {sp.sstr(el.a)} để khử mẫu")
    res = _solve_reduced(red, max_tier, log, nice, try_multipliers)
    if res is None or res.certificate is None:    # PROVED or None
        return None
    cert = _lift(res.certificate, problem, el, imap, emap, e_target, num, den0)
    if cert is None:
        log("  không đưa được chứng chỉ về biến ban đầu")
        return None
    cert.formulation = f"khử {el.y} theo {sp.sstr(problem.eqs[el.index])} = 0; " \
        + cert.formulation
    ok, msg = verify(cert, problem)
    if not ok:
        log(f"  bộ kiểm từ chối sau khi khử đẳng thức: {msg}")
        return None
    if nice and not is_nice(cert, problem.gens):
        log("  chứng chỉ đúng nhưng hệ số không đẹp: bỏ qua (chế độ đẹp)")
        ordinary_incumbent.offer(cert, problem)
        return None
    return Result("PROVED", certificate=cert, message=msg)
