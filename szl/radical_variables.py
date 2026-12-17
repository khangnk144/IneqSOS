"""Constants like sqrt(21) or 2^(1/3) block the rational LP.  Treat each root
r = n^(1/k) as a new variable s with s > 0 and s^k = n: the problem becomes
one with rational coefficients.  A certificate for it, with s replaced back
by r, is a certificate for the original problem (re-verified there)."""
from dataclasses import replace

import sympy as sp

from .certificate import Certificate, Term
from .problem_parser import Inequality


def _roots(problem):
    exprs = [problem.target] + [i.poly for i in problem.ineqs] + \
        list(problem.eqs) + list(problem.neqs)
    roots = set()
    for e in exprs:
        for p in e.atoms(sp.Pow):
            if p.base.is_Integer and p.base > 0 and p.exp.is_Rational \
                    and not p.exp.is_Integer:
                roots.add((int(p.base), int(p.exp.q)))
    return sorted(roots)


def has_radicals(problem):
    return bool(_roots(problem))


def as_variables(problem):
    """(augmented problem, {s: root}) with every root n^(1/k) -> s."""
    gens, ineqs, eqs = list(problem.gens), list(problem.ineqs), list(problem.eqs)
    subs, back = {}, {}
    for n, k in _roots(problem):
        s = sp.Symbol(f"r{n}_{k}" if k != 2 else f"sqrt{n}", real=True)
        root = sp.Integer(n) ** sp.Rational(1, k)
        back[s] = root
        gens.append(s)
        ineqs.append(Inequality(s, True, f"{s}>0"))
        eqs.append(s**k - n)
        for p in range(1, k):            # n^(p/k) -> s^p
            subs[sp.Integer(n) ** sp.Rational(p, k)] = s**p
    sub = lambda e: sp.expand(e.xreplace(subs)) if e.is_polynomial() \
        else e.xreplace(subs)
    aug = replace(problem, gens=gens, target=sub(problem.target),
                  ineqs=[replace(i, poly=sub(i.poly)) for i in ineqs],
                  eqs=[sub(e) for e in eqs], neqs=[sub(e) for e in problem.neqs])
    return aug, back


def map_back(cert, back):
    """Replace every s by its root: weights that become constants (s > 0)
    are folded into the coefficient; s^k - n = 0 parts vanish."""
    put = lambda e: sp.expand(sp.sympify(e).xreplace(back))
    terms = []
    for t in cert.terms:
        coef, ws = t.coef, []
        for used, orig, text in t.weights:
            if put(orig).is_number:
                coef *= put(used)
            else:
                ws.append((put(used), put(orig), text))
        terms.append(Term(sp.radsimp(coef), ws, put(t.q)))
    eq_parts = [(put(h), put(R)) for h, R in cert.eq_parts if put(h) != 0]
    return Certificate(terms, eq_parts, sp.factor(put(cert.den)),
                       cert.formulation + " (căn → biến)")
