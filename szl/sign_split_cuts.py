"""Cuts C for a binary sign split, and an exact symmetry between its cases.

cut_pool ranks a few candidate C from the monomials of the prepared target
with negative coefficients: products x_i*x_j of two variables of such a
monomial (odd exponents in it first: there the cut fixes the monomial's
sign), then single variables, then differences x_i - x_j.  The pool is only
a ranking; every case is proved and verified exactly afterwards.

mirror(problem, cut) looks for a substitution (one variable to its
negative, or two variables swapped) that maps C to -C and leaves F and every
hypothesis unchanged; then the case C <= 0 is the image of the case C >= 0
and mirror_certificate moves a certificate across.  The moved certificate
is checked by the ordinary verifier before use."""
from itertools import combinations

import sympy as sp

from .certificate import Certificate, Term
from .preprocess import prepare

MAX_CUTS = 8


def _canonical(cut, gens):
    """Primitive integer content, positive leading coefficient: C and -C
    (or 2C) are the same cut."""
    poly = sp.Poly(cut, *gens)
    _, prim = poly.primitive()
    if prim.LC() < 0:
        prim = -prim
    return sp.expand(prim.as_expr())


def _sign_known(cut, problem, nonneg):
    """C or -C is >= 0 on the whole domain by a hypothesis or by its form
    (a monomial whose odd-exponent variables are all assumed >= 0)."""
    for ineq in problem.ineqs:
        ratio = sp.cancel(cut / ineq.poly)
        if ratio.is_number and ratio != 0:
            return True
    poly = sp.Poly(cut, *problem.gens)
    if len(poly.terms()) == 1:
        (mon, _), = poly.terms()
        return all(g in nonneg for g, e in zip(problem.gens, mon) if e % 2)
    return False


def cut_pool(problem, limit=MAX_CUTS):
    """Up to `limit` canonical cuts, best first; [] when the target has no
    rational polynomial numerator to read monomials from."""
    gens = problem.gens
    try:
        P = sp.Poly(prepare(problem).P, *gens)
    except sp.PolynomialError:
        return []
    if not all(c.is_Rational for c in P.coeffs()):
        return []
    neg = [m for m, c in P.terms() if c < 0]
    used = sorted({i for m in neg for i, e in enumerate(m) if e}) or \
        list(range(len(gens)))
    nonneg = {i.poly for i in problem.ineqs if i.poly in gens}

    def score(idx):            # (monomials with odd exponents, containing)
        odd = sum(all(m[i] % 2 for i in idx) for m in neg)
        return (-odd, -sum(all(m[i] for i in idx) for m in neg))
    pairs = sorted(combinations(used, 2), key=score)
    singles = sorted(([i] for i in used), key=score)
    cands = [gens[i] * gens[j] for i, j in pairs] + \
        [gens[i] for i, in singles] + \
        [gens[i] - gens[j] for i, j in combinations(used, 2)]
    out = []
    for c in cands:
        c = _canonical(c, gens)
        if c not in out and not _sign_known(c, problem, nonneg):
            out.append(c)
    return out[:limit]


def _image(sub):
    return lambda e: sp.expand(sp.sympify(e).subs(sub, simultaneous=True))


def _problem_invariant(problem, img):
    if sp.cancel(sp.together(img(problem.target) - problem.target)) != 0:
        return False
    ineqs = {(sp.expand(i.poly), i.strict) for i in problem.ineqs}
    if {(img(p), s) for p, s in ineqs} != ineqs:
        return False
    for group in (problem.eqs, problem.neqs):
        base = {sp.expand(e) for e in group} | {sp.expand(-e) for e in group}
        if not all(img(e) in base for e in group):
            return False
    return True


def mirror(problem, cut):
    """A substitution {x: image} with C -> -C and the problem unchanged,
    or None.  Problems with proved lemmas are left alone."""
    if problem.lemma_count:
        return None
    gens = problem.gens
    subs = [{g: -g} for g in gens] + \
        [{a: b, b: a} for a, b in combinations(gens, 2)]
    for sub in subs:
        img = _image(sub)
        if sp.expand(img(cut) + cut) == 0 and _problem_invariant(problem, img):
            return sub
    return None


def mirror_certificate(cert, sub, case_problem):
    """The image of a certificate of one case under `sub`, written with the
    hypotheses (and their texts) of the other case `case_problem`."""
    img = _image(sub)
    texts = {sp.expand(i.poly): i.text for i in case_problem.ineqs}
    terms = [Term(t.coef, [(img(u), img(o), texts.get(img(o), x))
                           for u, o, x in t.weights], img(t.q))
             for t in cert.terms]
    eqs = {sp.expand(e) for e in case_problem.eqs}
    parts = []
    for h, R in cert.eq_parts:       # h may come back as -h: flip R too
        h2, R2 = img(h), img(R)
        if h2 not in eqs:
            h2, R2 = sp.expand(-h2), sp.expand(-R2)
        parts.append((h2, R2))
    den = sp.factor(sp.sympify(cert.den).subs(sub, simultaneous=True))
    return Certificate(terms, parts, den, cert.formulation)
