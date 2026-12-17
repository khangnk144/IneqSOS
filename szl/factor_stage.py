"""Tier 0: certificate straight from a factorisation P = c * prod f_i^k_i.

Even powers go into q.  Each odd-power factor must be proven nonnegative on
its own: it matches a hypothesis g >= 0 (up to a constant), or it is a PSD
quadratic (exact completing of squares, also over Q(sqrt d)), or -- for
rational factors -- the LP search proves it.  The factor certificates are then
multiplied out, which again gives a sum of W*q^2 terms.
"""
import sympy as sp

from .certificate import Term
from .quadratic_form_sos import quadratic_sos


def _algebraic_constants(expr):
    return sorted({a for a in expr.atoms(sp.Pow)
                   if a.is_number and not a.is_Rational}, key=sp.default_sort_key)


def _match_weight(f, weights):
    """weights: [(used poly, original g, text)]. Returns (kappa, weight)."""
    for w in weights:
        ratio = sp.cancel(f / w[0])
        if ratio.is_number and ratio != 0:
            return ratio, w
    return None


def _mul(terms, coef=1, weights=(), q=1):
    return [Term(t.coef * coef, t.weights + list(weights), t.q * q)
            for t in terms]


def factor_terms(P, gens, weights, prove_factor):
    """prove_factor(f) -> list[Term] or None (used for rational factors)."""
    if P == 0:
        return []
    ext = _algebraic_constants(P)
    try:
        const, factors = sp.factor_list(P, *gens, extension=ext) if ext \
            else sp.factor_list(P, *gens)
    except (sp.PolynomialError, NotImplementedError):
        return None
    if len(factors) == 1 and factors[0][1] == 1 and \
            _match_weight(factors[0][0], weights) is None and \
            sp.Poly(factors[0][0], *gens).total_degree() > 2:
        return None          # irreducible: nothing to gain, leave it to the LP
    terms =[Term(sp.nsimplify(const) if ext else const, [], sp.Integer(1))]
    for f, k in factors:
        if k // 2:
            terms = _mul(terms, q=f ** (k // 2))
        if k % 2 == 0:
            continue
        hit = _match_weight(f, weights)
        if hit is not None:
            terms = _mul(terms, coef=hit[0], weights=[hit[1]])
            continue
        sub = None
        if sp.Poly(f, *gens).total_degree() <= 2:
            quad = quadratic_sos(f, gens)
            if quad is not None:
                sub = [Term(c, [], q) for c, q in quad]
        if sub is None and not _algebraic_constants(f):
            sub = prove_factor(f)
        if sub is None:
            return None
        terms = [Term(t.coef * s.coef, t.weights + s.weights, t.q * s.q)
                 for t in terms for s in sub]
    if not all(sp.simplify(t.coef).is_positive for t in terms):
        return None
    return [Term(sp.radsimp(t.coef), t.weights, t.q) for t in terms]
