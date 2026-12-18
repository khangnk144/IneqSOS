"""fuse_to_certificate(): a sign split of ANY problem as one ordinary
certificate, accepted only when the unchanged certificate.verify accepts it.

conditional_fusion.combine() turns the two case identities
    num*D+ = den0*(A+ + C U + E+),   num*D- = den0*(A- - C V + E-)
into  num*M = den0*(S + E)  with M = V D+ + U D- (or the shortcuts), S a
sum of positive rationals times products of the problem's hypotheses (or
of the leaves' proved lemmas) times squares, and E = sum R_k h_k over the
problem's equalities.  That is exactly the legacy identity
    F = [ sum lambda_j W_j q_j^2 + sum R_k h_k ] / Den,   Den = M,
so the fused proof is a Certificate and soundness comes entirely from
verify(): the identity is re-expanded, every weight must be a hypothesis or
a lemma whose own certificate it re-checks, every equality must be one of
the problem's, and Den must be > 0 on the domain (zero at most at the
origin, which it then checks directly).  M >= 0 is never assumed here: when
verify cannot show the denominator positive, there is no fusion and the
split stays."""
from math import gcd, lcm

import sympy as sp

from .certificate import Certificate, Term, verify
from .conditional_fusion import combine, merge_parts, normalized_leaves

FORMULATION = "gộp hai trường hợp chia dấu"


def _leaf_lemmas(split):
    """The leaves' lemmas, one per polynomial (first one wins)."""
    out = {}
    for cert in (split.plus, split.minus):
        for L in getattr(cert, "lemmas", ()) or ():
            out.setdefault(sp.expand(L.poly), L)
    return out


def _merge(squares):
    """Same weights and roots equal up to sign: one term."""
    out = {}
    for s in squares:
        r = sp.expand(s.root)
        if r == 0:
            continue
        key = (s.weights, r) if (s.weights, sp.expand(-r)) not in out \
            else (s.weights, sp.expand(-r))
        out[key] = out.get(key, 0) + s.coef
    return [(c, w, r) for (w, r), c in out.items()]


def _content(squares, den, gens):
    """Positive rational dividing every weight and every coefficient of
    the denominator (both sides of the identity scale together)."""
    coefs = [sp.Rational(c) for c, _, _ in squares] + \
        [abs(sp.Rational(c)) for c in sp.Poly(den, *gens).coeffs()]
    coefs = [c for c in coefs if c != 0]
    return sp.Rational(gcd(*[c.p for c in coefs]), lcm(*[c.q for c in coefs]))


def fuse_to_certificate(split, problem):
    """A Certificate for the root problem fused from the split, or None
    (unsupported leaf, too many product terms, or verify refuses it)."""
    gens = problem.gens
    lemmas = _leaf_lemmas(split)
    hyps = {sp.expand(i.poly) for i in problem.ineqs}
    leaves = normalized_leaves(split, problem, hyps, set(lemmas))
    if leaves is None:
        return None
    fused = combine(*leaves, gens)
    if fused is None:
        return None
    _, den, num, parts = fused
    den, num, parts = sp.expand(den), _merge(num), merge_parts(parts)
    if den == 0 or not num and not parts:
        return None
    g = _content(num, den, gens)
    texts = {sp.expand(i.poly): i.text for i in problem.ineqs}
    texts.update({p: L.name for p, L in lemmas.items()})
    terms = [Term(sp.Rational(c) / g,
                  [(w, w, texts.get(w, sp.sstr(w))) for w in ws], r)
             for c, ws, r in num]
    used = {w for _, ws, _ in num for w in ws}
    cert = Certificate(terms, [(h, sp.expand(R / g)) for h, R in parts],
                       sp.factor(den / g), FORMULATION,
                       [L for p, L in lemmas.items() if p in used])
    return cert if verify(cert, problem)[0] else None
