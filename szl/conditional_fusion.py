"""fuse_conditional(): one conditional SOS quotient from a sign split of a
problem whose domain the conditional quotient accepts (affine or concave
quadratic conditions, affine equalities, != conditions, F = num/den0).

Each case certificate is read as  D F = A + (+-C) U + E  (as the leaf
identity num*D = den0*(A + (+-C) U + E) says) with A, U sums of c W q^2
(W a product of the problem's conditions), E = sum R h over equalities
h = 0, and D a sum of the same form as A, so D >= 0 on the WHOLE domain, not
only on its case.  An even power of the cut goes into the square, an odd
power leaves one C and the term goes to U.  With D+ F = A+ + C U + E+ and
D- F = A- - C V + E-, the sums M = V D+ + U D- and S = V A+ + U A- give
M F = S + V E+ + U E- (the C terms cancel); the shortcuts of fuse() (U = 0,
V = 0, V = r U) apply unchanged and scale E the same way.  combine() keeps
the equality parts so fused_legacy_certificate can print them; the
quotient drops them, its verifier checks M F = S on the equalities' subspace.
The result must pass conditional_quotient.verify_conditional_quotient, which
also needs a rational point of the domain where every condition is > 0
(conditional_witness).  None means no fusion; the split proof stays valid."""
from math import gcd, lcm

import sympy as sp

from .artin_certificate import rational_polynomial
from .conditional_quotient import (ConditionalQuotient, ConditionalSquare,
                                   check_conditional_problem,
                                   verify_conditional_quotient)
from .conditional_witness import interior_point
from .disjunctive_certificate import MAX_FUSED_TERMS, SignSplit


def _square(coef, weights, root):
    """Canonical square: weights sorted, each pair g*g moved into the root
    (g^2 W q^2 = W (g q)^2)."""
    ws = sorted((sp.expand(w) for w in weights), key=sp.default_sort_key)
    kept, root, i = [], sp.expand(root), 0
    while i < len(ws):
        if i + 1 < len(ws) and ws[i] == ws[i + 1]:
            root, i = sp.expand(root * ws[i]), i + 2
        else:
            kept.append(ws[i])
            i += 1
    return ConditionalSquare(sp.Rational(coef), tuple(kept), root)


def _times(a, b):
    return [_square(x.coef * y.coef, x.weights + y.weights, x.root * y.root)
            for x in a for y in b]


def _scaled(squares, k):
    return [ConditionalSquare(s.coef * k, s.weights, s.root) for s in squares]


def _value(squares):
    return sp.expand(sum((s.coef * sp.Mul(*s.weights) * s.root**2
                          for s in squares), sp.Integer(0)))


def _odd_factor(f, hyps, gens):
    """f as conditional squares: f itself a condition, or positive
    coefficients with every odd-exponent variable a condition x >= 0:
    c x^m = c (prod x_i^(m_i mod 2)) (x^floor(m/2))^2."""
    if sp.expand(f) in hyps:
        return [_square(1, (f,), 1)]
    p = sp.Poly(f, *gens)
    if not all(c > 0 for c in p.coeffs()):
        return None
    out = []
    for m, c in zip(p.monoms(), p.coeffs()):
        odd = [g for g, e in zip(gens, m) if e % 2]
        if any(g not in hyps for g in odd):
            return None
        out.append(_square(c, odd, sp.Mul(*[g**(e // 2)
                                            for g, e in zip(gens, m)])))
    return out


def _den_squares(den, hyps, gens):
    """The leaf denominator as conditional squares, or None."""
    den = sp.sympify(den)
    if den.is_number:
        return [_square(den, (), 1)] if den.is_Rational and den > 0 else None
    if not rational_polynomial(den, gens):
        return None
    const, factors = sp.factor_list(sp.expand(den), *gens)
    if not (const.is_Rational and const > 0):
        return None
    out = [_square(const, (), 1)]
    for f, k in factors:
        piece = [_square(1, (), f**(k // 2))]
        if k % 2:
            odd = _odd_factor(f, hyps, gens)
            if odd is None:
                return None
            piece = _times(odd, piece)
        out = _times(out, piece)
        if len(out) > MAX_FUSED_TERMS:
            return None
    return out


def _normalize_leaf(cert, signed_cut, hyps, gens, lemma_polys=None):
    """(D, d, A, U, E) with d*F = A + signed_cut*U + E in the leaf's sense:
    d the leaf denominator, D the same as conditional squares (None when it
    is not recognizably >= 0 on the domain), E the equality parts [(h, R)].
    None when the leaf uses a weight that is neither a condition, one of
    lemma_polys nor the signed cut; lemma_polys None refuses any lemma."""
    if cert.lemmas and lemma_polys is None:
        return None
    allowed = hyps | set(lemma_polys or ())
    if not rational_polynomial(cert.den, gens):
        return None
    E = []
    for h, R in cert.eq_parts:
        if not (rational_polynomial(h, gens) and rational_polynomial(R, gens)):
            return None
        E.append((sp.expand(h), sp.expand(R)))
    A, U = [], []
    for t in cert.terms:
        if not (sp.sympify(t.coef).is_Rational
                and rational_polynomial(t.q, gens)):
            return None
        ws, k = [], 0
        for _, orig, _ in t.weights:
            o = sp.expand(orig)
            if o in allowed:
                ws.append(o)
            elif sp.expand(o - signed_cut) == 0:
                k += 1
            else:
                return None
        sq = _square(t.coef, ws, signed_cut**(k // 2) * t.q)
        (U if k % 2 else A).append(sq)
    D = _den_squares(cert.den, hyps, gens)
    return D, sp.expand(cert.den), A, U, E


def normalized_leaves(split, problem, hyps, lemma_polys=None):
    """Both leaves of a split normalized against its cut, or None."""
    gens = problem.gens
    if not isinstance(split, SignSplit) or \
            not rational_polynomial(split.cut, gens):
        return None
    C = sp.expand(split.cut)
    if C == 0:
        return None
    plus = _normalize_leaf(split.plus, C, hyps, gens, lemma_polys)
    minus = _normalize_leaf(split.minus, sp.expand(-C), hyps, gens,
                            lemma_polys)
    return None if plus is None or minus is None else (plus, minus)


def _merge(squares):
    """Squares with the same weights and roots equal up to sign merge."""
    out = {}
    for s in squares:
        r = sp.expand(s.root)
        if r == 0:
            continue
        key = (s.weights, r) if (s.weights, sp.expand(-r)) not in out \
            else (s.weights, sp.expand(-r))
        out[key] = out.get(key, 0) + s.coef
    return [ConditionalSquare(c, w, r) for (w, r), c in out.items()]


def _common_scale(den, num):
    coefs = [sp.Rational(s.coef) for s in den + num]
    g = sp.Rational(gcd(*[c.p for c in coefs]), lcm(*[c.q for c in coefs]))
    return _scaled(den, 1 / g), _scaled(num, 1 / g)


def _ratio(U, V, gens):
    """r with V = r U as polynomials, else None."""
    pu, pv = sp.Poly(U, *gens).as_dict(), sp.Poly(V, *gens).as_dict()
    if pu.keys() != pv.keys():
        return None
    r = {sp.Rational(pv[m]) / sp.Rational(pu[m]) for m in pu}
    return r.pop() if len(r) == 1 else None


def _parts_times(parts, k):
    return [(h, sp.expand(k * R)) for h, R in parts]


def merge_parts(parts):
    """Equality parts with the same h add up; zero multipliers go."""
    out = {}
    for h, R in parts:
        out[h] = sp.expand(out.get(h, 0) + R)
    return [(h, R) for h, R in out.items() if R != 0]


def combine(plus, minus, gens):
    """The fused identity  d*F = value(num) + E  from two normalized leaves:
    (den, d, num, E) with den the squares of d (None when a leaf
    denominator has no squares form), or None when the product has too many
    terms."""
    (Dp, dp, Ap, U, Ep), (Dm, dm, Am, V, Em) = plus, minus
    squares = Dp is not None and Dm is not None
    u, v = _value(U), _value(V)
    if u == 0:                 # the C >= 0 case alone covers the domain
        return Dp, dp, Ap, Ep
    if v == 0:
        return Dm, dm, Am, Em
    if (r := _ratio(u, v, gens)) is not None and r > 0:
        m, k = r.p, r.q        # V = (m/k) U: m*D+ + k*D-
        den = _scaled(Dp, m) + _scaled(Dm, k) if squares else None
        return den, sp.expand(m * dp + k * dm), \
            _scaled(Ap, m) + _scaled(Am, k), \
            _parts_times(Ep, m) + _parts_times(Em, k)
    size = len(V) * (len(Dp or [1]) + len(Ap)) + \
        len(U) * (len(Dm or [1]) + len(Am))
    if size > MAX_FUSED_TERMS:
        return None
    den = _times(V, Dp) + _times(U, Dm) if squares else None
    return den, sp.expand(v * dp + u * dm), \
        _times(V, Ap) + _times(U, Am), \
        _parts_times(Ep, v) + _parts_times(Em, u)


def fuse_conditional(split, problem):
    """One ConditionalQuotient from a sign split of a problem the
    conditional quotient accepts, or None (unsupported leaf form, no
    interior point, too many product terms, or the result does not
    verify)."""
    if not check_conditional_problem(problem)[0] or \
            not isinstance(split, SignSplit):
        return None
    hyps = {sp.expand(i.poly) for i in problem.ineqs}
    leaves = normalized_leaves(split, problem, hyps)
    if leaves is None or leaves[0][0] is None or leaves[1][0] is None:
        return None
    witness = interior_point(problem)
    if witness is None:
        return None
    fused = combine(*leaves, problem.gens)
    if fused is None:
        return None
    den, num = _merge(fused[0]), _merge(fused[2])
    if not den:
        return None
    den, num = _common_scale(den, num)
    quot = ConditionalQuotient(den, num, witness)
    return quot if verify_conditional_quotient(quot, problem)[0] else None
