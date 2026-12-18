"""Binary sign split: a proof of F >= 0 in the two cases C >= 0 and C <= 0.

Every point of the domain has C >= 0 or -C >= 0 (C = 0 lies in both), so two
ordinary certificates, one per case, prove the problem.  The verifier builds
both case problems itself from the root problem and C; a split never carries
problems of its own, so no other hypothesis can be slipped into a case.

fuse() turns a split of a global polynomial F into one SOS quotient: if
  D+ F = A+ + C U   and   D- F = A- - C V
with D+-, A+-, U, V global sums of squares, then with M = V D+ + U D- and
S = V A+ + U A-, M F = S (the C terms cancel).  When U = k T and V = m T for
one T, the smaller M = m D+ + k D- works too."""
from dataclasses import dataclass, replace
from math import gcd, lcm

import sympy as sp

from .artin_certificate import (SOSQuotient, WeightedSquare,
                                check_global_problem, rational_polynomial,
                                sos_value, verify_global_quotient)
from .certificate import Certificate, verify
from .problem_parser import Inequality

MAX_FUSED_TERMS = 400          # products of squares grow fast; give up beyond


@dataclass
class SignSplit:
    cut: sp.Expr               # C, a nonzero polynomial
    plus: Certificate          # the problem plus C >= 0
    minus: Certificate         # the problem plus -C >= 0


def branch_problems(problem, cut):
    """(problem with C >= 0, problem with -C >= 0): the root's target, gens
    and hypotheses plus exactly one non-strict inequality.  It goes before
    any proved lemmas, which stay the last hypotheses."""
    C = sp.expand(cut)
    base = list(problem.ineqs)
    k = len(base) - problem.lemma_count

    def with_cut(poly, text):
        return replace(problem, ineqs=base[:k] + [Inequality(poly, False, text)]
                       + base[k:])
    s = sp.sstr(C).replace("**", "^")
    return with_cut(C, f"{s} >= 0"), with_cut(sp.expand(-C), f"{s} <= 0")


def verify_sign_split(split, problem):
    """Return (ok, message): each case certificate passes the ordinary
    verifier on the case problem built here from `problem` and the cut."""
    if not isinstance(split, SignSplit):
        return False, "Không phải chứng minh chia dấu."
    if not rational_polynomial(split.cut, problem.gens):
        return False, "C phải là đa thức hệ số hữu tỉ theo các biến đã khai báo."
    if sp.expand(split.cut) == 0:
        return False, "C = 0 không chia được miền thành hai trường hợp."
    if not (isinstance(split.plus, Certificate)
            and isinstance(split.minus, Certificate)):
        return False, "Thiếu chứng chỉ cho một trường hợp."
    plus_problem, minus_problem = branch_problems(problem, split.cut)
    for name, cert, sub in (("C ≥ 0", split.plus, plus_problem),
                            ("C ≤ 0", split.minus, minus_problem)):
        ok, msg = verify(cert, sub)
        if not ok:
            return False, f"Trường hợp {name}: {msg}"
    return True, ("Đã kiểm chứng cả hai trường hợp C ≥ 0 và C ≤ 0 (mỗi điểm "
                  "thuộc ít nhất một trường hợp) bằng số học chính xác.")


def _times(a, b):
    """Product of two sums of weighted squares: product of squares = square
    of the product."""
    return [WeightedSquare(x.coef * y.coef, sp.expand(x.root * y.root))
            for x in a for y in b]


def _scaled(squares, k):
    return [WeightedSquare(s.coef * k, s.root) for s in squares]


def _den_squares(den, gens):
    """The leaf denominator as weighted squares when it is recognizably a
    global SOS: a positive constant times factors that are even powers, or
    polynomials with positive coefficients and even exponents only."""
    den = sp.sympify(den)
    if den.is_number:
        return [WeightedSquare(sp.Rational(den), sp.Integer(1))] \
            if den.is_Rational and den > 0 else None
    if not rational_polynomial(den, gens):
        return None
    const, factors = sp.factor_list(sp.expand(den), *gens)
    if not (const.is_Rational and const > 0):
        return None
    out = [WeightedSquare(sp.Rational(const), sp.Integer(1))]
    for f, k in factors:
        piece = [WeightedSquare(sp.Integer(1), f**(k // 2))]
        if k % 2:
            p = sp.Poly(f, *gens)
            if not all(c > 0 for c in p.coeffs()) or \
                    any(e % 2 for m in p.monoms() for e in m):
                return None
            piece = [WeightedSquare(c, sp.Mul(*[g**(e // 2) for g, e in
                                                zip(gens, m)]) * f**(k // 2))
                     for m, c in zip(p.monoms(), p.coeffs())]
        out = _times(out, piece)
        if len(out) > MAX_FUSED_TERMS:
            return None
    return out


def _normalize_leaf(cert, signed_cut, gens):
    """(D, A, U) with D*F = A + signed_cut*U, or None when the leaf uses
    anything but powers of signed_cut as weights."""
    if cert.eq_parts or cert.lemmas:
        return None
    D = _den_squares(cert.den, gens)
    if D is None:
        return None
    A, U = [], []
    for t in cert.terms:
        if not (sp.sympify(t.coef).is_Rational
                and rational_polynomial(t.q, gens)):
            return None
        if any(sp.expand(o - signed_cut) != 0 for _, o, _ in t.weights):
            return None
        k = len(t.weights)    # signed_cut^k q^2: even part into the square
        sq = WeightedSquare(sp.Rational(t.coef), sp.expand(
            signed_cut**(k // 2) * t.q))
        (U if k % 2 else A).append(sq)
    return D, A, U


def _merge(squares):
    """Squares whose roots agree up to sign become one square."""
    out = {}
    for s in squares:
        r = sp.expand(s.root)
        if r == 0:
            continue
        key = r if sp.expand(-r) not in out else sp.expand(-r)
        out[key] = out.get(key, 0) + s.coef
    return [WeightedSquare(c, r) for r, c in out.items()]


def _common_scale(den, num):
    """Divide both sides by the gcd of all weights (M F = S stays true)."""
    coefs = [sp.Rational(s.coef) for s in den + num]
    g = sp.Rational(gcd(*[c.p for c in coefs]), lcm(*[c.q for c in coefs]))
    return _scaled(den, 1 / g), _scaled(num, 1 / g)


def _ratio(U, V, gens):
    """r > 0 rational with V = r U as polynomials (exact coefficient maps),
    else None."""
    pu, pv = sp.Poly(U, *gens).as_dict(), sp.Poly(V, *gens).as_dict()
    if pu.keys() != pv.keys():
        return None
    r = {sp.Rational(pv[m]) / sp.Rational(pu[m]) for m in pu}
    return r.pop() if len(r) == 1 else None


def fuse(split, problem):
    """One SOSQuotient for a global polynomial F from a sign split, or None
    (unsupported leaf form, too many product terms, or the result does not
    verify).  A failed fusion does not make the split proof invalid.  The
    quotient is checked on its own, so the leaves need no replay here."""
    if not check_global_problem(problem)[0] or not isinstance(split, SignSplit):
        return None
    gens = problem.gens
    if not rational_polynomial(split.cut, gens):
        return None
    C = sp.expand(split.cut)
    if C == 0:
        return None
    plus = _normalize_leaf(split.plus, C, gens)
    minus = _normalize_leaf(split.minus, sp.expand(-C), gens)
    if plus is None or minus is None:
        return None
    (Dp, Ap, U), (Dm, Am, V) = plus, minus
    u, v = sos_value(U), sos_value(V)
    if u == 0:                 # the C >= 0 leaf alone is global
        den, num = Dp, Ap
    elif v == 0:
        den, num = Dm, Am
    elif (r := _ratio(u, v, gens)) is not None and r > 0:
        m, k = r.p, r.q        # V = (m/k) U: m*D+ + k*D-
        den, num = _scaled(Dp, m) + _scaled(Dm, k), _scaled(Ap, m) + _scaled(Am, k)
    else:
        size = len(V) * (len(Dp) + len(Ap)) + len(U) * (len(Dm) + len(Am))
        if size > MAX_FUSED_TERMS:
            return None
        den = _times(V, Dp) + _times(U, Dm)
        num = _times(V, Ap) + _times(U, Am)
    den, num = _merge(den), _merge(num)
    if not den:
        return None
    den, num = _common_scale(den, num)
    quot = SOSQuotient(den, num)
    return quot if verify_global_quotient(quot, problem)[0] else None
