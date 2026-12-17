"""Turn a Problem into polynomial formulations ready for the SUI search.

F = N/Q is rewritten as F = P/Den with Den > 0 on the domain (P = N*M, where M
collects the odd-power factors of Q whose sign is not known).  Equality
constraints s - c = 0 with s linear homogeneous allow homogenisation (the
classic step of the source paper, Vi du 5 / Vi du 8).
"""
from dataclasses import dataclass, field

import sympy as sp

from .quadratic_form_sos import quadratic_sos


@dataclass
class Formulation:
    name: str
    P: sp.Expr                 # polynomial that the certificate must equal
    weights: list              # [(poly, text)] each poly >= 0 on the domain
    mult_eqs: list             # equalities handled by free multiplier columns
    slice_eq: sp.Expr = None   # h used for homogenisation (P_orig - P in <h>)
    scale: sp.Expr = 1         # P = scale * (P_orig mod h); scale > 0


@dataclass
class Prepared:
    P: sp.Expr                 # F = P / den
    den: sp.Expr               # positive on the domain (1 when F polynomial)
    formulations: list = field(default_factory=list)


def _sign_conditions(problem):
    nonneg, pos = set(), set()
    for ineq in problem.ineqs:
        if ineq.poly in problem.gens:
            nonneg.add(ineq.poly)
            if ineq.strict:
                pos.add(ineq.poly)
    nonzero = {g for e in problem.neqs for g in problem.gens
               if sp.cancel(e / g).is_number}
    return nonneg, pos | (nonneg & nonzero)     # x >= 0 and x != 0: x > 0


def known_positive(f, problem):
    """Sufficient (not necessary) syntactic tests that f > 0 on the domain."""
    if f.is_number:
        return bool(f > 0)
    for ineq in problem.ineqs:
        ratio = sp.cancel(f / ineq.poly)
        if ineq.strict and ratio.is_number and ratio > 0:
            return True
    poly = sp.Poly(f, *problem.gens)
    if poly.total_degree() <= 2:     # e.g. a^2-a+1 = (a-1/2)^2 + 3/4 > 0
        terms = quadratic_sos(f, problem.gens)
        if terms and any(q.is_number for _, q in terms):
            return True
    coeffs = poly.coeffs()
    if not all(c > 0 for c in coeffs):
        return False
    nonneg, pos = _sign_conditions(problem)
    used = f.free_symbols
    has_const = poly.coeff_monomial(1) > 0
    if used <= pos or (has_const and used <= nonneg):
        return True
    even = all(all(e % 2 == 0 for e in m) for m in poly.monoms())
    return even and has_const


def split_fraction(problem):
    gens = problem.gens
    num, den = sp.fraction(sp.together(problem.target))
    for part in (num, den):
        if not part.is_polynomial(*gens):
            raise ValueError("Chỉ hỗ trợ biểu thức đa thức/phân thức "
                             "(căn, hàm siêu việt nằm ngoài phạm vi).")
    if den.is_number:
        return sp.expand(num / den), sp.Integer(1)
    const, factors = sp.factor_list(den, *gens)
    extra = sp.Integer(-1 if const < 0 else 1)
    for f, k in factors:
        if k % 2 == 1 and not known_positive(f, problem):
            extra *= f
    return sp.expand(num * extra), sp.factor(den * extra)


def _homogenize(expr, gens, s, c):
    poly = sp.Poly(expr, *gens)
    d = poly.total_degree()
    parts = {}
    for mon, coef in poly.terms():
        k = sum(mon)
        parts[k] = parts.get(k, 0) + coef * sp.Mul(*[g**e for g, e in zip(gens, mon)])
    return sp.expand(sum(v * (s / c) ** (d - k) for k, v in parts.items()))


def _slice_equation(eqs, gens):
    for h in eqs:
        poly = sp.Poly(h, *gens)
        c = -poly.coeff_monomial(1)
        s = sp.expand(h + c)
        if c != 0 and s != 0 and sp.Poly(s, *gens).is_homogeneous \
                and sp.Poly(s, *gens).total_degree() == 1:
            return h, s, c
    return None


def prepare(problem):
    gens = problem.gens
    P, den = split_fraction(problem)
    prep = Prepared(P=P, den=den)
    weights = [(sp.expand(i.poly), i.text) for i in problem.ineqs]
    sl = _slice_equation(problem.eqs, gens)
    if sl is not None:
        h, s, c = sl
        rest = [e for e in problem.eqs if e is not h]
        Ph = _homogenize(P, gens, s, c)
        # (s/c)^k brings denominators c^k: clear them so a certificate like
        # 4*(...)^2 + 27*abc*(...) is found with integers, not 4/81, 1/3
        cs = sp.Poly(Ph, *gens).coeffs()
        scale = sp.ilcm(1, 1, *[x.q for x in cs]) if all(
            x.is_Rational for x in cs) else sp.Integer(1)
        wh = [(_homogenize(g, gens, s, c), t) for g, t in weights]
        prep.formulations.append(Formulation(
            "đồng bậc hóa theo " + str(h) + " = 0", sp.expand(scale * Ph),
            wh, rest, h, scale))
    prep.formulations.append(Formulation(
        "trực tiếp", P, weights, list(problem.eqs)))
    return prep
