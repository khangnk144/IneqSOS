"""Certificate assembly, independent verification (printing: certificate_text).

Identity proved:  F = [ sum lambda_j * W_j * q_j^2 + sum R_k * h_k ] / Den
with lambda_j > 0 rational, W_j products of hypotheses g_i >= 0, h_k = 0
hypotheses, Den > 0 on the domain.  Verification re-expands everything with
sympy (no code shared with the search), so a printed certificate is a proof.
"""
from dataclasses import dataclass, field

import sympy as sp

from .preprocess import known_positive


@dataclass
class Term:
    coef: sp.Rational
    weights: list          # [(poly used in the identity, original g, text)]
    q: sp.Expr


@dataclass
class Certificate:
    terms: list
    eq_parts: list = field(default_factory=list)   # [(h, R)]
    den: sp.Expr = sp.Integer(1)
    formulation: str = ""
    lemmas: list = field(default_factory=list)     # lemma_library.Lemma


def sum_of_terms(cert):
    total = sp.Integer(0)
    for t in cert.terms:
        w = sp.Mul(*[p for p, _, _ in t.weights])
        total += t.coef * w * t.q**2
    return sp.expand(total)


def attach_slice_multiplier(cert, P, slice_eq, gens):
    """Homogenised search: P - (found part) is a multiple of the slice h."""
    rest = sp.expand(P - sum_of_terms(cert)
                     - sum(R * h for h, R in cert.eq_parts))
    if rest == 0:
        return True
    quo, rem = sp.div(rest, slice_eq, *gens)
    if rem != 0:
        return False
    cert.eq_parts.append((slice_eq, sp.expand(quo)))
    return True


def _positive_off_origin(f, problem):
    """f > 0 at every domain point except possibly the origin: positive
    coefficients, a pure power of every variable (or a positive constant),
    and every variable assumed >= 0 or every exponent even."""
    gens = problem.gens
    poly = sp.Poly(f, *gens)
    if not all(c.is_positive for c in poly.coeffs()):
        return False
    nonneg = {i.poly for i in problem.ineqs}
    even = all(e % 2 == 0 for m in poly.monoms() for e in m)
    if not (even or set(gens) <= nonneg):
        return False
    if poly.coeff_monomial(1) > 0:
        return True
    return all(any(m[i] == sum(m) > 0 for m in poly.monoms())
               for i in range(len(gens)))


def _check_den(cert, problem, den0):
    """Den >= 0 where F is defined, and Den = 0 there only at the origin.
    Returns (ok, origin_needs_check)."""
    gens = problem.gens
    # the whole product can pass where one of its factors cannot:
    # 1 + x^3 + y^3 + x*y^3 = (x + 1)(x^2 - x + y^3 + 1) with x, y >= 0
    if known_positive(sp.expand(cert.den), problem):
        return True, False
    const, factors = sp.factor_list(cert.den, *gens)
    if not const > 0:
        return False, False
    origin = False
    for f, k in factors:
        if known_positive(f, problem):
            continue
        if sp.div(den0, f, *gens)[1] == 0 and k % 2 == 0:
            continue                 # zero only where F itself is undefined
        if not _positive_off_origin(f, problem):
            return False, False
        origin = True
    return True, origin


def _origin_value(problem, den0):
    """F at the origin when the origin is a defined domain point, else None."""
    zero = {g: 0 for g in problem.gens}
    if den0.subs(zero) == 0 or any(e.subs(zero) != 0 for e in problem.eqs) \
            or any(e.subs(zero) == 0 for e in problem.neqs):
        return None
    for i in problem.ineqs:
        v = i.poly.subs(zero)
        if v < 0 or (i.strict and v == 0):
            return None
    return problem.target.subs(zero)


def _has_float(cert):
    """Any binary floating-point number in the certificate: it could make an
    expansion vanish by rounding, so nothing inexact is ever accepted."""
    parts = [cert.den]
    for t in cert.terms:
        parts += [t.coef, t.q] + [x for u, o, _ in t.weights for x in (u, o)]
    parts += [x for h, R in cert.eq_parts for x in (h, R)]
    return any(sp.sympify(x).has(sp.Float) for x in parts)


def fold_paired_weights(cert):
    """g*g in a weight is moved into the square: coef*g*g*q^2 = coef*(g*q)^2,
    so the printer pulls the content of g out (x - 1/3 becomes (3x - 1)/3)
    instead of showing (x - 1/3)^2, a fraction inside a square."""
    terms = []
    for t in cert.terms:
        ws, q, i = list(t.weights), t.q, 0
        while i < len(ws):
            u, o, _ = ws[i]
            j = next((k for k in range(i + 1, len(ws)) if sp.expand(u - o) == 0
                      and sp.expand(ws[k][0] - u) == 0
                      and sp.expand(ws[k][1] - o) == 0), None)
            if j is None:
                i += 1
                continue
            q = sp.expand(q * o)
            del ws[j], ws[i]
        terms.append(Term(t.coef, ws, q))
    return Certificate(terms, cert.eq_parts, cert.den, cert.formulation,
                       cert.lemmas)


def verify(cert, problem):
    """Return (ok, message).  Checks every claim against the problem alone."""
    gens = problem.gens
    if _has_float(cert):
        return False, "Chứng chỉ chứa số thực dấu phẩy động (Float)."
    # sympy cancels h/h, so a rational R = F/h would fake any identity
    parts = [cert.den] + [t.q for t in cert.terms] + [R for _, R in cert.eq_parts]
    if not all(sp.sympify(e).is_polynomial(*gens) for e in parts):
        return False, "Chứng chỉ có q, R hoặc mẫu không phải đa thức."
    from .lemma_library import verified_lemmas   # (it imports this module)
    hyps = {sp.expand(i.poly) for i in problem.ineqs} | \
        verified_lemmas(cert, problem, verify)
    eqs = [sp.expand(e) for e in problem.eqs]
    for t in cert.terms:
        if not (t.coef.is_number and sp.simplify(t.coef).is_positive):
            return False, "Có hệ số lambda không dương."
        if not all(c.is_real for c in sp.Poly(t.q, *gens).coeffs()):
            return False, "Có q không thực."
        for used, orig, _ in t.weights:
            if sp.expand(orig) not in hyps or sp.expand(used - orig) != 0:
                return False, "Trọng số không phải giả thiết."
    if any(sp.expand(h) not in eqs for h, _ in cert.eq_parts):
        return False, "Dùng một đẳng thức không có trong giả thiết."
    num, den0 = sp.fraction(sp.together(problem.target))
    rhs = sum_of_terms(cert) + sum(R * h for h, R in cert.eq_parts)
    if sp.expand(num * cert.den - den0 * rhs) != 0:
        return False, "Khai triển hai vế không bằng nhau."
    ok, origin = _check_den(cert, problem, den0)
    if not ok:
        return False, "Không chứng minh được mẫu dương."
    msg = "Đã kiểm chứng: khai triển hai vế bằng nhau bằng số học chính xác."
    if origin:
        val = _origin_value(problem, den0)
        if val is not None and val.has(sp.Float):
            return False, "F(gốc) không chính xác (Float)."
        if val is not None and not val >= 0:
            return False, "Mẫu bằng 0 tại gốc và F(gốc) < 0."
        msg += (" Mẫu > 0 trừ tại gốc tọa độ; " +
                ("gốc không thuộc miền xác định." if val is None else
                 f"tại gốc F = {val} (kiểm trực tiếp)."))
    return True, msg


# printing lives in its own module; re-exported for existing callers
from .certificate_text import equality_condition, format_certificate  # noqa: E402,F401
