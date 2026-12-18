"""Exact SOS quotient (Hilbert-Artin form) for a global polynomial F:

    M * F = S,   M = sum b_j v_j^2 (not the zero polynomial),  S = sum a_i u_i^2

with every weight a positive rational and every root a polynomial with
rational coefficients.  M is a nonzero polynomial, so its zero set has empty
interior: F = S / M >= 0 on the dense set M > 0, hence everywhere because F is
continuous.  That argument needs F to be a polynomial on the whole space, so
the verifier accepts no hypothesis, no equality and no target with a pole
(on a variety or a domain with holes M could vanish on all of it).

The check re-expands everything with sympy only; nothing numeric is used."""
from dataclasses import dataclass, field

import sympy as sp


@dataclass
class WeightedSquare:
    coef: sp.Rational        # > 0
    root: sp.Expr            # polynomial in the problem's gens, rational coeffs


@dataclass
class SOSQuotient:
    den: list = field(default_factory=list)    # WeightedSquare, sum = M
    num: list = field(default_factory=list)    # WeightedSquare, sum = S


def square_list(pairs):
    """[WeightedSquare] from (coef, root) pairs; a zero root adds nothing, so
    it is dropped (one canonical form for the same sum)."""
    out = []
    for c, r in pairs:
        r = sp.expand(r)
        if r != 0:
            out.append(WeightedSquare(sp.Rational(c), r))
    return out


def sos_value(squares):
    """The expanded polynomial sum coef * root^2."""
    return sp.expand(sum((sp.sympify(s.coef) * sp.sympify(s.root)**2
                          for s in squares), sp.Integer(0)))  # as checked


def rational_polynomial(expr, gens):
    """expr is a polynomial in exactly `gens` with rational coefficients (no
    Float, radical, undeclared symbol or division by a variable)."""
    try:
        e = sp.sympify(expr)
    except (sp.SympifyError, TypeError):
        return False
    if e.has(sp.Float) or not e.free_symbols <= set(gens):
        return False
    if not e.is_polynomial(*gens):
        return False
    return all(c.is_Rational for c in sp.Poly(e, *gens).coeffs())


def check_global_problem(problem):
    """(ok, reason): F is a polynomial with rational coefficients on the whole
    space -- the only setting in which a nonzero SOS denominator suffices."""
    if problem.ineqs or problem.eqs or problem.neqs or problem.lemma_count:
        return False, ("Chứng chỉ thương SOS chỉ dùng cho bài toàn cục "
                       "(không có điều kiện, đẳng thức hay bổ đề).")
    if not rational_polynomial(problem.target, problem.gens):
        return False, ("Chứng chỉ thương SOS cần F là đa thức hệ số hữu tỉ "
                       "theo đúng các biến đã khai báo.")
    return True, ""


def _valid_squares(squares, gens):
    for s in squares:
        if not isinstance(s, WeightedSquare):
            return False
        c = sp.sympify(s.coef)
        if not (c.is_Rational and c > 0):
            return False
        if not rational_polynomial(s.root, gens):
            return False
    return True


def verify_global_quotient(cert, problem):
    """Return (ok, message).  Checks the identity against the problem alone."""
    ok, why = check_global_problem(problem)
    if not ok:
        return False, why
    if not isinstance(cert, SOSQuotient):
        return False, "Không phải chứng chỉ thương SOS."
    gens = problem.gens
    if not (_valid_squares(cert.den, gens) and _valid_squares(cert.num, gens)):
        return False, ("Có trọng số không phải số hữu tỉ dương, hoặc căn "
                       "không phải đa thức hệ số hữu tỉ.")
    M = sos_value(cert.den)
    if M == 0:     # 0 * F = 0 holds for every F and proves nothing
        return False, "Mẫu M khai triển bằng đa thức 0."
    if sp.expand(M * problem.target - sos_value(cert.num)) != 0:
        return False, "Khai triển M·F và S không bằng nhau."
    return True, ("Đã kiểm chứng: M·F = S khai triển bằng nhau bằng số học "
                  "chính xác. M là tổng bình phương, khác đa thức 0, nên "
                  "M > 0 trên một tập trù mật; ở đó F = S/M ≥ 0, và F ≥ 0 "
                  "mọi nơi theo tính liên tục.")


def quotient_is_nice(cert, gens):
    """The test is_nice applies to a legacy certificate, on every square of
    the numerator and of the denominator (weight, content, factors)."""
    from .certificate import Certificate, Term
    from .nice_solution import is_nice
    terms = [Term(s.coef, [], s.root) for s in list(cert.num) + list(cert.den)]
    return is_nice(Certificate(terms), gens)
