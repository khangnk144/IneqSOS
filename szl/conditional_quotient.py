"""Conditional SOS quotient for F >= 0 under conditions g_i >= 0 (or
g_i > 0), affine equalities h_k = 0 and conditions n_l != 0:

    M * F = S,   M = sum c_j W_j r_j^2,   S = sum d_k V_k s_k^2

with every coefficient a positive rational, every root a polynomial with
rational coefficients and every W, V a product (possibly empty) of the
problem's own hypothesis polynomials g_i.  F = num/den0 with num, den0
polynomials with rational coefficients (den0 = 1 for a polynomial F).

What is checked (conditional_domain computes the exact facts):
  - every g_i is affine or a concave quadratic (-Hessian positive
    semidefinite), every h_k affine, every n_l a nonzero polynomial, all
    with rational coefficients; no lemma;
  - L = {h_k = 0} is solved exactly for some variables (rational row
    reduction, recomputed from the problem, never read from the
    certificate); substituting the solution gives the restriction to L;
  - a rational point p on L (every h_k(p) = 0 exactly) with g_i(p) > 0;
  - M restricted to L is not the zero polynomial, and M*num - den0*S
    restricted to L is the zero polynomial.

Why that proves F >= 0 at every point x of the domain where F is defined:
  - K = {x in L : g_i(x) >= 0} is convex, and for 0 <= t < 1 the point
    y_t = (1-t) p + t x has g_i(y_t) >= (1-t) g_i(p) + t g_i(x) > 0 (each g_i
    is concave), so x is a limit of points of the set O = {y in L :
    g_i(y) > 0}, which is open in L;
  - M >= 0 on K (each W_j >= 0 there); M is a nonzero polynomial on L, so
    its zeros contain no open subset of L: every y_t is a limit of points
    z of O with M(z) > 0;
  - den0(x) != 0, so den0 != 0 near x and F is continuous there; at the
    points z near x, F(z) = num(z)/den0(z) = S(z)/M(z) >= 0 because S >= 0
    on K.  Hence F(x) >= 0.  The != conditions only remove points from the
    domain; the argument never needs them at z.
Without equalities, != conditions or a denominator this is the classical
statement for a convex set with interior.  Lemmas, nonlinear equalities and
other nonlinear conditions are refused: there K may be a variety or a
non-convex set on which M vanishes.

The check re-expands everything with sympy only; nothing numeric is used,
and every value is computed from the objects that were checked."""
from dataclasses import dataclass, field

import sympy as sp

from .artin_certificate import rational_polynomial
from .conditional_domain import (affine_solution, convex_condition, is_affine,
                                 on_subspace)


@dataclass
class ConditionalSquare:
    coef: sp.Rational        # > 0
    weights: tuple           # hypothesis polynomials g_i, product = W
    root: sp.Expr            # polynomial in the problem's gens, rational coeffs


@dataclass
class ConditionalQuotient:
    den: list = field(default_factory=list)     # ConditionalSquare, sum = M
    num: list = field(default_factory=list)     # ConditionalSquare, sum = S
    witness: tuple = ()      # rational point with every g_i(p) > 0


def conditional_value(squares):
    """The expanded polynomial sum coef * prod(weights) * root^2."""
    total = sp.Integer(0)
    for s in squares:
        total += sp.sympify(s.coef) * sp.Mul(*[sp.sympify(w) for w in
                                               s.weights]) \
            * sp.sympify(s.root)**2
    return sp.expand(total)


def target_fraction(problem):
    """(num, den0) of F, or None when either is not a polynomial with
    rational coefficients in the declared variables."""
    try:
        num, den0 = sp.fraction(sp.together(sp.sympify(problem.target)))
    except (sp.SympifyError, TypeError):
        return None
    gens = problem.gens
    if not (rational_polynomial(num, gens) and rational_polynomial(den0, gens)):
        return None
    return sp.expand(num), sp.expand(den0)


def check_conditional_problem(problem):
    """(ok, reason): F a quotient of rational polynomials, every condition
    affine or a concave quadratic, every equality affine (and solvable),
    every != condition a nonzero rational polynomial, no lemma; a problem
    with none of conditions, equalities, != and denominator is global and
    belongs to the global quotient."""
    if problem.lemma_count:
        return False, "Thương SOS có điều kiện không dùng cho bài có bổ đề."
    gens = problem.gens
    frac = target_fraction(problem)
    if frac is None:
        return False, ("Thương SOS có điều kiện cần F là đa thức hoặc phân "
                       "thức hệ số hữu tỉ theo đúng các biến đã khai báo.")
    if not (problem.ineqs or problem.eqs or problem.neqs
            or not frac[1].is_number):
        return False, "Thương SOS có điều kiện cần ít nhất một điều kiện."
    for i in problem.ineqs:
        if not convex_condition(i.poly, gens):
            return False, ("Mọi điều kiện phải tuyến tính (bậc ≤ 1) hoặc bậc "
                           "hai lõm (−Hessian nửa xác định dương) với hệ số "
                           f"hữu tỉ; gặp: {i.text or i.poly}")
    for n in problem.neqs:
        if not rational_polynomial(n, gens) or sp.expand(n) == 0:
            return False, ("Điều kiện ≠ phải là đa thức khác 0 hệ số hữu tỉ; "
                           f"gặp: {n}")
    if affine_solution(problem.eqs, gens) is None:
        return False, ("Mọi đẳng thức phải tuyến tính (bậc ≤ 1) với hệ số "
                       "hữu tỉ và có nghiệm chung.")
    return True, ""


def plain_linear_problem(problem):
    """The classical case: affine conditions only, polynomial F."""
    frac = target_fraction(problem)
    return bool(not (problem.eqs or problem.neqs) and problem.ineqs
                and frac is not None and frac[1].is_number
                and all(is_affine(i.poly, problem.gens)
                        for i in problem.ineqs))


def _witness_ok(witness, problem):
    gens = problem.gens
    if not isinstance(witness, (tuple, list)) or len(witness) != len(gens):
        return False
    point = []
    for v in witness:
        try:
            v = sp.sympify(v)
        except (sp.SympifyError, TypeError):
            return False
        if not v.is_Rational:
            return False
        point.append(v)
    at = dict(zip(gens, point))
    for i in problem.ineqs:
        val = sp.expand(i.poly).subs(at)
        if not (val.is_Rational and val > 0):
            return False
    return all(sp.expand(e).subs(at) == 0 for e in problem.eqs)


def _valid_squares(squares, hyps, gens):
    if not isinstance(squares, list):
        return False
    for s in squares:
        if not isinstance(s, ConditionalSquare):
            return False
        c = sp.sympify(s.coef)
        if not (c.is_Rational and c > 0):
            return False
        if not rational_polynomial(s.root, gens):
            return False
        if not isinstance(s.weights, (tuple, list)):
            return False
        for w in s.weights:
            if not rational_polynomial(w, gens):
                return False
            if not any(sp.expand(w - h) == 0 for h in hyps):
                return False
    return True


def verify_conditional_quotient(cert, problem):
    """Return (ok, message).  Checks the identity against the problem alone."""
    ok, why = check_conditional_problem(problem)
    if not ok:
        return False, why
    if not isinstance(cert, ConditionalQuotient):
        return False, "Không phải chứng chỉ thương SOS có điều kiện."
    if not _witness_ok(cert.witness, problem):
        return False, ("Thiếu điểm hữu tỉ p với mọi điều kiện g_i(p) > 0 "
                       "và mọi đẳng thức đúng tại p (cần để miền có phần "
                       "trong).")
    gens = problem.gens
    hyps = [i.poly for i in problem.ineqs]
    if not (_valid_squares(cert.den, hyps, gens)
            and _valid_squares(cert.num, hyps, gens)):
        return False, ("Có hệ số không phải số hữu tỉ dương, căn không phải "
                       "đa thức hệ số hữu tỉ, hoặc trọng số không phải điều "
                       "kiện của đề bài.")
    sol = affine_solution(problem.eqs, gens)       # from the problem only
    M = conditional_value(cert.den)
    if on_subspace(M, sol) == 0:  # 0 * F = 0 holds for every F: no proof
        return False, ("Mẫu M khai triển bằng đa thức 0." if not sol else
                       "Mẫu M bằng 0 trên toàn bộ không gian các đẳng thức.")
    num, den0 = target_fraction(problem)
    if on_subspace(M * num - den0 * conditional_value(cert.num), sol) != 0:
        return False, "Khai triển M·F và S không bằng nhau."
    point = ", ".join(sp.sstr(sp.sympify(v)) for v in cert.witness)
    if not plain_linear_problem(problem):
        return True, _widened_message(problem, point)
    return True, ("Đã kiểm chứng: M·F = S khai triển bằng nhau bằng số học "
                  "chính xác. Mọi điều kiện tuyến tính và cùng dương tại "
                  f"p = ({point}), nên miền lồi có phần trong; M ≥ 0 trên miền, "
                  "khác đa thức 0, nên M > 0 trên một tập trù mật của phần "
                  "trong, ở đó F = S/M ≥ 0; F ≥ 0 trên cả miền theo tính "
                  "liên tục.")


def _widened_message(problem, point):
    eqs = bool(problem.eqs)
    head = "Đã kiểm chứng: M·F = S khai triển bằng nhau bằng số học chính xác"
    if eqs:
        head += " sau khi thế nghiệm hữu tỉ của các đẳng thức tuyến tính"
    if problem.ineqs:
        kind = "tuyến tính" if all(is_affine(i.poly, problem.gens)
                                   for i in problem.ineqs) else \
            "tuyến tính hoặc bậc hai lõm"
        where = f"Mọi điều kiện {kind} và cùng dương tại p = ({point})"
    else:
        where = f"Không có điều kiện bất đẳng thức; p = ({point})"
    if eqs:
        where += " thỏa mọi đẳng thức"
    space = " trong không gian các đẳng thức" if eqs else ""
    tail = ""
    if problem.neqs or not target_fraction(problem)[1].is_number:
        tail = (" tại mọi điểm F xác định (F liên tục ở đó; điều kiện ≠ chỉ "
                "bỏ bớt điểm khỏi miền)")
    return (f"{head}. {where}, nên miền lồi có phần trong{space}; M ≥ 0 trên "
            f"miền, khác đa thức 0{space}, nên M > 0 trên một tập trù mật "
            "của phần trong, ở đó F = S/M ≥ 0; F ≥ 0 trên cả miền theo tính "
            f"liên tục{tail}.")


def conditional_quotient_is_nice(cert, gens):
    """The test is_nice applies to a legacy certificate, on every square of
    the numerator and of the denominator (weight, content, factors); the
    hypothesis factors are the problem's own and are not judged."""
    from .certificate import Certificate, Term
    from .nice_solution import is_nice
    terms = [Term(s.coef, [], s.root) for s in list(cert.num) + list(cert.den)]
    return is_nice(Certificate(terms), gens)
