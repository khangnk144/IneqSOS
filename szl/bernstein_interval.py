"""Exact Bernstein-basis proof of a one-variable polynomial inequality on an
interval [l, u] given by two linear hypotheses alpha*(x-l) >= 0 and
beta*(u-x) >= 0.  Substituting x = l + (u-l)t and degree-elevating to n gives
P = sum_k b_k*C(n,k) * t^k (1-t)^(n-k); when every b_k >= 0 that is already a
positivstellensatz certificate whose terms are products of the two
hypotheses (odd powers become weights, even powers go into the square)."""
import sympy as sp

from . import ordinary_incumbent, time_budget
from .certificate import Certificate, Term, verify
from .nice_solution import is_nice
from .sos_solver import Result

EXTRA_DEGREES = 12          # elevate at most this far above deg P


def _interval(problem, x):
    """Tightest (lower hyp, l, alpha) and (upper hyp, u, beta), or None."""
    lower = upper = None
    for ineq in problem.ineqs:
        p = sp.Poly(sp.expand(ineq.poly), x)
        if p.degree() != 1:
            continue
        a, b = p.all_coeffs()
        if not (a.is_rational and b.is_rational):
            continue
        root = -b / a
        if a > 0 and (lower is None or root > lower[1]):
            lower = (ineq, root, a)
        elif a < 0 and (upper is None or root < upper[1]):
            upper = (ineq, root, -a)
    if lower is None or upper is None or not lower[1] < upper[1]:
        return None
    return lower, upper


def _target_poly(problem, x):
    """(P, den): P >= 0 is equivalent to the target >= 0 where defined, and
    verify() accepts the identity num*den == den0*(certificate sum)."""
    num, den0 = sp.fraction(sp.together(problem.target))
    if not sp.Poly(den0, x).is_ground:
        return sp.expand(num * den0), sp.expand(den0**2)
    return sp.expand(num / den0), sp.Integer(1)


def _bernstein_coeffs(a, n):
    """b_k of sum_j a_j t^j in the degree-n Bernstein basis, k = 0..n."""
    d = len(a) - 1
    return [sum(a[j] * sp.binomial(k, j) / sp.binomial(n, j)
                for j in range(min(k, d) + 1)) for k in range(n + 1)]


def _build(n, b, lo, hi, x):
    (g1, l, alpha), (g2, u, beta) = lo, hi
    w = u - l
    terms = []
    for k, bk in enumerate(b):
        if bk == 0:
            continue
        coef = bk * sp.binomial(n, k) / (w**n * alpha**k * beta**(n - k))
        q = sp.expand(g1.poly**(k // 2) * g2.poly**((n - k) // 2))
        weights = [(g1.poly, g1.poly, g1.text)] * (k % 2) + \
                  [(g2.poly, g2.poly, g2.text)] * ((n - k) % 2)
        terms.append(Term(sp.Rational(coef), weights, q))
    return terms


def try_bernstein(problem, max_tier, log, nice=False):
    """Result('PROVED', ...) with a verified certificate, or None (never a
    disproof: failure only means this route found no certificate)."""
    # neqs are ignored on purpose: a certificate valid on the whole interval
    # stays valid on the smaller domain (the parser adds den != 0 itself).
    if len(problem.gens) != 1 or problem.eqs:
        return None
    x = problem.gens[0]
    iv = _interval(problem, x)
    if iv is None:
        return None
    lo, hi = iv
    P, den = _target_poly(problem, x)
    l, u = lo[1], hi[1]
    t = sp.Symbol("t")
    poly_t = sp.Poly(sp.expand(P.subs(x, l + (u - l) * t)), t)
    a = list(reversed(poly_t.all_coeffs())) if not poly_t.is_zero else [0]
    d = len(a) - 1
    for n in range(d, d + EXTRA_DEGREES + 1):
        if time_budget.expired():
            return None
        b = _bernstein_coeffs(a, n)
        if min(b) < 0:
            continue
        cert = Certificate(_build(n, b, lo, hi, x), den=den,
                           formulation=f"Bernstein bậc {n}")
        ok, msg = verify(cert, problem)
        if ok and nice and not is_nice(cert, problem.gens):
            log(f"  Bernstein bậc {n}: đúng nhưng hệ số không đẹp (chế độ đẹp)")
            ordinary_incumbent.offer(cert, problem)
            return None
        if ok:
            log(f"  Bernstein bậc {n} trên [{l}, {u}]: thành công")
            return Result("PROVED", certificate=cert, message=msg)
        log(f"  Bernstein bậc {n} trên [{l}, {u}]: không qua kiểm chứng")
        return None
    log(f"  Bernstein bậc {d}..{d + EXTRA_DEGREES} trên [{l}, {u}]: "
        "có hệ số âm")
    return None
