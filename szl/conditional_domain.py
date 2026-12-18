"""Exact facts about a problem's domain that the conditional SOS quotient's
density argument relies on (see conditional_quotient):

  - which inequality conditions keep {g >= 0} convex: affine g, or g of
    degree 2 whose Hessian H is constant with -H positive semidefinite (g
    concave), checked by every principal minor of -H being >= 0;
  - the affine subspace L of the equality conditions, as an exact rational
    solution {pivot variable: affine expression in the free variables}
    obtained by row reduction.  Substituting it maps L bijectively onto the
    space of the free variables, so a polynomial vanishes on all of L if and
    only if its substituted form is the zero polynomial.

Everything is computed with sympy rationals from the problem itself."""
from itertools import combinations

import sympy as sp

from .artin_certificate import rational_polynomial

MAX_CONCAVE_VARS = 8


def is_affine(poly, gens):
    """poly has rational coefficients and total degree <= 1."""
    return rational_polynomial(poly, gens) and \
        sp.Poly(sp.expand(poly), *gens).total_degree() <= 1


def is_concave_quadratic(poly, gens):
    """poly has rational coefficients, total degree 2 and -Hessian positive
    semidefinite (all principal minors >= 0, exact)."""
    if not rational_polynomial(poly, gens) or \
            sp.Poly(sp.expand(poly), *gens).total_degree() != 2:
        return False
    n = len(gens)
    if n > MAX_CONCAVE_VARS:           # 2^n - 1 minors: refusing is safe
        return False
    neg = -sp.hessian(sp.expand(poly), list(gens))
    return all(neg.extract(list(rows), list(rows)).det() >= 0
               for k in range(1, n + 1) for rows in combinations(range(n), k))


def convex_condition(poly, gens):
    return is_affine(poly, gens) or is_concave_quadratic(poly, gens)


def affine_solution(eqs, gens):
    """{pivot: expression in the free variables} solving every equality
    exactly; {} without equalities; None when an equality is not affine with
    rational coefficients or the system has no solution."""
    if not eqs:
        return {}
    if not all(is_affine(e, gens) for e in eqs):
        return None
    gens = list(gens)
    A, b = sp.linear_eq_to_matrix([sp.expand(e) for e in eqs], gens)
    R, pivots = A.row_join(b).rref()
    n = len(gens)
    if n in pivots:                    # a row 0 = c with c != 0
        return None
    free = [j for j in range(n) if j not in pivots]
    sol = {gens[p]: sp.expand(R[r, n] - sum((R[r, j] * gens[j] for j in free),
                                             sp.Integer(0)))
           for r, p in enumerate(pivots)}
    # the density argument rests on this solution: re-check it exactly
    if any(on_subspace(e, sol) != 0 for e in eqs):
        return None
    return sol


def on_subspace(expr, solution):
    """expr restricted to the subspace: the solution substituted, expanded."""
    expr = sp.sympify(expr)
    if solution:
        expr = expr.subs(solution, simultaneous=True)
    return sp.expand(expr)
