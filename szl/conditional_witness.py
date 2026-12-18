"""interior_point(): a rational point p of the domain with every inequality
condition g_i(p) > 0 and every equality exactly true, the witness the
conditional SOS quotient needs.  The equalities are solved exactly first
(conditional_domain.affine_solution), so the search runs in the free
variables only and every rational choice lies on the subspace.  Affine
conditions: an LP; concave quadratics: SLSQP.  Floating point only proposes
a point; it is rounded to small denominators and kept only when the exact
check passes."""
from fractions import Fraction

import sympy as sp

from .conditional_domain import affine_solution, on_subspace

WITNESS_BOXES = (1, 10, 1000)          # |x_j| <= box in the LP
WITNESS_DENOMINATORS = (1, 2, 4, 10, 100, 10**4, 10**6)


def _strictly_inside(point, problem):
    at = dict(zip(problem.gens, point))
    return all(sp.expand(i.poly).subs(at) > 0 for i in problem.ineqs) and \
        all(sp.expand(e).subs(at) == 0 for e in problem.eqs)


def _lp(np, linprog, free, polys, box):
    """Floats maximizing t subject to g_i(x) >= t, |x_j| <= box, t <= 1."""
    rows, rhs = [], []
    for g in polys:
        p = sp.Poly(g, *free)
        a = [float(p.coeff_monomial(v)) for v in free]
        rows.append([-v for v in a] + [1.0])           # -a.x + t <= b
        rhs.append(float(p.coeff_monomial(1)))
    c = np.zeros(len(free) + 1)
    c[-1] = -1.0
    res = linprog(c, A_ub=np.array(rows), b_ub=np.array(rhs),
                  bounds=[(-box, box)] * len(free) + [(None, 1)],
                  method="highs")
    return None if res.status != 0 or res.x[-1] <= 1e-9 else res.x[:-1]


def _slsqp(np, free, polys, box):
    """The same problem with concave quadratic g_i, by SLSQP."""
    from scipy.optimize import minimize
    values = sp.lambdify(free, polys, "numpy")
    n = len(free)
    res = minimize(lambda z: -z[-1], np.zeros(n + 1), method="SLSQP",
                   constraints=[{"type": "ineq", "fun": lambda z: np.array(
                       values(*z[:-1]), dtype=float) - z[-1]}],
                   bounds=[(-box, box)] * n + [(None, 1)])
    return None if not np.all(np.isfinite(res.x)) or res.x[-1] <= 1e-9 \
        else res.x[:-1]


def interior_point(problem):
    """A rational point with every condition > 0 and every equality = 0
    (exact check), or None."""
    try:
        import numpy as np
        from scipy.optimize import linprog
    except ImportError:          # scipy is optional: no witness, no fusion
        return None
    gens = problem.gens
    sol = affine_solution(problem.eqs, gens)
    if sol is None:
        return None
    free = [g for g in gens if g not in sol]

    def lift(values):
        at = dict(zip(free, values))
        return tuple(sp.Rational(sp.sympify(sol.get(g, g)).subs(at))
                     for g in gens)
    polys = [on_subspace(i.poly, sol) for i in problem.ineqs]
    if not polys or not free:          # nothing to optimize
        point = lift([sp.Integer(0)] * len(free))
        return point if _strictly_inside(point, problem) else None
    linear = all(sp.Poly(g, *free).total_degree() <= 1 for g in polys)
    for box in WITNESS_BOXES:
        x = _lp(np, linprog, free, polys, box) if linear else \
            _slsqp(np, free, polys, box)
        if x is None:
            continue
        for d in WITNESS_DENOMINATORS:
            point = lift([sp.Rational(Fraction(float(v)).limit_denominator(d))
                          for v in x])
            if _strictly_inside(point, problem):
                return point
    return None
