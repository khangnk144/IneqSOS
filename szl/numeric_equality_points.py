"""Equality points that are not rational (e.g. a = (3 + sqrt(5))/2), found by
local minimisation from many starts.  They are approximate, so they are used
only to *discard* candidate columns (|q(p)| clearly nonzero where W(p) > 0);
nothing is proved with them -- the final certificate check stays exact.
"""
import numpy as np
import sympy as sp

from . import sparse_poly as sp_

try:
    from scipy.optimize import minimize
except ImportError:          # scipy is optional
    minimize = None

STARTS, BOX, ZERO_TOL, Q_TOL = 16, 4.0, 1e-12, 1e-3
# near a flat exact zero y inside the domain (P ~ s^6) the minimiser stops
# ~1e-2 * |y| away with P below ZERO_TOL: the exact zero again, not a new one
NEAR_EXACT = 2e-2


def _values(poly, X):
    """Sparse poly at the rows of X: (value, sum of |terms|) as floats."""
    E = np.array(list(poly.keys()), dtype=float)
    C = np.array([float(c) for c in poly.values()])
    mon = np.prod(X[:, None, :] ** E[None, :, :], axis=2)
    return mon @ C, np.abs(mon) @ np.abs(C)


def _gradient(poly, n):
    """Exact partial derivatives of a sparse poly, as sparse polys."""
    out = []
    for i in range(n):
        d = {}
        for m, c in poly.items():
            if m[i]:
                k = m[:i] + (m[i] - 1,) + m[i + 1:]
                d[k] = d.get(k, 0) + c * m[i]
        out.append(d or {(0,) * n: 0})
    return out


def vanishes(poly, p):
    val, scale = _values(poly, np.array([p]))
    return abs(val[0]) <= Q_TOL * (scale[0] + 1e-12)


def positive(poly, p):
    val, scale = _values(poly, np.array([p]))
    return val[0] > Q_TOL * (scale[0] + 1e-12)


def _canon_same(homogeneous, tol=1e-4):
    """Normal form of a point and 'same point' test (rays when homogeneous)."""
    canon = (lambda x: x / np.abs(x).max()) if homogeneous else (lambda x: x)
    same = (lambda x, y: min(np.abs(x - y).max(), np.abs(x + y).max()) <= tol) \
        if homogeneous else (lambda x, y: np.abs(x - y).max() <= tol)
    return canon, same


def close_under(points, group, homogeneous):
    """Add the images g(p): P is G-invariant, so they are zeros too, and
    the rational kernel needs a whole orbit while the search may find one."""
    canon, same = _canon_same(homogeneous)
    out = []
    for p in points:
        for g in group or [tuple(range(len(p)))]:
            x = np.empty(len(p))
            x[list(g)] = p                 # x[g[i]] = p[i], as symmetry.act
            x = canon(x)
            if not any(same(x, y) for y in out):
                out.append(x)
    return [tuple(x) for x in out]


def numeric_zeros(gens, P, weights, eqs, homogeneous, known, seed=0):
    """Approximate local minima with P = 0, all weights >= 0, eqs = 0.
    `known` are exact zeros (skipped when found again)."""
    if minimize is None or not P:
        return []
    n = len(gens)
    f = lambda x: _values(P, np.array([x]))[0][0]
    grad = _gradient(P, n)
    jac = lambda x: np.array([_values(g, np.array([x]))[0][0] for g in grad])
    cons = [{"type": "ineq", "fun": (lambda x, w=w: _values(w, np.array([x]))[0][0])}
            for w in weights]
    for e in eqs:
        fe = sp.lambdify(gens, e, "numpy")
        cons.append({"type": "eq", "fun": (lambda x, fe=fe: fe(*x))})
    if homogeneous:              # the origin is a trivial zero: use a sphere
        cons.append({"type": "eq", "fun": lambda x: x @ x - 1.0})
    canon, same = _canon_same(homogeneous)
    rng = np.random.default_rng(seed)
    found = [canon(np.array([float(v) for v in p])) for p in known]
    # only around zeros inside the domain (all weights > 0): at boundary
    # zeros the search keeps its previous behaviour
    exact = [y for y, p in zip(found, known)
             if all(sp_.evaluate(w, p) > 0 for w in weights)]

    def near(x, y):
        tol = NEAR_EXACT * max(1.0, float(np.abs(y).max()))
        return _canon_same(homogeneous, tol)[1](x, y)
    out = []
    for _ in range(STARTS):
        x0 = rng.uniform(-BOX, BOX, n)
        try:
            res = minimize(f, x0, jac=jac, method="SLSQP", constraints=cons,
                           bounds=[(-BOX * 4, BOX * 4)] * n,
                           options={"maxiter": 300, "ftol": 1e-14})
        except (ValueError, ArithmeticError):
            continue
        x = res.x
        if not np.all(np.isfinite(x)):
            continue
        val, scale = _values(P, np.array([x]))
        if abs(val[0]) > ZERO_TOL * max(scale[0], 1.0) or \
                abs(val[0]) > ZERO_TOL * max(1.0, np.abs(x).max()) ** 2:
            continue          # merely small (near a zero), not a zero
        if any(c["fun"](x) < -1e-7 if c["type"] == "ineq" else abs(c["fun"](x)) > 1e-7
               for c in cons):
            continue
        x = canon(x)
        if any(near(x, y) for y in exact):
            continue
        if not any(same(x, y) for y in found):
            found.append(x)
            out.append(tuple(x))
    return out
