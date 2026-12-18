"""Equality points that are not rational (e.g. a = (3 + sqrt(5))/2), found by
local minimisation from many starts.  They are approximate, so they are used
only to *discard* candidate columns (|q(p)| clearly nonzero where W(p) > 0);
nothing is proved with them -- the final certificate check stays exact.
"""
from itertools import permutations
from math import factorial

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
POS_FLOOR = ZERO_TOL / Q_TOL ** 2         # 1e-6: see positive()
# images of a zero under all n! coordinate permutations are tested only up
# to this many variables (120 images per point at n = 5)
MAX_PERMUTED_VARS = 5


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
    """W(p) clearly > 0 at an approximate zero p.  Relative to W's terms,
    and also above POS_FLOOR (scaled like the point): a term W q^2 of a
    certificate obeys q(p)^2 <= P(p) / W(p) <= ZERO_TOL / W(p), so a smaller
    W(p) cannot force q(p) ~ 0 at Q_TOL.  Such tiny values (W = y = 4e-15)
    are rounding noise of a true zero ON the boundary W = 0, where nothing
    is forced; a monomial W passes the relative test at any size."""
    val, scale = _values(poly, np.array([p]))
    s = max(1.0, float(np.abs(np.asarray(p, dtype=float)).max()))
    return val[0] > max(Q_TOL * (scale[0] + 1e-12),
                        POS_FLOOR * s ** sp_.degree(poly))


def positive_points(W, approx, zeros, homogeneous):
    """The approximate zeros where W > 0 restricts q.  numeric_zeros drops a
    point near an exact zero inside the domain (the flat-minimum artefact)
    but keeps one near a boundary zero y: it may be a new zero, e.g. on a
    curve of zeros through y.  For a weight with W(y) = 0 it may equally be
    y reached imprecisely along a flat direction (P ~ dist^3 leaves W ~ 1e-5,
    above POS_FLOOR), where nothing is forced; so it does not count for
    those weights.  Ignoring a point only ever removes a constraint."""
    canon, _ = _canon_same(homogeneous)
    edge = [canon(np.array([float(v) for v in y])) for y in zeros
            if (any(y) or not homogeneous) and sp_.evaluate(W, y) == 0]

    def near(x, y):
        tol = NEAR_EXACT * max(1.0, float(np.abs(y).max()))
        return _canon_same(homogeneous, tol)[1](x, y)
    return [p for p in approx if positive(W, p) and
            not any(near(np.array(p, dtype=float), y) for y in edge)]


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


def _constraints(gens, weights, eqs, homogeneous):
    """The SLSQP constraints: weights >= 0, eqs = 0 (and the unit sphere)."""
    cons = [{"type": "ineq", "fun": (lambda x, w=w: _values(w, np.array([x]))[0][0])}
            for w in weights]
    for e in eqs:
        fe = sp.lambdify(gens, e, "numpy")
        cons.append({"type": "eq", "fun": (lambda x, fe=fe: fe(*x))})
    if homogeneous:              # the origin is a trivial zero: use a sphere
        cons.append({"type": "eq", "fun": lambda x: x @ x - 1.0})
    return cons


def _is_zero(P, cons, x):
    """Acceptance test of a candidate zero x (raw, not canonicalised)."""
    val, scale = _values(P, np.array([x]))
    if abs(val[0]) > ZERO_TOL * max(scale[0], 1.0) or \
            abs(val[0]) > ZERO_TOL * max(1.0, np.abs(x).max()) ** 2:
        return False          # merely small (near a zero), not a zero
    return not any(c["fun"](x) < -1e-7 if c["type"] == "ineq"
                   else abs(c["fun"](x)) > 1e-7 for c in cons)


def _known_points(known, weights, homogeneous):
    """Canonical exact zeros, and those inside the domain (all weights > 0):
    a numeric zero near one of the latter is that zero again."""
    canon, _ = _canon_same(homogeneous)
    found = [canon(np.array([float(v) for v in p])) for p in known]
    exact = [y for y, p in zip(found, known)
             if all(sp_.evaluate(w, p) > 0 for w in weights)]

    def near(x, y):
        tol = NEAR_EXACT * max(1.0, float(np.abs(y).max()))
        return _canon_same(homogeneous, tol)[1](x, y)
    return found, exact, near


def numeric_zeros(gens, P, weights, eqs, homogeneous, known, seed=0):
    """Approximate local minima with P = 0, all weights >= 0, eqs = 0.
    `known` are exact zeros (skipped when found again)."""
    if minimize is None or not P:
        return []
    n = len(gens)
    f = lambda x: _values(P, np.array([x]))[0][0]
    grad = _gradient(P, n)
    jac = lambda x: np.array([_values(g, np.array([x]))[0][0] for g in grad])
    cons = _constraints(gens, weights, eqs, homogeneous)
    canon, same = _canon_same(homogeneous)
    rng = np.random.default_rng(seed)
    # only around zeros inside the domain (all weights > 0): at boundary
    # zeros the search keeps its previous behaviour
    found, exact, near = _known_points(known, weights, homogeneous)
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
        if not np.all(np.isfinite(x)) or not _is_zero(P, cons, x):
            continue
        x = canon(x)
        if any(near(x, y) for y in exact):
            continue
        if not any(same(x, y) for y in found):
            found.append(x)
            out.append(tuple(x))
    return out


def complete_permutations(gens, P, weights, eqs, homogeneous, known, points,
                          group=()):
    """Add the coordinate-permutation images of approximate zeros that are
    zeros themselves (same test, canonical form and deduplication as
    numeric_zeros).  The irrational zeros of a non-symmetric P are often
    Galois conjugates that permute the coordinates (a cyclic factor times a
    non-cyclic one); the minimiser may find only some of them, and the
    rational kernel of "q vanishes there" exists only for the whole set.
    An image that fails the test is never added: a wrong point would
    forbid valid squares."""
    n = len(gens)
    if not points or not P or n > MAX_PERMUTED_VARS or \
            len(group or ()) == factorial(n):    # already closed by the group
        return list(points)
    cons = _constraints(gens, weights, eqs, homogeneous)
    _, same = _canon_same(homogeneous)
    found, exact, near = _known_points(known, weights, homogeneous)
    found += [np.array(p, dtype=float) for p in points]
    out = list(points)
    for p in points:
        for g in permutations(range(n)):
            x = np.empty(n)
            x[list(g)] = p             # x[g[i]] = p[i]; canonical stays canonical
            if any(same(x, y) for y in found) or any(near(x, y) for y in exact):
                continue
            # numeric_zeros tests the point on the unit sphere
            raw = x / np.linalg.norm(x) if homogeneous else x
            if _is_zero(P, cons, raw):
                found.append(x)
                out.append(tuple(x))
    return out
