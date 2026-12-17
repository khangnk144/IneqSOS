"""Candidate square roots q for columns W*q^2 (SUI steps 3-4).

Two generators, both filtered exactly by the known equality points: every
point p with W(p) > 0 and P(p) = 0 forces q(p) = 0.
  * direct: small-integer combinations of monomials (catches irreducible q)
  * products: products of 'tohop' linear/affine forms and constraint polys
  * kernel: small combinations of an exact basis of the forms vanishing at
    all equality points
"""
from fractions import Fraction
from itertools import combinations, product
from math import comb, gcd

import sympy as sp

from .conjugate_point_kernel import rational_kernel
from . import sparse_poly as sp_


def _vector_ok(coefs):
    if coefs[0] < 0:
        return False
    g = 0
    for c in coefs:
        g = gcd(g, abs(c))
    return g == 1


def direct_forms(mons, H, s, points, budget):
    """Yield q = sum c_i m_i, 1 <= support <= s, 0 < |c_i| <= H, vanishing at
    every point in `points`.  Stops after `budget` enumerated vectors."""
    vals = [[sp_.evaluate({m: Fraction(1)}, p) for m in mons] for p in points]
    nonzero = [c for c in range(-H, H + 1) if c]
    spent = 0
    for size in range(1, min(s, len(mons)) + 1):
        for pos in combinations(range(len(mons)), size):
            # a point where every chosen monomial is 0 imposes nothing
            rows = [[v[i] for i in pos] for v in vals]
            rows = [r for r in rows if any(r)]
            for coefs in product(nonzero, repeat=size):
                spent += 1
                if spent > budget:
                    return
                if not _vector_ok(coefs):
                    continue
                if all(sum(c * x for c, x in zip(coefs, r)) == 0 for r in rows):
                    yield {mons[i]: Fraction(c) for i, c in zip(pos, coefs)}


def _exact_kernel(mons, points):
    if not points:
        return None
    V = sp.Matrix([[sp.Rational(x.numerator, x.denominator) for x in
                    (sp_.evaluate({m: Fraction(1)}, p) for m in mons)]
                   for p in points])
    basis = V.nullspace()
    if not basis or len(basis) == len(mons):
        return None
    return [[int(x * sp.ilcm(*[y.q for y in vec])) for x in vec]
            for vec in basis]


def kernel_forms(mons, points, H, budget, approx=(), ints=None):
    """Spec section 11: q = c^T m must satisfy V c = 0 (V = monomial values at
    the equality points).  Take an exact integer basis of ker V and yield
    small integer combinations of it -- reaches q with large coefficients
    that blind enumeration never sees."""
    # irrational points: use their kernel when it is rational (conjugates)
    if ints is None:
        ints = rational_kernel(mons, points, approx) if approx else \
            _exact_kernel(mons, points)
    if not ints:
        return
    # by support size over the basis (like direct_forms): single basis
    # vectors first, then pairs, ... -- every size gets reached
    nonzero = [c for c in range(-H, H + 1) if c]
    spent, seen = 0, set()
    for size in range(1, len(ints) + 1):
        for pos in combinations(range(len(ints)), size):
            for coefs in product(nonzero, repeat=size):
                spent += 1
                if spent > budget:
                    return
                if coefs[0] < 0:
                    continue
                vec = [sum(c * ints[k][i] for c, k in zip(coefs, pos))
                       for i in range(len(mons))]
                nz = [v for v in vec if v]
                if not nz:
                    continue
                g = 0
                for v in nz:
                    g = gcd(g, abs(v))
                sign = 1 if nz[0] > 0 else -1
                key = tuple(sign * v // g for v in vec)
                if key in seen:
                    continue
                seen.add(key)
                yield {m: Fraction(v) for m, v in zip(mons, key) if v}


def enumeration_size(nmons, H, s):
    return sum(comb(nmons, k) * (2 * H) ** k for k in range(1, s + 1))


def pick_support(nmons, H, s, budget):
    """Largest support size <= s whose enumeration fits in the budget."""
    while s > 1 and enumeration_size(nmons, H, s) > budget:
        s -= 1
    return s


def linear_atoms(n, H, s, homogeneous):
    """The 'tohop' list: small-integer linear (or affine) forms."""
    mons = sp_.monomials_of_degree(n, 1) if homogeneous \
        else sp_.monomials_up_to(n, 1)
    s = min(s, len(mons))
    budget = enumeration_size(len(mons), H, s)
    return list(direct_forms(mons, H, s, [], budget))


def zero_mask(poly, points):
    mask = 0
    for i, p in enumerate(points):
        if sp_.evaluate(poly, p) == 0:
            mask |= 1 << i
    return mask


def product_forms(atoms, degrees, max_factors, needed, points, budget):
    """Lazily yield products of <= max_factors atoms (repetition allowed)
    whose degree is in `degrees` and which vanish on every point of the
    `needed` mask.  Branches that cannot reach an allowed degree are cut."""
    info, seen = [], set()
    for a in atoms:
        key = sp_.normal_key(a, allow_sign_flip=True)
        if sp_.degree(a) >= 1 and key not in seen:
            seen.add(key)
            info.append((a, sp_.degree(a), zero_mask(a, points)))
    if not info or not degrees:
        return
    top, low = max(degrees), min(degrees)
    dmax = max(d for _, d, _ in info)
    count = [0]
    prods = {(): {(0,) * _nvars(atoms): Fraction(1)}}

    def product_of(idx):
        """Multiply only for products actually yielded (prefixes memoised)."""
        if idx not in prods:
            prods[idx] = sp_.mul(product_of(idx[:-1]), info[idx[-1]][0])
        return prods[idx]

    def rec(start, idx, deg, mask, left):
        if deg in degrees and deg > 0 and (mask & needed) == needed:
            yield product_of(idx)
        if left == 0 or count[0] >= budget:
            return
        for i in range(start, len(info)):
            _, d, m = info[i]
            nd, nleft = deg + d, left - 1
            if nd > top or nd + nleft * dmax < low:
                continue
            if nleft == 0 and (nd not in degrees or ((mask | m) & needed) != needed):
                continue
            count[0] += 1
            yield from rec(i, idx + (i,), nd, mask | m, nleft)

    yield from rec(0, (), 0, 0, max_factors)


def structure_atoms(expr, gens):
    """Polynomials suggested by how the user wrote F: every base of an
    integer power (and its irreducible factors), plus base^(e//2) -- the
    natural q for a term base^e.  Expansion would otherwise hide them."""
    out = []
    for node in sp.preorder_traversal(expr):
        if not (isinstance(node, sp.Pow) and node.exp.is_Integer
                and node.exp >= 2 and node.base.free_symbols
                and node.base.is_polynomial(*gens)):
            continue
        base = sp.expand(node.base)
        out.append(base)
        out += [f for f, _ in sp.factor_list(base, *gens)[1]]
        if node.exp // 2 >= 2:
            out.append(sp.expand(base ** (node.exp // 2)))
    return list(dict.fromkeys(out))


def _nvars(atoms):
    for a in atoms:
        for m in a:
            return len(m)
    return 0
