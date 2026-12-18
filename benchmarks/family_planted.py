"""Planted-certificate families: the polynomial is built from hidden squares
and expanded, so the solver never sees the roots.  Deterministic (fixed seeds)."""
import random

import sympy as sp

NAMES = ["x", "y", "z", "t"]


def _gens(n):
    return sp.symbols(NAMES[:n], real=True)


def _monomial(rng, gens, maxdeg):
    e = [0] * len(gens)
    for _ in range(rng.randint(0, maxdeg)):
        e[rng.randrange(len(gens))] += 1
    return sp.Mul(*[g**k for g, k in zip(gens, e)])


def _rand_q(rng, gens, k, maxdeg):
    """Sparse integer polynomial with k distinct monomials, coefficients +-1..3."""
    mons = set()
    while len(mons) < k:
        mons.add(_monomial(rng, gens, maxdeg))
    return [(rng.choice([-1, 1]) * rng.randint(1, 3), m) for m in sorted(mons, key=str)]


def _poly(terms):
    return sum(c * m for c, m in terms)


def _sos(rng, gens, nsq, k, maxdeg):
    return sum(rng.randint(1, 2) * _poly(_rand_q(rng, gens, k, maxdeg)) ** 2
               for _ in range(nsq))


def _entry(family, name, gens, expr, cond="", expected="PROVED", **extra):
    d = dict(family=family, name=name, vars=", ".join(map(str, gens)), cond=cond,
             expr=sp.sstr(sp.expand(expr)), expected=expected)
    d.update(extra)
    return d


def planted_sos():
    rng = random.Random(1001)
    out = []
    for i, (n, nsq, k, md) in enumerate([(2, 2, 2, 2), (2, 3, 3, 2), (2, 4, 3, 3),
            (3, 2, 2, 2), (3, 3, 3, 2), (3, 3, 4, 2), (3, 4, 3, 3), (4, 2, 2, 2),
            (4, 3, 3, 2), (4, 4, 3, 2)]):
        g = _gens(n)
        out.append(_entry("planted_sos", f"sos{i}_v{n}_s{nsq}", g, _sos(rng, g, nsq, k, md)))
    x, y, z, t = _gens(4)
    # several cross terms collide on the same monomial (rank-deficient Gram)
    out.append(_entry("planted_sos", "lowrank_given", (x, y, z, t),
                      4*x**2*y**2 + 9*z**2*t**2 + 16*x**2*z**2 + 25*y**2*t**2 + 52*x*y*z*t))
    for j in range(2):
        a, b, c, d, e, f = (rng.randint(1, 4) * rng.choice([-1, 1]) for _ in range(6))
        F = (a*x*y + b*z*t)**2 + (c*x*z + d*y*t)**2 + (e*x*t + f*y*z)**2
        out.append(_entry("planted_sos", f"lowrank_3pairs_{j}", (x, y, z, t), F))
    a, b, c, d = (rng.randint(1, 4) for _ in range(4))
    out.append(_entry("planted_sos", "lowrank_3var", (x, y, z),
                      (a*x*y + b*z**2)**2 + (c*x*z - d*y*z)**2))
    return out


def planted_pd():
    rng = random.Random(2002)
    out = []
    for i, (n, nsq, dh, eps) in enumerate([(2, 2, 1, sp.Rational(1, 10)), (3, 2, 1, 1),
            (3, 3, 2, sp.Rational(1, 2)), (4, 2, 1, sp.Rational(1, 10)),
            (4, 3, 1, 1), (2, 3, 2, sp.Rational(1, 5))]):
        g = _gens(n)
        basis = [m for m in sp.itermonomials(g, dh)]
        out.append(_entry("planted_pd", f"pd{i}_v{n}", g,
                          _sos(rng, g, nsq, 3, 2) + eps * sum(m**2 for m in basis)))
    return out


def weighted_orthant():
    rng = random.Random(3003)
    x, y, z = _gens(3)
    out = [_entry("weighted_orthant", "given", (x, y, z),
                  x*(z*(x - 2*y + z))**2 + y*(2*x*z - 3*y**2)**2,
                  cond="x>=0, y>=0")]
    for i, (n, nw) in enumerate([(2, 2), (3, 2), (3, 3), (4, 2), (4, 3)]):
        g = _gens(n)
        used, F = set(), 0
        for _ in range(nw):
            w = [g[rng.randrange(n)] for _ in range(rng.randint(1, 2))]
            used |= set(w)
            F += sp.Mul(*w) * _poly(_rand_q(rng, g, 3, 2)) ** 2
        F += _poly(_rand_q(rng, g, 2, 2)) ** 2
        cond = ", ".join(f"{v}>=0" for v in g if v in used)
        out.append(_entry("weighted_orthant", f"wo{i}_v{n}_w{nw}", g, F, cond=cond))
    return out


def _vanishing_q(rng, gens, p):
    """Sparse q with q(p)=0 for p in {+-1}^n (every monomial value is +-1)."""
    while True:
        terms = _rand_q(rng, gens, 3, 2)
        sub = dict(zip(gens, p))
        vals = [m.subs(sub) for _, m in terms]
        c_last = -sum(c * v for (c, _), v in zip(terms[:-1], vals[:-1])) * vals[-1]
        if c_last != 0:
            return _poly(terms[:-1] + [(c_last, terms[-1][1])])


def planted_negatives():
    rng = random.Random(4004)
    out = []
    for i, n in enumerate([2, 3, 3, 4]):
        g = _gens(n)
        p = [rng.choice([-1, 1]) for _ in g]
        S = sum(rng.randint(1, 2) * _vanishing_q(rng, g, p) ** 2 for _ in range(2))
        bump = g[0]**2 * (g[1]**2 if i % 2 else 1)
        out.append(_entry("negatives", f"planted_minus{i}_v{n}", g, S - bump,
                          expected="DISPROVED",
                          witness={str(v): str(c) for v, c in zip(g, p)}))
    return out
