"""Exact symmetry reduction (spec section 04).

If a permutation group G of the variables leaves P, the hypothesis set and the
equality set invariant (checked exactly), every certificate can be averaged
over G.  So we may search only over orbit columns  sum_{s in G} s(W q^2)  with
one lambda per orbit, and keep one row per monomial orbit.  The certificate is
expanded back into ordinary terms before verification.
"""
from dataclasses import replace

from . import sparse_poly as sp_


def _act_mono(m, perm):
    out = [0] * len(m)
    for i, e in enumerate(m):
        out[perm[i]] = e
    return tuple(out)


def act(p, perm):
    return {_act_mono(m, perm): c for m, c in p.items()}


def _compose(a, b):
    return tuple(a[b[i]] for i in range(len(a)))


def _closure(gens_):
    n = len(gens_[0])
    group = {tuple(range(n))}
    frontier = list(group)
    while frontier:
        g = frontier.pop()
        for s in gens_:
            h = _compose(s, g)
            if h not in group:
                group.add(h)
                frontier.append(h)
    return sorted(group)


def _index_map(polys, perm, allow_neg):
    """For each poly i, (j, sign) with act(poly_i) == sign*poly_j, or None."""
    out = []
    for p in polys:
        img = act(p, perm)
        hit = None
        for j, q in enumerate(polys):
            if img == q:
                hit = (j, 1)
            elif allow_neg and img == sp_.scale(q, -1):
                hit = (j, -1)
            if hit:
                break
        if hit is None:
            return None
        out.append(hit)
    return out


def _preserves(perm, P, weights, eqs):
    return act(P, perm) == P and _index_map(weights, perm, False) is not None \
        and _index_map(eqs, perm, True) is not None


def find_group(n, P, weights, eqs):
    """Largest of S_n, C_n, <one transposition> preserving the problem."""
    if n < 2:
        return []
    rot = tuple((i + 1) % n for i in range(n))
    swap = tuple([1, 0] + list(range(2, n)))
    ok = [g for g in (rot, swap) if _preserves(g, P, weights, eqs)]
    if len(ok) == 2:
        return _closure([rot, swap])
    if rot in ok:
        return _closure([rot])
    for i in range(n):
        for j in range(i + 1, n):
            t = list(range(n))
            t[i], t[j] = j, i
            if _preserves(tuple(t), P, weights, eqs):
                return _closure([tuple(t)])
    return []


def _image(col, perm, wmap, emap):
    poly = act(col.poly, perm)
    if col.kind == 'eq':
        j, s = emap[col.eq_index]
        return replace(col, poly=poly, eq_index=j, sign=col.sign * s,
                       eq_mono=_act_mono(col.eq_mono, perm))
    weight = tuple(sorted(wmap[i][0] for i in col.weight))
    return replace(col, poly=poly, weight=weight, q=act(col.q, perm))


def orbit_columns(columns, group, weights, eqs):
    """Return orbit columns; each carries `members` (its G-images)."""
    maps = [(g, _index_map(weights, g, False), _index_map(eqs, g, True))
            for g in group]
    seen, out = set(), []
    for col in columns:
        members = [_image(col, g, w, e) for g, w, e in maps]
        total = {}
        for m in members:
            total = sp_.add(total, m.poly)
        key = sp_.normal_key(total, allow_sign_flip=False)
        if total and key not in seen:
            seen.add(key)
            out.append(replace(col, poly=total, members=members))
    return out


def representative_rows(group):
    """Predicate keeping one monomial per G-orbit (rows of an invariant
    system that lie in one orbit are identical equations)."""
    def keep(m):
        return m == max(_act_mono(m, g) for g in group)
    return keep
