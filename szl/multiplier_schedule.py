"""Positive multipliers: prove M*F = SOS with M = B + sum mu_i m_i, the
mu_i >= 0 found by the same LP as the squares (B > 0 off the origin and
every m_i >= 0 on the domain, so M > 0 there and F = [SOS]/M).

Two schedules:
  * multiplier_schedule: B = (1 + s1)^d, (1 + s2)^(d/2) or their homogeneous
    versions, the m_i products matched to the degree of B;
  * small_multiplier_pools: B = 1 with a tiny pool of low-degree m_i.  Then
    M >= 1 on the domain (M = 0 is impossible) and the LP may give a
    variable a small or zero share, which a B containing every variable
    never allows.  It only runs after every other route failed, so it never
    changes a result those routes reach.
"""
from itertools import combinations_with_replacement

import sympy as sp

from . import time_budget
from .preprocess import prepare
from .sos_solver import solve_core

SMALL_POOL_DEGREES = (2, 4)     # one solve_core attempt per entry


def _products(polys, deg, exact, gens):
    """Products (with repetition) of the given polys with total degree deg
    (or <= deg when not exact)."""
    out = []
    for r in range(1, deg + 1):
        for combo in combinations_with_replacement(polys, r):
            m = sp.expand(sp.Mul(*combo))
            if m.is_number:
                continue
            d = sp.Poly(m, *gens).total_degree()
            if (d == deg) if exact else (0 < d <= deg):
                out.append(m)
    return list(dict.fromkeys(out))


def multiplier_schedule(problem):
    """(B, [m_i]) pairs, increasing degree.  B > 0 off the origin and every
    m_i >= 0 on the domain, so M = B + sum mu_i m_i (mu_i >= 0) is > 0."""
    gens = problem.gens
    gs = [sp.expand(i.poly) for i in problem.ineqs]
    nonneg = {i.poly for i in problem.ineqs} >= set(gens)
    prep = prepare(problem)
    # a + b + c = k makes the problem homogeneous in effect: then M should be
    # homogeneous too ((a+b+c)^2, ab+bc+ca, ...), as in hand proofs
    homog = prep.P == 0 or sp.Poly(prep.P, *gens).is_homogeneous or \
        any(f.slice_eq is not None for f in prep.formulations)
    s1, s2 = sp.Add(*gens), sp.Add(*[g**2 for g in gens])
    out = []
    for d in (1, 2, 3, 4):
        if nonneg and d <= 3:
            base = s1**d if homog else (1 + s1)**d
            ms = _products(list(gens) + gs, d, homog, gens)
        elif d % 2 == 0:
            base = s2**(d // 2) if homog else (1 + s2)**(d // 2)
            ms = _products([g**2 for g in gens], d, homog, gens) + \
                _products(gs, d, homog, gens)
        else:
            continue
        out.append((sp.expand(base), [m for m in ms if m != 0]))
    return out


def _den_classes(m, gens, nonneg):
    """The verifier accepts a denominator factor with a positive constant
    term when its coefficients are positive and either every exponent is
    even ('even') or every variable in it is assumed >= 0 ('nonneg').  Each class is closed under positive combinations, so
    1 + sum mu_i m_i over one class always passes; across classes it need
    not (1 + x + z^2 with only x >= 0)."""
    poly = sp.Poly(m, *gens)
    if not all(c > 0 for c in poly.coeffs()):
        return set()
    out = set()
    if all(e % 2 == 0 for mon in poly.monoms() for e in mon):
        out.add('even')
    if m.free_symbols <= nonneg:
        out.add('nonneg')
    return out


def small_multiplier_pools(problem):
    """[(cap, [m_i])] for M = 1 + sum mu_i m_i, mu_i >= 0, deg m_i <= cap.
    Every m_i is >= 0 on the domain by construction: a product of variable
    squares, of variables assumed >= 0, or of at most two hypotheses.  Each
    cap gives one pool per class of _den_classes (a pool contained in the
    other one is skipped), so the verifier accepts every M the LP can pick;
    entries in no class (1 - x, x - y, x on a free x) are left out.

    Empty when P is a form, every hypothesis is a form and there is no
    equality: then the lowest-degree part of (1 + ...)*P = sum W q^2 is
    itself a certificate P = sum W q_low^2 (terms of other lowest degrees
    are >= 0 on a domain with interior and sum to 0, so they vanish), which
    the direct search already covers."""
    gens = problem.gens
    prep = prepare(problem)
    if prep.P == 0:
        return []
    gs = [sp.expand(i.poly) for i in problem.ineqs]
    if not problem.eqs and sp.Poly(prep.P, *gens).is_homogeneous and \
            all(sp.Poly(g, *gens).is_homogeneous for g in gs):
        return []
    nonneg = {g for g in gens if g in set(gs)}
    atoms = [g**2 for g in gens] + [g for g in gens if g in nonneg]
    out = []
    for cap in SMALL_POOL_DEGREES:
        ms = _products(atoms, cap, False, gens) + _products(gs, 2, False, gens)
        ms = list(dict.fromkeys(m for m in ms if m != 0))
        cls = {m: _den_classes(m, gens, nonneg) for m in ms}
        even, signed = ([m for m in ms if c in cls[m]]
                        for c in ('even', 'nonneg'))
        for pool, other in ((even, signed), (signed, even)):
            if pool and not set(pool) < set(other) and (cap, pool) not in out:
                out.append((cap, pool))
    return out


def _origin_ok(problem, M):
    """M >= 0 everywhere on the domain and M = 0 only at the origin; there F
    must be defined and >= 0 (or M must never vanish)."""
    zero = {g: 0 for g in problem.gens}
    if M.subs(zero) > 0 or any(e.subs(zero) != 0 for e in problem.eqs):
        return True                  # (or the origin is not in the domain)
    val = sp.simplify(problem.target.subs(zero))
    if not val.is_finite:          # F undefined at the origin: not in domain
        return True
    return bool(val >= 0)


def try_multipliers(problem, max_tier, log, nice=False):
    """LP searches the multiplier itself: M*F = SOS with M = B + sum mu_i m_i."""
    for B, ms in multiplier_schedule(problem):
        if time_budget.expired():
            return None
        if not _origin_ok(problem, B):
            continue
        log(f"Thử nhân với M = {sp.sstr(sp.factor(B))} + tổ hợp không âm của "
            f"{len(ms)} đại lượng không âm (LP tự chọn hệ số)")
        res = solve_core(problem, max_tier, log, multiplier=(B, ms), nice=nice)
        if res.status == "PROVED":
            return res
    return None


def try_small_multipliers(problem, max_tier, log, nice=False):
    """Last-resort route: M = 1 + sum mu_i m_i over small_multiplier_pools,
    one solve_core call per pool.  solve_core verifies the final certificate
    (denominator included); a rejected one is logged there and skipped."""
    if time_budget.expired():        # building the pools runs prepare()
        return None
    for cap, ms in small_multiplier_pools(problem):
        if time_budget.expired():
            return None
        log(f"Thử nhân với M = 1 + tổ hợp không âm của {len(ms)} đại lượng "
            f"không âm bậc <= {cap} (LP tự chọn hệ số)")
        res = solve_core(problem, max_tier, log,
                         multiplier=(sp.Integer(1), ms), nice=nice)
        if res.status == "PROVED":
            return res
    return None
