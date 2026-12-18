"""Held-out benchmark problems: build_problems() -> list of dicts
{family, name, vars, cond, expr, expected, [witness]}.  Deterministic.

  python benchmarks/problem_families.py            # list + cheap self-check
  python benchmarks/problem_families.py --sample   # also exact-sample the PROVED ones
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import family_classic as fc          # noqa: E402
import family_planted as fp          # noqa: E402


def build_problems():
    probs = (fp.planted_sos() + fp.planted_pd() + fp.weighted_orthant()
             + fc.simplex() + fc.rational() + fc.needs_multiplier()
             + fp.planted_negatives() + fc.classic_negatives())
    names = [(p["family"], p["name"]) for p in probs]
    assert len(set(names)) == len(names), "duplicate problem names"
    return probs


def _point_ok(problem, pt):
    """Domain membership, exactly: inequalities, equalities, denominators."""
    import sympy as sp
    sub = {g: sp.Rational(pt[str(g)]) for g in problem.gens}
    if any(e.subs(sub) != 0 for e in problem.eqs):
        return None
    if any(i.poly.subs(sub) < 0 or (i.strict and i.poly.subs(sub) == 0)
           for i in problem.ineqs):
        return None
    if any(e.subs(sub) == 0 for e in problem.neqs):
        return None
    return problem.target.subs(sub)


def _random_domain_point(rng, problem):
    import sympy as sp
    pt = {str(g): sp.Rational(rng.randint(-8, 8), rng.randint(1, 4)) for g in problem.gens}
    for e in problem.eqs:           # linear slice sum = k: rescale onto it
        lin = sp.Poly(e, *problem.gens)
        k = -lin.coeff_monomial(1)
        s = (e - lin.coeff_monomial(1)).subs({g: pt[str(g)] for g in problem.gens})
        if k != 0 and s != 0:
            pt = {n: v * k / s for n, v in pt.items()}
    return pt


def check_problem(p, samples=0):
    """Negatives: the stored witness must give F < 0 inside the domain (exact).
    PROVED-expected: optionally exact random sampling must never give F < 0."""
    from szl.problem_parser import build_problem
    pr = build_problem(p["vars"], p["cond"], p["expr"])
    if p["expected"] == "DISPROVED":
        v = _point_ok(pr, p["witness"])
        assert v is not None and v < 0, f"{p['name']}: witness gives {v}"
        return 1
    rng, valid = random.Random(7), 0
    for _ in range(samples * 30):
        v = _point_ok(pr, _random_domain_point(rng, pr))
        if v is not None:
            assert v >= 0, f"{p['name']}: F<0 at a sampled point"
            valid += 1
            if valid >= samples:
                break
    assert valid >= samples, f"{p['name']}: only {valid} valid sample points"
    return valid


if __name__ == "__main__":
    probs = build_problems()
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    for p in probs:
        check_problem(p, samples=n if "--sample" in sys.argv else 0)
        print(f"{p['family']:17s} {p['name']:22s} {p['expected']:9s} [{p['vars']}] "
              f"{p['cond']} | {p['expr'][:90]}")
    fams = {}
    for p in probs:
        fams[p["family"]] = fams.get(p["family"], 0) + 1
    print(len(probs), "problems", fams)
