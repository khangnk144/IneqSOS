"""Known inequalities usable as extra hypotheses ("lemmas").

Schur: for x, y, z >= 0 and t = 1, 2
    S = x^t (x-y)(x-z) + y^t (y-z)(y-x) + z^t (z-x)(z-y) >= 0,
which is not a weighted sum of squares by itself, yet appears in many
hand proofs, e.g. 27abc * [10*S + ...].  With S >= 0 added as a hypothesis
the LP may use W * S columns like any other weight.

Soundness: a lemma is proved by the same engine, on a sub-problem whose
hypotheses are taken from the original problem, and its certificate is
re-verified exactly whenever the main certificate is (see verified_lemmas).
"""
from dataclasses import dataclass, replace
from itertools import combinations

import sympy as sp

from . import time_budget
from .problem_parser import Inequality

SCHUR_POWERS = (1, 2)
_proved = {}                   # (gens, S, hypotheses) -> certificate or None


@dataclass
class Lemma:
    poly: sp.Expr              # proved >= 0 on the sub-problem's domain
    name: str                  # short name used when printing, e.g. S1
    text: str                  # the inequality written out
    certificate: object        # Certificate of poly >= 0
    problem: object            # sub-problem: same gens, subset of hypotheses
    form: str = ""             # the original (unexpanded) form, Maple syntax


def _schur(x, y, z, t):
    return sp.expand(x**t * (x - y) * (x - z) + y**t * (y - z) * (y - x)
                     + z**t * (z - x) * (z - y))


def _nonneg_vars(problem):
    out = {}
    for ineq in problem.ineqs:
        if ineq.poly in problem.gens:
            out.setdefault(ineq.poly, ineq)
    return [g for g in problem.gens if g in out], out


def schur_lemmas(problem, prove):
    """Proved Schur lemmas for every triple of variables assumed >= 0.
    prove(sub_problem) -> certificate or None (the caller's engine)."""
    gens, hyp = _nonneg_vars(problem)
    lemmas = []
    for x, y, z in combinations(gens, 3):
        for t in SCHUR_POWERS:
            S = _schur(x, y, z, t)
            sub = replace(problem, gens=[x, y, z], target=S, eqs=[], neqs=[],
                          ineqs=[hyp[x], hyp[y], hyp[z]], lemma_count=0)
            key = (S, tuple((i.poly, i.strict) for i in sub.ineqs))
            if key not in _proved:
                cert = prove(sub)       # in 3 variables: fast, reusable
                if cert is None and time_budget.expired():
                    continue            # a timeout is not a verdict: no cache
                _proved[key] = cert
            if _proved[key] is None:
                continue
            name = f"S{len(lemmas) + 1}"
            text = (f"{name} = {x}^{t}({x}-{y})({x}-{z}) + {y}^{t}({y}-{z})"
                    f"({y}-{x}) + {z}^{t}({z}-{x})({z}-{y}) >= 0  (Schur)")
            pw = lambda v: f"{v}" if t == 1 else f"{v}^{t}"
            form = (f"{pw(x)}*({x}-{y})*({x}-{z}) + {pw(y)}*({y}-{z})*({y}-{x})"
                    f" + {pw(z)}*({z}-{x})*({z}-{y})")
            lemmas.append(Lemma(S, name, text.replace("^1", ""),
                                _proved[key], sub, form))
    return lemmas


def with_lemmas(problem, lemmas):
    """The problem with every lemma added as a hypothesis poly >= 0."""
    return replace(problem, lemma_count=len(lemmas), ineqs=list(
        problem.ineqs) + [Inequality(L.poly, False, L.name) for L in lemmas])


def verified_lemmas(cert, problem, verify):
    """Lemma polys of cert whose own proof checks out on a sub-problem of
    `problem` (some of its variables, hypotheses all among problem's): on
    problem's domain those hypotheses hold, so the lemma does."""
    hyps = {(sp.expand(i.poly), i.strict) for i in problem.ineqs}
    out = set()
    for L in getattr(cert, "lemmas", ()):
        sub = L.problem
        if not set(sub.gens) <= set(problem.gens) or sub.eqs or sub.neqs \
                or sp.expand(sub.target - L.poly) != 0:
            continue
        if not all((sp.expand(i.poly), i.strict) in hyps for i in sub.ineqs):
            continue
        if verify(L.certificate, sub)[0]:
            out.add(sp.expand(L.poly))
    return out
