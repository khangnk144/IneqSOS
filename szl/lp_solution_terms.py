"""Turn an exact LP solution {column index: lambda} into certificate pieces:
printed terms W*q^2, equality multipliers R_k and the multiplier part of M."""
import sympy as sp

from . import sparse_poly as sp_
from .certificate import Term


def solution_terms(problem, gens, cols, lam, form):
    """(terms, {eq_index: R}, M_extra) for  sum lam_j * cols[j]."""
    origs = [i.poly for i in problem.ineqs]
    merged, R, mextra = {}, {}, sp.Integer(0)
    for j, v in sorted(lam.items()):
        coef = sp.Rational(v.numerator, v.denominator)
        for c in cols[j].members or [cols[j]]:
            if c.kind == 'mult':
                mextra += coef * sp_.to_sympy(c.q, gens)
            elif c.kind == 'eq':
                mono = sp.Mul(*[g**e for g, e in zip(gens, c.eq_mono)])
                R[c.eq_index] = R.get(c.eq_index, 0) + c.sign * coef * mono
            else:
                key = (tuple(sorted(c.weight)), sp_.normal_key(c.q, True))
                rep = merged.setdefault(key, [0, c])
                rep[0] += coef * sp_.square_ratio(c.q, rep[1].q)  # q^2
    terms = [Term(coef, [(form.weights[i][0], origs[i], form.weights[i][1])
                         for i in c.weight], sp_.to_sympy(c.q, gens))
             for coef, c in merged.values()]
    return terms, R, mextra
