"""Python reimplementation of the LP heuristic in SUI Zhen-lin's Maple
`lpsos` program (its `lpsolve` procedure, step 5 of the SUI method).

Finds lambda >= 0 with  const_i + sum_j a_ij lambda_j = 0  for every row.
Exact Fraction arithmetic.  Faithful to the Maple rules:
  * normalise each row so its constant is >= 0 (if it is 0: flip when there
    are more negative than positive coefficients);
  * elimination: 1 unknown -> solve, reject a negative value; >= 2 unknowns ->
    constant 0: isolate the largest coefficient; constant > 0: isolate the
    negative coefficient closest to 0 (none -> contradiction);
  * repair loop: take the most negative basic constant, pivot on its largest
    positive coefficient.
Changes from the Maple version: one pivot per iteration with a
smallest-index tie break, the table is recomputed after every pivot, and a
repeated basis is reported as CYCLE instead of looping until the budget.
"""
from fractions import Fraction

FEASIBLE, INFEASIBLE, CYCLE, BUDGET = "FEASIBLE", "INFEASIBLE", "CYCLE", "BUDGET"


def _normalise(c, co):
    if c < 0 or (c == 0 and sum(v < 0 for v in co.values())
                 > sum(v > 0 for v in co.values())):
        return -c, {k: -v for k, v in co.items()}
    return c, co


def _substitute(expr, var, repl):
    """expr = (c, co); replace var by repl = (rc, rco)."""
    c, co = expr
    a = co.get(var)
    if a is None:
        return expr
    co = dict(co)
    del co[var]
    c += a * repl[0]
    for k, v in repl[1].items():
        nv = co.get(k, 0) + a * v
        if nv:
            co[k] = nv
        else:
            co.pop(k, None)
    return c, co


def _isolate(c, co, var):
    a = co[var]
    return -c / a, {k: -v / a for k, v in co.items() if k != var}


def lpsolve(rows, max_iter=100):
    """rows: list of (const, {var: coeff}).  Returns (status, solution dict)."""
    eqs = [_normalise(Fraction(c), {k: Fraction(v) for k, v in co.items() if v})
           for c, co in rows]
    eqs = [e for e in eqs if e[0] or e[1]]
    sols = {}
    while eqs:
        c, co = eqs.pop(0)
        if not co:
            if c != 0:
                return INFEASIBLE, None
            continue
        if len(co) == 1:
            var = next(iter(co))
            repl = _isolate(c, co, var)
            if repl[0] < 0:
                return INFEASIBLE, None
        else:
            if c < 0:
                c, co = -c, {k: -v for k, v in co.items()}
            if c == 0:
                m = max(co.values())
                var = min(k for k, v in co.items() if v == m)
            else:
                neg = {k: v for k, v in co.items() if v < 0}
                if not neg:
                    return INFEASIBLE, None
                m = max(neg.values())
                var = min(k for k, v in neg.items() if v == m)
            repl = _isolate(c, co, var)
        eqs = [_substitute(e, var, repl) for e in eqs]
        eqs = [e for e in eqs if e[0] or e[1]]
        sols = {k: _substitute(e, var, repl) for k, e in sols.items()}
        sols[var] = repl
    return _repair(sols, max_iter)


def _repair(sols, max_iter):
    seen = {frozenset(sols)}
    for _ in range(max_iter + 1):
        bad = [(e[0], k) for k, e in sols.items() if e[0] < 0]
        if not bad:
            return FEASIBLE, {k: e[0] for k, e in sols.items()}
        m = min(bad)[0]
        i = min(k for v, k in bad if v == m)
        c, co = sols[i]
        pos = {k: v for k, v in co.items() if v > 0}
        if not pos:
            return INFEASIBLE, None   # lambda_i <= c < 0 for every lambda >= 0
        M = max(pos.values())
        j = min(k for k, v in pos.items() if v == M)
        # lambda_i = c + M lambda_j + rest  ->  lambda_j = (lambda_i - c - rest)/M
        rest = {k: -v / M for k, v in co.items() if k != j}
        rest[i] = Fraction(1) / M
        repl = (-c / M, rest)
        del sols[i]
        sols = {k: _substitute(e, j, repl) for k, e in sols.items()}
        sols[j] = repl
        key = frozenset(sols)
        if key in seen:
            return CYCLE, None
        seen.add(key)
    if all(e[0] >= 0 for e in sols.values()):   # the last pivot may finish it
        return FEASIBLE, {k: e[0] for k, e in sols.items()}
    return BUDGET, None
