"""Exact phase-I simplex with Bland's rule (spec section 18).

Solves A lambda = b, lambda >= 0 over the rationals.  Columns are sparse dicts
{row: Fraction}.  Returns ('FEASIBLE', x) or ('INFEASIBLE', y) where y is a
Farkas certificate: A^T y >= 0 and b^T y < 0 (checked before returning).
"""
from fractions import Fraction


def phase_one(columns, b, nrows, max_pivots=20000, stop=None):
    """stop(): optional callable; True ends the search as 'BUDGET'."""
    n = len(columns)
    sign = [(-1 if b.get(i, 0) < 0 else 1) for i in range(nrows)]
    width = n + nrows
    T = [[Fraction(0)] * (width + 1) for _ in range(nrows)]
    for j, col in enumerate(columns):
        for i, v in col.items():
            T[i][j] = sign[i] * v
    for i in range(nrows):
        T[i][n + i] = Fraction(1)
        T[i][width] = sign[i] * Fraction(b.get(i, 0))
    basis = [n + i for i in range(nrows)]
    # reduced costs for min sum(artificials): r_j = c_j - sum_i T[i][j]
    r = [Fraction(0)] * (width + 1)
    for i in range(nrows):
        for j, v in enumerate(T[i]):
            if v and (j < n or j == width):
                r[j] -= v
    for _ in range(max_pivots):
        if stop is not None and stop():
            return "BUDGET", None
        enter = next((j for j in range(width) if r[j] < 0), None)
        if enter is None:
            break
        best, leave = None, None
        for i in range(nrows):
            a = T[i][enter]
            if a > 0:
                ratio = T[i][width] / a
                if best is None or ratio < best or \
                        (ratio == best and basis[i] < basis[leave]):
                    best, leave = ratio, i
        if leave is None:
            raise ArithmeticError("Pha I không bị chặn: sai bất biến.")
        _pivot(T, r, leave, enter)
        basis[leave] = enter
    else:
        return "BUDGET", None
    if r[width] == 0:
        x = [Fraction(0)] * n
        for i, j in enumerate(basis):
            if j < n:
                x[j] = T[i][width]
        return "FEASIBLE", x
    # dual: pi_i = c_art - r_art = 1 - r[n+i];  y = -D pi
    y = [-sign[i] * (1 - r[n + i]) for i in range(nrows)]
    if not _farkas_ok(columns, b, y):
        raise ArithmeticError("Chứng cứ Farkas không qua kiểm tra.")
    return "INFEASIBLE", y


def _pivot(T, r, row, col):
    pr = T[row]
    a = pr[col]
    if a != 1:
        for k, v in enumerate(pr):
            if v:
                pr[k] = v / a
    nz = [k for k, v in enumerate(pr) if v]
    for target in [t for t in T if t is not pr] + [r]:
        f = target[col]
        if f:
            for k in nz:
                target[k] -= f * pr[k]


def _farkas_ok(columns, b, y):
    if sum(y[i] * v for i, v in b.items()) >= 0:
        return False
    return all(sum(y[i] * v for i, v in col.items()) >= 0 for col in columns)
