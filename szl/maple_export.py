"""Maple-ready text of a certificate: paste it into Maple, the last line must
print 0 (the identity F = [sum of squares + R*h] / Den holds symbolically)."""
import sympy as sp

from .certificate_text import _term_text


def _m(expr):
    return sp.sstr(expr).replace("**", "^")


def maple_text(cert, problem):
    forms = {sp.expand(L.poly): L.form for L in cert.lemmas if L.form}
    parts = [_term_text(t, forms) for t in cert.terms]  # factored; lemmas
    # such as Schur in their original form a^t*(a-b)*(a-c) + ...
    parts += [f"({_m(R)})*({_m(h)})" for h, R in cert.eq_parts if R != 0]
    numer = " + ".join(parts) if parts else "0"
    return (f"F := {_m(problem.target)};\n"
            f"G := ({numer}) / ({_m(cert.den)});\n"
            f"simplify(F - G);")


def maple_quotient_text(quot, problem):
    """M*P = S as polynomials: the last line must print 0 (no division, so
    nothing is claimed where M = 0).  With affine equalities the identity
    holds on their subspace only, so the check substitutes their exact
    solution (pivot variables in terms of the others) first."""
    from .certificate_text import squares_text
    check = "M*P - S"
    if problem.eqs:
        from .conditional_domain import affine_solution
        sol = affine_solution(problem.eqs, problem.gens)
        if sol:
            subs = ", ".join(f"{_m(g)} = {_m(v)}" for g, v in sol.items())
            check = f"subs({{{subs}}}, {check})"
    return (f"P := {_m(problem.target)};\n"
            f"M := {squares_text(quot.den, ' + ')};\n"
            f"S := {squares_text(quot.num, ' + ')};\n"
            f"simplify({check});")
