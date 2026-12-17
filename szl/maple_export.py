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
