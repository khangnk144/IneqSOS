"""LaTeX of a certificate, ready to paste into a post:  $$...$$  with each
term factored, a cyclic orbit of squares as one  \\sum_{\\text{cyc}}  term
and lemmas (Schur) in their original form.  Parts that vanish by an equality
hypothesis are left out and the hypothesis is named instead (as in hand
proofs, the hypothesis is known from the problem).  For reading only: the Maple text is what checks the proof."""
import sympy as sp

from .certificate_text import cyclic_groups


def _base(e):
    s = sp.latex(e)
    # a negative factor such as the weight -xy would read as a subtraction
    neg = e.is_Mul and e.could_extract_minus_sign()
    return f"\\left({s}\\right)" if e.is_Add or neg else s


def _power(base, k):
    return base if k == 1 else f"{base}^{{{k}}}"


def _coef(c):
    c = sp.radsimp(sp.expand(c))
    if c == 1:
        return ""
    return f"\\left({sp.latex(c)}\\right)" if c.is_Add else sp.latex(c)


def _lemma_tex(form):
    return "\\left(" + form.replace("*", "") + "\\right)"


def term_tex(t, forms):
    """forms: expanded lemma poly -> its original form (Maple syntax)."""
    const, factors = sp.factor_list(t.q)
    mono, powers = sp.Integer(1), {}       # variables merge into a monomial
    for _, orig, _ in t.weights:
        key = sp.expand(orig)
        if orig.is_Symbol:
            mono *= orig
            continue
        b = _lemma_tex(forms[key]) if key in forms else _base(orig)
        powers[b] = powers.get(b, 0) + 1
    for f, k in factors:
        if f.is_Symbol:
            mono *= f**(2 * k)
        else:
            powers[_base(f)] = powers.get(_base(f), 0) + 2 * k
    body = " ".join(([] if mono == 1 else [sp.latex(mono)]) +
                    [_power(b, k) for b, k in powers.items()])
    return (_coef(t.coef * const**2) + " " + body).strip() or "1"


def latex_text(cert, gens, target="F", cyc=True):
    """One  $$ aligned $$  block; target: LaTeX of the left-hand side;
    cyc=False: every square on its own (no \\sum_{\\text{cyc}})."""
    forms = {sp.expand(L.poly): L.form for L in cert.lemmas if L.form}
    groups = cyclic_groups(cert.terms, gens) if cyc else \
        [[i] for i in range(len(cert.terms))]
    rows = [("\\sum_{\\text{cyc}} " if len(g) > 1 else "")
            + term_tex(cert.terms[g[0]], forms) for g in groups]
    rows = rows or ["0"]
    if cert.den == 1:
        head, tail = f"{target} ={{}}& ", ""
    else:
        head, tail = (f"{target} ={{}}& \\frac{{1}}{{{sp.latex(cert.den)}}}"
                      "\\Big[ "), " \\Big]"
    body = " \\\\\n&+ ".join(rows)
    return "\n".join(["$$\\begin{aligned}", head + body + tail,
                      "\\end{aligned}$$"])


def quotient_latex(quot, target="F", eqs=()):
    """The identity  M (F) = S  (one square per row on the right); the
    hypothesis factors of a conditional quotient print as weights.  With
    equalities the identity holds on them only, and a last row says so."""
    from .certificate import Term
    tex = lambda sq: [term_tex(Term(s.coef, [(w, w, "") for w in getattr(
        s, "weights", ())], s.root), {}) for s in sq]
    den = " + ".join(tex(quot.den))
    rows = tex(quot.num) or ["0"]
    head = f"\\Big( {den} \\Big) \\left({target}\\right) ={{}}& "
    body = head + " \\\\\n&+ ".join(rows)
    if eqs:
        on = ",\\ ".join(f"{sp.latex(e)} = 0" for e in eqs)
        body += f" \\\\\n&\\text{{(trên các đẳng thức }} {on}\\text{{)}}"
    return "\n".join(["$$\\begin{aligned}", body, "\\end{aligned}$$"])


def input_tex(problem):
    """LaTeX of the expression as the user typed it (terms in their order);
    'L >= R' becomes L - (R).  Falls back to the parsed target."""
    import re
    from sympy.parsing.sympy_parser import parse_expr
    from .problem_parser import _OPS, _TRANSFORMS
    local = {g.name: g for g in problem.gens}
    parse = lambda t: parse_expr(t.strip(), local_dict=local, evaluate=False,
                                 transformations=_TRANSFORMS)
    try:
        parts = re.split(_OPS, problem.target_text)
        if len(parts) == 1:
            return sp.latex(parse(parts[0]), order="none")
        L, R = parse(parts[0]), parse(parts[2])
        if parts[1] in ("<=", "=<"):
            L, R = R, L
        r = sp.latex(R, order="none")
        return sp.latex(L, order="none") + " - " + (
            f"\\left({r}\\right)" if R.is_Add else r)
    except Exception:          # display only: never fail the run for it
        return sp.latex(problem.target)
