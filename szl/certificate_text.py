"""Exact pretty-printing of certificates (the identity, equality cases)."""
import sympy as sp


def _s(expr):
    return sp.sstr(expr).replace("**", "^")


def _coef_text(c):
    c = sp.radsimp(sp.expand(c))
    return f"({_s(c)})" if c.is_Add else _s(c)


def _compact(expr):
    """Factored form when it is shorter (keeps exact algebraic numbers)."""
    ext = [a for a in expr.atoms(sp.Pow) if a.is_number and not a.is_Rational]
    try:
        fac = sp.factor(expr, extension=ext) if ext else sp.factor(expr)
    except (sp.PolynomialError, NotImplementedError):
        return expr
    return fac if len(sp.sstr(fac)) < len(sp.sstr(expr)) else expr


def _names(cert):
    return {sp.expand(L.poly): L.name for L in cert.lemmas}


def _term_text(t, names={}):
    const, factors = sp.factor_list(t.q)
    coef = t.coef * const**2
    counts = {}
    for _, orig, _ in t.weights:
        w = names.get(sp.expand(orig)) or _s(orig)
        counts[w] = counts.get(w, 0) + 1
    for f, k in factors:
        counts[_s(f)] = counts.get(_s(f), 0) + 2 * k
    parts = [f"({w})" + (f"^{k}" if k > 1 else "") for w, k in counts.items()]
    if not parts:
        return _coef_text(coef)
    body = "*".join(parts)
    if sp.expand(coef - 1) == 0:
        return body
    return f"{_coef_text(coef)}*{body}"


def _rotate(e, gens):
    n = len(gens)
    return e.subs({gens[i]: gens[(i + 1) % n] for i in range(n)},
                  simultaneous=True)


def _wkey(ws):
    return tuple(sorted(sp.sstr(sp.expand(o)) for o in ws))


def cyclic_groups(terms, gens):
    """Index lists: a term with its n-1 cyclic shifts (x1->x2->..->xn->x1),
    all distinct and with the same coefficient, form one group; the other
    terms stay alone.  Candidates are bucketed by (coefficient, weights)
    first, so only those are expanded."""
    keys = [(sp.sstr(t.coef), _wkey(o for _, o, _ in t.weights))
            for t in terms]
    used, out = set(), []
    for i, t in enumerate(terms):
        if i in used:
            continue
        group, q, ws = [i], t.q, [o for _, o, _ in t.weights]
        for _ in range(len(gens) - 1 if len(gens) > 1 else 0):
            q, ws = _rotate(q, gens), [_rotate(o, gens) for o in ws]
            key = (keys[i][0], _wkey(ws))
            j = next((j for j in range(len(terms)) if keys[j] == key
                      and j not in used and j not in group and (
                          sp.expand(terms[j].q - q) == 0 or
                          sp.expand(terms[j].q + q) == 0)), None)
            if j is None:
                group = [i]
                break
            group.append(j)
        used.update(group)
        out.append(group)
    return out


def format_certificate(cert, target_name="F", gens=None):
    """gens given: cyclic orbits of squares print as one  Σ_cyc  term."""
    names = _names(cert)
    groups = cyclic_groups(cert.terms, gens) if gens else \
        [[i] for i in range(len(cert.terms))]
    pieces = [("Σ_cyc " if len(g) > 1 else "") +
              _term_text(cert.terms[g[0]], names) for g in groups]
    for h, R in cert.eq_parts:
        if R != 0:
            pieces.append(f"({_s(_compact(R))})*({_s(h)})"
                          f"      [= 0 vì giả thiết {_s(h)} = 0]")
    body = "\n    + ".join(pieces) if pieces else "0"
    text = f"{target_name} = {body}" if cert.den == 1 else \
        f"{target_name} = [ {body} ]\n    / ({_s(cert.den)})"
    if any(len(g) > 1 for g in groups):
        cyc = "->".join(_s(g) for g in list(gens) + [gens[0]])
        text += f"\n    (Σ_cyc: cộng mọi hoán vị vòng {cyc})"
    return text


QUOTIENT_NOTE = ("    (Mẫu là tổng bình phương, khác đa thức 0: có thể bằng 0 trên một "
                 "tập có số chiều thấp hơn; tại đó F ≥ 0 theo tính liên tục.)")


def _square_terms(squares):
    """Legacy terms of WeightedSquare / ConditionalSquare (the hypothesis
    factors of a conditional square become the term's weights)."""
    from .certificate import Term
    return [Term(s.coef, [(w, w, "") for w in getattr(s, "weights", ())],
                 s.root) for s in squares]


def squares_text(squares, joiner="\n    + "):
    """A sum of weighted squares as printed factored terms."""
    parts = [_term_text(t) for t in _square_terms(squares)]
    return joiner.join(parts) if parts else "0"


def format_quotient(quot, target_name="F"):
    """F = [ sum a_i u_i^2 ] / [ sum b_j v_j^2 ] with the note on the
    denominator's zeros."""
    return (f"{target_name} = [ {squares_text(quot.num)} ]\n"
            f"    / [ {squares_text(quot.den, ' + ')} ]\n{QUOTIENT_NOTE}")


def format_conditional_quotient(quot, gens, target_name="F", problem=None):
    """F = [ S ] / [ M ] with hypothesis factors, plus the density and
    continuity argument with the interior point (given the problem: the
    argument for equalities, != conditions, a denominator of F and concave
    quadratic conditions too)."""
    point = ", ".join(_s(v) for v in quot.witness)
    names = ", ".join(_s(g) for g in gens)
    head = (f"{target_name} = [ {squares_text(quot.num)} ]\n"
            f"    / [ {squares_text(quot.den, ' + ')} ]\n")
    from .conditional_quotient import plain_linear_problem, target_fraction
    if problem is None or plain_linear_problem(problem):
        return head + (
            "    (Các thừa số không bình phương là điều kiện đề bài, ≥ 0 trên "
            "miền. Mọi điều kiện tuyến tính và cùng dương tại "
            f"({names}) = ({point}), nên miền lồi có phần trong; mẫu ≥ 0, "
            "khác đa thức 0, nên > 0 trên một tập trù mật của miền; ở đó "
            f"{target_name} ≥ 0, và {target_name} ≥ 0 trên cả miền theo "
            "tính liên tục.)")
    from .conditional_domain import is_affine
    if problem.ineqs:
        kind = "tuyến tính" if all(is_affine(i.poly, gens)
                                   for i in problem.ineqs) else \
            "tuyến tính hoặc bậc hai lõm (−Hessian nửa xác định dương)"
        where = f"Mọi điều kiện {kind} và cùng dương tại ({names}) = ({point})"
    else:
        where = f"Không có điều kiện bất đẳng thức; lấy ({names}) = ({point})"
    space = ""
    if problem.eqs:
        eqs = ", ".join(f"{_s(e)} = 0" for e in problem.eqs)
        where += f", điểm này thỏa các đẳng thức {eqs}"
        space = " trong không gian các đẳng thức"
    holes = ""
    frac = target_fraction(problem)
    if problem.neqs or (frac is not None and not frac[1].is_number):
        holes = (f" ({target_name} liên tục tại mọi điểm nó xác định; điều "
                 "kiện ≠ chỉ bỏ bớt điểm khỏi miền)")
    identity = " (đẳng thức mẫu·F = tử đúng trên các đẳng thức)" \
        if problem.eqs else ""
    return head + (
        "    (Các thừa số không bình phương là điều kiện đề bài, ≥ 0 trên "
        f"miền. {where}, nên miền lồi có phần trong{space}; mẫu ≥ 0, khác "
        f"đa thức 0{space}, nên > 0 trên một tập trù mật của miền; ở đó "
        f"{target_name} ≥ 0{identity}, và {target_name} ≥ 0 trên cả miền "
        f"theo tính liên tục{holes}.)")


def quotient_equality_condition(quot):
    """Where M != 0: equality iff every numerator square vanishes (or, for a
    conditional square, one of its hypothesis factors)."""
    from .certificate import Certificate, sum_of_terms
    den = sum_of_terms(Certificate(_square_terms(quot.den)))
    return equality_condition(Certificate(_square_terms(quot.num), den=den))


def equality_condition(cert):
    """Equality iff, for each term with lambda > 0, W = 0 or q = 0."""
    clauses, names = [], _names(cert)
    for t in cert.terms:
        alts = [f"{names.get(sp.expand(o)) or _s(o)} = 0"
                for _, o, _ in t.weights]
        if not t.q.is_number:
            alts += [f"{_s(f)} = 0" for f, _ in sp.factor_list(t.q)[1]]
        if not alts:
            return "không bao giờ xảy ra (có hạng hằng dương)"
        clauses.append(alts[0] if len(alts) == 1
                       else "(" + " hoặc ".join(dict.fromkeys(alts)) + ")")
    if not clauses:
        return "mọi điểm thuộc miền (biểu thức đồng nhất 0)"
    where = "các điều kiện đề bài" if cert.den.is_number else \
        f"các điều kiện đề bài và mẫu {_s(cert.den)} ≠ 0"
    return " và ".join(dict.fromkeys(clauses)) + f"  (cùng {where})"
