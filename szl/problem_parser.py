"""Parse variables, conditions and the target expression into a Problem."""
import re
from dataclasses import dataclass, field

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor, implicit_multiplication, parse_expr, rationalize,
    standard_transformations,
)

_TRANSFORMS = standard_transformations + (
    implicit_multiplication, convert_xor, rationalize)
_OPS = r"(>=|<=|==|!=|=>|=<|>|<|=)"


@dataclass
class Inequality:
    poly: sp.Expr          # condition is poly >= 0 (or > 0 when strict)
    strict: bool
    text: str


@dataclass
class Problem:
    gens: list
    target: sp.Expr                                  # prove target >= 0
    ineqs: list = field(default_factory=list)        # list[Inequality]
    eqs: list = field(default_factory=list)          # list[sp.Expr], == 0
    neqs: list = field(default_factory=list)         # list[sp.Expr], != 0
    target_text: str = ""
    lemma_count: int = 0       # the last ineqs are proved lemmas (Schur...)


def parse_vars(text):
    names = [t for t in re.split(r"[\s,;]+", text.strip()) if t]
    if not names:
        raise ValueError("Cần ít nhất một biến.")
    for n in names:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", n):
            raise ValueError(f"Tên biến không hợp lệ: {n}")
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f"Biến bị lặp: {', '.join(dup)}")
    return [sp.Symbol(n, real=True) for n in names]


_NOT_REAL = (sp.I, sp.oo, -sp.oo, sp.zoo, sp.nan)


def _domain_check(raw):
    """Inspect the unevaluated parse: reject radicals/functions of variables
    (evaluation could silently change the domain, e.g. sqrt(x)^2 -> x) and
    return the numerators of every denominator, which must be != 0."""
    nonzero = []
    for node in sp.preorder_traversal(raw):
        if isinstance(node, sp.Function) and node.free_symbols:
            raise ValueError(f"Chỉ hỗ trợ đa thức/phân thức, gặp hàm: {node}")
        if isinstance(node, sp.Pow) and node.base.free_symbols:
            if not node.exp.is_Integer:
                raise ValueError("Chỉ hỗ trợ lũy thừa nguyên của biến "
                                 f"(căn nằm ngoài phạm vi): {node}")
            if node.exp < 0:
                num = sp.fraction(sp.together(node.base))[0]
                if num.free_symbols:
                    nonzero.append(sp.expand(num))
    return nonzero


def _expr(text, gens):
    """Parse one expression; returns (expr, expressions that must be != 0)."""
    local = {g.name: g for g in gens}
    try:
        raw = parse_expr(text.strip(), local_dict=local,
                         transformations=_TRANSFORMS, evaluate=False)
        e = parse_expr(text.strip(), local_dict=local,
                       transformations=_TRANSFORMS, evaluate=True)
    except Exception as exc:  # sympy raises many exception types
        raise ValueError(f"Không đọc được biểu thức '{text}': {exc}") from exc
    extra = (e.free_symbols | raw.free_symbols) - set(gens)
    if extra:
        names = ", ".join(sorted(s.name for s in extra))
        raise ValueError(f"Ký hiệu chưa khai báo là biến: {names}")
    if e.has(*_NOT_REAL):
        raise ValueError(f"Biểu thức phải có hệ số thực hữu hạn: '{text}'")
    return e, _domain_check(raw)


def _relation(lhs, op, rhs, text, problem):
    if not sp.together(lhs - rhs).is_polynomial(*problem.gens):
        raise ValueError(f"Điều kiện phải là đa thức (hãy quy đồng): '{text}'")
    if op in (">=", "=>"):
        problem.ineqs.append(Inequality(sp.expand(lhs - rhs), False, text))
    elif op in ("<=", "=<"):
        problem.ineqs.append(Inequality(sp.expand(rhs - lhs), False, text))
    elif op == ">":
        problem.ineqs.append(Inequality(sp.expand(lhs - rhs), True, text))
    elif op == "<":
        problem.ineqs.append(Inequality(sp.expand(rhs - lhs), True, text))
    elif op in ("==", "="):
        problem.eqs.append(sp.expand(lhs - rhs))
    elif op == "!=":
        problem.neqs.append(sp.expand(lhs - rhs))


def parse_conditions(text, gens, problem):
    """Conditions separated by ',' or ';'. Chains like 0<=a<=1 are allowed."""
    for raw in re.split(r"[;,\n]+", text or ""):
        cond = raw.strip()
        if not cond:
            continue
        parts = re.split(_OPS, cond)
        if len(parts) < 3:
            raise ValueError(f"Điều kiện thiếu dấu so sánh: '{cond}'")
        parsed = [_expr(p, gens) for p in parts[0::2]]
        exprs = [e for e, _ in parsed]
        for _, nonzero in parsed:
            problem.neqs.extend(nonzero)
        for i, op in enumerate(parts[1::2]):
            _relation(exprs[i], op, exprs[i + 1], cond, problem)


def parse_target(text, gens):
    """'F' means F >= 0; 'L >= R' or 'L <= R' are also accepted.
    Returns (F, expressions that must be != 0 for F to be defined)."""
    parts = re.split(_OPS, text)
    if len(parts) == 1:
        return _expr(text, gens)
    if len(parts) != 3:
        raise ValueError("Biểu thức cần chứng minh chỉ được có một dấu so sánh.")
    op = parts[1]
    if op in (">", "<"):
        raise ValueError("Chưa hỗ trợ mệnh đề chặt (> hoặc <): hãy nhập >= / <=; "
                         "chương trình in điều kiện dấu bằng để bạn loại trừ.")
    (lhs, n1), (rhs, n2) = _expr(parts[0], gens), _expr(parts[2], gens)
    if op in (">=", "=>"):
        return lhs - rhs, n1 + n2
    if op in ("<=", "=<"):
        return rhs - lhs, n1 + n2
    raise ValueError(f"Dấu '{op}' không dùng được cho mệnh đề cần chứng minh.")


def build_problem(vars_text, cond_text, target_text):
    gens = parse_vars(vars_text)
    target, nonzero = parse_target(target_text, gens)
    problem = Problem(gens=gens, target=target, neqs=list(nonzero),
                      target_text=target_text.strip())
    parse_conditions(cond_text, gens, problem)
    return problem
