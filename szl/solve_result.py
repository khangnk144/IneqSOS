"""Search outcome record, and the counterexample check that ends a search."""
from dataclasses import dataclass, field

import sympy as sp

from .certificate import Certificate
from .zero_search import find_counterexample


@dataclass
class Result:
    status: str                       # PROVED / DISPROVED / UNKNOWN
    certificate: Certificate = None
    counterexample: tuple = None
    branches: list = field(default_factory=list)   # [(order label, cert)]
    message: str = ""
    log: list = field(default_factory=list)
    ordinary: "Result" = None         # nice UNKNOWN: verified ugly proof


def check_counterexample(problem, prep, log):
    try:
        cex = find_counterexample(problem, prep)
    except ValueError:
        log("bỏ qua tìm phản ví dụ: biểu thức có hệ số không hữu tỉ")
        return None
    if cex is None:
        return None
    pt = ", ".join(f"{g}={sp.Rational(v.numerator, v.denominator)}"
                   for g, v in zip(problem.gens, cex))
    return Result("DISPROVED", counterexample=cex,
                  message=f"Phản ví dụ: {pt} cho giá trị âm.")
