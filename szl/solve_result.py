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
    proof: object = None              # SOSQuotient, ConditionalQuotient or
    # SignSplit; legacy proofs keep using certificate / branches


def proof_kind(res):
    """Kind of the proof: "legacy", "sign_split", "artin_quotient" or
    "conditional_quotient" (imports only when a new proof is present, so
    plain runs load nothing extra)."""
    if res.proof is None:
        return "legacy"
    from .artin_certificate import SOSQuotient
    from .conditional_quotient import ConditionalQuotient
    from .disjunctive_certificate import SignSplit
    if isinstance(res.proof, SignSplit):
        return "sign_split"
    if isinstance(res.proof, SOSQuotient):
        return "artin_quotient"
    if isinstance(res.proof, ConditionalQuotient):
        return "conditional_quotient"
    raise TypeError(f"unknown proof type {type(res.proof).__name__}")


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
