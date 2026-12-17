"""Strategy step: retry with proved lemmas (Schur, ...) as extra hypotheses,
so certificates like 27abc*[10*Schur + ...] become reachable."""
import sympy as sp

from . import search_options
from .certificate import verify
from .lemma_library import schur_lemmas, with_lemmas
from .sos_solver import Result, solve_core


def try_lemmas(problem, max_tier, log, nice, try_multipliers):
    if not search_options.lemmas:        # the user did not ask for Schur
        return None
    def prove(sub):                      # lemma proofs: quiet, any numbers
        quiet = lambda *a: None
        res = solve_core(sub, max_tier, quiet)
        if res.status != "PROVED":
            res = try_multipliers(sub, max_tier, quiet)
        return res.certificate if res and res.status == "PROVED" else None

    lemmas = schur_lemmas(problem, prove)
    if not lemmas:
        return None
    log("Thử thêm bổ đề đã chứng minh: " + "; ".join(L.name for L in lemmas))
    res = solve_core(with_lemmas(problem, lemmas), max_tier, log, nice=nice)
    if res.status != "PROVED":
        return None
    cert = res.certificate
    used = {sp.expand(o) for t in cert.terms for _, o, _ in t.weights}
    cert.lemmas = [L for L in lemmas if sp.expand(L.poly) in used]
    ok, msg = verify(cert, problem)      # lemma proofs re-checked in here
    if not ok:
        log(f"  bộ kiểm từ chối: {msg}")
        return None
    return Result("PROVED", certificate=cert, message=msg)
