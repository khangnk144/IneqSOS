"""One problem, one process: mirrors sui-sos.py's call to strategies.solve
(no export to ket-qua/).  Usage:
  solve_worker.py <repo> <normal|nice> <time_limit> <problem.json> [split,artin,shorter]
The optional last argument turns those opt-in routes on (default: all off).
Prints a single line  @@RESULT@@ {json}  on stdout."""
import json
import re
import sys
import time

MARK = "@@RESULT@@"


def _height(cert, gens):
    """Largest integer printed in the certificate text (coefficients, denominators)."""
    from szl.certificate import format_certificate
    ints = [int(s) for s in re.findall(r"\d+", format_certificate(cert, gens=None))]
    return max(ints, default=0)


def _kind(res):
    """The proof kind; "legacy" for a repo older than the opt-in routes."""
    try:
        from szl.solve_result import proof_kind
    except ImportError:
        return "legacy"
    return proof_kind(res)


def _quotient_height(quot, gens):
    """Largest numerator or denominator among the quotient's weights and the
    coefficients of its squared polynomials."""
    import sympy as sp
    nums = []
    for s in list(quot.num) + list(quot.den):
        nums.append(sp.Rational(s.coef))
        nums += [sp.Rational(c) for c in sp.Poly(s.root, *gens).coeffs()]
    return max((max(abs(c.p), c.q) for c in nums), default=0)


def _replay(res, problem, verify):
    """terms, height and an independent replay of the whole proof by kind:
    legacy as before (the top-level certificate), a sign split through both
    case problems, a quotient through the global or the conditional
    quotient check."""
    kind = _kind(res)
    if kind == "artin_quotient":
        from szl.artin_certificate import verify_global_quotient
        return {"terms": len(res.proof.num) + len(res.proof.den),
                "height": _quotient_height(res.proof, problem.gens),
                "verified": bool(verify_global_quotient(res.proof, problem)[0])}
    if kind == "conditional_quotient":
        from szl.conditional_quotient import verify_conditional_quotient
        return {"terms": len(res.proof.num) + len(res.proof.den),
                "height": _quotient_height(res.proof, problem.gens),
                "verified": bool(verify_conditional_quotient(res.proof,
                                                             problem)[0])}
    if kind == "sign_split":
        from szl.disjunctive_certificate import verify_sign_split
        certs = [res.proof.plus, res.proof.minus]
        verified = bool(verify_sign_split(res.proof, problem)[0])
    else:
        certs = ([res.certificate] if res.certificate is not None else []) + \
            [c for _, c in res.branches]
        verified = bool(verify(res.certificate, problem)[0]) \
            if res.certificate is not None else None
    return {"terms": sum(len(c.terms) for c in certs),
            "height": max((_height(c, problem.gens) for c in certs), default=0),
            "verified": verified}


def main():
    repo, mode, limit, path = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
    flags = {f for f in sys.argv[5].split(",") if f} if len(sys.argv) > 5 \
        else set()
    sys.path.insert(0, repo)
    with open(path, encoding="utf-8") as f:
        prob = json.load(f)
    out = {"status": "ERROR", "terms": None, "height": None, "verified": None, "message": ""}
    t0 = time.time()
    try:
        from szl.certificate import verify
        from szl.problem_parser import build_problem
        from szl.sos_solver import TIERS
        from szl.strategies import solve
        problem = build_problem(prob["vars"], prob["cond"], prob["expr"])
        t0 = time.time()
        res = solve(problem, max_tier=len(TIERS), log=lambda *_: None,
                    nice=(mode == "nice"), time_limit=limit or None,
                    lemmas=False, symmetric=False,
                    **{flag: True for flag in flags})   # older repos: none
        out["status"] = res.status
        if res.status == "PROVED":
            out["kind"] = _kind(res)
            out.update(_replay(res, problem, verify))
        out["message"] = (res.message or "")[:160]
    except OverflowError:
        out["status"] = "UNKNOWN"
        out["message"] = "OverflowError"
    except Exception as exc:                      # unsupported input or a crash
        out["message"] = f"{type(exc).__name__}: {exc}"[:200]
    out["solver_time"] = round(time.time() - t0, 3)
    print(MARK, json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
