"""One problem, one process: mirrors sui-sos.py's call to strategies.solve
(no export to ket-qua/).  Usage: solve_worker.py <repo> <normal|nice> <time_limit> <problem.json>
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


def main():
    repo, mode, limit, path = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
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
                    lemmas=False, symmetric=False)
        out["status"] = res.status
        certs = ([res.certificate] if res.certificate is not None else []) + \
            [c for _, c in res.branches]
        if res.status == "PROVED":
            out["terms"] = sum(len(c.terms) for c in certs)
            out["height"] = max((_height(c, problem.gens) for c in certs), default=0)
            if res.certificate is not None:
                out["verified"] = bool(verify(res.certificate, problem)[0])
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
