"""Nice search ended UNKNOWN: still show a verified ordinary proof if one
exists.  The ordinary proof only rides along in Result.ordinary and is never
called nice -- unless it passes the same is_nice check the nice search uses,
in which case it IS a nice proof and the result becomes PROVED."""
from . import ordinary_incumbent, time_budget
from .nice_solution import is_nice
from .solve_result import Result, proof_kind

ORDINARY_SECONDS = 60       # cap of the extra ordinary search
MIN_SEARCH_SECONDS = 1      # less time left than this: no new search


def add_ordinary_proof(res, search_ordinary, gens, log):
    """Use a verified ordinary proof for an UNKNOWN nice result: first the
    one the nice search already saw and discarded (no extra cost), else a
    fresh ordinary search via search_ordinary(limit) in the time left of the
    user's limit (the nice search's deadline; up to ORDINARY_SECONDS, or
    ORDINARY_SECONDS when there is no limit).  The caller guarantees
    res.status == "UNKNOWN"; a DISPROVED or PROVED outcome never gets here."""
    kept = ordinary_incumbent.take()
    if kept is not None:
        log("Có chứng chỉ thường đã kiểm chứng từ lúc tìm đẹp")
        found = Result("PROVED", certificate=kept[0], message=kept[1])
    else:
        found = _search_in_time_left(search_ordinary, log)
    if found is None or found.status != "PROVED":
        return
    if _proof_is_nice(found, gens):
        log("Lời giải thường có hệ số đẹp: nhận làm lời giải đẹp")
        res.status, res.certificate = "PROVED", found.certificate
        res.branches, res.message = found.branches, found.message
        res.proof = found.proof
    else:
        res.ordinary = found


def _proof_is_nice(found, gens):
    """The nice test on every certificate of the proof, whatever its kind."""
    kind = proof_kind(found)
    if kind == "artin_quotient":
        from .artin_certificate import quotient_is_nice
        return quotient_is_nice(found.proof, gens)
    if kind == "conditional_quotient":
        from .conditional_quotient import conditional_quotient_is_nice
        return conditional_quotient_is_nice(found.proof, gens)
    if kind == "sign_split":
        certs = [found.proof.plus, found.proof.minus]
    else:
        certs = ([found.certificate] if found.certificate is not None
                 else []) + [c for _, c in found.branches]
    return bool(certs) and all(is_nice(c, gens) for c in certs)


def _search_in_time_left(search_ordinary, log):
    """The extra search counts inside the user's limit; best effort: any
    error leaves the UNKNOWN result as it is."""
    left = time_budget.remaining()
    limit = ORDINARY_SECONDS if left is None else min(ORDINARY_SECONDS, left)
    if limit < MIN_SEARCH_SECONDS:
        log("Hết thời gian: không tìm thêm lời giải thường")
        return None
    log(f"Chưa có lời giải đẹp: thử tìm lời giải thường "
        f"(trong thời gian còn lại, tối đa {limit:.1f}s)")
    outer = time_budget.snapshot()
    try:
        return search_ordinary(limit)       # starts its own budget
    except Exception as exc:                # noqa: BLE001 - best effort
        log(f"bỏ qua tìm lời giải thường: {type(exc).__name__}: {exc}")
        return None
    finally:
        time_budget.restore(outer)
