"""Adaptive pricing: when the exact LP over the column dictionary has no
solution, its checked Farkas separator y (A^T y >= 0, b.y < 0) says which
NEW columns could help -- exactly those with negative price y . column.

Each round solves a restricted master exactly over the FULL coefficient
rows (no symmetry-reduced rows: a reduced-row separator does not price
full-row columns), prices the rest of the dictionary, asks
separator_root_proposals for new roots per weight block, adds the few
most negative ones and re-solves.  The separator only ever proposes
columns: it is never evidence that the inequality is false.  Rows a new
column brings in carry y = 0, which keeps y a valid separator for the old
columns; the rebuilt master then decides on all rows.

Statuses: FEASIBLE (columns, lam: exact solution of the master),
NO_NEGATIVE_COLUMN (no dictionary column and no root of any declared block
prices negatively: every block's H is exactly PSD), CUTOFF (a cap -- rounds,
time, pivots, work, rows, block size -- stopped the search) and SKIPPED.
"""
import time
from dataclasses import dataclass

from . import separator_root_proposals as srp
from . import sparse_poly as sp_
from . import time_budget
from .column_generator import Column, column_cost, column_squares
from .float_support import RESIDUAL_SECONDS, residual_support
from .lp_feasibility import (build_system, exact_status, solve_feasibility,
                             system_rows)
from .nice_solution import NICE_SECONDS
from .separator_dictionary_prices import Leftovers

ROUNDS, PER_BLOCK, NEW_PER_ROUND, ADD_DICT, WF = 2, 4, 24, 30, 3
# restricted master: every eq/multiplier column (at most MAX_FIXED) plus
# MASTER_COLS squares; cold exact phase I grows fast with its width
MASTER_COLS, MAX_FIXED, MAX_ROWS, MAX_PIVOTS = 120, 240, 300, 4000
# pricing runs after failed LPs (without cvxpy even before the SDP step),
# so one call only gets time_budget.pricing_cap(); all calls of a solve
# share time_budget's pricing allowance
WORK, MIN_BLOCK_WORK = 3_000_000, 200_000


@dataclass
class PricingResult:
    status: str
    columns: list = None
    lam: dict = None
    reason: str = ""
    added: int = 0            # new roots added over all rounds
    rounds: int = 0           # re-solves done after the first solve
    levels: tuple = ()        # widest short-support level reached per round


def price_and_resolve(gen, P, dictionary, log=print, nice=False, rounds=None):
    cap = time_budget.pricing_cap()
    if cap < time_budget.MIN_SECONDS:
        return _done(log, PricingResult("SKIPPED", reason="hết thời gian"))
    begin = time.monotonic()
    end = begin + cap
    try:
        return _price(gen, P, dictionary, log, nice,
                      ROUNDS if rounds is None else rounds, end,
                      lambda: time.monotonic() > end)
    finally:            # what this call really used, its polish included
        time_budget.charge_pricing(time.monotonic() - begin)


def _price(gen, P, dictionary, log, nice, rounds, end, stop):
    fixed = [c for c in dictionary if c.kind != 'sq']   # eq / multiplier
    if len(fixed) > MAX_FIXED or gen.n == 0:
        return _done(log, PricingResult("SKIPPED", reason="hệ quá lớn"))
    if stop():
        return _done(log, PricingResult("CUTOFF", reason="thời gian"))
    squares = _seed_order(P, fixed, [c for c in dictionary if c.kind == 'sq'],
                          end - time.monotonic())
    master = fixed + squares[:MASTER_COLS]
    rest = Leftovers(squares[MASTER_COLS:])
    known = set(gen.seen)     # dedup keys of every column the generator made
    res = PricingResult("CUTOFF")
    while True:
        rows = system_rows(P, master)
        if len(rows) > MAX_ROWS:
            res.reason = f"{len(rows)} hàng"
            return _done(log, res)
        A, b, nrows = build_system(P, master)
        status, out = exact_status(A, b, nrows, MAX_PIVOTS, stop)
        if status == "FEASIBLE":
            return _done(log, _finish(res, master, A, b, nrows, out, nice,
                                      end))
        if status != "INFEASIBLE":
            res.reason = "pivot/thời gian"
            return _done(log, res)
        if res.rounds >= rounds:
            res.reason = "số vòng"
            return _done(log, res)
        y = {rows[i]: v for i, v in out.items()}
        if any(srp.price(c.poly, y) for c in master if c.kind == 'eq'):
            res.status, res.reason = "SKIPPED", "cột đẳng thức có giá khác 0"
            return _done(log, res)        # signed pairs must price to zero
        entering = rest.take_negative(y, ADD_DICT)
        new, exact, level = _new_roots(gen, y, known, stop)
        res.levels += (level,)
        if not entering and not new:     # absence needs every price exact
            if exact and rest.all_nonnegative(y):
                res.status, res.reason = "NO_NEGATIVE_COLUMN", ""
            else:
                res.reason = "giới hạn tìm kiếm"
            return _done(log, res)
        master = master + entering + new
        known.update(sp_.normal_key(c.poly, False) for c in new)
        res.added += len(new)
        res.rounds += 1
        log(f"  định giá đối ngẫu: vòng {res.rounds}, +{len(new)} căn mới, "
            f"+{len(entering)} cột từ điển")


def _seed_order(P, fixed, squares, seconds):
    """Squares of a float least-residual combination first (a proposal:
    the exact restricted master decides), then the usual rank order.  The
    float LP gets at most `seconds`, what is left of the pricing call."""
    if len(squares) <= MASTER_COLS:
        return squares
    A, b, nrows = build_system(P, fixed + squares)
    first = [j - len(fixed) for j in residual_support(
        A, b, nrows, time_limit=min(RESIDUAL_SECONDS, seconds)) or ()
        if j >= len(fixed)]
    chosen = set(first)
    return [squares[j] for j in first] + \
        [c for j, c in enumerate(squares) if j not in chosen]


def _new_roots(gen, y, known, stop):
    """(columns, exact, level): up to PER_BLOCK new negative-price columns
    per weight block, most negative normalised price first, at most
    NEW_PER_ROUND in all; exact is True only when every block's H is
    exactly PSD (then no root can enter)."""
    per_block, exact, level = [], True, None
    blocks = gen._weights(WF)
    share = max(WORK // max(len(blocks), 1), MIN_BLOCK_WORK)
    for ids, W in blocks:
        if stop():
            return _spread(per_block), False, level
        basis = srp.block_basis(gen, W)
        if basis is None or len(basis[1]) > srp.MAX_BLOCK:
            exact = False                 # this block was not searched
            continue
        if not basis[1]:
            continue                      # only q = 0 is allowed here
        found, psd, lv = srp.block_columns(ids, W, *basis, y, PER_BLOCK,
                                           known, [share], stop)
        if lv and (level is None or lv > level):
            level = lv
        exact = exact and psd
        found.sort(key=lambda t: t[0])
        per_block.append([Column(poly, 'sq', ids, q, rank=(
            1, len(q), max(abs(c) for c in q.values()), len(ids),
            sp_.degree(q))) for _, poly, q in found])
    return _spread(per_block), exact, level


def _spread(per_block):
    """Best root of every block first, then second-best, ...: a wide
    master grows cold exact phase I fast, so the round total is capped."""
    out = [c for i in range(PER_BLOCK) for cols in per_block
           for c in cols[i:i + 1]]
    return out[:NEW_PER_ROUND]


def _finish(res, master, A, b, nrows, lam, nice, end):
    """Prefer the usual objectives (fewest squares, simplest numbers) on
    the master that is now known to be feasible.  Past the pricing clock
    an ordinary search keeps the exact solution it has; nice mode needs
    the search for small numbers, in what is left of the clock."""
    left = end - time.monotonic()
    if nice and left < time_budget.MIN_SECONDS:
        res.reason = "hết thời gian tìm nghiệm đẹp"
        return res
    better = None if left < 0 and not nice else solve_feasibility(
        A, b, nrows, [column_cost(c) for c in master],
        [column_squares(c) for c in master], nice, min(NICE_SECONDS, left))
    if better is None and nice:
        res.reason = "không có nghiệm đẹp"
        return res
    res.status, res.columns, res.lam = "FEASIBLE", master, better or lam
    return res


def _done(log, res):
    extra = f" ({res.reason})" if res.reason else ""
    log(f"  định giá đối ngẫu: {res.status}{extra}, {res.rounds} vòng, "
        f"{res.added} căn mới")
    return res
