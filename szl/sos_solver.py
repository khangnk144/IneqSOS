"""Orchestration of the SUI pipeline (spec section 03):
counterexample search -> tier 0 (factor) -> tiers of column generation + LP
-> independent verification."""

import sympy as sp

from . import sparse_poly as sp_
from . import ordinary_incumbent, time_budget
from .certificate import (Certificate, attach_slice_multiplier,
                          fold_paired_weights, verify)
from .column_generator import (Column, ColumnGenerator, column_cost,
                               column_squares)
from .factor_candidates import structure_atoms
from .factor_stage import factor_terms
from .lp_feasibility import build_system, solve_feasibility
from .lp_solution_terms import solution_terms
from .merge_same_weight_squares import merge_same_weight
from .nice_solution import is_nice
from .presentation_polish import polish_certificate
from .term_count_reduction import reduce_term_count
from .numeric_equality_points import (close_under, complete_permutations,
                                      numeric_zeros)
from .preprocess import prepare
from . import sdp_gram
from .sdp_gram import sdp_columns
from .separator_pricing import price_and_resolve
from .symmetry import find_group, orbit_columns, representative_rows
from .solve_result import Result, check_counterexample  # noqa: F401
from .zero_search import find_zero_points

TIERS = [
    dict(H=1, s=3, wf=1, pf=2, cap=1500, gen_budget=4000),
    dict(H=2, s=4, wf=2, pf=2, cap=3000, gen_budget=15000),
    dict(H=2, s=6, wf=3, pf=3, cap=6000, gen_budget=40000),
    dict(H=3, s=4, wf=4, pf=4, cap=9000, gen_budget=80000),
]


class Search:
    def __init__(self, problem, log, nice=False):
        self.problem, self.gens, self.log = problem, problem.gens, log
        self.nice = nice

    def lp_terms(self, P, form, max_tier, use_eqs=True, extra=(), sdp=True):
        """(terms, {eq_index: R}, M_extra): P + M_extra*P0 == sum terms +
        sum R*h; extra = [(m, -m*P0)] columns build M_extra = sum mu*m."""
        if time_budget.expired():          # zero search alone takes seconds
            self.log("  hết thời gian cho phép")
            return None
        try:
            Ps = sp_.from_sympy(P, self.gens)
            extra = [(sp_.from_sympy(m, self.gens), sp_.from_sympy(c, self.gens))
                     for m, c in extra]
            ws = [sp_.from_sympy(g, self.gens) for g, _ in form.weights]
            hs = [sp_.from_sympy(h, self.gens) for h in form.mult_eqs] \
                if use_eqs else []
        except ValueError:
            self.log("  bỏ qua LP: hệ số không hữu tỉ")
            return None
        homog = sp_.is_homogeneous(Ps) and not hs and \
            all(sp_.is_homogeneous(w) for w in ws)
        eqs_expr = list(form.mult_eqs) if use_eqs else []
        zeros, neg = find_zero_points(self.gens, Ps, ws, eqs_expr, homog)
        if neg is not None:
            self.log(f"  không thể có chứng chỉ ở dạng này: P < 0 tại {neg}")
            return None
        group = find_group(len(self.gens), Ps, ws, hs)
        approx = close_under(numeric_zeros(self.gens, Ps, ws, eqs_expr, homog,
                                           zeros), group, homog)
        # without a symmetry group the minimiser may miss conjugate zeros
        # that are permutations of found ones; the kernel needs them all
        approx = complete_permutations(self.gens, Ps, ws, eqs_expr, homog,
                                       zeros, approx, group)
        self.log(f"  điểm dấu bằng: {len(zeros)} hữu tỉ, {len(approx)} vô tỉ"
                 " (tối ưu số)")
        keep = representative_rows(group) if group else None
        if group:
            self.log(f"  đối xứng: nhóm cấp {len(group)} (gộp cột theo quỹ đạo)")
        gen = ColumnGenerator(self.gens, Ps, ws, hs, homog, zeros,
                              self._structure(), approx,
                              self.problem.lemma_count, group)
        gen.add_equality_columns()
        for m, poly in extra:
            gen.add_column(Column(poly, 'mult', q=m, rank=(0,)))
        for t, tier in enumerate(TIERS[:max_tier]):
            if time_budget.expired():
                self.log("  hết thời gian cho phép")
                return None
            gen.add_tier(**tier)
            if time_budget.expired():      # the tier may be cut short
                self.log("  hết thời gian cho phép")
                return None
            cols = gen.ordered()
            if group:
                cols = orbit_columns(cols, group, ws, hs)
            A, b, nrows = build_system(Ps, cols, keep)
            self.log(f"  tier {t + 1}: {len(cols)} cột x {nrows} hàng")
            lam = solve_feasibility(A, b, nrows, [column_cost(c) for c in cols],
                                    [column_squares(c) for c in cols], self.nice)
            if lam is not None:
                return self._terms(cols, lam, form, hs)
        # new roots from the LP dual: tried before the SDP only when there is
        # no SDP; with one they rarely add a proof and would cost seconds first
        price, first = sdp and max_tier, sdp_gram.cp is None
        found = price and first and self._price(gen, Ps)
        if not found and sdp and not time_budget.expired():
            found = sdp_columns(gen, Ps, hs, extra, self.log, self.nice)
        if not found and price and not first:
            found = self._price(gen, Ps)
        return self._terms(*found, form, hs) if found else None

    def _price(self, gen, Ps):
        if time_budget.expired():
            return None
        got = price_and_resolve(gen, Ps, gen.ordered(), self.log, self.nice)
        return (got.columns, got.lam) if got.status == 'FEASIBLE' else None

    def _structure(self):
        out = []
        for a in structure_atoms(self.problem.target, self.gens):
            try:
                out.append(sp_.from_sympy(a, self.gens))
            except ValueError:           # irrational coefficients: skip
                pass
        return out

    def _terms(self, cols, lam, form, hs):
        return solution_terms(self.problem, self.gens, cols, lam, form)

    def prove_factor(self, form):
        def run(f):
            found = self.lp_terms(f, form, 3, use_eqs=False, sdp=False)
            return found[0] if found else None
        return run


def solve_core(problem, max_tier=len(TIERS), log=print, multiplier=None,
               nice=False):
    """Search without case split.  multiplier = (B, [m_i]) searches
    M = B + sum mu_i m_i (mu_i >= 0, found by the same LP) with M*F = SOS;
    the caller guarantees B > 0 and m_i >= 0 on the domain."""
    prep = prepare(problem)
    log(f"P = {sp.sstr(prep.P)}" + ("" if prep.den == 1 else
                                     f" ; mẫu dương = {sp.sstr(prep.den)}"))
    search = Search(problem, log, nice)
    origs = [i.poly for i in problem.ineqs]
    B, ms = multiplier if multiplier else (sp.Integer(1), [])
    for form in prep.formulations:
        if time_budget.expired():
            log("  hết thời gian cho phép")
            break
        log(f"Dạng: {form.name}")
        weights = [(g, origs[i], t) for i, (g, t) in enumerate(form.weights)]
        terms = None if multiplier else factor_terms(
            form.P, problem.gens, weights, search.prove_factor(form))
        if terms is not None and nice and not is_nice(
                Certificate(terms), problem.gens):
            terms = None              # e.g. sqrt coefficients: try the LP
        eq_parts, M = [], form.scale * B
        if terms is None:
            extra = [(m, sp.expand(-m * form.P)) for m in ms]
            found = search.lp_terms(sp.expand(B * form.P), form, max_tier,
                                    extra=extra)
            if found is None:
                continue
            terms, R, mextra = found
            M = form.scale * (B + mextra)
            eq_parts = [(form.mult_eqs[k], sp.expand(r)) for k, r in R.items()]
        else:
            log("  tier 0 (factor) thành công")
        P_total = sp.expand(M * prep.P)
        if form.slice_eq is not None:   # print the hypotheses themselves; the
            for t in terms:             # difference goes into the h-multiple
                t.weights = [(o, o, x) for _, o, x in t.weights]
        merged = merge_same_weight(terms, problem.gens)
        if not nice or is_nice(Certificate(merged), problem.gens):
            terms = merged            # merging may turn 1/2 into 27/24353
        cert = fold_paired_weights(Certificate(
            terms, eq_parts, sp.factor(prep.den * M), form.name))
        if form.slice_eq is not None and not attach_slice_multiplier(
                cert, P_total, form.slice_eq, problem.gens):
            log("  phần dư không chia hết cho ràng buộc đồng bậc hóa")
            continue
        ok, msg = verify(cert, problem)
        cert = polish_certificate(reduce_term_count(cert, problem, nice),
                                  problem, nice) if ok else cert
        if ok and nice and not is_nice(cert, problem.gens):
            log("  chứng chỉ đúng nhưng hệ số không đẹp: bỏ qua (chế độ đẹp)")
            ordinary_incumbent.offer(cert, problem)
            continue
        if ok:
            return Result("PROVED", certificate=cert, message=msg)
        log(f"  bộ kiểm từ chối: {msg}")
    what = "biểu diễn đẹp" if nice else "chứng chỉ"
    return Result("UNKNOWN", message=f"Không tìm được {what} trong ngân sách "
                  "(không có nghĩa là bất đẳng thức sai).")
