# IneqSOS — exact sum-of-squares proofs for polynomial inequalities

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

IneqSOS proves inequalities of the form **F ≥ 0** under polynomial conditions
(a, b, c ≥ 0, a + b + c = 3, …) and returns an **exact, independently verified
certificate**: F is written as a sum of squares (SOS), possibly weighted by the
hypotheses and divided by a positive denominator.

All coefficients are exact. Fractions stay fractions and radicals such as
`sqrt(21)` stay symbolic. No floating-point number ever appears in a
certificate, and each certificate is re-expanded and checked in exact
arithmetic before it is reported.

The search follows the **SUI method** (SUI Zhen-lin's `lpsos`), described in the
article by Nguyễn Quốc Anh cited [below](#acknowledgements). The method is
extended with a semidefinite-programming (SDP) stage, exact rounding, symmetry
reduction and several solution-display options.

> If you find this project useful, please consider giving the repository a ⭐ —
> it helps others discover it.

---

## Example

```
$ python sui-sos.py --vars "a,b" --expr "(1-a*b)^2*(a^2+b^2-2)+(2-a-b)^2" --quiet

Kết quả: PROVED   (34.19s)
F = [ 1/13*(12*a^3*b + a^2*b - 13*a^2 + 9*a*b^3 + ... - 1)^2
    + ...
    + 545/132*(a)^2*(b)^2*(a + b - 2)^2 ]
    / (13*a^2 + 13*b^2 + 1)
```

(Output abridged; the program prints the full identity. Its console messages
are in Vietnamese.)

Every run also writes:

- **Maple code** that rebuilds the identity, ending in `simplify(F - G);`,
  which must print `0`. The expression is always written out in full, and each
  square is already factored.
- **A LaTeX block** (`$$\begin{aligned} … \end{aligned}$$`) ready to paste
  into a forum post, with Σ_cyc notation when the certificate is cyclic.
- A full, untruncated report in `ket-qua/` (`.txt`, `.mpl`, `.tex`).

---

## Features

- **Exact certificates.** Certificates are built and checked in rational
  arithmetic (`fractions.Fraction`, SymPy); floating point only guides the
  search. Each certificate is independently verified by exact expansion.
- **Conditions of any kind.**
  - Inequalities `g ≥ 0` / `g > 0` become weights `W · q²`.
  - Equalities get polynomial multipliers.
  - A linear constraint such as `a + b + c = k` makes the problem homogeneous.
  - `≠` conditions are supported.
- **Rational functions.** F = N / D is reduced to a polynomial problem when the
  sign of the denominator is known on the domain.
- **Disproofs.** An exact rational counterexample is reported when F < 0
  somewhere.
- **Equality cases.**
  - Rational equality points are found exactly.
  - Irrational equality points are found numerically. They are used only to
    prune the search, never to prove anything.
  - Full sets of algebraic conjugates are turned into rational linear
    conditions. The numeric search may find only part of such a set, so
    every coordinate permutation of a found point is also tried, and kept
    when it is an equality point too.
- **Radical constants.** A constant such as `sqrt(21)` or `2^(1/3)` is turned
  into a new variable s with s > 0 and s^k = n. The certificate found is then
  mapped back.
- **Multipliers and case splits.**
  - Multipliers: the program looks for M · F = SOS with M > 0, and the LP
    chooses M.
  - Case splits: the domain is split by variable order, one branch per
    symmetry orbit.
  - Last resort: small multipliers M = 1 + Σ μᵢ mᵢ from a short pool of
    low-degree terms, limited to shapes the verifier can check.
- **New roots from the LP dual.** When the exact LP has no solution, its
  checked Farkas separator shows which new squares could help. They are added
  and the LP is solved again. This runs after the SDP stage, or before it when
  `cvxpy` is missing. The separator only proposes columns; it is never taken
  as evidence that the inequality is false.
- **SDP stage (optional, needs `cvxpy`).** When no finite list of candidate
  squares works, the program searches over all Gram matrices:
  1. A strictly feasible (interior) solution is computed with SCS.
  2. It is rounded to rationals with a shared denominator.
  3. It is projected exactly onto the linear constraints.
  4. Positive semidefiniteness is proved by an exact LDLᵀ decomposition.

  When no interior point exists, facial reduction removes the directions
  that no certificate can use, so the blocks get smaller:
  - exactly, from the linear system alone; this also runs without `cvxpy`
    and may already settle the problem;
  - numerically, when the SDP solution is singular; the SDP is then solved
    again on the smaller blocks.
- **Gram basis reduction.** Necessary conditions shrink the basis so that an
  interior point exists:
  - vanishing at the equality points;
  - the Newton polytope;
  - higher-order vanishing at "flat" equality points.
- **Symmetry.**
  - The program detects permutation symmetries and reduces the search with
    them.
  - Optionally, it looks for symmetric or cyclic certificates and prints them
    with `Σ_cyc`.
- **Nice mode.** Only small, readable coefficients are accepted.
- **Short certificates.** In every mode, squares that share the same weight
  are merged, and an exact Carathéodory step removes terms that depend
  linearly on the others, so the certificate has fewer terms.
- **Lemma library.** Optionally, Schur's inequality
  `a^t(a−b)(a−c) + b^t(b−c)(b−a) + c^t(c−a)(c−b) ≥ 0` may be used as a
  hypothesis. It is displayed in this original form.
- **Time budget.** The search stops cleanly with `UNKNOWN` instead of running
  without bound.
- **Opt-in routes (off by default).** They run only when asked for, and
  with them off nothing changes:
  - `--split`, sign split. The program proves F ≥ 0 twice, once assuming
    C ≥ 0 and once assuming C ≤ 0. Together the two cases cover every point.
    The cut C is taken from the negative terms of F, such as `x*y`. When
    none of these works on a problem without conditions, an alternating
    SDP proposes new cuts. When possible the two cases are then merged
    into one identity M · F = S, with M and S sums of squares times
    conditions. The merge is kept only if it is checked in one of two ways:
    - the domain is convex with interior points: conditions that are linear
      or concave quadratics (such as `1 - x^2 - y^2 >= 0`), linear
      equalities, `!=` conditions, a fraction F, or no condition at all.
      The checker finds a strict interior point and verifies the identity
      on the subspace of the equalities. Since M ≥ 0 and M is not the zero
      polynomial there, M > 0 on a dense set, F = S / M ≥ 0 there, and
      F ≥ 0 on the whole domain by continuity;
    - on any other domain (for example `x*y >= 0` or `x*y*z = 1`): M is
      shown > 0 on the domain (except possibly at the origin, which is
      checked directly), so the merge is an ordinary certificate with
      denominator M, checked by the usual checker.

    Otherwise the two cases are kept.
  - `--artin`, SOS quotient (Artin). For a polynomial with no conditions,
    the program looks for M · F = S, with M ≠ 0 and S explicit sums of
    squares. Since F = S / M ≥ 0 wherever M ≠ 0, F ≥ 0 everywhere by
    continuity. M is either (Σ x²)^d or found by the SDP. The SDP solution
    is turned into exact rationals.
  - `--shorter`, after a proof is found. The program tries small fixed
    multipliers such as `x`, `x + y` or `a + b + c`, and keeps a proof only
    if it has fewer terms. This adds at most 60 s.

  The new proofs are checked exactly, like every other certificate. The
  sign split, the quotient and the shorter proof each have their own
  checker.

---

## Installation

Tested with Python 3.13.

```bash
python -m venv sos-env
# Windows: sos-env\Scripts\activate      Linux/macOS: source sos-env/bin/activate
pip install -r requirements.txt
pip install cvxpy        # optional: enables the SDP stage (SCS solver)
```

Dependencies are `sympy`, `numpy` and `scipy`, plus `cvxpy` for the optional
SDP stage. Without `cvxpy` the prover still works, using only its exact LP
tiers.

---

## Usage

### Interactive (Windows)

Double-click **`run-sos-interactive.bat`**. It asks for:

- the variables;
- the conditions;
- the expression;
- nice mode;
- a time limit (Enter = default);
- whether to use Schur (Enter = no);
- whether to look for a Σ_cyc form (Enter = no);
- whether to try the sign split, the SOS quotient and the shorter proof
  (`--split`, `--artin`, `--shorter`; Enter = no).

The batch file expects the virtual environment in `sos-env/`.

### Command line

```bash
python sui-sos.py --vars "a,b,c" \
                  --cond "a>=0, b>=0, c>=0, a+b+c=3" \
                  --expr "a^3+b^3+c^3-a^2*b-b^2*c-c^2*a"
```

| Option | Meaning |
|---|---|
| `--vars` | variable names, e.g. `"a, b, c"` |
| `--cond` | conditions, comma-separated: `>=`, `>`, `<=`, `<`, `=`, `!=` |
| `--expr` | F (prove F ≥ 0) or an inequality `"L >= R"`; `^` or `**`; fractions allowed |
| `--nice` | nice mode: only small, readable coefficients (may return `UNKNOWN` more often) |
| `--time-limit S` | time limit in seconds (`0` = none; nice mode defaults to 600) |
| `--schur` | allow Schur's inequality as a lemma (variables ≥ 0) |
| `--cyc` | look for a symmetric/cyclic certificate, displayed with Σ_cyc |
| `--split` | also try a sign split C ≥ 0 / C ≤ 0 (opt-in, slower) |
| `--artin` | also try an SOS quotient M·F = S (opt-in; no conditions, needs `cvxpy`) |
| `--shorter` | after a proof, look for a shorter one with a small multiplier (opt-in, ≤ 60 s) |
| `--tier N` | maximum LP tier (1–4) |
| `--quiet` | do not print the search log |

Results are `PROVED`, `DISPROVED` (with a counterexample) or `UNKNOWN`.
`UNKNOWN` does **not** mean the inequality is false. It means no certificate
was found within the budget.

When nice mode ends `UNKNOWN`, the program still looks for an ordinary
(not nice) proof. If it finds one, it prints it after the line
"Không tìm được lời giải đẹp. Lời giải thường …" and saves it as
`ket-qua/<timestamp>-thuong.*`; the result stays `UNKNOWN`. A verified
ordinary proof already seen during the nice search is always used first, at
no extra cost. Only without one does a new ordinary search run, inside
`--time-limit`: it needs at least 1 s left and uses at most what is left,
capped at 60 s (60 s when there is no limit). If the ordinary proof happens
to have nice coefficients, the result is `PROVED`.

`--split` and `--artin` run only after every default route has failed. They
are meant for problems the default search leaves `UNKNOWN`. Delzell's form
is one: both routes prove it, and the default search does not. Each one
stops after
at most 120 s. Under a time limit, the default routes would use all of it,
so when one of these routes can run on the problem, 40 % of the limit is
kept for it: at most 120 s per route. `--artin` runs only on problems
without conditions, and on any other problem it keeps nothing. With no
limit nothing is kept back. `--shorter` only changes problems that are
already proved.

On Windows consoles, set `PYTHONIOENCODING=utf-8`, because the program's
messages are in Vietnamese.

---

## How it works

```
parse → preprocess (positive denominator, homogenise, scale)
      → counterexample search (exact rational sampling)
      → equality points (exact + numeric) → kernel bases (LLL-reduced)
      → tier 0: factorisation
      → tiers 1–4: column generation  {W·q²}  +  exact LP  A·λ = b, λ ≥ 0
      → SDP: Gram matrices → facial reduction → interior point
             → exact rounding → exact LDLᵀ
      → new roots from the LP's Farkas separator, LP solved again
      → strategies: multipliers M·F, lemmas, case split, radical variables
      → opt-in: sign split C ≥ 0 / C ≤ 0, SOS quotient M·F = S, shorter proof
      → merge squares, drop dependent terms → independent exact verification
      → text / Maple / LaTeX
```

The **SUI method** follows five steps:

1. Guess the shape of the certificate.
2. Choose the building blocks.
3. Generate candidate factors (they vanish at the equality points).
4. Combine them into columns W·q².
5. Solve the linear system A·λ = b, λ ≥ 0.

Exactness is kept everywhere. Floating-point solvers (HiGHS, SCS) only
*propose* supports or Gram matrices. Every proposal is re-solved or corrected
in rational arithmetic and then verified against the original problem, so a
numerical failure can only cost time, never soundness.

Code layout:

| Path | Contents |
|---|---|
| `sui-sos.py` | Command-line entry point. |
| `szl/` | The prover; one module per concern, each documented at the top. |
| `tests/` | `unittest` suite: unit tests and end-to-end problems. |
| `benchmarks/` | Held-out problem families, a parallel runner and a result comparison. |

---

## Tests

```bash
python -m unittest discover -s tests
```

Benchmark (63 held-out problems, each in its own process):

```bash
python benchmarks/run_benchmark.py --label NAME --time-limit 60
python benchmarks/run_benchmark.py --label NAME --flags split,artin,shorter
python benchmarks/run_benchmark.py --compare benchmarks/results/A.json benchmarks/results/B.json
```

---

## Acknowledgements

This project would not exist without the following work.

- **SUI Zhen-lin**, author of `lpsos`, the Maple program behind the SUI
  sum-of-squares method that this project re-implements and extends.
- **SUI Zhen-lin** (隋振林), *一个求线性方程组非负解的通用程序* (A general
  program for non-negative solutions of linear equations), Journal of
  Guangdong University of Education 33(3) (2013), 32–35. The `lpsolve`
  procedure, a simplified simplex method on which `lpsos` is built;
  `szl/lpsolve_heuristic.py` re-implements it.
- **LIU Bao-qian** (刘保乾), *多项式非负分拆算法的若干改进和补充* (Improved
  methods of nonnegative decomposition algorithms for polynomials), Journal
  of Shantou University (Natural Science) 28(3) (2013), 18–28. Related work:
  the `agl2012_lsos` decomposition program built on `lpsolve`.
- **Nguyễn Quốc Anh**, *Chứng minh bất đẳng thức bằng phương pháp phân tích
  bình phương với sự trợ giúp của máy vi tính* (Proving inequalities by
  sum-of-squares decomposition with the help of a computer), Tạp chí
  **Epsilon**, No. 10, August 2016, pp. 174–192. This article presents the SUI
  method, its five steps and `sosany`, and is the primary source for this
  implementation.
- **H. Peyrl and P. A. Parrilo**, *Computing sum of squares decompositions with
  rational coefficients*, Theoretical Computer Science 409 (2008).
  doi:10.1016/j.tcs.2008.09.025. This is the basis of the exact
  rounding-and-projection step after the SDP.
- **P. A. Parrilo**, *Semidefinite programming relaxations for semialgebraic
  problems*, Mathematical Programming 96 (2003), 293–320. Gram-matrix / SDP
  formulation of SOS.
- **B. Reznick**, *Extremal PSD forms with few terms*, Duke Mathematical
  Journal 45 (1978), 363–374. Newton polytope restriction of SOS supports.
- **K. Gatermann and P. A. Parrilo**, *Symmetry groups, semidefinite programs,
  and sums of squares*, Journal of Pure and Applied Algebra 192 (2004),
  95–128. Symmetry reduction of SOS programs.
- **A. K. Lenstra, H. W. Lenstra Jr. and L. Lovász**, *Factoring polynomials
  with rational coefficients*, Mathematische Annalen 261 (1982), 515–534. LLL
  reduction, used for short integer kernel bases.
- **R. G. Bland**, *New finite pivoting rules for the simplex method*,
  Mathematics of Operations Research 2 (1977). doi:10.1287/moor.2.2.103. Exact
  phase-I simplex.
- **A. A. Ahmadi, S. Dash, Y. Hua and B. Stellato**, *Disjunctive Sum of
  Squares*, arXiv:2605.28674 (2026). Sign splits and the alternating SDP
  that proposes cuts.
- **V. Magron and M. Safey El Din**, *On Exact Reznick, Hilbert-Artin and
  Putinar's Representations*, arXiv:1811.10062. Reznick denominators and
  the exact rounding of SOS quotients.
- **S. Diamond and S. Boyd**, *CVXPY: A Python-embedded modeling language for
  convex optimization*, JMLR 17 (2016). **B. O'Donoghue, E. Chu, N. Parikh and
  S. Boyd**, *Conic optimization via operator splitting and homogeneous
  self-dual embedding*, JOTA 169 (2016) (SCS).
- The **SymPy**, **NumPy** and **SciPy** (HiGHS) projects.

---

## License

IneqSOS is released under the [MIT License](LICENSE).
Copyright © 2026 khangnk144.

You may use, copy, modify and distribute it, also commercially, provided the
copyright notice and the license text are kept in every copy or substantial
portion. The software is provided "as is", without warranty of any kind.

Third-party components are not bundled; they are installed separately and
remain under their own licenses: SymPy, NumPy and SciPy (BSD 3-Clause), CVXPY
(Apache 2.0) and SCS (MIT). The papers cited above are the property of their
authors and publishers and are not distributed with this repository.

---

## Disclaimer

Deciding polynomial non-negativity is hard in general. Not every non-negative
polynomial is a sum of squares, although Artin's theorem guarantees sums of
squares of *rational functions*. IneqSOS is therefore a **sound but
incomplete** prover:

- `PROVED` comes with a certificate you can check yourself, in Maple or with
  any CAS.
- `UNKNOWN` only means no certificate was found.

If IneqSOS helped you, a ⭐ on the repository is greatly appreciated!
