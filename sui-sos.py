"""Sui Zhen Lin style SOS prover.

Interactive:  python sui-sos.py
One-shot:     python sui-sos.py --vars "a,b,c" --cond "a>=0, b>=0, c>=0"
                                --expr "(a^2+b^2+c^2)^2 - 3*(a^3*b+b^3*c+c^3*a)"
"""
import argparse
import math
import sys
import time
from pathlib import Path

from szl.certificate import equality_condition, format_certificate
from szl.certificate_text import (format_conditional_quotient,
                                  format_quotient, quotient_equality_condition)
from szl.latex_export import input_tex, latex_text, quotient_latex
from szl.maple_export import maple_quotient_text, maple_text
from szl.problem_parser import build_problem
from szl.solve_result import proof_kind
from szl.sos_solver import TIERS
from szl.strategies import solve


NICE_DEFAULT_LIMIT = 600         # seconds; the nice mode may search long
ORDINARY_TITLE = ("Không tìm được lời giải đẹp. Lời giải thường (hệ số lớn, "
                  "không đẹp, đã kiểm chứng chính xác):")
ASK_ROUTES = (     # opt-in routes asked in --ask-mode; Enter = no
    ("split", "Thử chia dấu C ≥ 0 / C ≤ 0 rồi ghép (chậm hơn)? (y/N): "),
    ("artin", "Thử chứng chỉ Artin (mẫu số là tổng bình phương tổng quát)? "
              "(y/N): "),
    ("shorter", "Sau khi chứng minh được, tìm multiplier cho lời giải ngắn "
                "hơn? (y/N): "))
ROUTE_NAMES = {"split": "chia dấu", "artin": "Artin", "shorter": "rút gọn"}


def _ask(prompt):
    try:
        return input(prompt)
    except EOFError:
        return ""


def main():
    ap = argparse.ArgumentParser(description="Tìm biểu diễn tổng bình phương "
                                 "(thuật toán SUI) cho F >= 0 dưới điều kiện.")
    ap.add_argument("--vars", help='tên biến, ví dụ "a, b, c"')
    ap.add_argument("--cond", default=None,
                    help='điều kiện, ví dụ "a>=0, b>=0, a+b+c==1"')
    ap.add_argument("--expr", help='biểu thức F (chứng minh F >= 0) hoặc "L >= R"')
    ap.add_argument("--tier", type=int, default=len(TIERS),
                    help=f"số tier tối đa (1..{len(TIERS)})")
    ap.add_argument("--quiet", action="store_true", help="không in nhật ký tìm kiếm")
    ap.add_argument("--nice", action="store_true",
                    help="chế độ đẹp: chỉ nhận biểu diễn hệ số nhỏ (có thể UNKNOWN nhiều hơn)")
    ap.add_argument("--time-limit", type=float, default=None,
                    help="giới hạn thời gian tìm (giây, 0 = không giới hạn); "
                    f"chế độ đẹp mặc định {NICE_DEFAULT_LIMIT}")
    ap.add_argument("--schur", action="store_true",
                    help="cho phép dùng bổ đề Schur (khi các biến >= 0)")
    ap.add_argument("--cyc", action="store_true",
                    help="tìm lời giải đối xứng, viết gọn bằng tổng hoán vị vòng Σ_cyc")
    ap.add_argument("--split", action="store_true",
                    help="khi các cách khác thất bại: chia dấu C >= 0 / C <= 0 "
                    "rồi ghép (chậm hơn)")
    ap.add_argument("--artin", action="store_true",
                    help="khi các cách khác thất bại: tìm chứng chỉ Artin "
                    "(mẫu số là tổng bình phương tổng quát)")
    ap.add_argument("--shorter", action="store_true",
                    help="sau khi chứng minh được: tìm multiplier cho lời giải ngắn hơn")
    ap.add_argument("--ask-mode", action="store_true",
                    help="hỏi chế độ đẹp, thời gian, Schur, Σ_cyc, chia dấu, "
                    "Artin, lời giải ngắn hơn (dùng cho file .bat)")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    vars_text = args.vars or _ask("Nhập biến (vd: a, b, c): ")
    cond_text = args.cond if args.cond is not None else _ask(
        "Nhập điều kiện, cách nhau dấu phẩy (vd: a>=0, b>0, a+b+c=3; "
        "Enter nếu không có): ")
    expr_text = args.expr or _ask("Nhập biểu thức F (chứng minh F >= 0) hoặc "
                                      "dạng L >= R; dùng ^ hoặc **, phân thức được: ")

    if args.ask_mode and not args.nice:
        args.nice = _ask("Chế độ đẹp (chỉ nhận hệ số đẹp, có thể không ra)? "
                         "(y/n): ").strip().lower().startswith("y")
    if args.ask_mode and args.time_limit is None:
        default = f"{NICE_DEFAULT_LIMIT} giây" if args.nice else "không giới hạn"
        text = _ask(f"Giới hạn thời gian, giây (Enter = mặc định {default}; "
                    "0 = không giới hạn): ").strip()
        try:
            args.time_limit = float(text) if text else None
        except ValueError:
            print(f"Không hiểu '{text}', dùng mặc định ({default}).")
    if args.ask_mode and not args.schur:
        args.schur = _ask("Dùng bổ đề Schur (khi các biến >= 0)? "
                          "(y/n, Enter = không): ").strip().lower().startswith("y")
    if args.ask_mode and not args.cyc:
        args.cyc = _ask("Tìm dạng đối xứng, viết gọn bằng Σ_cyc? "
                        "(y/n, Enter = không): ").strip().lower().startswith("y")
    for name, question in ASK_ROUTES:
        if args.ask_mode and not getattr(args, name):
            setattr(args, name, _ask(question).strip().lower().startswith("y"))
    if args.time_limit is not None and not (
            math.isfinite(args.time_limit) and args.time_limit >= 0):
        print(f"Lỗi đầu vào: thời gian giới hạn phải là số giây hữu hạn >= 0 "
              f"(0 = không giới hạn), nhận được {args.time_limit:g}")
        return 2
    try:
        problem = build_problem(vars_text, cond_text, expr_text)
    except ValueError as exc:
        print(f"Lỗi đầu vào: {exc}")
        return 2

    log = (lambda *_: None) if args.quiet else (lambda m: print("  ·", m))
    if args.quiet:
        print("Đang tìm chứng chỉ...", flush=True)
    t0 = time.time()
    try:
        limit = args.time_limit if args.time_limit is not None else \
            (NICE_DEFAULT_LIMIT if args.nice else None)
        limit = limit or None             # 0 means no limit
        result = solve(problem, max_tier=args.tier, log=log, nice=args.nice,
                       time_limit=limit, lemmas=args.schur, symmetric=args.cyc,
                       split=args.split, artin=args.artin, shorter=args.shorter)
    except ValueError as exc:
        print(f"Không hỗ trợ: {exc}")
        return 2
    except OverflowError:       # a float step met coefficients beyond 1e308
        print(f"Kết quả: UNKNOWN   ({time.time() - t0:.2f}s)\nHệ số quá lớn/quá "
              "nhỏ cho bước tính số thực; thử chia F cho một hằng số dương.")
        return 1
    lines = [f"Biến: {vars_text}", f"Điều kiện: {cond_text}",
             f"Biểu thức: {expr_text}",
             f"Chế độ: {'đẹp' if args.nice else 'thường'}; Schur: "
             f"{'có' if args.schur else 'không'}; Σ_cyc: "
             f"{'có' if args.cyc else 'không'}" + "".join(
                 f"; {text}: có" for name, text in ROUTE_NAMES.items()
                 if getattr(args, name)), "",
             f"Kết quả: {result.status}   ({time.time() - t0:.2f}s)"]
    body, maple, texs = _render(result, problem, args)
    lines += body
    lines.append(result.message)
    ordinary = result.ordinary if result.status == "UNKNOWN" else None
    if ordinary is not None:      # nice found nothing; never passed off as nice
        lines += ["", ORDINARY_TITLE]
        obody, omaple, otexs = _render(ordinary, problem, args)
        lines += obody
        maple += ["# " + ORDINARY_TITLE] + omaple
        texs += ["% " + ORDINARY_TITLE] + otexs
    report = "\n".join(lines)
    print()
    print(report)
    if maple:
        _save(report, maple, texs, "-thuong" if ordinary is not None else "")
    return 0 if result.status == "PROVED" else 1


def _render(result, problem, args):
    """(report lines, Maple blocks, LaTeX blocks) for the certificates of one
    Result (a single certificate, the case-split branches, the two sign
    cases, or an SOS quotient)."""
    lines, maple, texs = [], [], []
    kind = proof_kind(result)
    if kind in ("artin_quotient", "conditional_quotient"):
        return _render_quotient(result.proof, problem, kind)
    certs = ([("", result.certificate)] if result.certificate is not None
             else []) + [(f"[Trường hợp {lb}]", c) for lb, c in result.branches]
    if kind == "sign_split":
        cut = str(result.proof.cut).replace("**", "^")
        head = f"Chia dấu theo C = {cut} (C = 0 thuộc cả hai trường hợp):"
        lines.append(head)
        maple.append(f"# {head}")
        texs.append(f"% {head}")
        certs = [("[Trường hợp C ≥ 0]", result.proof.plus),
                 ("[Trường hợp C ≤ 0]", result.proof.minus)]
    for label, cert in certs:
        if label:
            lines += ["", label]
            maple.append(f"# {label}")
        gens = problem.gens if args.cyc else None     # None: no Σ_cyc
        lines += [format_certificate(cert, gens=gens)]
        for L in cert.lemmas:            # each lemma with its own proof
            lines += [f"  với bổ đề {L.text}, vì:",
                      "  " + format_certificate(L.certificate, L.name,
                                                gens and L.problem.gens)]
        # a sign case's LaTeX is only true under its case hypothesis
        tex = [f"% {label}"] if kind == "sign_split" else []
        tex += [latex_text(cert, problem.gens, input_tex(problem), args.cyc)]
        tex += [latex_text(L.certificate, L.problem.gens,
                           L.form.replace("*", ""), args.cyc)
                for L in cert.lemmas if L.form]
        lines += [f"Dấu bằng khi: {equality_condition(cert)}",
                  "", "--- Dán vào Maple để kiểm tra (dòng cuối phải ra 0) ---",
                  maple_text(cert, problem), "",
                  "--- LaTeX để chèn vào bài post ($$...$$) ---",
                  *tex]
        maple.append(maple_text(cert, problem))
        texs += tex
    return lines, maple, texs


def _render_quotient(quot, problem, kind):
    """M*F = S: the quotient, its Maple check M*P - S = 0 and LaTeX."""
    maple = maple_quotient_text(quot, problem)
    conditional = kind == "conditional_quotient"
    tex = quotient_latex(quot, input_tex(problem),
                         problem.eqs if conditional else ())
    text = format_conditional_quotient(quot, problem.gens, problem=problem) \
        if conditional else format_quotient(quot)
    lines = [text,
             f"Dấu bằng khi: {quotient_equality_condition(quot)}",
             "", "--- Dán vào Maple để kiểm tra (dòng cuối phải ra 0) ---",
             maple, "", "--- LaTeX để chèn vào bài post ($$...$$) ---", tex]
    return lines, [maple], [tex]


def _save(report, maple, latex, tag=""):
    """Full result to ket-qua/: long certificates are awkward to copy from a
    console.  The .mpl file can be run in Maple with  read "path";  the .tex
    file holds the LaTeX (aligned environments) for writing it up."""
    folder = Path(__file__).resolve().parent / "ket-qua"
    folder.mkdir(exist_ok=True)
    stem = folder / (time.strftime("%Y%m%d-%H%M%S") + tag)
    stem.with_suffix(".txt").write_text(report + "\n", encoding="utf-8")
    stem.with_suffix(".mpl").write_text("\n".join(maple) + "\n",
                                         encoding="utf-8")
    stem.with_suffix(".tex").write_text("\n\n".join(latex) + "\n",
                                         encoding="utf-8")
    mpl = stem.with_suffix(".mpl").as_posix()
    print(f"\nĐã lưu đầy đủ: {stem.with_suffix('.txt')}  (LaTeX: .tex)")
    print(f'Trong Maple gõ:  read "{mpl}";')


if __name__ == "__main__":
    sys.exit(main())
