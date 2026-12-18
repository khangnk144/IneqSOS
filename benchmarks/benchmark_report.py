"""Summary table and two-run comparison for run_benchmark.py result files."""
import json
from collections import defaultdict

SOLVED = ("PROVED", "DISPROVED")


def _pct(xs, q):
    if not xs:
        return "-"
    xs = sorted(xs)
    return f"{xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]:.1f}"


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _wrong(r):
    return r["status"] in SOLVED and r["status"] != r["expected"] and r["expected"] != "?"


def summary(data):
    rows = data["results"]
    lines = [f"label={data['label']}  time_limit={data['meta']['time_limit']}s  "
             f"repo={data['meta']['repo']}  head={data['meta']['head']}"]
    for mode in sorted({r["mode"] for r in rows}):
        lines += ["", f"mode={mode}",
                  f"{'family':18s}{'n':>3s}{'PROVED':>7s}{'DISPR':>6s}{'UNKN':>5s}"
                  f"{'T/O':>5s}{'ERR':>5s}{'WRONG':>6s}{'p50 s':>7s}{'p90 s':>7s}"
                  f"{'terms med':>10s}"]
        groups = defaultdict(list)
        for r in rows:
            if r["mode"] == mode:
                groups[r["family"]].append(r)
        groups["ALL"] = [r for g in list(groups.values()) for r in g]
        for fam, rs in groups.items():
            cnt = lambda s: sum(r["status"] == s for r in rs)
            times = [r["solver_time"] for r in rs if r["status"] in SOLVED]
            terms = [r["terms"] for r in rs if r["terms"]]
            lines.append(f"{fam:18s}{len(rs):3d}{cnt('PROVED'):7d}{cnt('DISPROVED'):6d}"
                         f"{cnt('UNKNOWN'):5d}{cnt('TIMEOUT'):5d}{cnt('ERROR'):5d}"
                         f"{sum(map(_wrong, rs)):6d}{_pct(times, .5):>7s}{_pct(times, .9):>7s}"
                         f"{_pct(terms, .5):>10s}")
        unknown = [f"{r['family']}/{r['name']}" for r in groups["ALL"]
                   if r["status"] not in SOLVED and r["expected"] != "?"]
        lines.append("not solved: " + (", ".join(unknown) or "none"))
        bad = [f"{r['family']}/{r['name']}={r['status']}" for r in groups["ALL"] if _wrong(r)]
        bad += [f"{r['family']}/{r['name']}=unverified" for r in groups["ALL"]
                if r["verified"] is False]
        if bad:
            lines.append("!! SOUNDNESS: " + ", ".join(bad))
    return "\n".join(lines)


def compare(a, b, ratio=1.5, min_delta=1.0):
    ka = {(r["family"], r["name"], r["mode"]): r for r in a["results"]}
    kb = {(r["family"], r["name"], r["mode"]): r for r in b["results"]}
    rank = lambda s: 1 if s in SOLVED else 0
    gained, lost, changed, slower, faster, terms = [], [], [], [], [], []
    for k in sorted(ka.keys() & kb.keys()):
        x, y = ka[k], kb[k]
        tag = "/".join(k)
        if rank(x["status"]) < rank(y["status"]):
            gained.append(f"{tag}: {x['status']} -> {y['status']}")
        elif rank(x["status"]) > rank(y["status"]):
            lost.append(f"{tag}: {x['status']} -> {y['status']}")
        elif x["status"] != y["status"]:
            changed.append(f"{tag}: {x['status']} -> {y['status']}")
        if rank(x["status"]) and rank(y["status"]):
            tx, ty = x["solver_time"], y["solver_time"]
            if abs(ty - tx) >= min_delta and ty > ratio * tx:
                slower.append(f"{tag}: {tx:.1f}s -> {ty:.1f}s (x{ty / max(tx, .01):.1f})")
            elif abs(ty - tx) >= min_delta and tx > ratio * ty:
                faster.append(f"{tag}: {tx:.1f}s -> {ty:.1f}s (x{tx / max(ty, .01):.1f} faster)")
        if x["terms"] and y["terms"] and x["terms"] != y["terms"]:
            terms.append(f"{tag}: {x['terms']} -> {y['terms']} terms")
    out = [f"A={a['label']}  B={b['label']}  common={len(ka.keys() & kb.keys())}"]
    for title, items in (("IMPROVED (newly solved)", gained), ("REGRESSED (no longer solved)", lost),
                         ("other status changes", changed), ("slower", slower),
                         ("faster", faster), ("term-count changes", terms)):
        out += [f"\n{title}: {len(items)}"] + ["  " + i for i in items]
    out.append("\n" + "\n".join(f"{m}: solved A={sum(rank(r['status']) for k, r in ka.items() if k[2] == m)}"
                                f" B={sum(rank(r['status']) for k, r in kb.items() if k[2] == m)}"
                                for m in sorted({k[2] for k in ka})))
    return "\n".join(out)
