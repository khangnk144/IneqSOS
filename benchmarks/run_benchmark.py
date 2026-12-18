"""Run the held-out problems through strategies.solve, one subprocess each.

  python benchmarks/run_benchmark.py --label NAME [--time-limit 60] [--workers 6]
        [--modes normal nice] [--repo PATH] [--families a,b] [--names x,y]
        [--flags split,artin,shorter]   (opt-in routes; default: none)
  python benchmarks/run_benchmark.py --compare A.json B.json
  python benchmarks/run_benchmark.py --summarize A.json
Results: benchmarks/results/<label>.json.  Use D:/SOS/sos-env/Scripts/python.exe.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import benchmark_report as rep            # noqa: E402
from problem_families import build_problems   # noqa: E402

MARK = "@@RESULT@@"
GRACE = 30                                  # hard wall = time limit + grace
FLAGS = ("split", "artin", "shorter")       # strategies.solve keyword flags


def parse_flags(text):
    flags = [f for f in text.split(",") if f]
    bad = [f for f in flags if f not in FLAGS]
    if bad:
        raise ValueError(f"unknown flag(s) {bad}; choose from {list(FLAGS)}")
    return [f for f in FLAGS if f in flags]


def run_one(prob, mode, repo, limit, tmpdir, flags=()):
    path = os.path.join(tmpdir, f"{prob['family']}-{prob['name']}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({k: prob[k] for k in ("vars", "cond", "expr")}, f)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONPATH=repo)
    cmd = [sys.executable, os.path.join(HERE, "solve_worker.py"), repo, mode, str(limit), path]
    if flags:
        cmd.append(",".join(flags))
    t0 = time.time()
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, cwd=repo, env=env, text=True,
                         encoding="utf-8", errors="replace")
    try:
        stdout, stderr = p.communicate(timeout=limit + GRACE if limit else None)
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True) \
            if os.name == "nt" else p.kill()
        p.communicate()
        res = dict(status="TIMEOUT", solver_time=None, terms=None, height=None,
                   verified=None, message="hard wall timeout")
    else:
        line = next((l for l in stdout.splitlines() if l.startswith(MARK)), None)
        res = json.loads(line[len(MARK):]) if line else dict(
            status="ERROR", solver_time=None, terms=None, height=None, verified=None,
            message=("no result: " + (stderr or stdout)[-160:]).replace("\n", " "))
    wall = time.time() - t0
    if res["solver_time"] is None:
        res["solver_time"] = round(wall, 3)
    res.update(family=prob["family"], name=prob["name"], mode=mode,
               expected=prob["expected"], wall_time=round(wall, 3))
    return res


def git_head(repo):
    r = subprocess.run(["git", "-C", repo, "rev-parse", "--short", "HEAD"],
                       capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", repo, "status", "--porcelain", "--", "szl"],
                           capture_output=True, text=True).stdout.strip()
    return r.stdout.strip() + ("+dirty" if dirty else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--label")
    ap.add_argument("--time-limit", type=float, default=60)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--modes", nargs="+", default=["normal", "nice"], choices=["normal", "nice"])
    ap.add_argument("--repo", default=os.path.dirname(HERE))
    ap.add_argument("--families", default="")
    ap.add_argument("--names", default="")
    ap.add_argument("--flags", default="", help="comma list of " + ",".join(FLAGS))
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    ap.add_argument("--summarize", metavar="FILE")
    a = ap.parse_args()
    if a.compare:
        print(rep.compare(rep.load(a.compare[0]), rep.load(a.compare[1])))
        return 0
    if a.summarize:
        print(rep.summary(rep.load(a.summarize)))
        return 0
    if not a.label:
        ap.error("--label is required for a run")
    try:
        flags = parse_flags(a.flags)
    except ValueError as exc:
        ap.error(str(exc))
    repo = os.path.abspath(a.repo)
    probs = [p for p in build_problems()
             if (not a.families or p["family"] in a.families.split(","))
             and (not a.names or p["name"] in a.names.split(","))]
    jobs = [(p, m) for m in a.modes for p in probs]
    print(f"{len(jobs)} jobs, repo={repo}, limit={a.time_limit}s, workers={a.workers}"
          + (f", flags={','.join(flags)}" if flags else ""), flush=True)
    t0, results = time.time(), []
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run_one, p, m, repo, a.time_limit, tmp, flags) for p, m in jobs]
        for i, f in enumerate(futs, 1):
            r = f.result()
            results.append(r)
            print(f"[{i}/{len(jobs)}] {r['mode']:6s} {r['family']}/{r['name']}: {r['status']} "
                  f"{r['solver_time']}s", flush=True)
    data = dict(label=a.label, meta=dict(repo=repo, head=git_head(repo), time_limit=a.time_limit,
                workers=a.workers, total_seconds=round(time.time() - t0), date=time.strftime("%F %T")),
                results=results)
    if flags:                                   # absent when off: old files compare as before
        data["meta"]["flags"] = flags
    out = os.path.join(HERE, "results", a.label + ".json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    print("\n" + rep.summary(data) + f"\n\nsaved {out}  ({data['meta']['total_seconds']}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
