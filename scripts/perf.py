#!/usr/bin/env python3
"""Speed tools on `redline bench` (AGENTS.md, Speed).

    perf.py ab   [--model NAME] [--gpu 0] [--ctx 4096] [--rounds 3] [--seeds 1,2] [--spec-rows W] [--no-wait] BASE NEW
        Alternating A/B of two binaries on one GPU: BASE and NEW run `bench --runs 1 --json` in turn (A B, B A, ...); each text's median and the change in prefill, decode, drafted
        decode and drafted tokens a step, every run in brackets. With --spec-rows W every drafted step verifies W rows and the table is the step's time, ms = 1000 * tokens a step /
        drafted tok/s: the measure for a change that leaves the text alone (a sampled run moves its text, so drafted tok/s does not compare across builds: many --seeds, or this).
        Waits first until the GPU has no process of anyone else (--no-wait: not). BASE: build it from the base commit in a git worktree (`git worktree add <dir> <commit>`, then
        `make engine BUILD=<abs dir>` there): build/redline is rebuilt by make check.
    perf.py step [--redline build/redline] [--models models] [--ctx 4096] [--keep DIR] NAME
        One decode step's kernels by time: runs `bench` under rocprofv3 and sums the kernels of one plain decode step. A step ends with the head's one-row linear (`rx_<bits>_1`, the
        rx kernel with the fewest launches); the step printed is the first one of single-row kernels only (no prefill kernel, no multi-row linear) after a few warm-up steps. Prints
        each kernel's launches, time and share, the sum of the kernels and the step's wall time (the difference is gaps between launches). Per-launch averages of a whole run
        mix prefill and decode: read this step instead. Needs /opt/rocm/bin/rocprofv3 (not on PATH).
    perf.py rows [--redline build/redline] [--models models] [--ctx 16384] [--sessions 1] [--rows 8] [--runs 2] NAME [-- bench options]
        Calibrates a model's row-cost table (SPEC_MS in src/models/<model>/run.c, run_base.row_ms). The engine chooses how many rows a drafted step verifies by the expected tokens
        per millisecond of the step at that count (src/engine/spec.c, run_spec_rows); the milliseconds are a table by row count, measured with `bench --spec-rows W`, which makes
        every drafted step verify W rows: ms = 1000 * sessions * tokens a step / drafted tok/s. The costs are the mean of the bench's two texts (prose and code), at one context and a
        number of sessions (--concurrent N: a batched step of N sessions takes up to 16 / N rows a session). Prints the tables and a C initialiser to paste, each cost relative to
        the 2-row step (the row choice weighs only the ratios, which move far less with the power cap and the clocks than the milliseconds do). Run it on a free GPU.
"""
import argparse
import collections
import glob
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time


def step(a):
    out = a.keep or tempfile.mkdtemp(prefix="profile-")
    cmd = ["/opt/rocm/bin/rocprofv3", "--kernel-trace", "-d", out, "--", a.redline, "bench", "--models", a.models, "--ctx", str(a.ctx), "--runs", "1", "--concurrent", "1", a.name]
    r = subprocess.run(cmd, capture_output=True, text=True)
    dbs = sorted(glob.glob(os.path.join(out, "**", "*_results.db"), recursive=True), key=os.path.getmtime)
    if r.returncode or not dbs:
        sys.exit(f"rocprofv3 failed ({r.returncode}): {r.stderr[-400:]}")
    c = sqlite3.connect(dbs[-1])   # the engine is a child process: its database is the newest
    rows = c.execute("select s.kernel_name, d.start, d.end from rocpd_kernel_dispatch d join rocpd_info_kernel_symbol s on d.kernel_id = s.id order by d.start").fetchall()
    rows = [(n.removesuffix(".kd"), s, e) for n, s, e in rows]
    calls = collections.Counter(n for n, _, _ in rows if n.startswith("rx_"))
    heads = [k for k, v in calls.items() if v >= 16]
    if not heads:
        sys.exit("no decode steps found (no rx_* kernel launched 16 times)")
    marker = min(heads, key=calls.get)
    idx = [i for i, (n, _, _) in enumerate(rows) if n == marker]
    # a plain decode step: no prefill kernel (mm_i8) and no multi-row linear (g16q) between two head launches; the first one after a few warm-up steps
    pair = next(((x, y) for x, y in zip(idx[3:], idx[4:]) if not any(n == "mm_i8" or n.startswith("g16") for n, _, _ in rows[x + 1:y + 1])), None)
    if not pair:
        sys.exit("no plain decode step found")
    lo, hi = pair
    agg = collections.defaultdict(lambda: [0, 0])
    for n, s, e in rows[lo + 1:hi + 1]:
        agg[n][0] += 1
        agg[n][1] += e - s
    tot = sum(v[1] for v in agg.values())
    print(f"one decode step at context {a.ctx} (ends at {marker}), {len(idx)} steps in the run")
    for n, (k, t) in sorted(agg.items(), key=lambda x: -x[1][1]):
        print(f"{n[:44]:44s} {k:5d} {t / 1e3:8.0f} us {100 * t / tot:5.1f} %")
    print(f"kernels {tot / 1e6:.2f} ms, wall {(rows[hi][2] - rows[lo][2]) / 1e6:.2f} ms")



def rows(a):
    top = min(a.rows, 16 // a.sessions)   # the engine gives each session of a batched step at most 16 / sessions rows
    ms = {}   # width -> text -> step ms
    for w in range(1, top + 1):
        cmd = [a.redline, "bench", "--models", a.models, "--ctx", str(a.ctx), "--concurrent", str(a.sessions), "--runs", str(a.runs),
               "--spec-rows", str(w), "--json", *a.extra, a.name]
        out = subprocess.run(cmd, capture_output=True, text=True)
        if out.returncode:
            sys.exit(f"{' '.join(cmd)}\n{out.stderr}")
        for r in json.loads(out.stdout)["results"]:
            if r["drafted_decode_tok_s"] is None:   # n/a: no step drafted (one row: a plain step), so the plain decode's rate at one token a step
                rate, tps = r["decode_tok_s"][1], 1.0
            else:
                rate, tps = r["drafted_decode_tok_s"][1], r["drafted_tokens_per_step"][1]
            ms.setdefault(w, {})[r["text"]] = (1000.0 * a.sessions * tps / rate, rate, tps)
        print(f"w={w}: " + ", ".join(f"{t} {v[1]:.1f} tok/s {v[2]:.2f}/step {v[0]:.2f} ms" for t, v in ms.get(w, {}).items()), file=sys.stderr, flush=True)
    texts = sorted({t for w in ms.values() for t in w})
    mean = [sum(ms[w][t][0] for t in texts if t in ms[w]) / sum(t in ms[w] for t in texts) for w in sorted(ms)]
    base = mean[1] if len(mean) > 1 else mean[0]   # the 2-row step (the 1-row entry is never chosen when there are drafts)
    print(f"\n{a.name}, ctx {a.ctx}, {a.sessions} session(s), step ms by verify rows (the 2-row step: {base:.2f} ms):")
    print("rows  " + "  ".join(f"{t:>8}" for t in texts) + "      mean     ratio")
    for i, w in enumerate(sorted(ms)):
        print(f"{w:4}  " + "  ".join(f"{ms[w][t][0]:8.2f}" if t in ms[w] else " " * 8 for t in texts) + f"  {mean[i]:8.2f}  {mean[i] / base:8.3f}")
    print("\n    {0, %s}," % ", ".join(f"{m / base:.3f}f" for m in mean))



def busy(gpu):
    out = subprocess.run(["amd-smi", "process"], capture_output=True, text=True).stdout
    on = False
    for line in out.splitlines():
        if line.startswith("GPU:"):
            on = line.split()[1] == str(gpu)
        elif on and "PID" in line:
            return True
    return False


def ab(a):
    env = dict(os.environ, ROCR_VISIBLE_DEVICES=a.gpu)
    keys = ["prefill_tok_s", "decode_tok_s", "drafted_decode_tok_s", "drafted_tokens_per_step"]
    res = {}
    for rnd in range(a.rounds):
        for seed in a.seeds.split(","):
            for v in ("AB" if rnd % 2 == 0 else "BA"):
                while not a.no_wait and busy(a.gpu):
                    time.sleep(60)
                cmd = [a.base if v == "A" else a.new, "bench", "--models", a.models, "--ctx", a.ctx, "--runs", "1", "--seed", seed, "--json"]
                if a.spec_rows: cmd += ["--spec-rows", a.spec_rows]
                o = subprocess.run(cmd + [a.model], capture_output=True, text=True, env=env).stdout
                for r in json.loads(o)["results"]:
                    for k in keys: res.setdefault((v, r["text"], k), []).append(r[k][1])
                    res.setdefault((v, r["text"], "step_ms"), []).append(1000 * r["drafted_tokens_per_step"][1] / r["drafted_decode_tok_s"][1])
    med = lambda x: sorted(x)[len(x) // 2]
    for t in sorted({k[1] for k in res}):
        for k in (["step_ms"] if a.spec_rows else keys):
            x, y = res[("A", t, k)], res[("B", t, k)]
            print("%-6s %-24s A %8.2f [%s]  B %8.2f [%s]  %+.2f%%" % (t, k, med(x), ",".join("%.1f" % z for z in x), med(y), ",".join("%.1f" % z for z in y), 100 * (med(y) / med(x) - 1)))



def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ab"); p.set_defaults(f=ab)
    p.add_argument("base"); p.add_argument("new")
    p.add_argument("--model", default="muse-glimmer-1_5-30b"); p.add_argument("--models", default="models")
    p.add_argument("--gpu", default="0"); p.add_argument("--ctx", default="4096"); p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--seeds", default="1"); p.add_argument("--spec-rows"); p.add_argument("--no-wait", action="store_true")
    p = sub.add_parser("step"); p.set_defaults(f=step)
    p.add_argument("name")
    p.add_argument("--redline", default="build/redline"); p.add_argument("--models", default="models"); p.add_argument("--ctx", type=int, default=4096)
    p.add_argument("--keep", help="keep the profiler's output in this folder")
    p = sub.add_parser("rows"); p.set_defaults(f=rows)
    p.add_argument("name", help="the model's folder in --models")
    p.add_argument("--redline", default="build/redline"); p.add_argument("--models", default="models"); p.add_argument("--ctx", type=int, default=16384)
    p.add_argument("--sessions", type=int, default=1)
    p.add_argument("--rows", type=int, default=8, help="the most rows to time: the drafter's block (8); a step longer than that is a copied tail, which keeps all its rows")
    p.add_argument("--runs", type=int, default=2)
    p.add_argument("extra", nargs="*", help="more bench options, after --")
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
