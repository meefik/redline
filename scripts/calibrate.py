#!/usr/bin/env python3
"""A model's calibrated files from its original checkpoint, in one resumable command (the steps of AGENTS.md, "Calibrated models").

    ROCR_VISIBLE_DEVICES=<n> .venv/bin/python scripts/calibrate.py <model> <checkpoint> <drafter checkpoint> [--out build/models/<model>] [--layers N]
    ROCR_VISIBLE_DEVICES=0,1 .venv/bin/python scripts/calibrate.py <model> <checkpoint> <drafter checkpoint> --search [--random 40]

Every step does only what is missing, so a stopped run is run again with the same line:
  1. the calibration documents  build/calib/<model>        gptq.py docs, from tests/corpus/calib-v1
  2. the Hessians               build/hess/<model>         ref.py calibrate, in the passes the model's memory allows (below)
  3. the trellis checkpoint     build/q/<model>            quantize.py --hessians (the widths of scripts/specs/<model>.json where there is one), and the drafter
  4. the files                  <out>/{core,drafter,ngram}.red   pack.py
  5. the reference              <out>/ref.red              ref.py pack, from the recording build/ref/<model> (hours to make: ref.py record) and build/redline

Passes: Qwen3.8 one pass over all 64 layers and the head (111 GB of Hessians); Inkling one layer a pass, the head with layer 0 (the experts' Hessians are 4 GB a layer);
Qwen4 four layers a pass, their experts coded right after (quantize.py --experts-only) and those Hessians dropped, because the experts' Hessians of all 40 layers (184 GB) do not fit;
Muse-Glimmer 13 layers a pass (2.3 GB a layer, 121 GB in all), their linears coded right after (quantize.py --layers) and those Hessians dropped; a pass costs about 4 minutes.
--layers N: only the first N layers and the head, no pack (a smoke run of the plumbing). The model needs a free GPU for steps 2, 3 and 5.

--search (a dense model with a library layout, scripts/models.py `classes`; AGENTS.md, "Width search"): after step 5, with the cards of ROCR_VISIBLE_DEVICES (steps 1-5 use the first, the
rest of the work is split over all of them), each step again only if missing:
  6. the library    build/lib/<model>/q3/k3, k4     widths.py library, half of the layers a card; k4 is made complete (embedding, head, rest, tokenizer, config) with build/q/<model>'s files
  7. the designs    build/ws/<model>/<tag>.json     widths.py designs (the classes, the depth bands, --random random halves)
  8. the scores     build/ws/<model>/<tag>.npz      widths.py run, one worker a card, each on the 66 documents (a design in 1.5-2 minutes, a core is built and removed)
then it prints the fit and the commands that choose a size, which is a decision (widths.py fit, solve, assemble, compare). --dry-run prints every command and runs none.
"""
import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import DENSE, MODELS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
S = os.path.join(ROOT, "scripts")


DRY = False


def run(*cmd):
    print("[calibrate]", " ".join(map(str, cmd)), flush=True)
    if not DRY:
        subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT)


def parallel(jobs):
    """[(card, command)] started together, one process a card; any failure stops the run, which is run again with the same line"""
    procs = []
    for card, cmd in jobs:
        print(f"[calibrate] ROCR_VISIBLE_DEVICES={card}", " ".join(map(str, cmd)), flush=True)
        if not DRY:
            procs.append(subprocess.Popen([str(c) for c in cmd], cwd=ROOT, env={**os.environ, "ROCR_VISIBLE_DEVICES": card}))
    if any([p.wait() for p in procs]):
        sys.exit("a worker failed: run the same line again (it resumes)")


def search(model, checkpoint, nl, cards, nrand):
    lib, ws, q = (os.path.join(ROOT, "build", d, model) for d in ("lib", "ws", "q"))
    bounds = [nl * i // len(cards) for i in range(len(cards) + 1)]
    for k in (4, 3):
        out = os.path.join(lib, "q3", f"k{k}")
        parallel([(c, [PY, f"{S}/widths.py", "library", model, checkpoint, k, out, "--first", bounds[i], "--last", bounds[i + 1]]) for i, c in enumerate(cards)])
    k4 = os.path.join(lib, "q3", "k4")
    if not DRY:   # widths.py assemble takes the embedding, head, rest, tokenizer and config from the first complete width folder
        for f in os.listdir(q):
            if os.path.isfile(os.path.join(q, f)) and not f.startswith("model-L") and not os.path.lexists(os.path.join(k4, f)):
                os.link(os.path.join(q, f), os.path.join(k4, f))
    if not (os.path.isdir(ws) and any(f.endswith(".json") for f in os.listdir(ws))):
        run(PY, f"{S}/widths.py", "designs", model, ws, "--random", nrand)
    parallel([(c, [PY, f"{S}/widths.py", "run", model, lib, ws, f"{ws}-work{i}", "--worker", i, "--of", len(cards)]) for i, c in enumerate(cards)])
    run(PY, f"{S}/widths.py", "fit", model, ws)
    print(f"""[calibrate] the designs are scored. Choose a size (widths.py fit above: the knot count K and smoothness lam of the lowest leave-one-out error):
  {PY} scripts/widths.py solve {model} {ws} {k4} <linears GB> <spec.json> --K <K> --lam <lam>
  {PY} scripts/widths.py assemble {model} {lib} <spec.json> <art dir>      then pack.py, ref.py score <folder> <tag>.npz, widths.py compare (all 66 documents)
  the chosen spec goes to scripts/specs/{model}.json, and this script runs again for the shipped files""")


def main():
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("model", choices=MODELS)
    ap.add_argument("checkpoint")
    ap.add_argument("drafter")
    ap.add_argument("--out")
    ap.add_argument("--layers", type=int, default=0)
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--random", type=int, default=40)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    global DRY
    DRY = a.dry_run
    if "ROCR_VISIBLE_DEVICES" not in os.environ:
        sys.exit("set ROCR_VISIBLE_DEVICES to one free card (amd-smi process shows which; --search: the cards, e.g. 0,1)")
    cards = os.environ["ROCR_VISIBLE_DEVICES"].split(",")
    if a.search and (a.layers or MODELS[a.model]["classes"] != DENSE):
        sys.exit(f"--search needs the whole model and a dense one with a library layout ({[m for m, v in MODELS.items() if v['classes'] == DENSE]})")
    if len(cards) > 1 and not a.search:
        sys.exit("one card, or --search to use several")
    os.environ["ROCR_VISIBLE_DEVICES"] = cards[0]   # steps 1-5 use one card
    nl, per, tok = (MODELS[a.model][k] for k in ("layers", "per", "tok"))
    out = a.out or os.path.join(ROOT, "build", "models", a.model)
    docs, hess, q = (os.path.join(ROOT, "build", d, a.model) for d in ("calib", "hess", "q"))
    n = a.layers or nl

    if not os.path.exists(os.path.join(docs, "docs.i32")):
        run(PY, f"{S}/gptq.py", "docs", os.path.join(a.checkpoint, tok), os.path.join(ROOT, "tests", "corpus", "calib-v1"), docs)

    have = lambda *names: all(os.path.exists(os.path.join(hess, f"{x}.safetensors")) for x in names)
    calibrate = lambda sel: run(PY, f"{S}/ref.py", "calibrate", a.model, a.checkpoint, docs, "--out", hess, "--device", "cuda:0", "--layers", sel)
    if a.model == "qwen4-35b-a3b":
        for a0 in range(0, n, per):
            b0 = min(a0 + per, n)
            if os.path.exists(os.path.join(q, "experts", f"layer{b0 - 1}.safetensors")):
                continue   # coded: its experts' Hessians are gone
            if not have(*(f"layer{i}" for i in range(a0, b0))):
                calibrate(f"{a0}:{b0}" + (",head" if b0 == n else ""))
            run(PY, f"{S}/quantize.py", a.model, a.checkpoint, q, "--hessians", hess, "--experts-only", f"{a0}:{b0}")
        if not have("head"):
            calibrate("head")
    elif a.model == "muse-glimmer-1_5-30b":
        for a0 in range(0, n, per):
            b0 = min(a0 + per, n)
            meta = os.path.join(q, f"model-L{b0 - 1:02d}.safetensors.json")
            if os.path.exists(meta) and json.load(open(meta)).get("cal"):
                continue   # coded: its Hessians are gone
            if not have(*(f"layer{i}" for i in range(a0, b0))):
                calibrate(f"{a0}:{b0}" + (",head" if a0 == 0 else ""))
            run(PY, f"{S}/quantize.py", a.model, a.checkpoint, q, "--hessians", hess, "--layers", b0, "--linears-only")
            for i in range(a0, b0):
                os.remove(os.path.join(hess, f"layer{i}.safetensors"))
        if not have("head"):   # a run that stopped between chunk 0's layer files and the head's, with those layers coded since
            calibrate("head")
    elif per:   # one layer a pass
        for i in range(n):
            if not have(f"layer{i}") or (i == 0 and not have("head")):
                calibrate("0,head" if i == 0 else str(i))
    elif not have(*(f"layer{i}" for i in range(n)), "head"):
        calibrate(f"0:{n},head")

    quant = [PY, f"{S}/quantize.py", a.model, a.checkpoint, q, "--hessians", hess, "--drafter", a.drafter]
    run(*quant, *(["--layers", a.layers] if a.layers else []))
    if a.layers:
        return print("[calibrate] --layers: quantised, not packed")
    if not DRY:
        os.makedirs(out, exist_ok=True)
    pack = {"qwen3_8-27b": [q, out, "--drafter", f"{q}/drafter"],
            "muse-glimmer-1_5-30b": [q, out, "--drafter", f"{q}/drafter"],
            "qwen4-35b-a3b": [f"{q}/art", out, "--experts", f"{q}/experts", "--drafter", f"{q}/drafter"],
            "inkling-2-mini": [f"{q}/art", out, "--experts", f"{q}/experts", "--drafter", f"{q}/drafter"]}[a.model]
    run("python3", f"{S}/pack.py", a.model, *pack)
    run(PY, f"{S}/ref.py", "pack", out, os.path.join(ROOT, "build", "ref", a.model))
    if a.search:
        search(a.model, a.checkpoint, nl, cards, a.random)


if __name__ == "__main__":
    main()
