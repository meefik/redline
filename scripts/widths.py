#!/usr/bin/env python3
"""Per-unit quantisation widths: build a model's files at chosen widths from a library of coded widths, fit how much each unit's width is worth, and choose the units for
a size. The method and its findings: AGENTS.md ("Width search"). Qwen3.8's units are attn_in, attn_out, mlp_in, mlp_down of each layer. calibrate.py --search runs the first
three commands below on every card.

    ROCR_VISIBLE_DEVICES=<n> widths.py library <model> <checkpoint> <bits> <out dir> [--first A] [--last B] [--per 8] [--hess <dir>]
        a width folder of the library: layers A .. B-1 (default all) at one width, coded with GPTQ in passes of --per layers so the Hessians fit on disk (each pass: ref.py calibrate,
        about 4 minutes as it runs every layer, then quantize.py --bits k --linears-only, then the pass's Hessians are deleted). A stopped run is run again with the same line; two
        cards take halves with their own --hess. <out dir> holds model-L<i>.safetensors and their .json sidecars; the embedding, head and the rest come from another width's complete folder
    widths.py designs <model> <dir> [--random N] [--seed S]
        writes the designs as <dir>/<tag>.json: every unit at 3 and at 4 bits, each class alone at 4, each class in four depth bands at 4, and N random halves of the 4 bit units
    ROCR_VISIBLE_DEVICES=<n> widths.py run <model> <lib dir> <dir> <work dir> [--worker i --of n]
        for each design without a <tag>.npz (the worker takes every n-th): assemble, pack.py (no drafter: the score does not use it), ref.py score on the 66 documents of
        build/ref/<model> into <dir>/<tag>.npz, then the files are removed (a core is 14 GB). A stopped run is run again with the same line
    widths.py assemble <model> <lib dir> <spec.json> <out art dir>
        <lib>/q3/k<k> are quantize.py's outputs with every linear at k bits (--bits k --head-bits k, the same Hessians); k<k>a, k<k>b are partial ones (some kinds, some layers),
        h<k> an lm_head alone, e<k> an embedding alone. The units of the spec (and "head", "embed") each from its width's folder (a head or embedding without its h<k> / e<k>:
        from any folder that holds it at that width); pack.py's checkpoint argument
    widths.py fit      <model> <dir> [--lo 3 --hi 4 | --widths 4,5,6] [--docs even|odd] [--holdout tag-prefix,...]
        <dir> holds builds as <tag>.json (the spec) and <tag>.npz (ref.py score: per document KL); the units at each width above the lowest (--widths: any number; --lo, --hi: two), a smooth profile along the layers
        for each class: the leave-one-out error of the builds (those whose tag starts with a --holdout prefix; default all) for each knot count K and smoothness
    widths.py solve    <model> <dir> <hi-width folder> <linears GB> <out.json> [--lo 3 --hi 4 | --widths 4,5,6] [--K 6] [--lam 10] [--head k] [--embed k] [--docs even|odd]
        the fitted gain of each unit at each width over the lowest, the steps (4 to 5, 5 to 6, or 4 to 6 where the hull skips 5) with the best gain per byte until the linears (the folder's tensors give each unit's weights) reach
        the size: a spec for quantize.py --spec and assemble
    widths.py compare  <a.npz> <b.npz> [--docs even|odd]      b against a on the same documents: the paired difference of the KL, its standard error, the documents b wins

--docs even|odd keeps half the documents: fit on one half, compare on the other (a choice made on the documents it is scored on is better than it will be on others).

`assemble` and `run` empty only folders they made themselves (marked by a .widths file), and write none under models/.

spec.json: {"default": 3, "units": {"L12.mlp_down": 4, ...}, "head": 4, "embed": 4}.

A model whose routed experts have a width a layer (scripts/models.py EXPERTS: Inkling, 3 to 6 bits in its NVFP4 layers 0-19; Qwen4, 4 to 6 bits in all 40) has one unit a layer, "L<i>.experts", and its library is
the experts of every layer at each width, as quantize.py's experts/ folders: <lib>/k<k>/layer<i>.safetensors and config.json (<lib>/k<default> holds all the layers, the others the layers with
a unit), and <lib>/art (quantize.py's art/). `assemble` then writes <out>/art and <out>/experts (pack.py's checkpoint and --experts) by links, `run` packs and scores them as above; `designs`,
`fit`, `solve` (the units' GB: the experts of the layers with a unit) and `compare` are the same, with --lo 4 --hi 6; `library` is quantize.py's own run (it codes a layer's width as its format says), except Qwen4's: `library qwen4-35b-a3b <checkpoint> 5,6 <lib dir>` codes the widths of each chunk of its Hessians together (quantize.py --experts-only --keep-hessians) into <lib>/q<k>/experts, the folders <lib>/k<k> link there, and <lib>/k4 and <lib>/art are links to the shipped calibrated 4 bits (made by hand: build/q/qwen4-35b-a3b's experts and art, from calibrate.py); <lib>/ngram.red, a link to the shipped one, goes into every folder `run` packs (pack.py --no-ngram).
"""
import glob
import json
import os
import random
import re
import shutil
import subprocess
import sys

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import models  # noqa: E402

PFX = "model.language_model."
ROOT, PY = models.ROOT, sys.executable


def nunits(m):
    """the layers of a model entry (scripts/models.py) that have units"""
    return m.get("span", m["layers"])

UNIT3 = {"self_attn.qkv_proj": "attn_in", "self_attn.q_proj": "attn_in", "self_attn.k_proj": "attn_in", "self_attn.v_proj": "attn_in", "linear_attn.in_proj_qkv": "attn_in",
         "linear_attn.in_proj_z": "attn_in", "self_attn.o_proj": "attn_out", "linear_attn.out_proj": "attn_out", "mlp.gate_proj": "mlp_in",
         "mlp.up_proj": "mlp_in", "mlp.down_proj": "mlp_down"}
LAYER3 = re.compile(re.escape(PFX) + r"layers\.(\d+)\.(.+)\.tq_(?:words|scale)$")


MARK = ".widths"   # in every folder made here: the only non-empty ones ever removed


def fresh_dir(path):
    """an empty folder at `path`, in place of one made here before; never one under models/ (shared, mapped by servers) or one holding anyone else's files"""
    models_dir = os.path.join(ROOT, "models")   # not $MODELS_DIR: that may well be build/models, where new files belong
    for f in (os.path.abspath, os.path.realpath):
        if (f(path) + os.sep).startswith(f(models_dir) + os.sep):
            sys.exit(f"{path}: under {models_dir}, take another folder")
    if os.path.lexists(path):
        if os.path.islink(path) or not os.path.isdir(path) or (os.listdir(path) and not os.path.exists(os.path.join(path, MARK))):
            sys.exit(f"{path}: not a folder widths.py made (no {MARK} in it): remove it, or take another")
        shutil.rmtree(path)
    os.makedirs(path)
    open(os.path.join(path, MARK), "w").close()


def _names(path):
    with safe_open(path, "pt") as h:
        return set(h.keys())


def assemble(model, lib, spec, out):
    """the art folder for pack.py from the width folders of a library: a layer whose four units come from one width is that folder's file (linked), the others are written"""
    if model not in MODELS:
        sys.exit(f"no library layout for {model} yet: {sorted(MODELS)}")
    if MODELS[model]["classes"] == models.EXPERTS:
        return assemble_experts(model, lib, spec, out)
    spec = json.load(open(spec))
    default, units, head = spec["default"], spec.get("units", {}), spec.get("head", spec["default"])
    d = lambda k: os.path.join(lib, "q3", f"k{k}") if os.path.isdir(os.path.join(lib, "q3", f"k{k}")) else os.path.join(lib, "q3", f"k{k}a")   # k<k>a, k<k>b: some kinds, some layers only
    def shard(k, name, need):
        """the file of layer shard `name` at width k holding the tensors `need`: k<k>, then k<k>a, k<k>b"""
        for suffix in ("", "a", "b"):
            p = os.path.join(lib, "q3", f"k{k}{suffix}", name)
            if os.path.exists(p) and set(need) <= _names(p):
                return p
        raise SystemExit(f"layer {name}: no library shard at {k} bits with {sorted(need)[:2]}")
    # tokenizer, rest, embedding, config: from the default's folder, or (a library whose width folders hold layers only: Muse-Glimmer's 3 bits) the first complete one
    ref = next(p for p in (d(k) for k in (default, 4, 3, 5)) if os.path.exists(os.path.join(p, "model-rest.safetensors")))
    def whole(name, tensor, k, first):
        """the file `name` (lm_head or the embedding) coded at k bits: from the folders `first`, else any that has it at that width"""
        q3 = os.path.join(lib, "q3")
        for folder in [os.path.join(q3, f) for f in first] + [ref] + sorted(glob.glob(os.path.join(q3, "*"))):
            p = os.path.join(folder, name)
            if os.path.exists(p):
                with safe_open(p, "pt") as h:
                    if h.get_slice(tensor).get_shape()[-1] == 8 * k:
                        return p
        sys.exit(f"no {name} at {k} bits in {q3}: add it as {q3}/{first[0]}/{name}")
    head_file = whole("model-head.safetensors", "lm_head.tq_words", head, (f"h{head}", f"k{head}", f"k{head}a")) if "head" in spec else os.path.join(ref, "model-head.safetensors")
    embed = spec.get("embed", 3 if model == "qwen3_8-27b" else None)   # lm_head is read every step, the embedding one row a token
    embed_file = os.path.join(ref, "model-embed.safetensors") if embed is None else whole("model-embed.safetensors", PFX + "embed_tokens.tq_words", embed, (f"e{embed}",))
    fresh_dir(out)
    for p in os.listdir(ref):   # the layers, the head, the embedding and the config follow
        if not (p.startswith(("model-L", "model-head", "model-embed", ".")) or p == "config.json") and os.path.isfile(os.path.join(ref, p)):
            os.link(os.path.join(ref, p), os.path.join(out, p))
    os.link(head_file, os.path.join(out, "model-head.safetensors"))
    os.link(embed_file, os.path.join(out, "model-embed.safetensors"))
    signed, counts = set(), {}
    cfgs = {}

    def cfg(k):
        if k not in cfgs:
            cfgs[k] = json.load(open(os.path.join(d(k), "config.json")))
        return cfgs[k]
    for f in sorted(glob.glob(os.path.join(ref, "model-L*.safetensors"))):
        layer = int(os.path.basename(f)[7:9])
        with safe_open(f, "pt") as h:
            names = list(h.keys())
        ks = {u: units.get(f"L{layer}.{u}", default) for u in ("attn_in", "attn_out", "mlp_in", "mlp_down")}
        for u, k in ks.items():
            counts[k] = counts.get(k, 0) + 1
        by_unit = {}
        for n in names:
            by_unit.setdefault(UNIT3[LAYER3.match(n)[2]], []).append(n)
        one = os.path.join(d(ks[next(iter(by_unit))]), os.path.basename(f))
        if len({ks[u] for u in by_unit}) == 1 and os.path.exists(one) and _names(one) == set(names):
            os.link(one, os.path.join(out, os.path.basename(f)))
        else:
            t = {}
            for u, ns in by_unit.items():
                with safe_open(shard(ks[u], os.path.basename(f), ns), "pt") as h:
                    t.update({n: h.get_tensor(n) for n in ns})
            save_file(t, os.path.join(out, os.path.basename(f)), metadata={"format": "pt"})
        for u, k in ks.items():   # the signed output projections of the width they were coded at: the sidecar of the shard the unit came from
            if u == "attn_out":
                src = shard(k, os.path.basename(f), by_unit[u])
                signed.update(st for st in json.load(open(src + ".json"))["signed"] if st.startswith(f"layers.{layer}."))
    c = json.load(open(os.path.join(ref, "config.json")))
    (c["quantization_config"]["rotation"] if "quantization_config" in c else c["rotation"])["signed"] = sorted(signed)
    json.dump(c, open(os.path.join(out, "config.json"), "w"), indent=2)
    print(f"[widths] {out}: units by width {dict(sorted(counts.items()))}, head k{head}", flush=True)


MODELS = {m: v for m, v in models.MODELS.items() if v["classes"]}   # the models with a library layout (scripts/models.py)


FIXED = 4   # the width folder that holds every layer as shipped


def assemble_experts(model, lib, spec, out):
    """<out>/art (pack.py's checkpoint: <lib>/art, linked) and <out>/experts (--experts): layer i's experts linked from <lib>/k<k>, k the width of its unit (the spec's, else its default); the layers
    past the units have the default's one"""
    spec = json.load(open(spec))
    default, units, counts = spec["default"], spec.get("units", {}), {}
    fresh_dir(out)
    os.makedirs(os.path.join(out, "experts"))
    art = os.path.join(lib, "art")
    for dp, _, fs in os.walk(art):
        dst = os.path.join(out, "art", os.path.relpath(dp, art))
        os.makedirs(dst, exist_ok=True)
        for f in fs:
            os.link(os.path.join(dp, f), os.path.join(dst, f))
    for l in range(MODELS[model]["layers"]):
        fixed = l >= nunits(MODELS[model])   # the layers past the units are the shipped ones, which the first width's folder holds whole
        k = FIXED if fixed else units.get(f"L{l}.experts", default)
        os.link(os.path.join(lib, f"k{k}", f"layer{l}.safetensors"), os.path.join(out, "experts", f"layer{l}.safetensors"))
        counts["shipped" if fixed else k] = counts.get("shipped" if fixed else k, 0) + 1
    shutil.copy(os.path.join(lib, f"k{FIXED}", "config.json"), os.path.join(out, "experts", "config.json"))
    print(f"[widths] {out}: layers by width {dict(sorted(counts.items(), key=str))}", flush=True)


def unit_params(folder):
    """{"L<i>.<class>": weights} of a quantize.py output folder (a .tq_words tensor holds 256 weights for each index but its last)"""
    out = {}
    for f in sorted(glob.glob(os.path.join(folder, "layer*.safetensors"))):   # an experts folder: a unit a layer
        with safe_open(f, "pt") as h:
            for n in h.keys():
                if n.endswith("tq_words"):
                    u = f"L{int(os.path.basename(f)[5:-len('.safetensors')])}.experts"
                    out[u] = out.get(u, 0) + int(np.prod(h.get_slice(n).get_shape()[:-1])) * 256
    for f in sorted(glob.glob(os.path.join(folder, "model-L*.safetensors"))):
        with safe_open(f, "pt") as h:
            for n in h.keys():
                m = LAYER3.match(n)
                if m and n.endswith("tq_words"):
                    u = f"L{m[1]}.{UNIT3[m[2]]}"
                    out[u] = out.get(u, 0) + int(np.prod(h.get_slice(n).get_shape()[:-1])) * 256
    return out


def docs_of(n, which):
    return np.arange(n) if which is None else np.arange(n)[{"even": 0, "odd": 1}[which]::2]


def builds(model, d, levels, which):
    """([(tag, {unit: width} of the units above the lowest width, KL)], (head, embed)) of the builds of dir d whose widths are all among `levels`, with one head and embedding width (the commonest):
    KL = the rows-weighted mean over the documents"""
    m, found, lo = MODELS[model], [], levels[0]
    for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
        tag = f[:-4]
        if not os.path.exists(tag + ".json"):
            continue
        sp = json.load(open(tag + ".json"))
        w = {f"L{l}.{c}": sp.get("units", {}).get(f"L{l}.{c}", sp["default"]) for l in range(nunits(m)) for c in m["classes"]}
        if not set(w.values()) <= set(levels):
            continue
        z = np.load(f)
        i = docs_of(len(z["kl"]), which)
        found.append((os.path.basename(tag), {u: k for u, k in w.items() if k != lo}, float(np.average(z["kl"][i], weights=z["rows"][i])), (sp.get("head"), sp.get("embed"))))
    if not found:
        sys.exit(f"{d}: no build with units at {levels} bits only")
    common = max({x[3] for x in found}, key=[x[3] for x in found].count)
    skipped = [x[0] for x in found if x[3] != common]
    if skipped:
        print(f"[widths] head, embed {common} in {len(found) - len(skipped)} builds; left out (other head or embedding widths): {len(skipped)}")
    return [x[:3] for x in found if x[3] == common], common


def hats(K, layers):
    """the layer's weights on K knots along the depth (piecewise linear)"""
    kn, H = np.linspace(0, layers - 1, K), np.zeros((layers, K))
    for l in range(layers):
        j = min(np.searchsorted(kn, l, side="right") - 1, K - 2)
        t = (l - kn[j]) / (kn[j + 1] - kn[j])
        H[l, j], H[l, j + 1] = 1 - t, t
    return H


def features(at, model, H, upper):
    """the knot features of a build: for each width above the lowest and each class, the layers at that width on their hats (at: {unit: width} of the units above the lowest)"""
    m = MODELS[model]
    X = np.zeros((len(upper) * len(m["classes"]), H.shape[1]))
    for ui, w in enumerate(upper):
        for ci, c in enumerate(m["classes"]):
            for l in range(nunits(m)):
                if at.get(f"L{l}.{c}") == w:
                    X[ui * len(m["classes"]) + ci] += H[l]
    return X.ravel()


def ridge(X, y, nc, K, lam):
    """intercept and nc x K knot values; the penalty is on the second differences along the depth: a smooth profile"""
    X1 = np.hstack([np.ones((len(X), 1)), X])
    D = np.zeros((nc * (K - 2), nc * K))
    for ci in range(nc):
        for j in range(K - 2):
            D[ci * (K - 2) + j, ci * K + j:ci * K + j + 3] = (1, -2, 1)
    R = np.zeros((nc * K + 1,) * 2)
    R[1:, 1:] = D.T @ D * lam + 1e-8 * np.eye(nc * K)
    return np.linalg.solve(X1.T @ X1 + R, X1.T @ y)


def fit(model, d, levels, which, holdout):
    data, _ = builds(model, d, levels, which)
    upper = levels[1:]
    y, nc, layers = np.array([x[2] for x in data]), len(MODELS[model]["classes"]) * len(upper), nunits(MODELS[model])
    print(f"{len(data)} builds")
    for K in (4, 6, 8, 12):
        H = hats(K, layers)
        X = np.array([features(x[1], model, H, upper) for x in data])
        for lam in (0, 1, 10, 1e2, 1e3, 1e4):
            err = []
            for i, x in enumerate(data):
                if not holdout or x[0].startswith(holdout):
                    m = np.ones(len(data), bool)
                    m[i] = False
                    err.append(np.r_[1, X[i]] @ ridge(X[m], y[m], nc, K, lam) - y[i])
            print(f"K={K:2d} lam={lam:g}: leave-one-out rmse {np.sqrt(np.mean(np.square(err))):.6f} ({len(err)} builds)")


def hull(pts):
    """the upper concave hull of (bytes, gain) points sorted by bytes, from the first: [(bytes, gain, width)], so the steps along it have falling gain per byte"""
    h = []
    for p in pts:
        while len(h) >= 2 and (h[-1][1] - h[-2][1]) * (p[0] - h[-1][0]) <= (p[1] - h[-1][1]) * (h[-1][0] - h[-2][0]):
            h.pop()
        h.append(p)
    return h


def solve(model, d, hi_dir, gb, out, levels, K, lam, head, embed, which):
    (data, common), m = builds(model, d, levels, which), MODELS[model]
    lo, upper = levels[0], levels[1:]
    nc, H = len(m["classes"]), hats(K, nunits(m))
    X, y = np.array([features(x[1], model, H, upper) for x in data]), np.array([x[2] for x in data])
    c = ridge(X, y, nc * len(upper), K, lam)
    g = c[1:].reshape(nc * len(upper), K)   # the KL change of a unit at each width above the lowest, at each knot (negative: better)
    par = unit_params(hi_dir)
    want = gb * 1e9 - sum(par.values()) * lo / 8
    if want < 0:
        sys.exit(f"{gb} GB is below the units at {lo} bits ({sum(par.values()) * lo / 8 / 1e9:.3f} GB)")
    steps = []   # (gain per byte, unit, width, bytes, gain) of each step along a unit's hull
    for ci, cl in enumerate(m["classes"]):
        for l in range(nunits(m)):
            u = f"L{l}.{cl}"
            pts = [(0.0, 0.0, lo)] + [(par[u] * (w - lo) / 8, -float(H[l] @ g[ui * nc + ci]), w) for ui, w in enumerate(upper)]
            h = hull(pts)
            for a, b in zip(h, h[1:]):
                if b[1] > a[1]:
                    steps.append(((b[1] - a[1]) / (b[0] - a[0]), u, b[2], b[0] - a[0], b[1] - a[1]))
    units, used, pred, dead = {}, 0.0, c[0], set()
    for _, u, w, nb, ng in sorted(steps, reverse=True):
        if u in dead:
            continue
        if used + nb <= want:
            units[u], used, pred = w, used + nb, pred - ng
        else:
            dead.add(u)   # a unit's later steps need this one
    spec = {"default": lo, "units": units}
    spec.update({k: v for k, v in (("head", head), ("embed", embed)) if v})
    json.dump(spec, open(out, "w"), indent=1)
    counts = {w: sum(1 for k in units.values() if k == w) for w in upper}
    print(f"{out}: units above {lo} bits {counts}, {(sum(par.values()) * lo / 8 + used) / 1e9:.3f} GB; the model's KL of it {pred:.5f} at head, embed {common}"
          f" (optimistic: the units were picked for their fitted gain, by about 0.002 on Qwen3.8; measure the build)")


def compare(a, b, which):
    za, zb = np.load(a), np.load(b)
    i = docs_of(len(za["kl"]), which)
    w, da = za["rows"][i].astype(float), zb["kl"][i] - za["kl"][i]
    mean = np.average(da, weights=w)
    se = np.sqrt(np.average((da - mean) ** 2, weights=w) / len(i))
    print(f"KL {np.average(za['kl'][i], weights=w):.5f} -> {np.average(zb['kl'][i], weights=w):.5f}: difference {mean:+.5f} ({mean / np.average(za['kl'][i], weights=w) * 100:+.1f} %), "
          f"{mean / se:+.1f} standard errors, b better on {100 * np.mean(da < 0):.0f} % of {len(i)} documents; top-1 "
          f"{100 * np.average(za['top1'][i], weights=w):.2f} -> {100 * np.average(zb['top1'][i], weights=w):.2f} %")


def _sh(*cmd):
    print("[widths]", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT)


def _coded(out, layer, bits):
    meta = os.path.join(out, f"model-L{layer:02d}.safetensors.json")
    if not os.path.exists(meta):
        return False
    m = json.load(open(meta))
    return m.get("cal") and set(m["bits"].values()) == {bits}


def library(model, checkpoint, bits, out, first, last, per, hess):
    if "ROCR_VISIBLE_DEVICES" not in os.environ:
        sys.exit("set ROCR_VISIBLE_DEVICES to one free card (amd-smi process shows which)")
    last = last or MODELS[model]["layers"]
    docs = os.path.join(ROOT, "build", "calib", model)
    hess = hess or os.path.join(ROOT, "build", "hess", model + f"-k{bits}-{first}")
    for a0 in range(first, last, per):
        b0 = min(a0 + per, last)
        if all(_coded(out, i, bits) for i in range(a0, b0)):
            continue
        if not all(os.path.exists(os.path.join(hess, f"layer{i}.safetensors")) for i in range(a0, b0)):
            _sh(PY, f"{ROOT}/scripts/ref.py", "calibrate", model, checkpoint, docs, "--out", hess, "--device", "cuda:0", "--layers", f"{a0}:{b0}")
        _sh(PY, f"{ROOT}/scripts/quantize.py", model, checkpoint, out, "--bits", bits, "--hessians", hess, "--from-layer", a0, "--layers", b0, "--linears-only")
        for i in range(a0, b0):
            os.remove(os.path.join(hess, f"layer{i}.safetensors"))


def experts_library(model, checkpoint, widths, lib, first, last, hess):
    """Qwen4's experts at each of `widths` for the layers first..last-1, a chunk of models.py's `per` layers at a time: the chunk's Hessians (ref.py calibrate; 4.6 GB a layer, so a chunk
    and not the model) coded at every width missing, then dropped; <lib>/q<k>/experts holds the layers, <lib>/k<k> links to it"""
    if "ROCR_VISIBLE_DEVICES" not in os.environ:
        sys.exit("set ROCR_VISIBLE_DEVICES to one free card (amd-smi process shows which)")
    per, last = MODELS[model]["per"], last or MODELS[model]["layers"]
    docs, hess = os.path.join(ROOT, "build", "calib", model), hess or os.path.join(ROOT, "build", "hess", f"{model}-lib-{first}")
    layer = lambda k, i: os.path.join(lib, f"q{k}", "experts", f"layer{i}.safetensors")
    for a0 in range(first, last, per):
        b0 = min(a0 + per, last)
        todo = [k for k in widths if not all(os.path.exists(layer(k, i)) for i in range(a0, b0))]
        if not todo:
            continue
        files = [os.path.join(hess, f"layer{i}.safetensors") for i in range(a0, b0)]
        if not all(os.path.exists(f) and any(n.startswith("experts.") for n in _names(f)) for f in files):   # a file with its experts dropped has only the dense Hessians
            _sh(PY, f"{ROOT}/scripts/ref.py", "calibrate", model, checkpoint, docs, "--out", hess, "--device", "cuda:0", "--layers", f"{a0}:{b0}")
        for k in todo:
            _sh(PY, f"{ROOT}/scripts/quantize.py", model, checkpoint, os.path.join(lib, f"q{k}"), "--bits", k, "--hessians", hess, "--experts-only", f"{a0}:{b0}", "--from-layer", first,
                *(["--keep-hessians"] if k != todo[-1] else []))
        for f in files:
            os.remove(f)
    for k in widths:
        if os.path.isdir(os.path.join(lib, f"q{k}", "experts")) and not os.path.lexists(os.path.join(lib, f"k{k}")):
            os.symlink(os.path.join(f"q{k}", "experts"), os.path.join(lib, f"k{k}"))


def designs(model, d, nrand, seed, levels):
    L, classes, lo, upper = nunits(MODELS[model]), MODELS[model]["classes"], levels[0], levels[1:]
    units = lambda ls, cs, w: {f"L{l}.{c}": w for l in ls for c in cs}
    out = {f"all{lo}": {}, **{f"all{w}": units(range(L), classes, w) for w in upper}}
    for w in upper:
        sfx = f"-w{w}" if len(upper) > 1 else ""   # two widths: the dense search's tags
        for c in classes:
            if len(classes) > 1:   # one class alone is all{w}
                out[f"class-{c}{sfx}"] = units(range(L), [c], w)
            for b in range(4):
                out[f"band-{c}-{b}{sfx}"] = units(range(b * L // 4, (b + 1) * L // 4), [c], w)
    rng = random.Random(seed)
    every = [f"L{l}.{c}" for l in range(L) for c in classes]
    for i in range(nrand):
        if len(upper) == 1:   # half of the units at the higher width
            out[f"rand-{seed}-{i:02d}"] = {u: upper[0] for u in rng.sample(every, len(every) // 2)}
        else:   # every unit at a width of its own
            out[f"rand-{seed}-{i:02d}"] = {u: w for u in every if (w := rng.choice(levels)) != lo}
    os.makedirs(d, exist_ok=True)
    for tag, u in out.items():
        json.dump({"default": lo, "units": u}, open(os.path.join(d, tag + ".json"), "w"), indent=1)
    print(f"{len(out)} designs in {d}")


def worker(model, lib, d, work, i, n):
    tags = sorted(os.path.basename(f)[:-5] for f in glob.glob(os.path.join(d, "*.json")))
    for tag in tags[i::n]:
        if os.path.exists(os.path.join(d, tag + ".npz")):
            continue
        art, folder = os.path.join(work, "art"), os.path.join(work, model)
        fresh_dir(folder)
        print(f"[widths] {tag}", flush=True)
        _sh(PY, f"{ROOT}/scripts/widths.py", "assemble", model, lib, os.path.join(d, tag + ".json"), art)
        if MODELS[model]["classes"] == models.EXPERTS:
            ngram = os.path.join(lib, "ngram.red")   # Qwen4's n-gram table: no width changes it, so a folder links the one file
            _sh("python3", f"{ROOT}/scripts/pack.py", model, os.path.join(art, "art"), folder, "--experts", os.path.join(art, "experts"), *(["--no-ngram"] if os.path.exists(ngram) else []))
            if os.path.exists(ngram):
                os.link(ngram, os.path.join(folder, "ngram.red"))
        else:
            _sh("python3", f"{ROOT}/scripts/pack.py", model, art, folder)
        shutil.rmtree(art)
        _sh(PY, f"{ROOT}/scripts/ref.py", "score", folder, os.path.join(d, tag + ".npz"))
        shutil.rmtree(folder)


def main(a):
    opt = {x: a[i + 1] for i, x in enumerate(a) if x.startswith("--") and i + 1 < len(a)}
    pos = [x for i, x in enumerate(a[1:], 1) if not x.startswith("--") and not a[i - 1].startswith("--")]
    levels = sorted(int(w) for w in opt["--widths"].split(",")) if "--widths" in opt else [int(opt.get("--lo", 3)), int(opt.get("--hi", 4))]
    which = opt.get("--docs")
    if which not in (None, "even", "odd"):
        sys.exit(__doc__)
    if pos[:1] == ["library"] and len(pos) == 5 and pos[1] in MODELS and MODELS[pos[1]]["classes"] == models.EXPERTS and MODELS[pos[1]]["per"] > 1:
        experts_library(pos[1], pos[2], [int(k) for k in pos[3].split(",")], pos[4], int(opt.get("--first", 0)), int(opt.get("--last", 0)), opt.get("--hess"))
    elif pos[:1] == ["library"] and len(pos) == 5 and pos[1] in MODELS and MODELS[pos[1]]["classes"] == models.EXPERTS:
        sys.exit(f"{pos[1]}'s library is quantize.py's experts/ folders at each width, <lib>/k<k> (the module's header)")
    elif pos[:1] == ["library"] and len(pos) == 5 and pos[1] in MODELS:
        library(pos[1], pos[2], int(pos[3]), pos[4], int(opt.get("--first", 0)), int(opt.get("--last", 0)), int(opt.get("--per", 8)), opt.get("--hess"))
    elif pos[:1] == ["designs"] and len(pos) == 3 and pos[1] in MODELS:
        designs(pos[1], pos[2], int(opt.get("--random", 40)), int(opt.get("--seed", 1)), levels)
    elif pos[:1] == ["run"] and len(pos) == 5 and pos[1] in MODELS:
        worker(pos[1], pos[2], pos[3], pos[4], int(opt.get("--worker", 0)), int(opt.get("--of", 1)))
    elif pos[:1] == ["assemble"] and len(pos) == 5:
        assemble(*pos[1:])
    elif pos[:1] == ["fit"] and len(pos) == 3 and pos[1] in MODELS:
        fit(pos[1], pos[2], levels, which, tuple(opt["--holdout"].split(",")) if "--holdout" in opt else None)
    elif pos[:1] == ["solve"] and len(pos) == 6 and pos[1] in MODELS:
        solve(pos[1], pos[2], pos[3], float(pos[4]), pos[5], levels, int(opt.get("--K", 6)), float(opt.get("--lam", 10)),
              int(opt["--head"]) if "--head" in opt else None, int(opt["--embed"]) if "--embed" in opt else None, which)
    elif pos[:1] == ["compare"] and len(pos) == 3:
        compare(pos[1], pos[2], which)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
