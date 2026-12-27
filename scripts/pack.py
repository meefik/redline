#!/usr/bin/env python3
"""Pack a model's checkpoint into a folder of .red files (the format: AGENTS.md, Reference, "The .red format").

    pack.py qwen3_8-27b    <tq checkpoint> <out dir> [--drafter <drafter tq dir>]
    pack.py muse-glimmer-1_5-30b <tq checkpoint> <out dir> [--drafter <drafter tq dir>]
    pack.py inkling-2-mini <tq checkpoint> <out dir> --experts <tq experts dir> [--drafter <DFlash2 drafter dir>]   (quantize.py's art/, experts/, drafter/)
    pack.py qwen4-35b-a3b  <tq checkpoint> <out dir> --experts <tq experts dir> [--drafter <DFlash2 drafter dir>]   (quantize.py's art/, experts/, drafter/)
    pack.py qwen4-35b-a3b ... --no-ngram                         (everything but ngram.red)
    pack.py <model> <out dir> --drafter-only <drafter tq dir>   (rewrites <out dir>/drafter.red beside its core.red: the drafter is its own file)
    pack.py qwen4-35b-a3b <out dir> --ngram-only <art dir>      (the same for ngram.red, from quantize.py's --ngram-only art/)
    pack.py <qwen3_8-27b | qwen4-35b-a3b | muse-glimmer-1_5-30b> <out dir> --vision-only <vision dir>
                                                              (vision.red, from quantize.py's --vision-only vision/)

Only the container is built here, so what the engine runs as trellis codes (Qwen3.8's linears; Qwen4's and Inkling's routed experts, dense projections, head and
embedding) must already be quantized. Tensors are copied byte for byte under their checkpoint names (without `model.language_model.` / `model.llm.`;
the vision tower is left out: it has a part of its own, --vision-only). Writes core.red (stamped with meta.core_id), and where the model has them drafter.red and ngram.red. Standard library only.
"""
import glob
import hashlib
import json
import math
import os
import struct
import sys
import unicodedata

MAGIC, VERSION, ALIGN, CHUNK = b"REDLINE\0", 3, 4096, 64 << 20
HEADER = struct.Struct("<8sIIQQQIIHHHHHH4x")
ENTRY = struct.Struct("<88sII4QQQ")
DTYPES = {"U8": 0, "BF16": 1, "F32": 2, "I32": 3, "F8_E4M3": 4, "I64": 5}
SIZE = (1, 2, 4, 4, 1, 8)
SIGNED, HOST = 1 << 8, 1 << 9
MAD = [16078309, 482661503]   # the rl6 code's constants
MERGED = {   # Qwen3.8: merged module -> members, in row order
    "self_attn.qkv_proj": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "linear_attn.in_proj_qkvz": ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"),
    "mlp.gate_up_proj": ("mlp.gate_proj", "mlp.up_proj"),
}
TQ = (".tq_words", ".tq_scale")
NGRAM = ".ple.ple_embedding.ngram_embedding."


def sources(d, rename, pattern="*.safetensors"):
    """{name: [(file, offset, nbytes, dtype, shape)]} over the safetensors of `d`; rename(name) -> the name stored, or None to leave a tensor out"""
    out = {}
    for p in sorted(glob.glob(os.path.join(d, pattern))):
        with open(p, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        hdr.pop("__metadata__", None)
        for name, v in hdr.items():
            name = rename(name)
            if name is None:
                continue
            if v["dtype"] not in DTYPES or name in out:
                raise ValueError(f"{name}: unsupported dtype or duplicate")
            a, b = v["data_offsets"]
            out[name] = [(p, 8 + n + a, b - a, DTYPES[v["dtype"]], tuple(v["shape"]))]
    if not out:
        raise ValueError(f"{d}: no tensors")
    return out


def strip(*prefixes, keep=(), skip=()):
    """a rename that drops the vision tower and the `skip` prefixes, strips a prefix, and refuses a name it does not know"""
    def rename(name):
        if ".visual." in name or name.startswith(("model.visual.",) + skip):
            return None
        for p in prefixes:
            if name.startswith(p):
                return name[len(p):]
        if name.startswith(keep):
            return name
        raise ValueError(f"unsupported tensor {name!r}")
    return rename


def merge(src):
    """Qwen3.8: the members of a merged module as the pieces of one tensor"""
    out, used = {}, set()
    for l in sorted({n.split(".", 2)[1] for n in src if n.startswith("layers.")}, key=int):
        p = f"layers.{l}."
        for merged, members in MERGED.items():
            if not any(p + m + ".tq_words" in src for m in members):
                continue
            if len({src[p + m + ".tq_words"][0][4][2] for m in members}) != 1:
                raise ValueError(f"{p}{merged}: the members have different widths")
            for s in TQ:
                out[p + merged + s] = sum((src[p + m + s] for m in members), [])
                used.update(p + m + s for m in members)
        for sfx in (".q8", ".q8s"):   # the GDN's b and a projections, 8-bit, as the one matrix [b; a] the engine reads
            ba = [p + "linear_attn.in_proj_b" + sfx, p + "linear_attn.in_proj_a" + sfx]
            if all(n in src for n in ba):
                out[p + "linear_attn.in_proj_ba" + sfx] = src[ba[0]] + src[ba[1]]
                used.update(ba)
    return {**{n: v for n, v in src.items() if n not in used}, **out}


def ranges(pairs):
    """sorted (code point, value) -> flat (lo, hi, value) triples of runs of equal value"""
    out = []
    for cp, v in pairs:
        if out and out[-1][1] + 1 == cp and out[-1][2] == v:
            out[-1][1] = cp
        else:
            out.append([cp, cp, v])
    return [x for t in out for x in t]


def tok_blobs(vocab, added, merges, nfc=False, case=False):
    """the tok.* tensors: vocabulary (a token a line), merges, special and added ids, the Unicode classes (`case` adds Lu / Lt = 8, Ll = 16) and,
    with `nfc`, the NFC tables"""
    toks = {i: t for t, i in vocab.items()}
    for a in added:
        toks[a["id"]] = a["content"]
    lines = [toks.get(i, "") for i in range(max(toks) + 1)]
    if any("\n" in t for t in lines):
        raise ValueError("a token contains a newline")
    cls, ccc, dec_idx, dec_data, comp = [], [], [], [], []
    for cp in range(0x110000):
        c = chr(cp)
        cat = unicodedata.category(c)
        bits = {"L": 1, "M": 2, "N": 4}.get(cat[0], 0) | ({"Lu": 8, "Lt": 8, "Ll": 16}.get(cat, 0) if case else 0)
        if bits:
            cls.append((cp, bits))
        if not nfc:
            continue
        if unicodedata.combining(c):
            ccc.append((cp, unicodedata.combining(c)))
        if 0xAC00 <= cp <= 0xD7A3:   # Hangul syllables are algorithmic
            continue
        dec = unicodedata.normalize("NFD", c)
        if dec != c:
            dec_idx += [cp, len(dec_data), len(dec)]
            dec_data += [ord(x) for x in dec]
        one = unicodedata.decomposition(c)
        if one and not one.startswith("<"):
            x = [int(h, 16) for h in one.split()]
            if len(x) == 2 and unicodedata.normalize("NFC", chr(x[0]) + chr(x[1])) == c:
                comp.append((x[0], x[1], cp))
    i32 = lambda v: (struct.pack(f"<{len(v)}i", *v), 3)
    out = {"tok.vocab": ("\n".join(lines).encode(), 0), "tok.merges": (merges.encode(), 0),
           "tok.special": i32(sorted(a["id"] for a in added if a["special"])), "tok.added": i32(sorted(a["id"] for a in added)),
           "tok.cls": i32(ranges(cls))}
    if nfc:
        out.update({"tok.ccc": i32(ranges(ccc)), "tok.dec_idx": i32(dec_idx), "tok.dec_data": i32(dec_data),
                    "tok.comp": i32([x for t in sorted(comp) for x in t])})
    return out


def bpe_files(d, **kw):
    """the tokenizer of a folder holding vocab.json, merges.txt and tokenizer.json (the added tokens)"""
    vocab = json.load(open(os.path.join(d, "vocab.json"), encoding="utf-8"))
    added = json.load(open(os.path.join(d, "tokenizer.json"), encoding="utf-8"))["added_tokens"]
    merges = open(os.path.join(d, "merges.txt"), encoding="utf-8").read()
    if merges.startswith("#version"):
        merges = merges.split("\n", 1)[1]
    return tok_blobs(vocab, added, merges.rstrip("\n"), **kw)


def tq_config(d, bits=None):   # bits: None, or the widths the config's "bits" may be
    """the trellis of a checkpoint's config.json, if it is the rl6 / L16 / T256 / block-128 one the engine implements: (quantization_config, rotation)"""
    q = json.load(open(os.path.join(d, "config.json")))
    q = q.get("quantization_config", q)   # the experts' config is the quantization config itself
    r = q["rotation"]
    if not (q["quant_method"] == "tq" and q["code"] == "rl6" and q["mad"] == MAD and q["L"] == 16 and q["T"] == 256 and r["type"] == "hadamard-block"
            and r["block"] == 128 and not r["signs"] and (bits is None or q["bits"] in bits)):
        raise ValueError(f"{d}: quantization_config is not the supported tq / rl6 / L16 / T256 / block-128 format")
    return q, r


def drafter(path, target_q=None, fn=lambda src: src):
    """{`drafter.` + name: pieces} of a drafter checkpoint (fn merges them), whose trellis (if it has one) must be the target's"""
    if target_q:
        q = json.load(open(os.path.join(path, "config.json")))["quantization_config"]
        if (q["mad"], q["L"], q["T"]) != (target_q["mad"], target_q["L"], target_q["T"]):
            raise ValueError("the drafter must use the target's trellis constants")
    return {"drafter." + n: v for n, v in fn(sources(path, lambda n: n)).items()}


def qwen3(art, drafter_dir=None, **_):
    q, r = tq_config(art)
    src = merge(sources(art, strip("model.language_model.", keep="lm_head.", skip=("mtp.",)), "model-*.safetensors"))
    src.update(drafter(drafter_dir, q, merge))
    consts = (*q["mad"], q["L"], q["T"], r["block"], r.get("seed", 0), q["embed"]["group"])
    return src, bpe_files(art, nfc=True), consts, set(r["signed"])


def glimmer(art, drafter_dir=None, **_):
    """quantize.py's flat checkpoint (as Qwen3.8's), the tokenizer from its tokenizer.json (Inkling's pre-tokenizer: the case bits of the Unicode classes)"""
    q, r = tq_config(art)
    src = merge(sources(art, strip("model.language_model.", keep="lm_head."), "model-*.safetensors"))   # no vision tower: quantize.py left it out
    if drafter_dir:
        src.update(drafter(drafter_dir, q, merge))
    j = json.load(open(os.path.join(art, "tokenizer.json"), encoding="utf-8"))
    merges = "\n".join(m if isinstance(m, str) else " ".join(m) for m in j["model"]["merges"])
    consts = (*q["mad"], q["L"], q["T"], r["block"], r.get("seed", 0), q["embed"]["group"])
    return src, tok_blobs(j["model"]["vocab"], j["added_tokens"], merges, case=True), consts, set(r["signed"])


def inkling(art, drafter_dir=None, experts=None, **_):
    if not experts:
        raise ValueError("Inkling-2-Mini needs --experts")
    experts_q = tq_config(experts)[0]
    src = sources(art, strip("model.llm."))   # quantize.py's art/: the experts (NVFP4 / MXFP8 in the checkpoint) are the trellis ones of --experts
    for p in sorted(glob.glob(os.path.join(experts, "layer*.safetensors"))):
        i = os.path.basename(p)[5:-len(".safetensors")]
        src.update({f"layers.{i}.{n}": v for n, v in sources(experts, lambda n: n, os.path.basename(p)).items()})
    if drafter_dir:
        src.update(drafter(drafter_dir, experts_q, merge))
    j = json.load(open(os.path.join(art, "tokenizer.json"), encoding="utf-8"))
    merges = "\n".join(m if isinstance(m, str) else " ".join(m) for m in j["model"]["merges"])
    return src, tok_blobs(j["model"]["vocab"], j["added_tokens"], merges, case=True), (*MAD, 16, 256, 128, 0, 128), set(json.load(open(os.path.join(art, "signed.json"))))   # the embedding's scales per 128 columns; quantize.py's signed matrices (a model that signs some needs rot_seed 1 here and in model.h: weights_signs)


def ngram_table(shards):
    """{table name: pieces} of the n-gram table's 128 shards, {(prefix, suffix, shard): pieces}"""
    out = {}
    for pfx, suffix in {k[:2] for k in shards}:
        if sorted(j for q, x, j in shards if (q, x) == (pfx, suffix)) != list(range(128)):
            raise ValueError(f"{pfx}: the n-gram table needs shards 0..127")
        out[pfx + NGRAM + suffix] = sum((shards[(pfx, suffix, j)] for j in range(128)), [])
    return out


def qwen4(art, drafter_dir=None, experts=None, **_):
    if not experts:
        raise ValueError("Qwen4 needs --experts")
    experts_q = tq_config(experts, bits=(4, 5, 6))[0]   # a layer's width is its tensors': 4 to 6, the same for its gate_up and down
    src, shards = {}, {}
    for n, v in sources(art, strip("model.language_model.", keep="lm_head.", skip=("mtp.",))).items():   # the MTP head: DFlash2 drafts instead
        if ".mlp.experts." in n:
            continue   # the bf16 experts: replaced by the trellis ones
        if NGRAM + "shard_" in n:
            pfx, rest = n.split(NGRAM)
            j, suffix = rest[len("shard_"):].split(".", 1)   # weight, or q8 / q8s of an 8-bit table
            shards[(pfx, suffix, int(j))] = v
        else:
            src[n] = v
    src.update(ngram_table(shards))
    for p in sorted(glob.glob(os.path.join(experts, "layer*.safetensors"))):
        i = os.path.basename(p)[5:-len(".safetensors")]
        src.update({f"layers.{i}.{n}": v for n, v in sources(experts, lambda n: n, os.path.basename(p)).items()})
    for n, v in src.items():
        if n.endswith(".mlp.experts.gate_up_proj.tq_words") and (v[0][4][3] not in (32, 40, 48) or src[n.replace("gate_up", "down")][0][4][3] != v[0][4][3]):
            raise ValueError(f"{n}: the experts' words are 4 bits (32 words a column), 5 (40) or 6 (48), both tensors of a layer alike")
    if drafter_dir:
        src.update(drafter(drafter_dir, experts_q, merge))
    if "embed_tokens.tq_gscale" not in src:
        raise ValueError(f"{art}: not quantize.py's checkpoint (no trellis embedding)")
    return src, bpe_files(os.path.join(art, "tokenizer-compat")), (*MAD, 16, 256, 128, 0, 128), set()   # the embedding's scales per 128 columns


# model -> (header id, layout, is_host, part of a tensor); a layout gives (tensors {name: pieces}, tok tensors, header constants, signed names)
MODELS = {
    "qwen3_8-27b": (1, qwen3, lambda n: False, lambda n: "drafter" if n.startswith("drafter.") else "core"),
    "muse-glimmer-1_5-30b": (4, glimmer, lambda n: n == "vision.pos_embed.weight", lambda n: "drafter" if n.startswith("drafter.") else "core"),
    "inkling-2-mini": (2, inkling, lambda n: False, lambda n: "drafter" if n.startswith("drafter.") else "core"),
    # the n-gram table is read by lookup from the mapped file: it does not go to the device
    "qwen4-35b-a3b": (3, qwen4, lambda n: NGRAM in n or n == "vision.pos_embed.weight",   # the host interpolates the position table
                      lambda n: "ngram" if NGRAM in n else "drafter" if n.startswith("drafter.") else "core"),
}


def write(path, model, names, tensors, tok, consts, signed, stamp):
    """one .red file: the named tensors, device ones then host ones, then the tokenizer; `stamp` ends it with meta.core_id"""
    mid, _, is_host, _ = MODELS[model]
    names = sorted(names, key=lambda n: (n in tok, is_host(n), n)) + (["meta.core_id"] if stamp else [])
    data_off = -(-(HEADER.size + ENTRY.size * len(names)) // ALIGN) * ALIGN
    entries, h = [], hashlib.sha256()
    with open(path + ".tmp", "wb") as f:
        f.seek(data_off)
        for n in names:
            f.write(b"\0" * (-f.tell() % ALIGN))
            off = f.tell()
            if n == "meta.core_id":
                dt, shape, flags, nb = 0, (32,), 1 | HOST, 32
                f.write(h.digest())
            elif n in tensors:
                pieces = tensors[n]
                dt, shape = pieces[0][3], (sum(p[4][0] for p in pieces),) + pieces[0][4][1:]
                flags = len(shape) | (SIGNED if n.endswith(".tq_words") and n[:-9] in signed else 0) | (HOST if is_host(n) else 0)
                nb = sum(p[2] for p in pieces)
                if nb != SIZE[dt] * math.prod(shape):
                    raise ValueError(f"{n}: byte size does not match shape")
            else:
                blob, dt = tok[n]
                shape, flags, nb = (len(blob) // SIZE[dt],), 1, len(blob)
            if len(shape) > 4 or len(n.encode()) > 87:
                raise ValueError(f"{n}: name or rank too long for the table")
            e = ENTRY.pack(n.encode(), dt, flags, *(shape + (0,) * (4 - len(shape))), 0, nb)
            if n != "meta.core_id":
                h.update(e)   # the id hashes each entry with a zero offset, then its bytes
                if n in tensors:
                    for p, a, pnb, _, _ in tensors[n]:
                        with open(p, "rb") as g:
                            g.seek(a)
                            for left in range(pnb, 0, -CHUNK):
                                b = g.read(min(left, CHUNK))
                                f.write(b)
                                h.update(b)
                else:
                    f.write(tok[n][0])
                    h.update(tok[n][0])
            entries.append(e[:-16] + struct.pack("<QQ", off, nb))
        size = f.tell()
        f.seek(0)
        f.write(HEADER.pack(MAGIC, VERSION, len(names), HEADER.size, data_off, size, *consts, mid))
        f.write(b"".join(entries))
    os.replace(path + ".tmp", path)


def drafter_only(model, out, d):
    """<out>/drafter.red from a drafter checkpoint, with the header constants of the core.red beside it"""
    with open(os.path.join(out, "core.red"), "rb") as f:
        h = HEADER.unpack(f.read(HEADER.size))
    consts = h[6:-1]
    q = {"mad": list(consts[:2]), "L": consts[2], "T": consts[3]}
    src = drafter(d, q, merge)
    write(os.path.join(out, "drafter.red"), model, list(src), src, {}, consts, set(), stamp=False)


def ngram_only(model, out, art):
    """<out>/ngram.red from quantize.py's --ngram-only art/, with the header constants of the core.red beside it"""
    if model != "qwen4-35b-a3b":
        raise ValueError("--ngram-only is Qwen4's")
    with open(os.path.join(out, "core.red"), "rb") as f:
        consts = HEADER.unpack(f.read(HEADER.size))[6:-1]
    shards = {}
    for n, v in sources(art, strip("model.language_model.")).items():
        pfx, rest = n.split(NGRAM)
        j, suffix = rest[len("shard_"):].split(".", 1)
        shards[(pfx, suffix, int(j))] = v
    src = ngram_table(shards)
    write(os.path.join(out, "ngram.red"), model, list(src), src, {}, consts, set(), stamp=False)


def vision_only(model, out, art):
    """<out>/vision.red from quantize.py's --vision-only vision/, with the header constants of the core.red beside it"""
    if model not in ("qwen3_8-27b", "qwen4-35b-a3b", "muse-glimmer-1_5-30b"):
        raise ValueError("--vision-only: this model has no vision tower here")
    with open(os.path.join(out, "core.red"), "rb") as f:
        consts = HEADER.unpack(f.read(HEADER.size))[6:-1]
    src = sources(art, lambda n: n)
    if any(not n.startswith("vision.") for n in src):
        raise ValueError(f"{art}: not quantize.py's --vision-only output")
    write(os.path.join(out, "vision.red"), model, list(src), src, {}, consts, set(), stamp=False)


def main(argv):
    only = {"--drafter-only": drafter_only, "--ngram-only": ngram_only, "--vision-only": vision_only}
    if len(argv) == 5 and argv[1] in MODELS and argv[3] in only:
        return only[argv[3]](argv[1], argv[2], argv[4])
    if len(argv) < 4 or argv[1] not in MODELS:
        sys.exit(__doc__)
    model, art, out = argv[1:4]
    no_ngram = "--no-ngram" in argv   # Qwen4: a width search's folders link the one ngram.red (21 GB), which no width changes
    opts = {}
    for flag, key in (("--drafter", "drafter_dir"), ("--experts", "experts")):
        if flag in argv:
            opts[key] = argv[argv.index(flag) + 1]
    src, tok, consts, signed = MODELS[model][1](art, **opts)
    os.makedirs(out, exist_ok=True)
    for part in ("core", "ngram", "drafter"):
        if part == "ngram" and no_ngram:
            continue
        names = [n for n in src if MODELS[model][3](n) == part]
        if part == "core":
            names += list(tok)
        if names:
            write(os.path.join(out, part + ".red"), model, names, src, tok, consts, signed, stamp=part == "core")


if __name__ == "__main__":
    main(sys.argv)
