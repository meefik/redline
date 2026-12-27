#!/usr/bin/env python3
"""Make a model's `ref.red`, the reference `redline score` compares with (AGENTS.md, Reference, Score).

    ref.py tokens <tokenizer.json> <out dir>                  the ids of tests/corpus/kl-v1 (66 documents) for a tokenizer: tokens.i32 and kld.json
    ref.py record <model> <checkpoint> [--out build/ref/<model>] [--device cuda:0] [--docs 0,5,10] [--overwrite]     the bf16 model's recording (a GPU, hours)
    ref.py record-vision <checkpoint> [--out build/ref/qwen4-35b-a3b-vision] [--device cuda:0] [--overwrite]     Qwen4 with images (tests/corpus/vision-v1; a GPU)
    ref.py calibrate <model> <checkpoint> <docs dir> [--out build/hess/<model>] [--device cuda:0] [--layers 0:8,head] [--docs N]   Hessians for quantize.py --hessians (scripts/gptq.py)
    ref.py score  <model folder> <out.npz> [<reference dir>] [--redline build/redline]    the same documents, per document (KL, top-1, NLL), for paired comparisons
    ref.py pack   <model folder> [<reference dir>] [--redline build/redline] [--out <ref.red>]

`tokens`, `record` and `record-vision` refuse a directory that holds a recording (hours to make) unless given --overwrite.

`pack` takes the documents of the bf16 model's recording (<reference dir>), all 66 of kl-v1, scores the model folder on them with `redline score`, and writes
<model folder>/ref.red: the documents (tokens, the 512 best ids and their half-precision log-probabilities a row, the rows' statistics), the numbers the folder's
weights measured (KL mean, top-1, PPL ratio: `redline score` on the same weights and engine reproduces them; a change to either is a new ref.red), the fixed
texts `redline bench` drafts on, and the `meta.core_id` of the folder's core.red (made by pack.py), which the engine checks.

The reference directory (default build/ref/<model folder's name>) is a recording of the original bf16 model on the corpus: kld.json (format
kld-top-512-tail), tokens.i32, rows.f32 (nll, entropy, tail mass per scored row) and top.bin (per row the 512 best (id i32, log p f32)). It is not published:
`record` makes it from the original checkpoint, layer by layer with transformers' own decoder layers (the models <model> it knows are in RECORDERS). numpy
for `pack`, plus `tokenizers` for `tokens`, plus torch, transformers and safetensors for `record`.
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pack import ALIGN, DTYPES, ENTRY, HEADER, HOST, MAGIC, SIZE, VERSION  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CORPUS = os.path.join(ROOT, "tests", "corpus")
TOP = 512


def tokens(tokenizer_json, out):
    """one document a file of tests/corpus/kl-v1, scored from its first token; its kind (prose, md, code) is the file name's last part"""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tokenizer_json)
    files = sorted(f for f in os.listdir(os.path.join(CORPUS, "kl-v1")) if f.endswith(".txt"))
    ids = [tok.encode(open(os.path.join(CORPUS, "kl-v1", f), encoding="utf-8").read(), add_special_tokens=False).ids for f in files]
    os.makedirs(out, exist_ok=True)
    np.asarray([t for x in ids for t in x], np.int32).tofile(os.path.join(out, "tokens.i32"))
    docs, row0 = [], 0
    for f, x in zip(files, ids):
        docs.append({"source": f[:-4].split("-")[-1], "name": f, "tokens": len(x), "score_from": 0, "row0": row0})
        row0 += len(x) - 1
    json.dump({"format": "kld-top-512-tail", "corpus": "kl-v1", "rows": row0, "docs": docs}, open(os.path.join(out, "kld.json"), "w"), indent=1)
    print(f"{len(files)} documents, {sum(map(len, ids))} tokens -> {out}")


def rows_of(h, tgt, logits, chunk=512):
    """the statistics of the rows `h` [n, d] predict `tgt` [n]: (rows [n, 3] f32: nll of tgt, entropy, probability mass outside the top 512; top ids
    [n, 512] i32; their log p [n, 512] f32). logits(h chunk) -> [chunk, V]; chunks, as a long document's [T, V] f32 logits would not fit beside the weights."""
    import torch
    out = []
    for r in range(0, h.shape[0], chunk):
        logp = torch.log_softmax(logits(h[r:r + chunk]).float(), dim=-1)
        p = logp.exp()
        top_lp, top_id = torch.topk(logp, TOP, dim=-1, sorted=True)
        tail = (p.sum(-1, dtype=torch.float64) - top_lp.double().exp().sum(-1)).clamp_min(0)
        rows = torch.stack([-logp.gather(1, tgt[r:r + chunk, None])[:, 0].double(), -(p * logp).sum(-1, dtype=torch.float64), tail], 1)
        out.append((rows.float().cpu().numpy(), top_id.int().cpu().numpy(), top_lp.cpu().numpy()))
    return [np.concatenate(a) for a in zip(*out)]


def load_into(module, tensors, prefix, device, allow_missing=()):
    sd = {k[len(prefix):]: v.to(device) for k, v in tensors.items() if k.startswith(prefix)}
    missing, unexpected = module.load_state_dict(sd, strict=False, assign=True)
    missing = [k for k in missing if not any(a in k for a in allow_missing)]
    if missing or unexpected:
        raise SystemExit(f"{prefix}: missing {missing[:5]}, unexpected {unexpected[:5]}")


class Shards:
    """a checkpoint's tensors by name prefix, read from its safetensors on demand"""

    def __init__(self, root):
        from safetensors import safe_open
        self.root, self.safe_open, self.map = root, safe_open, {}
        for f in sorted(os.listdir(root)):
            if f.endswith(".safetensors"):
                with safe_open(os.path.join(root, f), framework="pt") as g:
                    self.map.update({k: f for k in g.keys()})

    def get(self, prefix, skip=None):
        by_file = {}
        for k, f in self.map.items():
            if k.startswith(prefix) and not (skip and skip in k):
                by_file.setdefault(f, []).append(k)
        out = {}
        for f, ks in by_file.items():
            with self.safe_open(os.path.join(self.root, f), framework="pt") as g:
                out.update({k: g.get_tensor(k) for k in ks})
        return out


class Recording:
    """the corpus as ids (`tokens`), and the files of a recording written document by document"""

    def __init__(self, tokenizer_json, out, docs):
        tokens(tokenizer_json, out)
        self.out, self.corpus = out, os.path.join(out, "tokens.i32")
        flat, all_docs, off = np.fromfile(self.corpus, np.int32), [], 0
        for d in json.load(open(os.path.join(out, "kld.json")))["docs"]:
            all_docs.append({**d, "ids": flat[off:off + d["tokens"]].tolist()})
            off += d["tokens"]
        self.begin(all_docs, docs, "kl-v1")

    @classmethod
    def of(cls, out, docs, corpus):
        """a recording of documents given as ids (dicts of source, name, ids, score_from), not tokenized from kl-v1"""
        self = cls.__new__(cls)
        os.makedirs(out, exist_ok=True)
        self.out, self.corpus = out, os.path.join(out, "tokens.i32")
        self.begin([{**d, "tokens": len(d["ids"])} for d in docs], None, corpus)
        return self

    def begin(self, all_docs, docs, name):
        out = self.out
        self.docs, self.name = all_docs, name
        self.pick = list(range(len(self.docs))) if docs is None else docs
        self.ids = [self.docs[i]["ids"] for i in self.pick]
        self.man, self.toks, self.row0 = [], [], 0
        self.rows_f, self.top_f = open(os.path.join(out, "rows.f32"), "wb"), open(os.path.join(out, "top.bin"), "wb")

    def add(self, k, rows, top_id, top_lp):
        d, x = self.docs[self.pick[k]], self.ids[k]
        print(f"doc {self.pick[k]} ({d['source']}, {len(x)} tokens): PPL {np.exp(rows[:, 0].mean()):.3f}, entropy {rows[:, 1].mean():.3f}", flush=True)
        self.rows_f.write(rows.astype(np.float32).tobytes())
        self.top_f.write(np.concatenate([top_id.view(np.uint8).reshape(-1, TOP, 4), top_lp.astype(np.float32).view(np.uint8).reshape(-1, TOP, 4)], 2).tobytes())
        self.toks.extend(x)
        self.man.append({"source": d["source"], "name": d["name"], "tokens": len(x), "score_from": d["score_from"], "row0": self.row0, "corpus_doc": self.pick[k]})
        self.row0 += len(rows)

    def finish(self, model, recorder, n_vocab, device):
        import datetime

        import torch
        import transformers
        self.rows_f.close()
        self.top_f.close()
        np.asarray(self.toks, np.int32).tofile(self.corpus)
        h = 0xcbf29ce484222325
        for b in open(self.corpus, "rb").read():
            h = ((h ^ b) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
        json.dump({"format": "kld-top-512-tail", "model": model, "corpus": self.name, "corpus_fnv1a64": f"{h:016x}",
                   "recorder": f"scripts/ref.py, transformers {transformers.__version__}, torch {torch.__version__}: {recorder}",
                   "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                   "created": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                   "n_vocab": n_vocab, "top": TOP, "rows": self.row0, "docs": self.man}, open(os.path.join(self.out, "kld.json"), "w"), indent=1)
        print(f"{self.row0} rows from {len(self.man)} documents -> {self.out}")


# The inputs of the matrices quantize.py codes, as the modules of the reference that read them (a point's module names: the first the layer has; a Hessian is of one input,
# so matrices that read the same one are hooked once). The keys are quantize.py's: Qwen3.8's units, Qwen4's attn_in / attn_out and its experts, Inkling's stems.
POINTS_ATTN = (("attn_in", ("self_attn.q_proj", "linear_attn.in_proj_qkv")), ("attn_out", ("self_attn.o_proj", "linear_attn.out_proj")))
POINTS_DENSE = POINTS_ATTN + (("mlp_in", ("mlp.gate_proj",)), ("mlp_down", ("mlp.down_proj",)))
POINTS = {"qwen3_8-27b": POINTS_DENSE, "muse-glimmer-1_5-30b": POINTS_DENSE, "qwen4-35b-a3b": POINTS_ATTN}
INKLING_STEMS = ("attn.wq_du", "attn.wk_dv", "attn.wv_dv", "attn.gate_attn", "attn.wo_ud")


def attach_points(cal, layer, i, points):
    """hooks on the modules of `layer` (the model's layer i) that read each point's input"""
    def has(n):
        try:
            layer.get_submodule(n)
            return True
        except AttributeError:
            return False
    for key, names in points:
        found = [n for n in names if has(n)]
        if len(found) != 1:
            raise SystemExit(f"layer {i}: expected one of {names} for {key}, found {found}")
        cal.attach(i, key, layer.get_submodule(found[0]))


def find_linear(model, layer, w):
    """the module of the model's layer `layer` whose weight is the checkpoint tensor w (the loader renames modules: the weights tell which)"""
    import torch
    hits = [n for n, m in model.named_modules() if f"layers.{layer}." in n and isinstance(getattr(m, "weight", None), torch.Tensor) and m.weight.shape == w.shape
            and torch.equal(m.weight.data, w.to(m.weight.device))]
    if len(hits) != 1:
        raise SystemExit(f"layer {layer}: {len(hits)} modules hold the checkpoint weight of shape {tuple(w.shape)}: {hits}")
    return model.get_submodule(hits[0])


def calibrate(model, ckpt, docs_dir, out, device, layers, ndocs=None):
    """Hessians of `model`'s matrices from the bf16 reference over the documents of docs_dir (gptq.py docs), by the model's recorder with a Calibrator in place of a recording"""
    import gptq
    sel = None
    if layers:
        sel = set()
        for p in layers.split(","):
            a, _, b = p.partition(":")
            sel |= {"head"} if p == "head" else set(range(int(a), int(b) if b else int(a) + 1))
    cal = gptq.Calibrator(out, gptq.load_docs(docs_dir)[:ndocs], device, layers=sel)   # ndocs: only the first (a smoke run; the 8th is held out)
    RECORDERS[model](ckpt, None, device, None, cal=cal)


def qwen3_family():
    """Qwen3.8-27B's transformers classes and the way its layers are called: the text positions (the three rotary sections share them), the gated delta rule layers take no mask"""
    import torch
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel, Qwen3_5TextRotaryEmbedding

    def run(model, config, i, layer, hx):
        T = hx.shape[1]
        pid = torch.arange(T, device=hx.device).view(1, 1, -1).expand(3, 1, -1)
        mask = None if config.layer_types[i] == "linear_attention" else torch.ones(T, T, dtype=torch.bool, device=hx.device).tril()[None, None]
        return layer(hx, position_embeddings=model.rotary_emb(hx, pid), attention_mask=mask, position_ids=pid)
    return dict(config=Qwen3_5TextConfig, model=Qwen3_5TextModel, rotary=Qwen3_5TextRotaryEmbedding, run=run, points="qwen3_8-27b", logits=lambda head, c: c @ head.T,
                name="Qwen3.8-27B bf16", note="bf16 weights and activations, layer by layer, gated delta rule on transformers' torch path, the head in f32 on the bf16 operands")


def glimmer_family():
    """Muse-Glimmer-1.5-30B: `MuseGlimmerTextDecoderLayer` unchanged. The sliding layers see the 2,048 keys up to the query's own, the global ones (layer_rope_theta 0) all and get
    no position embeddings; the head, the output multiplier and the softcap run in f32 on the bf16 operands (the module's bf16 logits tie rows at the top)"""
    import torch
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextModel, MuseGlimmerTextRotaryEmbedding

    def run(model, config, i, layer, hx):
        T = hx.shape[1]
        pid = torch.arange(T, device=hx.device)[None]
        mask = torch.ones(T, T, dtype=torch.bool, device=hx.device).tril()
        if config.layer_types[i] == "sliding_attention":
            mask &= torch.ones(T, T, dtype=torch.bool, device=hx.device).triu(-(config.sliding_window - 1))
        pos = model.rotary_emb(hx, pid) if config.layer_rope_theta[i] else None
        return layer(hx, position_embeddings=pos, attention_mask=mask[None, None], position_ids=pid)

    def logits(head, c, cfg=None):
        return 20.0 * torch.tanh((c @ head.T) * 0.19611613513818404 / 20.0)
    return dict(config=MuseGlimmerTextConfig, model=MuseGlimmerTextModel, rotary=MuseGlimmerTextRotaryEmbedding, run=run, points="muse-glimmer-1_5-30b", logits=logits,
                name="Muse-Glimmer-1.5-30B bf16", note="bf16 weights and activations, layer by layer, attention with an explicit causal (sliding-window) mask, the head and softcap in f32 on the bf16 operands")


def record_layers(fam, ckpt, out, device, docs, cal=None):
    """A dense model's bf16 checkpoint run a layer at a time over every document (the checkpoint is 52 GB or more, the card 32). The residual streams of all documents
    wait in host memory (13 KB a token) while each layer is read, run (transformers' own decoder layer, unchanged: `fam`) and dropped. The final norm runs in the module;
    the head in f32 on its bf16 operands."""
    import time

    import torch
    P = "model.language_model."
    torch.set_grad_enabled(False)
    device = torch.device(device)
    rec = cal or Recording(os.path.join(ckpt, "tokenizer.json"), out, docs)   # cal: the documents of gptq.py, Hessians instead of a recording
    ids, t0 = rec.ids, time.time()
    cfg = json.load(open(os.path.join(ckpt, "config.json")))["text_config"]
    cfg.pop("model_type", None)
    cfg["dtype"] = "bfloat16"
    config = fam["config"](**cfg)
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            model = fam["model"](config)
    finally:
        torch.set_default_dtype(default)
    model.rotary_emb = fam["rotary"](config=config).to(device)   # a non-persistent buffer: not in the file
    model.eval()
    sh = Shards(ckpt)
    load_into(model, {**sh.get(P + "embed_tokens."), **sh.get(P + "norm.")}, P, device, allow_missing=("layers.", "rotary"))
    head = sh.get("lm_head.")["lm_head.weight"].to(device).float()
    h = [model.embed_tokens(torch.tensor([x], device=device)).cpu() for x in ids]
    print(f"{len(ids)} documents, {sum(map(len, ids))} tokens, {config.num_hidden_layers} layers", flush=True)
    for i in range(config.num_hidden_layers):
        t1 = time.time()
        layer = model.layers[i]
        load_into(layer, sh.get(f"{P}layers.{i}."), f"{P}layers.{i}.", device)
        if cal and cal.wants(i):
            attach_points(cal, layer, i, POINTS[fam["points"]])
        for d, x in enumerate(ids):
            if cal:
                cal.doc(d)
            h[d] = fam["run"](model, config, i, layer, h[d].to(device)).cpu()
        if cal:
            cal.save()
        layer.to("meta")
        print(f"layer {i} ({config.layer_types[i]}): {time.time() - t1:.0f} s", flush=True)
    if cal:
        if cal.wants("head"):
            for k in range(len(ids)):
                cal.doc(k)
                cal.dense(None, "head", model.norm(h[k].to(device))[0])
            cal.save()
        return
    for k, x in enumerate(ids):
        final = model.norm(h[k].to(device))[0]
        if not torch.isfinite(final.float()).all():
            raise SystemExit(f"non-finite final hidden states in document {rec.pick[k]}")
        s0 = rec.docs[rec.pick[k]]["score_from"]
        rec.add(k, *rows_of(final[s0:len(x) - 1].float(), torch.tensor(x[s0 + 1:], device=device), lambda c: fam["logits"](head, c)))
    rec.finish(fam["name"], fam["note"], head.shape[0], device)
    print(f"{time.time() - t0:.0f} s")


def record_qwen3(ckpt, out, device, docs, cal=None):
    """Qwen3.8-27B (the 52 GB checkpoint; the gated delta rule on its torch path)"""
    record_layers(qwen3_family(), ckpt, out, device, docs, cal)


def record_glimmer(ckpt, out, device, docs, cal=None):
    """Muse-Glimmer-1.5-30B (the 60 GB checkpoint)"""
    record_layers(glimmer_family(), ckpt, out, device, docs, cal)


def qwen4_text(ckpt, device):
    """Qwen4's text model on the meta device (a layer's weights are loaded as it runs): (model, config, shards, f32 head, the n-gram table's rows)"""
    import torch
    from pack import sources
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
    from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextModel, Qwen4ExpTextRotaryEmbedding
    P, SHARD = "model.language_model.", "ngram_embedding.shard_"
    torch.set_grad_enabled(False)
    device = torch.device(device)
    cfg = json.load(open(os.path.join(ckpt, "config.json")))["text_config"]
    cfg.pop("model_type", None)
    cfg["dtype"] = "bfloat16"
    config = Qwen4ExpTextConfig(**cfg)
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            model = Qwen4ExpTextModel(config)
    finally:
        torch.set_default_dtype(default)
    model.rotary_emb = Qwen4ExpTextRotaryEmbedding(config=config).to(device)
    model.eval()
    sh = Shards(ckpt)
    load_into(model, {**sh.get(P + "embed_tokens."), **sh.get(P + "hyper_connection_mixer.")}, P, device, allow_missing=("layers.", "rotary"))
    head = sh.get("lm_head.")["lm_head.weight"].to(device).float()

    class NgramRows(torch.nn.Module):
        """the n-gram table's rows from the checkpoint's shards, by memory map: ids [..., k] -> bf16 rows [..., k, 128] (a stand-in for `nn.Embedding`)"""

        def __init__(self):
            super().__init__()
            self.device, self.weight = device, torch.empty(0, device=device)   # the HF code reads the embedding's device
            shards = {int(n.split(SHARD)[1].split(".")[0]): v[0] for n, v in sources(ckpt, lambda n: n if SHARD in n else None).items()}
            if sorted(shards) != list(range(128)):
                raise SystemExit("expected one n-gram table of 128 shards")
            self.maps = [np.memmap(path, dtype=np.uint16, mode="r", offset=off, shape=shape) for path, off, _, _, shape in map(shards.get, range(128))]
            self.rows_per = self.maps[0].shape[0]

        def forward(self, x):
            flat = x.reshape(-1).cpu().numpy().astype(np.int64)
            out = np.empty((len(flat), self.maps[0].shape[1]), np.uint16)
            shard, local = flat // self.rows_per, flat % self.rows_per
            for j in np.unique(shard):
                m = shard == j
                out[m] = self.maps[int(j)][local[m]]
            return torch.from_numpy(out).view(torch.bfloat16).reshape(*x.shape, -1).to(device)

    ngram = NgramRows() if config.ple_layer_ids else None
    return model, config, sh, head, ngram


def qwen4_layers(model, config, sh, ngram, ids, h, device, cal=None, positions=None):
    """every layer over every document, in place in h (streams [1, T, 4 H] in host memory); positions: each document's [3, 1, T] ids (None: 0..T-1)"""
    import time

    import torch
    P, SHARD = "model.language_model.", "ngram_embedding.shard_"
    print(f"{len(ids)} documents, {sum(map(len, ids))} tokens, {config.num_hidden_layers} layers", flush=True)
    for i in range(config.num_hidden_layers):
        t1 = time.time()
        layer = model.layers[i]
        load_into(layer, sh.get(f"{P}layers.{i}.", skip=SHARD), f"{P}layers.{i}.", device, allow_missing=("ngram_embedding",))
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = ngram
        if cal and cal.wants(i):
            attach_points(cal, layer, i, POINTS["qwen4-35b-a3b"])
            cal.attach_experts(i, layer.mlp.experts)
        for d, x in enumerate(ids):
            if cal:
                cal.doc(d)
            T, hx = len(x), h[d].to(device)
            p = torch.arange(T, device=device).view(1, 1, -1).expand(3, 1, -1) if positions is None else positions[d].to(device)
            pos = model.rotary_emb(hx, p)
            mask = torch.arange(T + 1, device=device)[None]   # the indexed layers' mask in transformers 5.27: cumulative valid-token counts (create_compression_mask, no padding)
            h[d] = layer(hx, position_embeddings=pos, attention_mask=mask, conv_mask=None, cache=None, ple_input_ids=torch.tensor([x], device=device)).cpu()
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = None
        if cal:
            cal.save()
        layer.to("meta")
        print(f"layer {i} ({config.layer_types[i]}): {time.time() - t1:.0f} s", flush=True)


def record_qwen4(ckpt, out, device, docs, cal=None):
    """Qwen4-35B-A3B: like Qwen3.8's, with transformers' `Qwen4ExpTextDecoderLayer` (its indexer, experts and the rest unchanged) over the four hyper-connection streams
    of each token (16 KB a token in host memory). The checkpoint is 114 GB, 41 GB of it the n-gram table, whose rows are read by lookup from the checkpoint's
    shards (the 128 shards are consecutive blocks of rows) and never held; the full checkpoint must be on disk. The head runs in f32 on the bf16 operands. Documents above
    2,052 tokens exercise the indexer's sparse selection."""
    import time

    import torch
    torch.set_grad_enabled(False)
    device = torch.device(device)
    rec = cal or Recording(os.path.join(ckpt, "tokenizer-compat", "tokenizer.json"), out, docs)
    ids, t0 = rec.ids, time.time()
    model, config, sh, head, ngram = qwen4_text(ckpt, device)
    h = [model.embed_tokens(torch.tensor([x], device=device)).repeat(1, 1, config.hc_count).cpu() for x in ids]
    qwen4_layers(model, config, sh, ngram, ids, h, device, cal)
    if cal:
        if cal.wants("head"):
            for k in range(len(ids)):
                cal.doc(k)
                cal.dense(None, "head", model.hyper_connection_mixer(h[k].to(device))[0])
            cal.save()
        return
    for k, x in enumerate(ids):
        final = model.hyper_connection_mixer(h[k].to(device))[0]
        if not torch.isfinite(final.float()).all():
            raise SystemExit(f"non-finite final hidden states in document {rec.pick[k]}")
        s0 = rec.docs[rec.pick[k]]["score_from"]
        rec.add(k, *rows_of(final[s0:len(x) - 1].float(), torch.tensor(x[s0 + 1:], device=device), lambda c: c @ head.T))
    rec.finish("Qwen/Qwen4-35B-A3B", "bf16 weights and activations, layer by layer, indexer as in the module, the head in f32 on the bf16 operands", head.shape[0], device)
    print(f"{time.time() - t0:.0f} s")


def record_vision(ckpt, out, device):
    """Qwen4 with images: the cases of tests/corpus/vision-v1 (golden.py's prompt ids and positions), the bf16 tower's features in place of the image pads'
    embeddings, then the text layers as record_qwen4 runs them with transformers' three position ids. The n-gram layer hashes the pad ids, as the reference
    model does. A case is scored from its last image pad on: the positions before are text alone, and a pad is never a token the model predicts."""
    import time

    import torch
    from golden import IMAGE_PAD, VisionTower, vision_cases
    torch.set_grad_enabled(False)
    device = torch.device(device)
    cases, images = vision_cases("qwen4-35b-a3b", ckpt)
    tower = VisionTower("qwen4-35b-a3b", ckpt, device)
    features = {n: tower(v[3], v[2]).cpu() for n, v in images.items()}
    del tower
    t0 = time.time()
    model, config, sh, head, ngram = qwen4_text(ckpt, device)
    ids, h, positions = [c["ids"] for c in cases], [], []
    for c in cases:
        x = torch.tensor([c["ids"]], device=device)
        e = model.embed_tokens(x)
        f = torch.cat([features[n] for n in c["images"]]).to(device, e.dtype)
        e = e.masked_scatter((x == IMAGE_PAD)[..., None], f)
        h.append(e.repeat(1, 1, config.hc_count).cpu())
        positions.append(torch.from_numpy(c["pos"]).long()[:, None])
    last = [max(i for i, t in enumerate(x) if t == IMAGE_PAD) for x in ids]
    rec = Recording.of(out, [{"source": c["name"], "name": c["name"], "ids": c["ids"], "score_from": s0} for c, s0 in zip(cases, last)], "vision-v1")
    qwen4_layers(model, config, sh, ngram, ids, h, device, positions=positions)
    for k, x in enumerate(ids):
        final = model.hyper_connection_mixer(h[k].to(device))[0]
        if not torch.isfinite(final.float()).all():
            raise SystemExit(f"non-finite final hidden states in case {cases[k]['name']}")
        rec.add(k, *rows_of(final[last[k]:len(x) - 1].float(), torch.tensor(x[last[k] + 1:], device=device), lambda c: c @ head.T))
    rec.finish("Qwen/Qwen4-35B-A3B", "vision cases: bf16 tower and layers, three position ids, the head in f32 on the bf16 operands", head.shape[0], device)
    print(f"{time.time() - t0:.0f} s")


def record_inkling(ckpt, out, device, docs, cal=None):
    """Inkling-2-Mini: the published checkpoint run by transformers' own Inkling2Loop code. Plain from_pretrained dequantises every NVFP4 / MXFP8 expert to bf16
    (~53 GB), which fits neither the card nor host RAM. Here the experts stay packed on the GPU (~15.7 GB) and each MoE call dequantises its layer with the
    loader's own op and runs transformers' eager expert loop unchanged, so the numerics are those of a loaded bf16 model (W4A16 / W8A16, bf16 activations).
    Eager attention runs in blocks of 2,048 queries: a long document's [heads, T, T] scores do not fit beside the weights."""
    import time

    import torch
    from safetensors import safe_open
    from transformers import Inkling2LoopForConditionalGeneration, conversion_mapping, core_model_loading
    from transformers.models.inkling2_loop import modeling_inkling2_loop as mod
    torch.set_grad_enabled(False)   # autograd would keep every dequantised expert layer alive
    device = torch.device(device)
    rec = cal or Recording(os.path.join(ckpt, "tokenizer.json"), out, docs)
    t0 = time.time()
    ORIG, EXPERT_FORWARD = mod.Inkling2LoopExperts, mod.Inkling2LoopExperts.forward.__wrapped__   # the eager loop under transformers' dispatch decorator

    class PackedExperts(torch.nn.Module):
        """Inkling2LoopExperts without parameters: the checkpoint's packed tensors, dequantised per call"""

        def __init__(self, config):
            super().__init__()
            self.num_experts = config.n_routed_experts
            self.act_fn = mod.Inkling2LoopSoftcappedSwiGLU(config)
            self.packed = None   # {"13": [weight, scale, amax, denominator], "2": [...]}
            self.layer = None    # set with the packed tensors (the calibration's key)

        _apply_gate = ORIG._apply_gate

        def forward(self, hidden_states, top_k_index, top_k_weights):
            deq = core_model_loading.Inkling2LoopDequantizeExperts()

            def weight(name, target, interleave):
                src = [f"w{name}", f"w{name}_scale", f"w{name}_amax", f"w{name}_denominator"]
                w = deq.convert(dict(zip(src, self.packed[name])), src, [target])
                if interleave:
                    w = core_model_loading.Interleave(dim=1).convert(w, [target], [target])
                return w[target]

            self.gate_up_proj, self.down_proj = weight("13", "gate_up_proj", True), weight("2", "down_proj", False)
            try:
                out = EXPERT_FORWARD(self, hidden_states, top_k_index, top_k_weights)
                if cal and cal.wants(self.layer):   # the dequantised weights are only here: a layer applied again by the loop adds to the same Hessian
                    cal.experts(self.layer, self, hidden_states, top_k_index, top_k_weights, out)
                return out
            finally:
                del self.gate_up_proj, self.down_proj

    # the loader skips the experts' tensors: their dequantisation is removed from its conversion
    conversion_mapping.get_checkpoint_conversion_mapping("inkling2_loop")
    cache = conversion_mapping._checkpoint_conversion_mapping_cache
    for key in [k for k in cache if k.startswith("inkling2_loop")]:
        cache[key] = [t for t in cache[key] if not any("experts\\.w" in p for p in getattr(t, "_original_source_patterns", []))]
    # swapped in the MoE block's constructor, not by rebinding mod.Inkling2LoopExperts: _init_weights finds the experts by isinstance against that name
    block, orig_init = mod.Inkling2LoopSparseMoeBlock, mod.Inkling2LoopSparseMoeBlock.__init__

    def init(self, config):
        torch.nn.Module.__init__(self)
        self.experts = PackedExperts(config)
        self.gate = mod.Inkling2LoopTopKRouter(config)

    block.__init__ = init
    try:
        model, info = Inkling2LoopForConditionalGeneration.from_pretrained(ckpt, dtype=torch.bfloat16, output_loading_info=True)   # on the host: ~3.2 GB without the experts
    finally:
        block.__init__ = orig_init
    bad = sorted(info["missing_keys"]) + sorted(str(k) for k in info.get("mismatched_keys", []))
    if bad:   # a missing or mis-shaped weight would be left initialised, not loaded: the reference would be garbage
        raise SystemExit(f"weights not loaded from the checkpoint: {bad[:10]}")
    model.to(device).eval()
    index, files = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"], {}
    blocks = [(int(n.split(".layers.")[1].split(".")[0]), m) for n, m in model.named_modules() if isinstance(m, PackedExperts)]
    for layer, b in blocks:
        b.packed, b.layer = {}, layer
        for name in ("13", "2"):
            parts = []
            for suffix in ("", "_scale", "_amax", "_outer_scale_denominator"):
                key = f"model.llm.layers.{layer}.mlp.experts.w{name}_weight{suffix}"
                if key not in index:   # MXFP8 layers carry no amax / denominator
                    parts.append(None)
                    continue
                f = files.setdefault(index[key], safe_open(os.path.join(ckpt, index[key]), framework="pt", device=str(device)))
                parts.append(f.get_tensor(key))
            b.packed[name] = parts
    if len(blocks) != model.config.text_config.num_hidden_layers:
        raise SystemExit(f"{len(blocks)} expert blocks, expected {model.config.text_config.num_hidden_layers}")
    print(f"loaded in {time.time() - t0:.0f} s, {torch.cuda.memory_allocated() / 1e9:.1f} GB on the GPU", flush=True)
    if cal:   # the matrices' modules by their checkpoint weights (the loader renames the modules)
        for layer in range(model.config.text_config.num_hidden_layers):
            for stem in INKLING_STEMS if cal.wants(layer) else ():
                key = f"model.llm.layers.{layer}.{stem}.weight"
                f = files.setdefault(index[key], safe_open(os.path.join(ckpt, index[key]), framework="pt", device=str(device)))
                cal.attach(layer, stem, find_linear(model, layer, f.get_tensor(key)))
    EAGER, CH = mod.eager_attention_forward, 2048

    def chunked_eager(module, query, key, value, attention_mask, scaling, dropout=0.0, position_bias=None, sinks=None, **kw):
        T = query.shape[2]
        if T <= CH:
            return EAGER(module, query, key, value, attention_mask, scaling, dropout, position_bias, sinks, **kw)
        cut = lambda t, a, b: None if t is None else (t[..., a:b, :] if t.shape[-2] == T else t)
        outs = [EAGER(module, query[:, :, a:a + CH], key, value, cut(attention_mask, a, a + CH), scaling, dropout, cut(position_bias, a, a + CH),
                      cut(sinks, a, a + CH), **kw)[0] for a in range(0, T, CH)]
        return torch.cat(outs, dim=1), None

    mod.eager_attention_forward = chunked_eager
    if cal:
        for k, x in enumerate(rec.ids):
            cal.doc(k)
            h = model.model(input_ids=torch.tensor([x], device=device)).last_hidden_state[0]
            if cal.wants("head"):
                cal.dense(None, "head", h)   # the unembedding's input, the final hidden states
        cal.save()
        print(f"{time.time() - t0:.0f} s")
        return
    for k, x in enumerate(rec.ids):
        s0 = rec.docs[rec.pick[k]]["score_from"]
        xs = torch.tensor([x], device=device)
        h = model.model(input_ids=xs).last_hidden_state[0][s0:len(x) - 1]
        rec.add(k, *rows_of(h, xs[0, s0 + 1:], lambda c: model.logit_softcap(model.lm_head(c).float())))
    rec.finish("thinkingmachines/Inkling-2-Mini", "experts dequantised per call (W4A16 / W8A16), bf16 activations, eager attention",
               model.config.text_config.unpadded_vocab_size, device)
    print(f"{time.time() - t0:.0f} s")


RECORDERS = {"qwen3_8-27b": record_qwen3, "muse-glimmer-1_5-30b": record_glimmer, "inkling-2-mini": record_inkling, "qwen4-35b-a3b": record_qwen4}


def load_recording(ref):
    """every document of a recording: (manifest, tokens, top ids, log p rounded to halves as ref.red stores them, rows)"""
    man = json.load(open(os.path.join(ref, "kld.json")))
    if man["format"] != "kld-top-512-tail" or man["top"] != TOP:
        raise ValueError(f"{ref}: not a top-{TOP} reference")
    n = man["rows"]
    toks = np.fromfile(os.path.join(ref, "tokens.i32"), np.int32)
    rows = np.fromfile(os.path.join(ref, "rows.f32"), np.float32).reshape(n, 3)
    top = np.memmap(os.path.join(ref, "top.bin"), np.uint8, "r", shape=(n, TOP, 8))
    t0 = np.concatenate([[0], np.cumsum([d["tokens"] for d in man["docs"]])])
    docs, tk, rw, ids, lp, row0 = [], [], [], [], [], 0
    for i, d in enumerate(man["docs"]):
        r, m = d["row0"], d["tokens"] - 1 - d["score_from"]
        tk.append(toks[t0[i]:t0[i + 1]])
        rw.append(rows[r:r + m])
        b = np.array(top[r:r + m])
        ids.append(np.ascontiguousarray(b[:, :, :4]).view(np.int32).reshape(m, TOP))
        lp.append(np.ascontiguousarray(b[:, :, 4:]).view(np.float32).reshape(m, TOP).astype(np.float16))
        docs.append({**d, "row0": row0, "corpus_doc": i})
        row0 += m
    return ({**{k: v for k, v in man.items() if k != "docs"}, "rows": row0, "docs": docs}, np.concatenate(tk), np.concatenate(ids),
            np.concatenate(lp), np.concatenate(rw))


def measure(redline, folder, man, toks, ids, lp, rows):
    """the model folder on the recording's documents, one `redline score -` (the candidate's log p at the reference's ids and its rows' statistics): per row KL(P || Q) (over the 512 ids
    and one bucket for the rest, P renormalised over the 513 buckets), whether the top-1 agrees and the candidate's NLL, and the folder's bits per weight"""
    n = man["rows"]
    xlp, xrows = np.zeros((n, TOP), np.float32), np.zeros((n, 4), np.float32)
    jobs, o = [], 0
    with tempfile.TemporaryDirectory() as tmp:
        for i, d in enumerate(man["docs"]):
            m = d["tokens"] - 1 - d["score_from"]
            t, x, pre = (os.path.join(tmp, f"{c}{i}") for c in "tio")
            toks[o:o + d["tokens"]].tofile(t)
            ids[d["row0"]:d["row0"] + m].tofile(x)
            jobs.append((t, x, pre, d["score_from"], d["row0"], m))
            o += d["tokens"]
        folder = os.path.abspath(folder)
        p = subprocess.Popen([redline, "score", "--models", os.path.dirname(folder), os.path.basename(folder), "-"], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, text=True)
        p.stdin.write("".join(f"{t} {x} {pre} {sf}\n" for t, x, pre, sf, _, _ in jobs))
        p.stdin.close()
        for i, (t, x, pre, sf, r, m) in enumerate(jobs):
            if p.stdout.readline().strip() != f"scored {pre}":
                raise SystemExit(f"redline score stopped before document {i} (status {p.wait()})")
            xlp[r:r + m] = np.fromfile(pre + ".xlookup", np.float32).reshape(m, TOP)
            xrows[r:r + m] = np.fromfile(pre + ".xrows", np.float32).reshape(m, 4)
        bpw = p.stdout.readline().split()   # after the documents: "bpw <value>", the engine's own count of the folder's bits per weight
        if p.wait() or len(bpw) != 2 or bpw[0] != "bpw":
            raise SystemExit(f"redline score failed (status {p.returncode})")
    lpp = lp.astype(np.float64)
    pt, qt = rows[:, 2].astype(np.float64), xrows[:, 0].astype(np.float64)
    pr = np.exp(lpp)
    S = pr.sum(1) + pt
    A = (pr * (lpp - xlp.astype(np.float64))).sum(1)
    tail = pt > 0
    A[tail] += pt[tail] * (np.log(pt[tail]) - np.log(np.maximum(qt[tail], np.finfo(np.float64).tiny)))
    kl = A / S - np.log(S)
    return kl, xrows[:, 2].astype(np.int64) == ids[:, 0].astype(np.int64), xrows[:, 1].astype(np.float64), float(bpw[1])


def score(redline, folder, man, toks, ids, lp, rows):
    """KL mean, top-1 fraction, PPL ratio and bits per weight of the model folder on the recording's documents"""
    kl, top1, nll, bpw = measure(redline, folder, man, toks, ids, lp, rows)
    return float(kl.mean()), float(top1.mean()), float(np.exp(nll.mean()) / np.exp(rows[:, 0].astype(np.float64).mean())), bpw


def score_all(folder, ref, redline, out):
    """the folder on the documents of `ref.red`, per document, saved in `out` (.npz: kl, top1, nll (the candidate's minus the reference's), rows, bpw). A paired
    difference of two builds' per-document KL has far less noise than the difference of their means"""
    man, toks, ids, lp, rows = load_recording(ref)
    kl, top1, nll, bpw = measure(redline, folder, man, toks, ids, lp, rows)
    sl = [(d["row0"], d["row0"] + d["tokens"] - 1 - d["score_from"]) for d in man["docs"]]
    dk, dt, dn = (np.array([x[a:b].mean() for a, b in sl]) for x in (kl, top1, nll - rows[:, 0].astype(np.float64)))
    w = np.array([b - a for a, b in sl], float)
    out = out if out.endswith(".npz") else out + ".npz"
    with open(out + ".tmp", "wb") as f:   # renamed when whole: `widths.py run` takes an .npz that exists for a scored design
        np.savez(f, kl=dk, top1=dt, nll=dn, rows=w, bpw=bpw)
    os.replace(out + ".tmp", out)
    print(f"{out}: KL {np.average(dk, weights=w):.5f}, top-1 {100 * np.average(dt, weights=w):.2f} %, PPL ratio {np.exp(np.average(dn, weights=w)):.4f}, bpw {bpw:.3f} "
          f"({len(sl)} documents, {int(w.sum())} rows)")


def core_of(path):
    """the header's trellis fields (mad0, mad1, L, T, rot_block, rot_seed, embed_group, model) and meta.core_id of a core.red"""
    with open(path, "rb") as f:
        h = HEADER.unpack(f.read(HEADER.size))
        f.seek(h[3])
        for _ in range(h[2]):
            name, _, _, *rest = ENTRY.unpack(f.read(ENTRY.size))
            if name.rstrip(b"\0") == b"meta.core_id":
                f.seek(rest[4])
                return h[6:], f.read(32)
    raise SystemExit(f"{path}: no meta.core_id (pack.py stamps it)")


def write(out, consts, cid, man, toks, ids, lp, rows, expect, note):
    texts = [(k, open(os.path.join(CORPUS, f"bench-{k}-v1.txt"), "rb").read()) for k in ("prose", "code")]
    n = man["rows"]
    docs = np.array([[d["tokens"], d["score_from"]] for d in man["docs"]], np.int32)
    meta = {"format": "redline-ref-2", "reference": {k: v for k, v in man.items() if k != "docs"}, "sources": [d["source"] for d in man["docs"]],
            "expect": dict(zip(("kl", "top1", "ppl_ratio", "bpw"), expect)), "note": note, "bench": {k: hashlib.sha256(b).hexdigest() for k, b in texts}}
    blobs = [("ref.tokens", "I32", toks.shape, toks.tobytes()), ("ref.docs", "I32", docs.shape, docs.tobytes()),
             ("ref.top_ids", "U8", (n, TOP, 3), np.ascontiguousarray(ids.astype("<u4").view(np.uint8).reshape(n, TOP, 4)[:, :, :3]).tobytes()),
             ("ref.top_logp", "U8", (n, TOP, 2), np.ascontiguousarray(lp.astype("<f2")).tobytes()),
             ("ref.rows", "F32", (n, 3), rows.astype("<f4").tobytes()), ("ref.core", "U8", (32,), cid),
             ("ref.expect", "F32", (4,), np.asarray(expect, np.float32).tobytes()),
             *[(f"ref.bench.{k}", "U8", None, b) for k, b in texts], ("ref.meta", "U8", None, json.dumps(meta).encode())]
    data_off = -(-(HEADER.size + ENTRY.size * len(blobs)) // ALIGN) * ALIGN
    entries = []
    with open(out + ".tmp", "wb") as f:
        f.seek(data_off)
        for name, dt, shape, b in blobs:
            f.write(b"\0" * (-f.tell() % ALIGN))
            shape = shape or (len(b),)
            if len(b) != SIZE[DTYPES[dt]] * int(np.prod(shape)):
                raise ValueError(f"{name}: byte size does not match shape")
            entries.append(ENTRY.pack(name.encode(), DTYPES[dt], len(shape) | HOST, *(tuple(shape) + (0,) * (4 - len(shape))), f.tell(), len(b)))
            f.write(b)
        size = f.tell()
        f.seek(0)
        f.write(HEADER.pack(MAGIC, VERSION, len(blobs), HEADER.size, data_off, size, *consts))
        f.write(b"".join(entries))
    os.replace(out + ".tmp", out)
    return size


def check_whole(ref):
    """a ref.red is the reference for every later build: not from a --docs run, nor from a recording that stopped half way (kld.json and tokens.i32 are written first)"""
    man = json.load(open(os.path.join(ref, "kld.json")))
    n = sum(f.endswith(".txt") for f in os.listdir(os.path.join(CORPUS, "kl-v1")))
    whole = man.get("corpus") == "kl-v1" and len(man["docs"]) == n and {d.get("corpus_doc", i) for i, d in enumerate(man["docs"])} == set(range(n))
    for name, size in (("rows.f32", 12), ("top.bin", 8 * TOP)):
        path = os.path.join(ref, name)
        whole = whole and os.path.exists(path) and os.path.getsize(path) == size * man["rows"]
    if not whole:
        raise SystemExit(f"{ref}: not a whole recording of the {n} documents of kl-v1: no ref.red from it")


def keep_recording(out, overwrite):
    """a recording takes hours of GPU and its files are truncated as the next one starts: only on request"""
    if not overwrite and any(os.path.exists(os.path.join(out, f)) for f in ("rows.f32", "top.bin")):
        raise SystemExit(f"{out} holds a recording: --overwrite to replace it, or another directory")


def pack(folder, ref, redline, out):
    check_whole(ref)
    man, toks, ids, lp, rows = load_recording(ref)
    consts, cid = core_of(os.path.join(folder, "core.red"))
    expect = score(redline, folder, man, toks, ids, lp, rows)
    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    size = write(out, consts, cid, man, toks, ids, lp, rows, expect, f"expected numbers measured by engine {commit}")
    print(f"{out}: {size} bytes; expected KL {expect[0]:.5f}, top-1 {expect[1] * 100:.2f} %, PPL ratio {expect[2]:.4f}, bpw {expect[3]:.3f}")


def main(argv):
    overwrite = "--overwrite" in argv   # takes no value: removed before the options that do are read
    argv = [a for a in argv if a != "--overwrite"]
    opt = {a: argv[i + 1] for i, a in enumerate(argv) if a.startswith("--") and i + 1 < len(argv)}
    pos = [a for i, a in enumerate(argv[2:], 2) if not a.startswith("--") and not argv[i - 1].startswith("--")]
    if argv[1:2] == ["tokens"] and len(pos) == 2:
        keep_recording(pos[1], overwrite)
        tokens(*pos)
    elif argv[1:2] == ["record"] and len(pos) == 2 and pos[0] in RECORDERS:
        docs = [int(i) for i in opt["--docs"].split(",")] if "--docs" in opt else None
        out = opt.get("--out", os.path.join(ROOT, "build", "ref", pos[0]))
        keep_recording(out, overwrite)
        RECORDERS[pos[0]](pos[1], out, opt.get("--device", "cuda:0"), docs)
    elif argv[1:2] == ["record-vision"] and len(pos) == 1:
        out = opt.get("--out", os.path.join(ROOT, "build", "ref", "qwen4-35b-a3b-vision"))
        keep_recording(out, overwrite)
        record_vision(pos[0], out, opt.get("--device", "cuda:0"))
    elif argv[1:2] == ["calibrate"] and len(pos) == 3 and pos[0] in RECORDERS:
        calibrate(pos[0], pos[1], pos[2], opt.get("--out", os.path.join(ROOT, "build", "hess", pos[0])), opt.get("--device", "cuda:0"), opt.get("--layers"), int(opt["--docs"]) if "--docs" in opt else None)
    elif argv[1:2] == ["score"] and len(pos) in (2, 3):
        ref = pos[2] if len(pos) == 3 else os.path.join(ROOT, "build", "ref", os.path.basename(os.path.abspath(pos[0])))
        score_all(pos[0], ref, opt.get("--redline", os.path.join(ROOT, "build", "redline")), pos[1])
    elif argv[1:2] == ["pack"] and len(pos) in (1, 2):
        ref = pos[1] if len(pos) == 2 else os.path.join(ROOT, "build", "ref", os.path.basename(os.path.abspath(pos[0])))
        pack(pos[0], ref, opt.get("--redline", os.path.join(ROOT, "build", "redline")), opt.get("--out", os.path.join(pos[0], "ref.red")))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
