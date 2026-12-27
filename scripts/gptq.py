#!/usr/bin/env python3
"""Calibration of the trellis quantiser (scripts/quantize.py --hessians): documents, the Hessians of the matrices' inputs, and the GPTQ loop over a matrix's columns.

    gptq.py docs <tokenizer.json> <text dir> <out dir> [--tokens 262144] [--doc-max 4096]
    gptq.py check          # the algebra of the loop, the accumulation and the files on the CPU (no GPU)

`docs` cuts the *.txt files of <text dir> (tests/corpus/calib-v1; their names in order, one document each, at most --doc-max tokens, raw text) into <out dir>/docs.i32
(int32 ndocs, int32 len[ndocs], the tokens) and docs.json (the lengths). Every 8th document is held out: it only measures the codes. The text must not be
tests/corpus/kl-v1 (the documents `redline score` measures on) or a model's own reference.

`ref.py calibrate` runs the original bf16 model over those documents, layer by layer as `ref.py record` does, with a Calibrator's hooks on the inputs of the matrices
`quantize.py` codes, and writes <hess dir>/layer<i>.safetensors (and head.safetensors); `quantize.py --hessians <hess dir>` reads them (class Hessians). Per input
point <key>: <key>.H (float32 [K, K], the sum over the fit documents' rows x of x xT, in the model's own basis), <key>.n (the rows) and <key>.held (bfloat16 [R, K], a
sample of the held-out documents' rows). The routed experts: experts.gu and experts.down (the experts' input and the input of their down projection), each .H [E, K, K], .n [E],
.held [R, K] and .held_e [R] (the expert of each held row); every row is scaled by its routing weight g, so H is the sum of g^2 x xT.

H of a matrix W [N, K] makes the error of a row w of W coded as q cost (w - q) H (w - q)T on the calibration data, which is what GPTQ minimises, column by column, with the error
of each column fed into the ones after it. The weights are coded in a rotated basis (quantize.py rot_cols), so H is rotated there the same way.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

HELD = 8   # every HELD-th document is held out


def docs(tokenizer_json, text_dir, out, tokens=262144, doc_max=4096):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tokenizer_json)
    ids = []
    for f in sorted(os.listdir(text_dir)):
        if f.endswith(".txt") and sum(map(len, ids)) < tokens:
            x = tok.encode(open(os.path.join(text_dir, f), encoding="utf-8").read(), add_special_tokens=False).ids[:doc_max]
            if len(x) >= 16:   # the harness scores a document's rows but the last: a stub carries nothing
                ids.append(x)
    os.makedirs(out, exist_ok=True)
    lens = [len(x) for x in ids]
    with open(os.path.join(out, "docs.i32"), "wb") as f:
        np.array([len(ids)] + lens, np.int32).tofile(f)
        np.array([t for x in ids for t in x], np.int32).tofile(f)
    json.dump({"lens": lens, "held_every": HELD}, open(os.path.join(out, "docs.json"), "w"))
    print(f"{len(ids)} documents, {sum(lens)} tokens ({sum(lens[HELD - 1::HELD])} held out) -> {out}")


def load_docs(d):
    """the documents of a `docs` directory as lists of token ids"""
    a = np.fromfile(os.path.join(d, "docs.i32"), np.int32)
    n = int(a[0])
    lens, toks = a[1:1 + n], a[1 + n:]
    off = np.concatenate([[0], np.cumsum(lens)])
    return [toks[off[i]:off[i + 1]].tolist() for i in range(n)]


def blend(H, n, n0=256):
    """H of n rows blended with the identity: n / (n + n0) of it (unit mean diagonal) and the rest the identity, so a matrix the calibration barely reached is
    coded as with H = I (n = 0 gives I exactly)"""
    m = H.diagonal().mean()
    I = torch.eye(H.shape[-1], dtype=H.dtype, device=H.device)
    return I if n == 0 or m <= 0 else (n / (n + n0)) * H / m + (n0 / (n + n0)) * I


def hinv_factor(Hs, damp=0.01):
    """Hs [B, K, K] -> the upper Cholesky factor U of each H^-1 (H^-1 = UT U), float32, damped by damp times the mean diagonal. On the CPU in float64: hipsolver's
    potrs fails on the GPU, and the factor of a 2,048 matrix is a second there."""
    Hs = Hs.double().cpu()
    Hs.diagonal(dim1=-2, dim2=-1).add_(damp * Hs.diagonal(dim1=-2, dim2=-1).mean(-1, keepdim=True))
    return torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hs)), upper=True).float()


def out_err(D, W, H):
    """the relative output error of the coded D against W [N, K] under H: sum of (w - d) H (w - d)T over the rows, over the same of w"""
    d = (D - W).double()
    W, H = W.double(), H.double()
    return (((d @ H) * d).sum() / ((W @ H) * W).sum()).item()


def out_err_rows(D, W, X):
    """the relative output error of the coded D against W [N, K] on the rows X [R, K] (in W's basis): |(W - D) XT|^2 over |W XT|^2"""
    X = X.to(W.device).float()
    return (((W - D) @ X.T).pow(2).sum() / (W @ X.T).pow(2).sum()).item()


@torch.no_grad()
def gptq_columns(W, Hinv, quant, blk=128):
    """GPTQ over the columns of W [B, N, K] (float32, on the device; modified in place) with Hinv [B, K, K] from hinv_factor (on the device): quant(j, w [B, N])
    codes column j (the values the error feedback has made of it) and returns the dequantised column [B, N]. Rows are independent, so the whole of B * N goes to
    quant at once. Lazy updates: the error of a block of blk columns reaches the columns after the block in one product. Returns the dequantised [B, N, K]."""
    B, N, K = W.shape
    D = torch.empty_like(W)
    for i1 in range(0, K, blk):
        i2 = min(i1 + blk, K)
        W1, Hi = W[:, :, i1:i2].clone(), Hinv[:, i1:i2, i1:i2]
        Err = torch.empty_like(W1)
        for i in range(i2 - i1):
            w = W1[:, :, i]
            q = quant(i1 + i, w)
            D[:, :, i1 + i] = q
            e = (w - q) / Hi[:, i, i][:, None]
            W1[:, :, i:] -= e[:, :, None] * Hi[:, i, i:][:, None, :]
            Err[:, :, i] = e
        if i2 < K:
            W[:, :, i2:] -= torch.bmm(Err, Hinv[:, i1:i2, i2:])
    return D


class Calibrator:
    """The hooks of a bf16 reference run: Hessians of the inputs of the matrices a model's quantiser codes. A model's recorder (ref.py) attaches the modules' hooks, sets
    the document in hand (doc), and has the Hessians of a layer written (save). Documents HELD - 1, 2 * HELD - 1, .. only give sample rows (held_rows each)."""

    def __init__(self, out, ids=None, device="cuda", held_rows=512, cap=4096, expert_rows=256, layers=None):
        """layers: the layers (and "head") to make Hessians of, None for all of them"""
        self.out, self.ids, self.dev, self.layers = out, ids, torch.device(device), None if layers is None else set(layers)
        self.held_rows, self.cap, self.expert_rows = held_rows, cap, expert_rows
        self.held = False
        self.dense_st, self.exp_st, self.handles, self.checked = {}, {}, [], False

    def wants(self, layer):
        """is `layer` (an int, or "head") one to make Hessians of"""
        return self.layers is None or layer in self.layers

    def doc(self, d):
        self.held = d % HELD == HELD - 1

    def _sample(self, n, rows):
        return torch.linspace(0, n - 1, min(n, rows), device=self.dev).long()

    def dense(self, layer, key, x):
        """rows x [..., K] of the input <key> of `layer` (None: the head): into its Hessian, or its held-out sample"""
        x = x.reshape(-1, x.shape[-1])
        st = self.dense_st.setdefault((layer, key), {"H": None, "n": 0, "held": []})
        if self.held:
            st["held"].append(x[self._sample(len(x), self.held_rows)].to(torch.bfloat16).cpu())
            return
        if st["H"] is None:
            st["H"] = torch.zeros((x.shape[-1],) * 2, dtype=torch.float32, device=self.dev)
        xf = x.float()
        st["H"] += xf.T @ xf
        st["n"] += len(x)

    def attach(self, layer, key, module):
        """a forward pre-hook on `module` (a Linear): its input is the point <key> of `layer`"""
        self.handles.append(module.register_forward_pre_hook(lambda m, args: self.dense(layer, key, args[0])))

    @staticmethod
    def inter(m, e, xe):
        """the input of expert e's down projection for its tokens xe: the module's own gate (act_fn on the halves of gate_up, or its _apply_gate where it has one)"""
        gu = F.linear(xe, m.gate_up_proj[e])
        if hasattr(m, "_apply_gate"):
            return m._apply_gate(gu)
        gate, up = gu.chunk(2, -1)
        return m.act_fn(gate) * up

    def experts(self, layer, m, hidden, idx, w, out=None):
        """one call of a routed-experts module `m` (gate_up_proj [E, 2I, K], down_proj [E, K, I]) over hidden [T, K], its experts idx [T, k] and their weights w [T, k]. out, the
        module's own output: the first call checks that the intermediate made here is the module's (its output is rebuilt from it)"""
        x = hidden.reshape(-1, hidden.shape[-1])
        idx, w = idx.reshape(len(x), -1), w.reshape(len(x), -1)
        E, K = m.gate_up_proj.shape[0], x.shape[-1]
        st = self.exp_st.setdefault(layer, {})
        check = out is not None and not self.checked
        ref = torch.zeros(x.shape, dtype=torch.float32, device=x.device) if check else None
        for e in torch.unique(idx).tolist():
            tok, pos = (idx == e).nonzero(as_tuple=True)
            xe, g = x[tok], w[tok, pos].float()
            a = self.inter(m, e, xe)
            for name, rows in (("gu", xe), ("down", a)):
                v = rows.float() * g[:, None]
                s = st.setdefault(name, {"H": torch.zeros((E, v.shape[-1], v.shape[-1]), device=self.dev), "n": torch.zeros(E, dtype=torch.int64),
                                          "held": [], "held_e": []})
                if self.held:
                    sel = self._sample(len(v), self.expert_rows)
                    s["held"].append(v[sel].to(torch.bfloat16).cpu())
                    s["held_e"].append(torch.full((len(sel),), e, dtype=torch.int32))
                else:
                    s["H"][e] += v.T @ v
                    s["n"][e] += len(v)
            if check:
                ref.index_add_(0, tok, F.linear(a, m.down_proj[e]).float() * g[:, None])
        if check:
            o = out.reshape(ref.shape).float()
            rel = ((ref - o).norm() / o.norm().clamp_min(1e-30)).item()
            if rel > 0.02:
                raise SystemExit(f"layer {layer}: the experts' intermediate made by Calibrator.inter does not reproduce the module's output (relative error {rel:.4f})")
            self.checked = True

    def attach_experts(self, layer, module):
        """a forward hook on a routed-experts module called as module(hidden_states, top_k_index, top_k_weights)"""
        def hook(m, args, kwargs, out):
            a = list(args) + [kwargs[k] for k in ("hidden_states", "top_k_index", "top_k_weights")[len(args):]]
            self.experts(layer, m, a[0], a[1], a[2], out)
        self.handles.append(module.register_forward_hook(hook, with_kwargs=True))

    def save(self):
        """the files of the layers with a Hessian so far (<out>/layer<i>.safetensors, head.safetensors); hooks and Hessians are dropped"""
        for h in self.handles:
            h.remove()
        os.makedirs(self.out, exist_ok=True)
        for layer in sorted({l for l, _ in self.dense_st} | set(self.exp_st), key=lambda l: -1 if l is None else l):
            t = {}
            for (l, key), st in self.dense_st.items():
                if l == layer:
                    K = st["H"].shape[0] if st["H"] is not None else st["held"][0].shape[-1]
                    held = torch.cat(st["held"]) if st["held"] else torch.zeros((0, K), dtype=torch.bfloat16)
                    if len(held) > self.cap:
                        held = held[torch.linspace(0, len(held) - 1, self.cap).long()]
                    t[key + ".H"] = (st["H"] if st["H"] is not None else torch.zeros(K, K)).cpu().contiguous()
                    t[key + ".n"], t[key + ".held"] = torch.tensor([st["n"]], dtype=torch.int64), held.contiguous()
            for name, s in self.exp_st.get(layer, {}).items():
                t[f"experts.{name}.H"], t[f"experts.{name}.n"] = s["H"].cpu().contiguous(), s["n"]
                K = s["H"].shape[-1]
                t[f"experts.{name}.held"] = torch.cat(s["held"]) if s["held"] else torch.zeros((0, K), dtype=torch.bfloat16)
                t[f"experts.{name}.held_e"] = torch.cat(s["held_e"]) if s["held_e"] else torch.zeros(0, dtype=torch.int32)
            path = os.path.join(self.out, "head.safetensors" if layer is None else f"layer{layer}.safetensors")
            save_file(t, path + ".tmp", metadata={"format": "pt"})
            os.replace(path + ".tmp", path)
            print(f"[calibrate] {os.path.basename(path)}: {sorted(k[:-2] for k in t if k.endswith('.H'))}", flush=True)
        self.dense_st, self.exp_st, self.handles = {}, {}, []


class Hessians:
    """a directory of Calibrator files: the Hessians and the held-out rows of a matrix input, on the CPU. A file is opened for each call and its tensors are copied out:
    a handle kept open per layer keeps the layer's mapping (3.4 GB for Inkling's experts) and the in-place edits of a Hessian turn those pages into private memory, so
    a run over all the layers held every layer's file (80 GB, mostly swapped) until it ended"""

    def __init__(self, d):
        self.d = d

    def _file(self, layer):
        path = os.path.join(self.d, ("head" if layer == "head" else f"layer{layer}") + ".safetensors")
        if not os.path.exists(path):
            raise SystemExit(f"{path}: not there; run `ref.py calibrate` for this layer (scripts/gptq.py)")
        return safe_open(path, "pt")

    def drop_experts(self, layer):
        """remove the experts' entries of layer's file (the dense ones stay): 4.6 GB a layer for Qwen4, coded already"""
        path = os.path.join(self.d, f"layer{layer}.safetensors")
        with safe_open(path, "pt") as f:
            keep = {k: f.get_tensor(k) for k in f.keys() if not k.startswith("experts.")}
        save_file(keep, path + ".tmp")
        os.replace(path + ".tmp", path)

    def dense(self, layer, key):
        """(H [K, K], rows, held rows [R, K]) of the input <key> of layer (an int, or "head")"""
        with self._file(layer) as f:
            if key + ".H" not in f.keys():
                raise SystemExit(f"{self.d}: layer {layer} has no Hessian {key} (it has {sorted(k[:-2] for k in f.keys() if k.endswith('.H'))})")
            return f.get_tensor(key + ".H").clone(), int(f.get_tensor(key + ".n")[0]), f.get_tensor(key + ".held").clone()

    def experts(self, layer, which, lo, hi):
        """(H [hi - lo, K, K], rows [hi - lo], [held rows of each expert]) of the experts lo .. hi - 1; which: gu (their input) or down"""
        name = f"experts.{which}"
        with self._file(layer) as f:
            if name + ".H" not in f.keys():
                raise SystemExit(f"{self.d}: layer {layer} has no experts' Hessian")
            held, he = f.get_tensor(name + ".held"), f.get_tensor(name + ".held_e")
            return (f.get_slice(name + ".H")[lo:hi].clone(), f.get_tensor(name + ".n")[lo:hi].tolist(),
                    [held[he == e].clone() for e in range(lo, hi)])


def check():
    """the loop's algebra on the CPU with a uniform rounding for the quantiser: H = I rounds every column alone (the feedback is zero); a correlated H gives a
    lower output error than rounding alone; the blend of n = 0 rows is I"""
    g = torch.Generator().manual_seed(0)
    B, N, K = 3, 64, 256
    W = torch.randn(B, N, K, generator=g)
    step = 0.5
    rnd = lambda j, w: (w / step).round() * step
    alone = torch.stack([rnd(0, W[:, :, j]) for j in range(K)], -1)
    D = gptq_columns(W.clone(), hinv_factor(torch.eye(K).expand(B, K, K), 0.0), rnd)
    assert torch.equal(D, alone), "H = I: not the columns rounded alone"
    X = torch.randn(4 * K, K, generator=g) @ (torch.randn(K, K, generator=g) / K ** 0.5 + torch.eye(K))   # correlated inputs
    H = (X.T @ X).expand(B, K, K).contiguous()
    D = gptq_columns(W.clone(), hinv_factor(H, 0.01), rnd)
    e_gptq = np.mean([out_err(D[b], W[b], H[b]) for b in range(B)])
    e_alone = np.mean([out_err(alone[b], W[b], H[b]) for b in range(B)])
    assert e_gptq < 0.8 * e_alone, f"GPTQ {e_gptq} against rounding alone {e_alone}"
    assert torch.equal(blend(H[0], 0), torch.eye(K)) and torch.allclose(blend(H[0], 10 ** 9), H[0] / H[0].diagonal().mean(), rtol=1e-4)
    print(f"[check] H = I rounds the columns alone; correlated H: output error {e_gptq:.5f} against {e_alone:.5f} for rounding alone ({e_alone / e_gptq:.2f}x); blend: ok")


class _ToyExperts(torch.nn.Module):
    def __init__(self, E, K, I, act):
        super().__init__()
        g = torch.Generator().manual_seed(1)
        self.gate_up_proj = torch.nn.Parameter(torch.randn(E, 2 * I, K, generator=g) / K ** 0.5, requires_grad=False)
        self.down_proj = torch.nn.Parameter(torch.randn(E, K, I, generator=g) / I ** 0.5, requires_grad=False)
        self.act_fn, self.act_used = torch.nn.SiLU(), act

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        for e in range(self.gate_up_proj.shape[0]):
            tok, pos = (top_k_index == e).nonzero(as_tuple=True)
            gate, up = F.linear(hidden_states[tok], self.gate_up_proj[e]).chunk(2, -1)
            out.index_add_(0, tok, F.linear(self.act_used(gate) * up, self.down_proj[e]) * top_k_weights[tok, pos, None])
        return out


def check_hooks():
    """the hooks on a toy layer: Hessians equal the direct sums over the fit documents, held-out documents only sample rows, the experts' intermediate is checked against the
    module's output, and the files read back as written"""
    import tempfile
    g = torch.Generator().manual_seed(0)
    K, I, E, tk = 16, 8, 6, 2
    lin, ex = torch.nn.Linear(K, 4, bias=False), _ToyExperts(E, K, I, torch.nn.SiLU())
    docs = [torch.randn(1, 20 + d, K, generator=g) for d in range(9)]   # document 7 is held out
    idx = [torch.stack([torch.randperm(E, generator=g)[:tk] for _ in range(len(x[0]))])[None] for x in docs]
    w = [torch.rand(1, len(x[0]), tk, generator=g) for x in docs]
    out = tempfile.mkdtemp()
    cal = Calibrator(out, device="cpu", held_rows=5, expert_rows=3)
    cal.attach(3, "attn_in", lin)
    cal.attach_experts(3, ex)
    for d, x in enumerate(docs):
        cal.doc(d)
        lin(x)
        ex(x[0], idx[d][0], w[d][0])
        cal.dense(None, "head", x)
    cal.save()
    H = Hessians(out)
    fit = [d for d in range(9) if d != 7]
    X = torch.cat([docs[d][0] for d in fit])
    h, n, held = H.dense(3, "attn_in")
    assert n == len(X) and torch.allclose(h, X.T @ X, rtol=1e-4, atol=1e-4) and held.shape == (5, K) and torch.equal(held.float(), docs[7][0][cal._sample(len(docs[7][0]), 5)].bfloat16().float())
    assert H.dense("head", "head")[1] == len(X)
    hg, ng, heldg = H.experts(3, "gu", 0, E)
    hd, nd, _ = H.experts(3, "down", 0, E)
    for e in range(E):
        rows, gs, acts = [], [], []
        for d in fit:
            tok, pos = (idx[d][0] == e).nonzero(as_tuple=True)
            xe, ge = docs[d][0][tok], w[d][0][tok, pos]
            rows.append(xe * ge[:, None])
            acts.append(torch.nn.functional.silu(F.linear(xe, ex.gate_up_proj[e]).chunk(2, -1)[0]) * F.linear(xe, ex.gate_up_proj[e]).chunk(2, -1)[1] * ge[:, None])
        r, a = torch.cat(rows), torch.cat(acts)
        assert ng[e] == nd[e] == len(r) and torch.allclose(hg[e], r.T @ r, rtol=1e-3, atol=1e-4) and torch.allclose(hd[e], a.T @ a, rtol=1e-3, atol=1e-4), e
        assert len(heldg[e]) <= 3
    # a module whose forward is not the one Calibrator.inter rebuilds is refused
    bad = _ToyExperts(E, K, I, torch.nn.GELU())
    c2 = Calibrator(tempfile.mkdtemp(), device="cpu")
    c2.attach_experts(0, bad)
    try:
        c2.doc(0)
        bad(docs[0][0], idx[0][0], w[0][0])
    except SystemExit as err:
        assert "does not reproduce" in str(err)
    else:
        raise AssertionError("a mismatched experts module was accepted")
    print("[check] hooks: Hessians and held-out samples equal the direct sums for dense inputs, the head and experts; the experts' intermediate is verified; files read back")


def main(argv):
    if argv[1:] == ["check"]:
        check()
        return check_hooks()
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("cmd", choices=("docs",))
    ap.add_argument("tokenizer")
    ap.add_argument("text")
    ap.add_argument("out")
    ap.add_argument("--tokens", type=int, default=262144)
    ap.add_argument("--doc-max", type=int, default=4096)
    a = ap.parse_args(argv[1:])
    docs(a.tokenizer, a.text, a.out, a.tokens, a.doc_max)


if __name__ == "__main__":
    main(sys.argv)
