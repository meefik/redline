#!/usr/bin/env python3
"""Quantize a model's original checkpoint into the trellis ("tq") checkpoint scripts/pack.py packs.

    quantize.py qwen3_8-27b   <bf16 checkpoint> <out dir> [--bits 3 | --spec widths.json] [--embed-bits] [--head-bits]   (neither --bits nor --spec: specs/qwen3_8-27b.json, the shipped widths)
                              [--drafter <bf16 drafter dir>] [--layers N]
    quantize.py qwen4-35b-a3b <bf16 checkpoint> <out dir> [--bits 4 | --spec widths.json] [--head-bits 6] [--embed-bits 6] [--layers N] [--drafter <bf16 DFlash2 drafter dir>]
    quantize.py inkling-2-mini <checkpoint> <out dir> [--layers N] [--bits 4 | --spec widths.json] [--drafter <bf16 DFlash2 drafter dir>]
    quantize.py drafter <bf16 DFlash2 drafter dir> <out dir>
    quantize.py qwen4-35b-a3b <checkpoint> <out dir> --hessians <calib dir> [--calibrate experts,dense,head]
    quantize.py check
    quantize.py qwen4-35b-a3b <checkpoint> <out dir> --ngram-only
    quantize.py <qwen3_8-27b | qwen4-35b-a3b | muse-glimmer-1_5-30b> <checkpoint> <out dir> --vision-only
    quantize.py qwen4-35b-a3b <checkpoint> <out dir> --hessians <calib dir> --experts-only A:B

`drafter` makes a drafter alone (it is not part of a model's checkpoint), and Qwen4's --ngram-only <out>/art/ with the n-gram table alone, for pack.py's
--drafter-only / --ngram-only: the target's own files stay as they are. --vision-only writes <out>/vision/ with the model's vision tower (pack.py --vision-only).

Needs PyTorch with a GPU (ROCm or CUDA) and Triton. Every quantized tensor is a rl6-code trellis (L 16, 256-row tail-biting runs, one scale per row) in a
128-block Hadamard basis of the input features, coded per row with no calibration (H = I: no Hessians, so no GPTQ error feedback).
A finished layer is kept, so a rerun resumes.

  qwen3_8-27b    <out>/model-L<i>.safetensors (the linears at --bits or the widths of --spec); model-embed (scales per 128 columns); model-head (lm_head at --head-bits); model-rest (everything else as stored, except the GDN's in_proj_b / in_proj_a in 8 bits); config.json. With --drafter, <out>/drafter/ (its
                 linears in 4 bits, its selector's projection and codebooks in 8 bits: the same for every model).
  inkling-2-mini <out>/experts/ (the routed experts, pack.py's --experts: layer<i>.safetensors and config.json): the checkpoint's NVFP4 experts (layers 0-19) dequantised
                 as the reference does and coded in the widths of --spec (3 to 6 bits a layer, {"default": 3, "units": {"L6.experts": 4, ...}}; neither --spec nor --bits: specs/inkling-2-mini.json, the shipped widths; --bits: that width everywhere), its MXFP8 ones (layers 20-23) in 6; w13's rows de-interleaved (the gate rows, then the up rows).
                 <out>/art/ (pack.py's checkpoint): the attention projections and the unembedding in 6 bits, the embedding in 6 bits with scales per 128 columns, the
                 router and the small projections in 8 bits (<stem>.q8, <stem>.q8s), everything else as stored. With --drafter, <out>/drafter/ (as Qwen3.8's).
  muse-glimmer-1_5-30b  as Qwen3.8 (model-L<i>: per layer self_attn.qkv_proj, o_proj, mlp.gate_proj + up_proj coded as one matrix, down_proj; model-embed, model-head; model-rest) at --bits
                 (default 4) or the widths of --spec; the embedding and head (6 bits) padded with zero rows to a multiple of 256. self_attn.qkv_proj is the one matrix the engine reads: per
                 query head 128 query rows then its 128 gate rows, then the key rows, then the value rows (gate_proj of the attention is in it).
  qwen4-35b-a3b  <out>/experts/ (the routed experts, H = I: layer<i>.safetensors and config.json, pack.py's --experts; 4 bits a layer, or 5 where --spec's "experts" says); <out>/art/ (pack.py's checkpoint:
                 the attention and GDN projections and lm_head in 6 bits (--spec, --head-bits), the input projections as the one matrix the engine reads (self_attn.qkv_proj,
                 linear_attn.in_proj_qkvz), the embedding in 6 bits (--embed-bits) with scales per 128 columns (model-embed); the other dense matrices and the n-gram table
                 in 8 bits: <stem>.q8 U8 and <stem>.q8s F32, one scale per 128 weights; everything else as stored); with --drafter, <out>/drafter/ (as Qwen3.8's).

Nothing is calibrated unless given --hessians: the shipped models' linears were coded with calibration Hessians (GPTQ), so these come out with a larger error. --hessians <dir> (made by `ref.py calibrate` from tests/corpus/calib-v1 through scripts/gptq.py) codes by
GPTQ, with the Hessians of the matrices' inputs in place of H = I, what --calibrate picks (default experts, dense, head):
  qwen3_8-27b, muse-glimmer-1_5-30b   dense: every linear of a layer (keys attn_in, attn_out, mlp_in, mlp_down); head
  qwen4-35b-a3b  experts (each with its own); dense: the attention and GDN projections (attn_in, attn_out); head
  inkling-2-mini experts; dense: the attention projections (each stem its own key); head (the unembedding)
Every layer coded needs its file (--layers N takes the first N). A matrix prints its held-out output error for H = I and for GPTQ. The format, the widths and the engine do not change.
`quantize.py check` (GPU) shows that H = I is the coding above.
"""
import argparse
import functools
import glob
import json
import math
import os
import re
import shutil
import sys
import time

import numpy as np
import torch
import triton
import triton.language as tl
from safetensors import safe_open
from safetensors.torch import save_file

import gptq
import models

DEV = "cuda"
L, T = 16, 256
RL6_A, RL6_B = 16078309, 482661503   # the code: 6-bit bytes of lo24(s) * A + B, values in [-126, 126]
GAIN = {2: 1.04, 3: 1.08, 4: 1.12, 5: 1.16, 6: 1.24, 7: 1.24}   # the row scale's gain by width
GAIN_OUT = {5: 1.36, 6: 1.5, 7: 1.6}   # the projections fed by attention heads take more from five bits up
PFX = "model.language_model."
VITERBI_BYTES = 2 << 30   # back-pointer memory of one Viterbi call
N0 = 256   # gptq.blend: a matrix input of fewer rows than this is mostly the identity
ROWS = 1 << 15   # rows (of all the matrices of a call) a calibrated column search takes at once


# ---- rotation: the block-128 Hadamard of the input features
def hadamard(n=128):
    h = torch.ones((1, 1))
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


def rot_cols(W, d=None, rows=1 << 15):
    """(W diag(d)) blockdiag(H): rotate the input features (d: +-1 signs or None). In chunks of rows: one batched matmul over Qwen4's whole lm_head
    (248,320 x 2048) gave wrong rows past about 130k on ROCm."""
    N, K = W.shape
    if d is not None:
        W = W * d.to(W.device)[None, :]
    h = hadamard().to(W.device)
    return torch.cat([(W[r:r + rows].reshape(-1, K // 128, 128) @ h).reshape(-1, K) for r in range(0, N, rows)])


def signs(k, seed):
    g = torch.Generator().manual_seed(seed * 1_000_003 + k)
    return (torch.randint(0, 2, (k,), generator=g) * 2 - 1).to(torch.float32)


# ---- the trellis: the code, Viterbi search, words
@functools.cache
def code_table():
    """the integer values of the 2^L states and the table scaled to unit variance"""
    s = torch.arange(2 ** L, dtype=torch.int64)
    x = ((s & 0xFFFFFF) * RL6_A + RL6_B) & 0xFFFFFFFF
    v = sum(((x >> (8 * i)) & 63) for i in range(4)) - 126
    inv_std = float(1.0 / v.float().std())
    return (v.float() * inv_std).to(DEV), inv_std


_A, _B = tl.constexpr(RL6_A), tl.constexpr(RL6_B)


@triton.jit
def _mad(s, inv_std):
    x = (s.to(tl.uint32) & 0xFFFFFF) * _A + _B
    v = (x & 63) + ((x >> 8) & 63) + ((x >> 16) & 63) + ((x >> 24) & 63)
    return (v.to(tl.int32) - 126).to(tl.float32) * inv_std


@triton.jit
def _viterbi(w_ptr, m_ptr, bp_ptr, st_ptr, fix_ptr, T, inv_std, L: tl.constexpr, K: tl.constexpr, FIX: tl.constexpr):
    """One program = one sequence. m_t[u] = the best path cost into the states whose low L-K bits are u; state s = h * U + a * H + j with u = a * H + j.
    FIX: tail-biting, the start state's top L-K bits are given (the end state's low L-K bits)."""
    H: tl.constexpr = 1 << K
    U: tl.constexpr = 1 << (L - K)
    A: tl.constexpr = U // H
    pid = tl.program_id(0)
    a = tl.arange(0, A)[:, None]
    j = tl.arange(0, H)[None, :]
    u = a * H + j
    mrow = m_ptr + pid * U
    wrow = w_ptr + pid * T
    w0 = tl.load(wrow)
    if FIX:
        fx = tl.load(fix_ptr + pid)
    best = tl.full((A, H), float("inf"), tl.float32)
    arg = tl.zeros((A, H), tl.int32)
    for h in tl.static_range(H):
        c = _mad(h * U + u, inv_std)
        cand = (w0 - c) * (w0 - c)
        if FIX:
            cand = tl.where(((h * U + u) >> K) == fx, cand, float("inf"))
        take = cand < best
        best = tl.where(take, cand, best)
        arg = tl.where(take, h, arg)
    tl.store(bp_ptr + (pid * T + 1).to(tl.int64) * U + u, arg.to(tl.uint8))
    tl.store(mrow + u, best)
    tl.debug_barrier()
    for t in range(1, T - 1):
        wt = tl.load(wrow + t)
        best = tl.full((A, H), float("inf"), tl.float32)
        arg = tl.zeros((A, H), tl.int32)
        for h in tl.static_range(H):
            mh = tl.load(mrow + h * A + a)
            c = _mad(h * U + u, inv_std)
            cand = mh + (wt - c) * (wt - c)
            take = cand < best
            best = tl.where(take, cand, best)
            arg = tl.where(take, h, arg)
        tl.store(bp_ptr + (pid * T + t + 1).to(tl.int64) * U + u, arg.to(tl.uint8))
        tl.debug_barrier()
        tl.store(mrow + u, best)
        tl.debug_barrier()
    wl = tl.load(wrow + T - 1)
    bval = float("inf")
    bidx = 0
    for h in tl.static_range(H):
        mh = tl.load(mrow + h * A + a)
        s = h * U + u
        c = _mad(s, inv_std)
        cand = mh + (wl - c) * (wl - c)
        if FIX:
            cand = tl.where((s & (U - 1)) == fx, cand, float("inf"))
        mn = tl.min(cand)
        ix = tl.min(tl.where(cand == mn, s, 1 << 30))
        take = mn < bval
        bidx = tl.where(take, ix, bidx)
        bval = tl.where(take, mn, bval)
    s = bidx
    tl.store(st_ptr + pid * T + T - 1, s)
    for tt in range(0, T - 1):
        t = T - 1 - tt
        uu = s >> K
        hh = tl.load(bp_ptr + (pid * T + t).to(tl.int64) * U + uu).to(tl.int32)
        s = uu | (hh << (L - K))
        tl.store(st_ptr + pid * T + t - 1, s)


def _search(w, k, inv_std, fix=None):
    B = w.shape[0]
    U = 2 ** (L - k)
    m = torch.empty((B, U), dtype=torch.float32, device=w.device)
    bp = torch.empty((B, T, U), dtype=torch.uint8, device=w.device)
    st = torch.empty((B, T), dtype=torch.int32, device=w.device)
    _viterbi[(B,)](w, m, bp, st, st if fix is None else fix, T, inv_std, L=L, K=k, FIX=fix is not None, num_warps=16)
    return st


def trellis(seq, k, inv_std):
    """tail-biting search of the sequences seq [B, T] (float32): pass 1 on the sequence rolled by T/2 (the wrap point lands mid-path) is free, pass 2 fixes
    the start's top L-k bits to pass 1's end, so the stream is circular. Returns the states [B, T] int32."""
    out = []
    step = max(1, VITERBI_BYTES // (T * 2 ** (L - k)))
    for i in range(0, seq.shape[0], step):
        w = seq[i:i + step]
        st = _search(torch.roll(w, T // 2, 1).contiguous(), k, inv_std)
        fix = (st[:, T // 2 - 1] & (2 ** (L - k) - 1)).contiguous()
        out.append(_search(w.contiguous(), k, inv_std, fix))
    return torch.cat(out)


def pack_states(st, k):
    """states [S, T] -> words [S, k * T / 32] int32: the low k bits of each state, MSB first, at stream bits [t * k, t * k + k)"""
    S = st.shape[0]
    j = (st & ((1 << k) - 1)).to(torch.int64)
    bits = ((j[:, :, None] >> torch.arange(k - 1, -1, -1, device=st.device)) & 1).reshape(S, T * k)
    x = (bits.reshape(S, -1, 32) << torch.arange(31, -1, -1, device=st.device)).sum(-1) & 0xFFFFFFFF
    return torch.where(x >= 2 ** 31, x - 2 ** 32, x).to(torch.int32)


def words_of(codes, k):
    """codes int16 [N, K] (the low k bits of each row's state) -> words int32 [N / T, K, 8k] on the CPU"""
    return torch.stack([pack_states(codes[b * T:(b + 1) * T].t().long(), k).cpu() for b in range(codes.shape[0] // T)]).contiguous()


@torch.no_grad()
def code_rows(Wr, k, gain):
    """H = I: every column's 256-row runs are independent, so all of them go to the search at once. Wr [N, K] (rotated, on the GPU) ->
    (codes int16 [N, K], scale [N], the dequantised weights)"""
    N, K = Wr.shape
    code, inv_std = code_table()
    r = Wr.pow(2).mean(1).sqrt().clamp_min(1e-8) * gain
    seq = (Wr / r[:, None]).view(N // T, T, K).permute(0, 2, 1).reshape(-1, T).contiguous()
    st = trellis(seq, k, inv_std)
    D = code[st.long()].view(N // T, K, T).permute(0, 2, 1).reshape(N, K) * r[:, None]
    codes = (st & ((1 << k) - 1)).to(torch.int16).view(N // T, K, T).permute(0, 2, 1).reshape(N, K)
    return codes, (r * inv_std).float(), D


# ---- checkpoints
class Checkpoint:
    """the tensors of a folder of safetensors, by name"""

    def __init__(self, d):
        self.files = {}
        for p in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
            with safe_open(p, "pt", device="cpu") as f:
                self.files.update({n: p for n in f.keys()})
        if not self.files:
            raise SystemExit(f"{d}: no safetensors")

    def get(self, name):
        with safe_open(self.files[name], "pt", device="cpu") as f:
            return f.get_tensor(name)

    def __contains__(self, name):
        return name in self.files


def write_config(src, dst, **quant):
    cfg = json.load(open(os.path.join(src, "config.json")))
    cfg["quantization_config"] = {"quant_method": "tq", "code": "rl6", "mad": [RL6_A, RL6_B], "L": L, "T": T, **quant}
    json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=2)


def save(tensors, path, **settings):
    save_file(tensors, path + ".tmp", metadata={"format": "pt", **{k: str(v) for k, v in settings.items()}})
    os.replace(path + ".tmp", path)


def check_shard(path, bits, cal):
    """an experts shard is reused only when it was coded as this run would: its width and calibration are in its header (in the file itself, so they are there whenever it is).
    A shard from before they were recorded has its width in its tensors' shape; its calibration cannot be told, so it is reused with a warning (recoding takes hours)"""
    with safe_open(path, "pt") as h:
        meta = h.metadata() or {}
        if "bits" not in meta:
            words = next(n for n in h.keys() if n.endswith(".tq_words"))
            meta = {"bits": str(h.get_slice(words).get_shape()[-1] // 8), "cal": str(int(cal))}
            print(f"[quantize] {path}: calibration not recorded, taken to be as this run's", flush=True)
    have, want = (meta.get("bits"), meta.get("cal")), (str(bits), str(int(cal)))
    if have != want:
        sys.exit(f"{path}: coded with (bits, calibrated) = {have}, this run wants {want} (None: not recorded): remove it, or take another out dir")


@torch.no_grad()
def gptq_rows(Wr, Hs, k, gain, damp=0.01):
    """code_rows with a Hessian for each of B matrices of N rows: Wr [B * N, K] (rotated, on the GPU), Hs [B, K, K] -> (codes int16 [B * N, K], scale [B * N], the
    dequantised weights). A column's search runs over every row of every matrix at once (rows are independent); the error feedback is gptq.gptq_columns's. The
    row scale is code_rows's, from the weights before any feedback. With Hs = I and damp 0 every column is coded alone, as code_rows does (calib check on the GPU:
    `quantize.py check`). A matrix of more rows than ROWS goes in pieces of 256-row runs (the feedback of a row never reaches another)."""
    B, K = Hs.shape[0], Wr.shape[1]
    N = Wr.shape[0] // B
    code, inv_std = code_table()
    Hinv = gptq.hinv_factor(Hs, damp).to(Wr.device)
    W3 = Wr.view(B, N, K)
    step = max(T, ROWS // B // T * T)
    codes = torch.empty((B, N, K), dtype=torch.int16, device=Wr.device)
    scale = torch.empty((B, N), dtype=torch.float32, device=Wr.device)
    D = torch.empty((B, N, K), dtype=torch.float32, device=Wr.device)
    for n0 in range(0, N, step):
        n1 = min(n0 + step, N)
        m = n1 - n0
        r = W3[:, n0:n1].pow(2).mean(-1).sqrt().clamp_min(1e-8) * gain

        def quant(j, w):
            st = trellis((w / r).reshape(-1, T).contiguous(), k, inv_std)
            codes[:, n0:n1, j] = (st & ((1 << k) - 1)).to(torch.int16).reshape(B, m)
            return code[st.long()].reshape(B, m) * r

        D[:, n0:n1] = gptq.gptq_columns(W3[:, n0:n1].clone(), Hinv, quant)
        scale[:, n0:n1] = (r * inv_std).float()
    return codes.view(B * N, K), scale.view(B * N), D.view(B * N, K)


def tq_pack(base, codes, scale, k):
    return {base + ".tq_words": words_of(codes, k), base + ".tq_scale": scale.cpu().contiguous()}


def code_calibrated(base, Wr, Hs, k, gain, held=None):
    """the tensors of B matrices stacked in Wr [B * N, K] (rotated), coded by GPTQ with Hs [B, K, K]; with held (a list of B row sets [R, K] in the same basis, or None
    for a matrix without) also the relative output error of each matrix on them, for these codes and for code_rows's (H = I): (tensors, [errors], [errors of H = I])"""
    codes, scale, D = gptq_rows(Wr, Hs, k, gain)
    t = tq_pack(base, codes, scale, k)
    if held is None or all(h is None for h in held):
        return t, [], []
    D0 = code_rows(Wr, k, gain)[2]
    N = Wr.shape[0] // Hs.shape[0]
    new, old = [], []
    for b, X in enumerate(held):
        if X is not None:
            s = slice(b * N, (b + 1) * N)
            new.append(gptq.out_err_rows(D[s], Wr[s], X))
            old.append(gptq.out_err_rows(D0[s], Wr[s], X))
    return t, new, old


def tq_tensors(base, Wr, k, gain):
    """the tensors of one linear whose rotated weights are Wr [N, K] on the GPU, and its relative weight error"""
    codes, scale, D = code_rows(Wr, k, gain)
    err = ((D - Wr).pow(2).sum() / Wr.pow(2).sum()).item()
    return {base + ".tq_words": words_of(codes, k), base + ".tq_scale": scale.cpu().contiguous()}, err


def code_linear(base, W, k, gain, policy):
    """the trellis of W [N, K] (on the GPU), with random input signs (the engine's `signed` tensors) per policy: never, always, or auto (coded both ways, the
    lower weight error kept): (tensors, relative error, signed)"""
    best = None
    for d in ((None, signs(W.shape[1], SIGN_SEED)) if policy == "auto" else (signs(W.shape[1], SIGN_SEED),) if policy == "always" else (None,)):
        t, err = tq_tensors(base, rot_cols(W, d), k, gain)
        if best is None or err < best[1]:
            best = (t, err, d is not None)
        torch.cuda.empty_cache()
    return best


# ---- Qwen3.8-27B
SPLIT = {"ffn_gate_up": ("mlp.gate_proj", "mlp.up_proj"), "ffn_down": ("mlp.down_proj",),
         "ssm_inz": ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"), "ssm_out": ("linear_attn.out_proj",),
         "attn_qg": ("self_attn.q_proj",), "attn_k": ("self_attn.k_proj",), "attn_v": ("self_attn.v_proj",), "attn_output": ("self_attn.o_proj",),
         "attn_qkvg": ("self_attn.qkv_proj",)}
KINDS = {"full_attention": ("attn_qg", "attn_k", "attn_v", "attn_output", "ffn_gate_up", "ffn_down"),
         "linear_attention": ("ssm_inz", "ssm_out", "ffn_gate_up", "ffn_down"),
         "glimmer": ("attn_qkvg", "attn_output", "ffn_gate_up", "ffn_down")}   # Muse-Glimmer: every layer the same linears
UNIT = {"attn_qg": "attn_in", "attn_k": "attn_in", "attn_v": "attn_in", "ssm_inz": "attn_in", "attn_qkvg": "attn_in", "attn_output": "attn_out", "ssm_out": "attn_out",
        "ffn_gate_up": "mlp_in", "ffn_down": "mlp_down"}   # the linears the engine reads as one matrix share a width
GLIMMER = "muse-glimmer-1_5-30b"
GLIMMER_HEADS, GLIMMER_HD = 32, 128


def linear_weight(ck, layer, m):
    """the HF linear `m` of a layer in f32; Muse-Glimmer's self_attn.qkv_proj is the one matrix the engine reads: per query head its 128 query rows then its 128 gate rows
    (the fused QK / RoPE kernel takes the gate along with the query), then the key rows and the value rows"""
    g = lambda n: ck.get(f"{PFX}layers.{layer}.self_attn.{n}.weight").float()
    if m != "self_attn.qkv_proj":
        return ck.get(f"{PFX}layers.{layer}.{m}.weight").float()
    q, gate = (x.view(GLIMMER_HEADS, GLIMMER_HD, -1) for x in (g("q_proj"), g("gate_proj")))
    return torch.cat([torch.stack([q, gate], 1).reshape(2 * GLIMMER_HEADS * GLIMMER_HD, -1), g("k_proj"), g("v_proj")])


def padded(W):
    """W [V, K] with zero rows up to a multiple of the trellis's 256 (the padded vocabulary of Glimmer's embedding and head)"""
    return torch.cat([W, torch.zeros((-W.shape[0] % T, W.shape[1]), dtype=W.dtype)]) if W.shape[0] % T else W
SIGNED_KINDS = ("attn_output", "ssm_out")   # the output projections: signs "auto" (the others never; measured: signs change the error of no other matrix)
SIGN_SEED = 1   # the models that sign must have rot_seed 1 in their header (Qwen3.8 does)


def qwen3_linears(a, ck, types, out):
    """every linear at its width (a.spec: {"default": k, "units": {"L12.mlp_down": 4, ...}}, a unit being attn_in, attn_out, mlp_in or mlp_down of a layer).
    A layer is kept when its shard was made at the same widths. Returns the names of the linears coded with random signs and every linear's width."""
    signed, bits = set(), {}
    for layer, ltype in enumerate(types[:a.layers or len(types)]):
        if layer < a.from_layer:
            continue   # --from-layer: another process codes the layers before it (a library built on two cards)
        shard = os.path.join(out, f"model-L{layer:02d}.safetensors")
        meta = shard + ".json"
        want = {kind: a.spec["units"].get(f"L{layer}.{UNIT[kind]}", a.spec["default"]) for kind in KINDS[ltype]}
        if not (os.path.exists(shard) and os.path.exists(meta) and json.load(open(meta))["bits"] == want and json.load(open(meta)).get("cal", False) == a.dense_cal):
            t0, tensors, sg = time.time(), {}, []
            for kind in KINDS[ltype]:
                ws = [linear_weight(ck, layer, m) for m in SPLIT[kind]]
                W = torch.cat(ws).to(DEV)
                k = want[kind]
                gain = (GAIN_OUT if kind in SIGNED_KINDS else {}).get(k, GAIN[k])
                policy = "auto" if kind in SIGNED_KINDS else "never"
                if a.dense_cal:   # the signs are the weight error's choice (H = I); the Hessian is of the input in the basis they make
                    d = signs(W.shape[1], SIGN_SEED) if policy == "auto" and code_linear("X", W, k, gain, policy)[2] else None
                    Hs, held = dense_cal(a.cal.dense(layer, UNIT[kind]), d)
                    t, new, old = code_calibrated("X", rot_cols(W, d), Hs, k, gain, held)
                    is_signed, err = d is not None, new[0] if new else float("nan")
                    msg = f"held-out out-err H = I {old[0] if old else float('nan'):.5f} -> GPTQ {err:.5f}"
                else:
                    t, err, is_signed = code_linear("X", W, k, gain, policy)
                    msg = f"out-err {err:.5f}"
                row = 0
                for m, w in zip(SPLIT[kind], ws):   # the coded rows of the joint matrix, back to the HF linears
                    n = w.shape[0]
                    b0, b1 = row // T, (row + n) // T
                    base = f"{PFX}layers.{layer}.{m}"
                    tensors[base + ".tq_words"] = t["X.tq_words"][b0:b1].contiguous()
                    tensors[base + ".tq_scale"] = t["X.tq_scale"][row:row + n].contiguous()
                    row += n
                if is_signed:
                    sg.append(f"layers.{layer}.{SPLIT[kind][0]}")
                print(f"[quantize] L{layer} {kind:12s} k{k} {msg}{' signed' if is_signed else ''}", flush=True)
            save(tensors, shard)
            json.dump({"bits": want, "signed": sg, "cal": a.dense_cal}, open(meta, "w"))
            print(f"[quantize] layer {layer} in {time.time() - t0:.0f} s", flush=True)
        signed.update(json.load(open(meta))["signed"])
        bits.update({f"layers.{layer}.{m}": want[kind] for kind in KINDS[ltype] for m in SPLIT[kind]})
    return sorted(signed), bits


def embed_tensors(W, bits, group=128, chunk=16384):
    """the embedding W [V, K] (V % 256 == 0) coded with H = I, one scale per row and `group` columns (the columns of a group are coded with their own row scales):
    (words, scales)"""
    V, K = W.shape
    words = torch.empty((V // T, K, 8 * bits), dtype=torch.int32)
    scale = torch.empty((V, K // group), dtype=torch.bfloat16)
    for r0 in range(0, V, chunk):
        r1 = min(V, r0 + chunk)
        wr = rot_cols(W[r0:r1].to(DEV).float())
        codes = torch.empty(wr.shape, dtype=torch.int16, device=DEV)
        for g0 in range(0, K, group):
            c, s, _ = code_rows(wr[:, g0:g0 + group].contiguous(), bits, GAIN[bits])
            codes[:, g0:g0 + group] = c
            scale[r0:r1, g0 // group] = s.to(torch.bfloat16).cpu()
        words[r0 // T:r1 // T] = words_of(codes, bits)
    return words, scale.contiguous()


def qwen3_embed(ck, out, bits, group=128, chunk=16384):
    words, scale = embed_tensors(padded(ck.get(PFX + "embed_tokens.weight")), bits, group, chunk)
    save({PFX + "embed_tokens.tq_words": words, PFX + "embed_tokens.tq_gscale": scale}, os.path.join(out, "model-embed.safetensors"))
    return {"bits": bits, "group": group, "code": "rl6", "L": L, "T": T}


def qwen3_head(ck, out, bits, entry=None, chunk=32768):
    """lm_head [V, K] (V % 256 == 0) as one trellis linear, in the order of the token ids; entry: Hessians.dense's for the head (GPTQ)"""
    W = padded(ck.get("lm_head.weight")).float()
    words, scale, errs = [], [], []
    Hs, held = dense_cal(entry) if entry else (None, None)
    for r0 in range(0, W.shape[0], chunk):
        Wr = rot_cols(W[r0:r0 + chunk].to(DEV))
        if entry:
            t, new, old = code_calibrated("X", Wr, Hs, bits, GAIN[bits], held)
            errs.append((new[0], old[0]) if new else (float("nan"),) * 2)
        else:
            t, err = tq_tensors("X", Wr, bits, GAIN[bits])
        words.append(t["X.tq_words"])
        scale.append(t["X.tq_scale"])
        torch.cuda.empty_cache()
    if entry:
        print(f"[quantize] head: k{bits} held-out out-err H = I {np.mean([e[1] for e in errs]):.6f} -> GPTQ {np.mean([e[0] for e in errs]):.6f}", flush=True)
    else:
        print(f"[quantize] head: k{bits} out-err {err:.6f}", flush=True)
    save({"lm_head.tq_words": torch.cat(words), "lm_head.tq_scale": torch.cat(scale)}, os.path.join(out, "model-head.safetensors"))


DRAFTER_LINEAR = re.compile(r"^(layers\.\d+\.(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj|(attention|mlp)_conv\.kernel_projection)|fc)\.weight$")
DRAFTER_Q8 = re.compile(r"^candidate_selector\.(hidden_projection\.weight|(predecessor|successor)_codebook)$")
DRAFTER_BITS = 4


def drafter(src, out):
    """the DFlash2 drafter of any model, one format: the big linears in the trellis with H = I (a weaker drafter costs speed, never output quality), the
    selector's projection and codebooks in 8 bits (<stem>.q8, <stem>.q8s), the rest as stored"""
    os.makedirs(out, exist_ok=True)
    tensors = {}
    with safe_open(os.path.join(src, "model.safetensors"), "pt", device="cpu") as f:
        for n in sorted(f.keys()):
            w = f.get_tensor(n)
            if DRAFTER_LINEAR.match(n):
                if w.shape[0] % 256:   # the trellis codes 256-row blocks: pad with copies of the first rows (the engine reads the real ones)
                    w = torch.cat([w, w[:256 - w.shape[0] % 256]])
                t, err = tq_tensors(n[:-len(".weight")], rot_cols(w.float().to(DEV)), DRAFTER_BITS, GAIN[DRAFTER_BITS])
                tensors.update(t)
                print(f"[quantize] drafter {n} k{DRAFTER_BITS} rel err {err:.5f}", flush=True)
                torch.cuda.empty_cache()
            elif DRAFTER_Q8.match(n):
                stem = n[:-len(".weight")] if n.endswith(".weight") else n
                tensors[stem + ".q8"], tensors[stem + ".q8s"] = q8(w)
            else:
                tensors[n] = w
    save(tensors, os.path.join(out, "model.safetensors"))
    write_config(src, out, rotation={"type": "hadamard-block", "block": 128, "signs": False, "seed": 0, "signed": []}, bits=DRAFTER_BITS)


def qwen3(a):
    ck = Checkpoint(a.checkpoint)
    cfg = json.load(open(os.path.join(a.checkpoint, "config.json")))
    types = cfg.get("text_config", cfg)["layer_types"]
    if a.model == GLIMMER:
        types = ["glimmer"] * len(types)
    os.makedirs(a.out, exist_ok=True)
    signed, bits = qwen3_linears(a, ck, types, a.out)
    if a.linears_only:
        return
    embed = qwen3_embed(ck, a.out, a.embed_bits)
    qwen3_head(ck, a.out, a.head_bits, a.cal.dense("head", "head") if a.head_cal else None)
    done = {f"{PFX}layers.{l}.{m}.weight" for l, t in enumerate(types) for kind in KINDS[t] for m in SPLIT[kind]}
    done |= {f"{PFX}layers.{l}.self_attn.{m}_proj.weight" for l in range(len(types)) for m in "qkv"} | {f"{PFX}layers.{l}.self_attn.gate_proj.weight" for l in range(len(types))} if a.model == GLIMMER else set()
    done |= {PFX + "embed_tokens.weight", "lm_head.weight"}
    rest = {}
    for n in sorted(ck.files):
        if n in done or ".visual." in n or n.startswith(("mtp.", "model.visual.", "model.vision_")):
            continue
        if re.fullmatch(r".*layers\.\d+\.linear_attn\.in_proj_[ab]\.weight", n):   # the GDN's b and a projections: 8 bits, as every small matrix
            rest[n[:-len(".weight")] + ".q8"], rest[n[:-len(".weight")] + ".q8s"] = q8(ck.get(n))
        else:
            rest[n] = ck.get(n)
    save(rest, os.path.join(a.out, "model-rest.safetensors"))
    write_config(a.checkpoint, a.out, bits=bits, embed=embed,
                 rotation={"type": "hadamard-block", "block": 128, "signs": False, "seed": SIGN_SEED, "signed": signed})
    for p in glob.glob(os.path.join(a.checkpoint, "*")):
        if p.endswith((".json", ".jinja", ".txt")) and not p.endswith(("config.json", "index.json")):
            shutil.copy2(p, a.out)
    if a.drafter:
        drafter(a.drafter, os.path.join(a.out, "drafter"))


def art_rest(w, ck, short, q8_re, layers):
    """the tensors of the checkpoint `ck` that are not coded as a trellis: `short(name)` is the name relative to the text model (None: left out), the ones matching
    q8_re in 8 bits (<stem>.q8, <stem>.q8s in place of <stem>.weight), the others as stored; layers: only the first `layers` layers (0: all)"""
    for n in sorted(ck.files):
        t = short(n)
        if t is None or (layers and t.startswith("layers.") and int(t.split(".")[1]) >= layers):
            continue
        if q8_re.fullmatch(t):
            stem = n[:-len(".weight")] if n.endswith(".weight") else n
            codes, sc = q8(ck.get(n))
            w.add(stem + ".q8", codes)
            w.add(stem + ".q8s", sc)
        else:
            w.add(n, ck.get(n))


# ---- Inkling-2-Mini
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def inkling_dequant(ck, layer, name, es):
    """experts `es` of w13 / w2 [E, R, C] of a layer, dequantised as transformers' Inkling2LoopDequantizeExperts does (f32, rounded to bf16 once), on the GPU,
    and the width they are coded in: NVFP4 -> 4, MXFP8 -> 6"""
    pfx = f"model.llm.layers.{layer}.mlp.experts.{name}"
    w, s = ck.get(pfx + "_weight")[es].to(DEV), ck.get(pfx + "_weight_scale")[es].to(DEV).float()
    if pfx + "_weight_amax" in ck:   # NVFP4: two e2m1 codes a byte (the even column in the low nibble), a scale per 16 columns, a factor per expert
        g = ck.get(pfx + "_weight_amax")[es].to(DEV) / ck.get(pfx + "_weight_outer_scale_denominator").to(DEV)
        v = torch.tensor(E2M1, device=DEV)
        mag = lambda c: torch.where((c & 8) > 0, -v[(c & 7).long()], v[(c & 7).long()])
        x = torch.stack([mag(w & 15), mag(w >> 4)], -1).flatten(-2)
        return (x * s.repeat_interleave(16, -1) * g[:, None, None]).bfloat16().float(), 4
    s = torch.where(s > 0, 2.0 ** (s - 127), torch.tensor(2.0 ** -127, device=DEV))   # MXFP8: an e8m0 scale per 32 columns
    return (w.float() * s.repeat_interleave(32, -1)).bfloat16().float(), 6


def inkling_experts(a, ck):
    out = os.path.join(a.out, "experts")
    os.makedirs(out, exist_ok=True)
    for layer in range(a.layers or 24):
        path = os.path.join(out, f"layer{layer}.safetensors")
        if os.path.exists(path):
            k = 6   # MXFP8
            if f"model.llm.layers.{layer}.mlp.experts.w13_weight_amax" in ck:   # NVFP4, as inkling_dequant and the spec below
                k = a.spec["units"].get(f"L{layer}.experts", a.spec["default"]) if a.spec else 4
            check_shard(path, k, a.expert_cal)
            continue
        t0, tensors = time.time(), {}
        for name in ("w13", "w2"):
            words, scale, errs, new, old = [], [], [], [], []
            for e0 in range(0, 128, 16):
                W, k = inkling_dequant(ck, layer, name, slice(e0, e0 + 16))
                if k == 4 and a.spec:   # an NVFP4 layer's width is the spec's (MXFP8 layers stay 6)
                    k = a.spec["units"].get(f"L{layer}.experts", a.spec["default"])
                E, N, K = W.shape
                if name == "w13":   # gate i = row 2 i, up i = row 2 i + 1: the gate rows, then the up rows
                    W = torch.cat([W[:, 0::2], W[:, 1::2]], 1)
                if a.expert_cal:
                    Hs, held, _ = expert_cal(a.cal, layer, "gu" if name == "w13" else "down", e0, e0 + E)
                    t, e_new, e_old = code_calibrated("X", rot_cols(W.reshape(-1, K)), Hs, k, GAIN[k], held)
                    new, old = new + e_new, old + e_old
                else:
                    t, err = tq_tensors("X", rot_cols(W.reshape(-1, K)), k, GAIN[k])
                    errs.append(err)
                words.append(t["X.tq_words"].reshape(E, N // T, K, 8 * k))
                scale.append(t["X.tq_scale"].reshape(E, N))
                del W
                torch.cuda.empty_cache()
            tensors[f"mlp.experts.{name}.tq_words"], tensors[f"mlp.experts.{name}.tq_scale"] = torch.cat(words), torch.cat(scale)
            if a.expert_cal:
                print_cal(f"layer {layer} {name} k{k}", new, old)
            else:
                print(f"[quantize] layer {layer} {name}: k{k} rel err mean {sum(errs) / len(errs):.5f} max {max(errs):.5f}", flush=True)
        save(tensors, path, bits=k, cal=int(a.expert_cal))
        print(f"[quantize] layer {layer} in {time.time() - t0:.0f} s", flush=True)
    json.dump({"quant_method": "tq", "code": "rl6", "mad": [RL6_A, RL6_B], "L": L, "T": T, "bits": {"nvfp4": 4, "mxfp8": 6},
               "rotation": {"type": "hadamard-block", "block": 128, "signs": False}}, open(os.path.join(out, "config.json"), "w"), indent=2)


# the Inkling matrices coded as the trellis (rows each a multiple of 256, the members of a matrix stacked) and their gain: the inputs' lowest error is at
# GAIN[6], the projections fed by attention heads (wo) want the Qwen4 output projections' 2.0
INKLING_TQ = (("attn.wq_du", 3072, GAIN[6], "never"), ("attn.wk_dv", 1024, GAIN[6], "never"), ("attn.wv_dv", 1024, GAIN[6], "never"), ("attn.gate_attn", 3072, GAIN[6], "never"),
              ("attn.wo_ud", 2304, 2.0, "never"))   # (stem, rows, gain, signs). "auto" lowers wo's weight error (x 0.8 at the median, 0.69 at best) and no other matrix's, but
# redline score does not follow: KL 0.01184 -> 0.01240 (13 of 24 layers signed; the experts' error is ten times wo's)
# the small matrices in 8 bits (one scale per 128 weights; K % 128 == 0): the router and the relative-position, sink and dynamic-convolution projections; the controllers'
# forget and gain matrices (K = 64) stay as stored
INKLING_Q8 = re.compile(r"layers\.\d+\.(attn\.(wr_du\.weight|attn_sink_proj\.weight|[kv]_sconv\.weight_proj)|mlp\.gate\.weight|controllers\.\w+\.down_weight)")
INKLING_VOCAB = 200058   # the head's rows (the checkpoint's unembedding is padded to 201024): padded to 200192 = 782 * 256 with zero rows


def inkling_art(a, ck):
    """<out>/art/ (pack.py's checkpoint): the attention projections and the unembedding in 6 bits, everything else as stored except the routed experts (inkling_experts)
    and the vision tower"""
    w = Writer(os.path.join(a.out, "art"))
    done = set()
    for layer in range(a.layers or 24):
        for stem, n, gain, policy in INKLING_TQ:
            base = f"model.llm.layers.{layer}.{stem}"
            qwen4_tq(w, ck, base, [base], TQ_BITS, gain, policy, "model.llm.", hess=a.cal.dense(layer, stem) if a.dense_cal else None)
            done.add(f"model.llm.layers.{layer}.{stem}.weight")
    U = ck.get("model.llm.unembed.weight")[:INKLING_VOCAB]
    pad = torch.zeros((-INKLING_VOCAB % T, U.shape[1]), dtype=U.dtype)
    Wr = rot_cols(torch.cat([U, pad]).float().to(DEV))
    if a.head_cal:
        Hs, held = dense_cal(a.cal.dense("head", "head"))
        t, new, old = code_calibrated("model.llm.unembed", Wr, Hs, TQ_BITS, GAIN[TQ_BITS], held)
        err = new[0] if new else float("nan")
    else:
        t, err = tq_tensors("model.llm.unembed", Wr, TQ_BITS, GAIN[TQ_BITS])
    for n, x in t.items():
        w.add(n, x)
    print(f"[quantize] unembed: k{TQ_BITS} rel err {err:.5f}", flush=True)
    done.add("model.llm.unembed.weight")
    E = ck.get("model.llm.embed.weight")[:INKLING_VOCAB]   # the same rows as the unembedding's, 6 bits, scales per 128 columns
    words, scale = embed_tensors(torch.cat([E, torch.zeros((-INKLING_VOCAB % T, E.shape[1]), dtype=E.dtype)]), TQ_BITS)
    w.add("model.llm.embed.tq_words", words)
    w.add("model.llm.embed.tq_gscale", scale)
    done.add("model.llm.embed.weight")
    art_rest(w, ck, lambda n: n[len("model.llm."):] if n.startswith("model.llm.") and n not in done and ".mlp.experts." not in n else None, INKLING_Q8, a.layers)   # not the vision tower or the MTP head (DFlash2 drafts instead)
    w.flush()
    shutil.copy(os.path.join(a.checkpoint, "tokenizer.json"), os.path.join(a.out, "art", "tokenizer.json"))


# ---- Qwen4-35B-A3B
G = 128   # 8-bit tensors: one scale per 128 weights of a row (the dense kernels sum K in chunks of 128)
TQ_BITS = 6   # the trellis width of Inkling's dense projections, unembedding and embedding, and Qwen4's default
# Qwen4's trellis matrices -> (their members in row order (each a multiple of 256 rows: coding the whole is coding each), their unit). A unit's width is a.spec's (the
# units of Qwen3.8's names: attn_in, attn_out). Without input signs the output projections' heavy rows want more gain than Qwen3.8's GAIN_OUT; measured as the
# weight error over gains on layers 0, 3 and 11 (o_proj, out_proj; the inputs' is lowest at GAIN[k]): attention o_proj best 1.3 / 1.5-1.8 / 1.8-2.0 at 4 / 5 / 6 bits,
# GDN out_proj 1.6 / 2.0 / 2.0 (flat within 5 % around the best, so one table)
TQ4 = {
    "self_attn.qkv_proj": (("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"), "attn_in"),
    "self_attn.o_proj": (("self_attn.o_proj",), "attn_out"),
    "linear_attn.in_proj_qkvz": (("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"), "attn_in"),
    "linear_attn.out_proj": (("linear_attn.out_proj",), "attn_out"),
}
GAIN_OUT4 = {4: 1.5, 5: 1.8, 6: 2.0}
Q8 = re.compile(r"(layers\.\d+\.(self_attn\.indexer\.index_qk_proj"
                r"|linear_attn\.(in_proj_b|in_proj_a)"
                r"|mlp\.(gate|shared_expert_gate|shared_expert\.(gate_proj|up_proj|down_proj))"
                r"|ple\.(key_proj|value_proj|ple_embedding\.ngram_embedding\.shard_\d+)"
                r"|(attn|mlp)_hyper_connection\.(input_mix_weight_down|input_mix_weight_up|block_inject_weight))"
                r"|hyper_connection_mixer\.(input_mix_weight_down|input_mix_weight_up))"
                r"\.weight")


@torch.no_grad()
def q8(w, rows=1 << 20):
    """bf16 [N, K] (K % 128 == 0) -> (codes uint8 [N, K], two's complement, scale f32 [N, K / 128]): w = q * s, s = max |w| / 127 over the group, q = round
    half to even of w / s"""
    N, K = w.shape
    if K % G:
        raise ValueError(f"K = {K} is not a multiple of {G}")
    codes, scales = [], []
    for r0 in range(0, N, rows):
        x = w[r0:r0 + rows].float().view(-1, K // G, G)   # on the CPU: the GPU divides by a scalar as a multiplication by its reciprocal, a last-bit difference
        s = x.abs().amax(-1) / 127.0
        codes.append(torch.round(x / torch.where(s > 0, s, torch.ones_like(s))[..., None]).clamp(-127, 127).to(torch.int8).view(-1, K).view(torch.uint8))
        scales.append(s)
    return torch.cat(codes), torch.cat(scales)


class Writer:
    """tensors collected into safetensors files of about 4 GB"""

    def __init__(self, d, limit=4 << 30):
        os.makedirs(d, exist_ok=True)
        self.d, self.limit, self.buf, self.size, self.n, self.signed = d, limit, {}, 0, 0, []

    def add(self, name, t):
        self.buf[name] = t.contiguous()
        self.size += t.numel() * t.element_size()
        if self.size >= self.limit:
            self.flush()

    def flush(self):
        if self.buf:
            save(self.buf, os.path.join(self.d, f"part-{self.n:03d}.safetensors"))
            self.buf, self.size, self.n = {}, 0, self.n + 1
        json.dump(self.signed, open(os.path.join(self.d, "signed.json"), "w"))   # the stems pack.py flags signed


def rot_hessian(H, d=None):
    """H [..., K, K] (Hessians in the model's basis, on the GPU) in the basis rot_cols(W, d) codes: (D B)T H (D B), D the signs, B the block Hadamard"""
    K = H.shape[-1]
    M = rot_cols(H.reshape(-1, K), d).reshape(H.shape)   # H D B
    return rot_cols(M.transpose(-1, -2).reshape(-1, K), d).reshape(H.shape)


def dense_cal(entry, d=None):
    """Hessians.dense's (H, rows, held rows) of one input -> (H [1, K, K] rotated and blended with the identity, on the GPU, and [the held rows rotated] or None)"""
    H, n, held = entry
    return gptq.blend(rot_hessian(H.to(DEV), d), n, N0)[None], ([rot_cols(held.to(DEV).float(), d)] if len(held) else None)


def expert_cal(cal, layer, which, lo, hi):
    """the routed experts lo .. hi - 1 of `layer` (which: gu, down): (their Hessians [B, K, K] rotated and blended, their held rows rotated (None: none), their row counts)"""
    H, n, held = cal.experts(layer, which, lo, hi)
    return (torch.stack([gptq.blend(h, c, N0) for h, c in zip(rot_hessian(H.to(DEV)), n)]),
            [rot_cols(x.to(DEV).float()) if len(x) else None for x in held], n)


def print_cal(what, new, old, extra=""):
    if not new:
        return print(f"[quantize] {what}: coded by GPTQ (no held-out rows measured){extra}", flush=True)
    print(f"[quantize] {what}: held-out relative output error H = I {np.mean(old):.5f} -> GPTQ {np.mean(new):.5f} ({np.mean(old) / np.mean(new):.2f}x; {len(new)} measured){extra}", flush=True)


def qwen4_experts(a, ck, cfg):
    """the routed experts of every layer (gate_up [E, 1024, 2048], down [E, 2048, 512]) coded with H = I, or each with its own Hessian (a.cal: ref.py calibrate, GPTQ),
    in the layout of the experts kernel: words [E, N / 256, K, 8k], scale [E, N]. The engine reads only the 4- and 5-bit widths."""
    out = os.path.join(a.out, "experts")
    os.makedirs(out, exist_ok=True)
    for layer in range(a.first, a.layers or cfg.get("text_config", cfg)["num_hidden_layers"]):
        path = os.path.join(out, f"layer{layer}.safetensors")
        k = a.spec["experts"].get(f"L{layer}", a.bits)   # a layer's width: the spec's "experts", else --bits (4)
        if os.path.exists(path):
            check_shard(path, k, a.expert_cal)
            continue
        t0, tensors = time.time(), {}
        for kind in ("gate_up_proj", "down_proj"):
            w = ck.get(f"{PFX}layers.{layer}.mlp.experts.{kind}")   # [E, N, K] bf16
            E, N, K = w.shape
            words, scale, errs, new, old, ntok = [], [], [], [], [], []
            for e0 in range(0, E, 32):
                blk = w[e0:e0 + 32].float().to(DEV)
                Wr = rot_cols(blk.reshape(-1, K))
                if a.expert_cal:
                    Hs, held, n = expert_cal(a.cal, layer, "gu" if kind == "gate_up_proj" else "down", e0, e0 + blk.shape[0])
                    t, e_new, e_old = code_calibrated("X", Wr, Hs, k, GAIN[k], held)
                    new, old, ntok = new + e_new, old + e_old, ntok + n
                else:
                    t, err = tq_tensors("X", Wr, k, GAIN[k])
                    errs.append(err)
                words.append(t["X.tq_words"].reshape(blk.shape[0], N // T, K, 8 * k))
                scale.append(t["X.tq_scale"].reshape(blk.shape[0], N))
                torch.cuda.empty_cache()
            tensors[f"mlp.experts.{kind}.tq_words"], tensors[f"mlp.experts.{kind}.tq_scale"] = torch.cat(words), torch.cat(scale)
            if a.expert_cal:
                print_cal(f"layer {layer} {kind}", new, old, f", rows an expert min {min(ntok)} median {int(np.median(ntok))}")
            else:
                print(f"[quantize] layer {layer} {kind}: {E} experts k{k} rel err mean {sum(errs) / len(errs):.5f} max {max(errs):.5f}", flush=True)
        save(tensors, path, bits=k, cal=int(a.expert_cal))
        print(f"[quantize] layer {layer} in {time.time() - t0:.0f} s", flush=True)
    json.dump({"quant_method": "tq", "code": "rl6", "mad": [RL6_A, RL6_B], "L": L, "T": T, "bits": a.bits,   # the default width: a layer's is its tensors' (pack.py and the engine read it there)
               "rotation": {"type": "hadamard-block", "block": 128, "signs": False}}, open(os.path.join(out, "config.json"), "w"), indent=2)


def qwen4_tq(w, ck, base, members, k, gain, policy="never", strip="", hess=None):
    """the trellis of the matrix whose rows are the checkpoint's `members` (stems), under `base`, with input signs per `policy` (code_linear); the engine's name of a
    signed one (base without the prefix `strip`) goes to w.signed. hess: Hessians.dense's entry for its input, the matrix coded by GPTQ (no input signs)"""
    W = torch.cat([ck.get(m + ".weight") for m in members]).float().to(DEV)
    if hess:
        assert policy == "never", "a calibrated matrix here has no input signs"
        Hs, held = dense_cal(hess)
        t, new, old = code_calibrated(base, rot_cols(W), Hs, k, gain, held)
        signed, msg = False, f"held-out relative output error H = I {old[0]:.5f} -> GPTQ {new[0]:.5f} ({old[0] / new[0]:.2f}x)" if new else "calibrated (no held-out rows)"
    else:
        t, err, signed = code_linear(base, W, k, gain, policy)
        msg = f"rel err {err:.5f}{' signed' if signed else ''}"
    for n, x in t.items():
        w.add(n, x)
    if signed:
        w.signed.append(base[len(strip):])
    print(f"[quantize] {base}: k{k} {msg}", flush=True)


def qwen4_art(a, ck, cfg):
    """the checkpoint without the routed experts, the vision tower and the MTP head (DFlash2 drafts instead), as pack.py's checkpoint argument: the
    projections of TQ4 and lm_head in the trellis, the embedding in the trellis (model-embed), the other dense matrices and the n-gram table (per
    shard) in 8 bits (<stem>.q8 and <stem>.q8s in place of <stem>.weight), everything else as stored"""
    out = os.path.join(a.out, "art")
    w = Writer(out)
    qwen3_embed(ck, out, a.embed_bits)
    qwen4_tq(w, ck, "lm_head", ("lm_head",), a.head_bits, GAIN[a.head_bits], hess=a.cal.dense("head", "head") if a.head_cal else None)
    tq = set()
    for layer in range(a.layers or cfg.get("text_config", cfg)["num_hidden_layers"]):
        p = f"{PFX}layers.{layer}."
        for base, (members, unit) in TQ4.items():
            if p + members[0] + ".weight" in ck:
                k = a.spec["units"].get(f"L{layer}.{unit}", a.spec["default"])
                hess = a.cal.dense(layer, unit) if a.dense_cal else None
                qwen4_tq(w, ck, p + base, [p + m for m in members], k, GAIN_OUT4[k] if unit == "attn_out" else GAIN[k], hess=hess)
                tq.update(p + m + ".weight" for m in members)
    def short(n):
        stem = n[len(PFX):] if n.startswith(PFX) else n
        drop = ".visual." in n or n.startswith(("model.visual.", "mtp.")) or ".mlp.experts." in n or n in tq or stem in ("embed_tokens.weight", "lm_head.weight")
        return None if drop else stem
    art_rest(w, ck, short, Q8, a.layers)
    w.flush()
    if os.path.isdir(os.path.join(a.checkpoint, "tokenizer-compat")):
        shutil.copytree(os.path.join(a.checkpoint, "tokenizer-compat"), os.path.join(out, "tokenizer-compat"), dirs_exist_ok=True)


def qwen4_ngram(a, ck):
    """<out>/art/ with the n-gram table's shards alone, in 8 bits as qwen4_art makes them"""
    out = os.path.join(a.out, "art")
    if os.path.isdir(out) and os.listdir(out):   # the Writer's part-000 and signed.json would replace a full quantisation's
        sys.exit(f"{out} is not empty: --ngram-only takes an out dir of its own")
    w = Writer(out)
    art_rest(w, ck, lambda n: n[len(PFX):] if n.startswith(PFX) and ".ple_embedding.ngram_embedding.shard_" in n else None, Q8, 0)
    w.flush()


# The vision tower (vision.red): the matrices in 8 bits, norms, biases and the position table as stored. Zero-padded to the shapes the shared kernels take (K a
# multiple of 128, rows a multiple of 256); the padding changes no result. Attention heads are 72 wide and the kernels' 128, so each head's rows of qkv and
# each head's columns of proj are padded to 128 (the same dot products). The patch embedding's Conv3d, whose stride is its kernel, is the linear it amounts to.
V_HEADS, V_HEAD, V_ATT = 16, 72, 128
V_SHAPES = {   # name in a block or outside: (checkpoint's rows, K) -> stored (rows, K)
    "patch_embed.proj": ((1152, 1536), (1280, 1536)),
    "attn.qkv": ((3456, 1152), (6144, 1152)),
    "attn.proj": ((1152, 1152), (1280, 2048)),
    "mlp.linear_fc1": ((4304, 1152), (4352, 1152)),
    "mlp.linear_fc2": ((1152, 4304), (1280, 4352)),
    "merger.linear_fc1": ((4608, 4608), (4608, 4608)),
    "merger.linear_fc2": ((None, 4608), (None, 4608)),   # None: the text model's hidden size (Qwen4 2048, Qwen3.8 5120)
}


def pad_to(x, shape):
    return torch.nn.functional.pad(x, [n for d in range(x.dim() - 1, -1, -1) for n in (0, shape[d] - x.shape[d])])


def vision_writer(out):
    """the Writer of <out>/vision/ (apart from art/, whose pack takes the text model's names only) and its `matrix`: every matrix of a tower is coded rotated
    (random signs, then the block-128 Hadamard), and the engine rotates its inputs the same way: a few large channels no longer set the int8 step of the 128
    around them"""
    w, d = Writer(os.path.join(out, "vision")), signs(128, SIGN_SEED)
    w.add("vision.rot_sign", d)

    def matrix(name, x):   # [rows, K], already padded
        x = rot_cols(x.float().to(DEV), d.repeat(x.shape[1] // 128)).cpu()
        w.add(name + ".q8", (codes := q8(x))[0])
        w.add(name + ".q8s", codes[1])

    return w, matrix


def qwen_vision(a, ck):
    """<out>/vision/ with the tower of Qwen4 or Qwen3.8, as `vision.<name>`: <stem>.q8 and .q8s for a matrix, the rest under its checkpoint name"""
    (w, matrix), P = vision_writer(a.out), "model.visual."
    out = json.load(open(os.path.join(a.checkpoint, "config.json")))["vision_config"]["out_hidden_size"]
    for n in sorted(x for x in ck.files if x.startswith(P)):
        t, x = n[len(P):], ck.get(n)
        stem, kind = t.rsplit(".", 1)
        key = stem if stem in V_SHAPES else re.sub(r"^blocks\.\d+\.", "", stem)
        name = "vision." + t
        if t == "pos_embed.weight" or re.fullmatch(r"(blocks\.\d+\.norm[12]|merger\.norm)\.(weight|bias)", t):
            w.add(name, x)
            continue
        if key not in V_SHAPES or kind not in ("weight", "bias"):
            raise SystemExit(f"{n}: not a tensor of the vision tower this script knows")
        (rows, K), shape = (tuple(out if d is None else d for d in s) for s in V_SHAPES[key])
        if key == "patch_embed.proj" and kind == "weight":
            x = x.reshape(x.shape[0], -1)   # [1152, 3, 2, 16, 16]: the order of pixel_values' 1536
        if x.shape != ((rows, K) if kind == "weight" else (rows,)):
            raise SystemExit(f"{n}: shape {tuple(x.shape)}")
        if key == "attn.qkv":   # [q | k | v][head][72] rows
            x = pad_to(x.reshape(3, V_HEADS, V_HEAD, *x.shape[1:]), (3, V_HEADS, V_ATT, *x.shape[1:])).reshape(shape[0], *x.shape[1:])
        if key == "attn.proj" and kind == "weight":   # [head][72] columns
            x = pad_to(x.reshape(rows, V_HEADS, V_HEAD), (rows, V_HEADS, V_ATT)).reshape(rows, -1)
        x = pad_to(x, shape if kind == "weight" else shape[:1])
        if kind == "bias":
            w.add(name, x)
        else:
            matrix(name[:-len(".weight")], x)
    w.flush()


# Muse-Glimmer's: the same formats. Heads are 96 wide (padded to 128); q, k and v are one matrix, as the engine reads them. The merge of 2 x 2 patches
# interleaves their channels (output d * 4 + k is patch k's channel d), so the adapter's input columns are reordered to patch after patch: the engine's merge
# is then a reshape. Names: vision.{patch_embed, blocks.N.{attn.qkv, attn.proj, mlp.fc1, mlp.fc2, norm1, norm2}, ln_pre, ln_post, adapter.fc1, adapter.fc2,
# projection, pos_embed}.
G_LAYERS, G_H, G_HEAD = 50, 1536, 96


def glimmer_vision(a, ck):
    w, matrix = vision_writer(a.out)
    seen = set()

    def get(n, shape):
        x = ck.get("model." + n)
        if x.shape != shape:
            raise SystemExit(f"model.{n}: shape {tuple(x.shape)}")
        seen.add("model." + n)
        return x

    def copy(name, n, shape):
        w.add("vision." + name, get(n, shape))

    T = "vision_tower."
    matrix("vision.patch_embed", pad_to(get(T + "patch_embedder.patch_embedding.weight", (G_H, 1176)), (G_H, 1280)))
    copy("pos_embed.weight", T + "patch_embedder.position_embedding_table.weight", (1024, G_H))
    for n in ("ln_pre", "ln_post"):
        for kind in ("weight", "bias"):
            copy(f"{n}.{kind}", f"{T}{n}.{kind}", (G_H,))
    for i in range(G_LAYERS):
        L, out = f"{T}layers.{i}.", f"blocks.{i}."
        for n in ("norm1", "norm2"):
            for kind in ("weight", "bias"):
                copy(f"{out}{n}.{kind}", f"{L}{n}.{kind}", (G_H,))
        heads = lambda x: pad_to(x.reshape(V_HEADS, G_HEAD, *x.shape[1:]), (V_HEADS, V_ATT, *x.shape[1:])).reshape(V_HEADS * V_ATT, *x.shape[1:])
        matrix("vision." + out + "attn.qkv", torch.cat([heads(get(f"{L}attn.{p}_proj.weight", (G_H, G_H))) for p in "qkv"]))
        w.add("vision." + out + "attn.qkv.bias", torch.cat([heads(get(f"{L}attn.{p}_proj.bias", (G_H,))) for p in "qkv"]))
        x = get(L + "attn.proj.weight", (G_H, G_H)).reshape(G_H, V_HEADS, G_HEAD)
        matrix("vision." + out + "attn.proj", pad_to(x, (G_H, V_HEADS, V_ATT)).reshape(G_H, -1))
        copy(out + "attn.proj.bias", L + "attn.proj.bias", (G_H,))
        for n, shape in (("fc1", (8960, G_H)), ("fc2", (G_H, 8960))):
            matrix(f"vision.{out}mlp.{n}", get(f"{L}mlp.{n}.weight", shape))
            copy(f"{out}mlp.{n}.bias", f"{L}mlp.{n}.bias", shape[:1])
    x = get("vision_adapter.fc1.weight", (4096, 4 * G_H))
    matrix("vision.adapter.fc1", x.reshape(4096, G_H, 4).transpose(1, 2).reshape(4096, 4 * G_H))
    matrix("vision.adapter.fc2", get("vision_adapter.fc2.weight", (4096, 4096)))
    matrix("vision.projection", get("vision_projection.weight", (6656, 4096)))
    left = sorted(n for n in ck.files if n.startswith(("model.vision_", "model.vision.")) and n not in seen)
    if left:
        raise SystemExit(f"{left[0]}: not a tensor of the vision tower this script knows")
    w.flush()


def qwen4(a):
    ck = Checkpoint(a.checkpoint)
    cfg = json.load(open(os.path.join(a.checkpoint, "config.json")))
    qwen4_experts(a, ck, cfg)
    if a.experts_only:   # a chunk of the experts: their Hessians (4.6 GB a layer, 184 GB for the 40) go once coded, so the next chunk's fit beside the rest
        if not a.keep_hessians:
            for layer in range(a.first, a.layers):
                a.cal.drop_experts(layer)
        return
    qwen4_art(a, ck, cfg)
    if a.drafter:
        drafter(a.drafter, os.path.join(a.out, "drafter"))


def check():
    """the calibrated search with Hs = I and no damping is code_rows's: the same codes and scales on two matrices (needs the GPU)"""
    g = torch.Generator().manual_seed(0)
    W = torch.randn(512, 256, generator=g).to(DEV)
    for k in (4, 6):
        c0, s0, d0 = code_rows(W, k, GAIN[k])
        c1, s1, d1 = gptq_rows(W, torch.eye(256).expand(2, 256, 256), k, GAIN[k], 0.0)
        assert torch.equal(c0, c1) and torch.equal(s0, s1) and torch.equal(d0, d1), f"k{k}: H = I is not code_rows"
        print(f"[check] k{k}: gptq_rows with H = I equals code_rows (codes, scales, weights)", flush=True)


def main(argv):
    if argv[1:] == ["check"]:
        return check()
    if len(argv) == 4 and argv[1] == "drafter":
        return drafter(argv[2], argv[3])
    ap = argparse.ArgumentParser(usage=__doc__)
    ap.add_argument("model", choices=models.codes())
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--bits", type=int, help="every linear's width (Qwen3.8 default 3), or Qwen4's experts' (4)")
    ap.add_argument("--spec", help="widths per unit: JSON {\"default\": 3, \"units\": {\"L12.mlp_down\": 4, ...}}; Qwen3.8's units attn_in, attn_out, mlp_in, mlp_down (3-7 bits); Qwen4's dense ones (default 6) attn_in, attn_out (4-6 bits) and \"experts\": {\"L12\": 5, ...} (a layer's routed experts, 4 to 6 bits, over --bits 4); optional \"head\" and \"embed\" widths")
    ap.add_argument("--layers", type=int, default=0, help="only the first N layers (testing)")
    ap.add_argument("--from-layer", type=int, default=0, help="with --linears-only or --experts-only: the first layer this run's library codes (the layers before it are left to another process)")
    ap.add_argument("--linears-only", action="store_true", help="Qwen3.8 / Muse-Glimmer: only the layers' linears (with --layers N: the first N), not the embedding, head, rest or drafter: the passes of calibrate.py")
    ap.add_argument("--embed-bits", type=int, help="the embedding's width (Qwen3.8 default 3, Qwen4's 6)")
    ap.add_argument("--head-bits", type=int, help="lm_head's width (Qwen3.8 default 5, Qwen4's 6)")
    ap.add_argument("--hessians", help="a directory of Hessians (ref.py calibrate): GPTQ in place of H = I")
    ap.add_argument("--calibrate", default="experts,dense,head", help="with --hessians, what to calibrate: any of experts, dense (the attention and GDN projections), head")
    ap.add_argument("--drafter")
    ap.add_argument("--ngram-only", action="store_true", help="only Qwen4's n-gram table")
    ap.add_argument("--vision-only", action="store_true", help="only the vision tower (Qwen3.8, Qwen4, Muse-Glimmer)")
    ap.add_argument("--keep-hessians", action="store_true", help="with --experts-only: keep the chunk's expert Hessians, for the same chunk coded at another width (widths.py library)")
    ap.add_argument("--experts-only", metavar="A:B", help="only Qwen4's routed experts of layers A..B-1 (needs --hessians), then drop those layers' expert Hessians; the layers before A must be coded")
    a = ap.parse_args(argv[1:])
    if a.hessians and not set(a.calibrate.split(",")) <= {"experts", "dense", "head"}:
        ap.error("--calibrate: experts, dense, head")
    parts = set(a.calibrate.split(",")) if a.hessians else set()
    a.cal = gptq.Hessians(a.hessians) if a.hessians else None
    a.expert_cal, a.dense_cal, a.head_cal = "experts" in parts, "dense" in parts, "head" in parts
    a.first = 0
    if a.experts_only:
        if a.model != "qwen4-35b-a3b" or not a.hessians:
            ap.error("--experts-only is Qwen4's, with --hessians")
        a.first, a.layers = map(int, a.experts_only.split(":"))
        for i in range(a.from_layer, a.first):   # the layers before --from-layer are another process's
            if not os.path.exists(f"{a.out}/experts/layer{i}.safetensors"):
                ap.error(f"layer {i} is not coded: run the chunks in order")
    if a.ngram_only:
        if a.model != "qwen4-35b-a3b":
            ap.error("--ngram-only is Qwen4's")
        return qwen4_ngram(a, Checkpoint(a.checkpoint))
    if a.vision_only:
        towers = {"qwen3_8-27b": qwen_vision, "qwen4-35b-a3b": qwen_vision, GLIMMER: glimmer_vision}
        if a.model not in towers:
            ap.error("--vision-only: this model has no vision tower here")
        return towers[a.model](a, Checkpoint(a.checkpoint))
    if a.model != "inkling-2-mini":
        q3 = a.model in ("qwen3_8-27b", GLIMMER)
        bits0, embed0, head0 = (4, 6, 6) if a.model == GLIMMER else (3, 3, 5)   # the defaults without a spec: the linears', the embedding's, the head's
        default_spec = os.path.join(os.path.dirname(os.path.abspath(__file__)), "specs", a.model + ".json")   # the shipped widths, when there are any: neither --spec nor --bits given
        spec_path = a.spec or (default_spec if a.bits is None and os.path.exists(default_spec) else None)
        a.spec = json.load(open(spec_path)) if spec_path else {}
        a.embed_bits, a.head_bits = a.embed_bits or a.spec.get("embed") or (embed0 if q3 else 6), a.head_bits or a.spec.get("head") or (head0 if q3 else 6)
        a.spec = {"default": a.spec.get("default", (a.bits if q3 else None) or (bits0 if q3 else 6)), "units": a.spec.get("units", {}), "experts": a.spec.get("experts", {})}
        if a.spec["experts"] and (a.model != "qwen4-35b-a3b" or not set(a.spec["experts"].values()) <= {4, 5, 6}):
            ap.error('"experts" (a layer\'s routed-experts width, {"L12": 5}, over --bits) is Qwen4\'s, 4 to 6 bits')
        widths = set(GAIN) if q3 else set(GAIN_OUT4)   # Qwen4's output gains are measured for 4-6 bits
        if not {a.spec["default"], *a.spec["units"].values()} <= widths or not {a.head_bits, a.embed_bits} <= set(GAIN):
            ap.error(f"the linears' widths are {sorted(widths)}, the head's and the embedding's {sorted(GAIN)}")
    if a.model == "inkling-2-mini":   # the routed experts' widths of the NVFP4 layers: --spec, else specs/inkling-2-mini.json, else 4 bits everywhere; --bits: that width everywhere
        spec_path = a.spec or os.path.join(os.path.dirname(os.path.abspath(__file__)), "specs", a.model + ".json")
        a.spec = json.load(open(spec_path)) if a.bits is None and os.path.exists(spec_path) else {}
        if a.bits is not None:   # every NVFP4 layer at --bits (widths.py's library)
            a.spec = {"default": a.bits, "units": {}}
        if a.spec and not {a.spec["default"], *a.spec["units"].values()} <= {3, 4, 5, 6}:
            ap.error("the experts' widths are 3 to 6 bits")
    if a.model in ("qwen3_8-27b", GLIMMER):
        qwen3(a)
    elif a.model == "inkling-2-mini":
        ck = Checkpoint(a.checkpoint)
        inkling_experts(a, ck)
        inkling_art(a, ck)
        if a.drafter:
            drafter(a.drafter, os.path.join(a.out, "drafter"))
    else:
        a.bits = a.bits or 4   # the experts'
        qwen4(a)


if __name__ == "__main__":
    main(sys.argv)
