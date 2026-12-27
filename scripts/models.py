"""The models' facts that the scripts share. The codes are the one list `models.list` (the Makefile and src/cli.mk read it too); a model that is listed there and not here is an error
at import, so adding a model starts with both.

    layers   hidden layers
    per      layers a Hessian pass takes (calibrate.py; 0: all of them in one)
    tok      the checkpoint's tokenizer file the calibration documents are cut with
    classes  the units of each layer for the width search (widths.py): a dense model's four linears (DENSE), a model whose routed experts' width a layer has (EXPERTS: the unit is
             the layer's experts); None: no library layout yet
    span     EXPERTS models: the first `span` layers have a unit (Inkling's later layers are stored in 6 bits); default every layer (Qwen4's 40)
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DENSE = ("attn_in", "attn_out", "mlp_in", "mlp_down")
EXPERTS = ("experts",)
MODELS = {
    "qwen3_8-27b": dict(layers=64, per=0, tok="tokenizer.json", classes=DENSE),
    "inkling-2-mini": dict(layers=24, per=1, tok="tokenizer.json", classes=EXPERTS, span=20),   # layers 0-19 are NVFP4 (3 to 6 bits), 20-23 MXFP8 (6)
    "qwen4-35b-a3b": dict(layers=40, per=4, tok="tokenizer-compat/tokenizer.json", classes=EXPERTS),   # the routed experts, 4 to 6 bits a layer (dense units stay at 6)
    "muse-glimmer-1_5-30b": dict(layers=52, per=13, tok="tokenizer.json", classes=DENSE),
}


def codes():
    return open(os.path.join(ROOT, "models.list")).read().split()


_missing = [c for c in codes() if c not in MODELS] + [c for c in MODELS if c not in codes()]
if _missing:
    raise SystemExit(f"models.list and scripts/models.py disagree on {_missing}")
