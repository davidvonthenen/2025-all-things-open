#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Export a Hugging Face *token classification* NER model (per-token logits) to ExecuTorch .pte.

- Loads the model from --model-dir (your saved 'ner_model')
- Uses torch.export -> (optional) PT2E INT8 -> to_edge_transform_and_lower(XNNPACK)
- Writes .pte + tokenizer + export_manifest.json into --out-dir

Why this script?
Your previous export used a *sequence classification* head, which collapses T -> 1.
This script exports a *token classification* head so logits are [B, T, C] as NER expects.
"""

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import json
import platform
import sys
from pathlib import Path
import warnings

import torch
import torch.nn as nn

warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.simplefilter(action="ignore", category=UserWarning)

# --- PT2E shims (INT8 path, optional) ---
try:
    from torch.ao.quantization.quantize_pt2e import prepare_pt2e, convert_pt2e
except Exception:
    prepare_pt2e = None
    convert_pt2e = None

XNNPACKQuantizer = None
_QUANTIZER_SRC = None
try:
    from torchao.quantization.pt2e.quantizer.xnnpack_quantizer import XNNPACKQuantizer as _XQ
    XNNPACKQuantizer = _XQ
    _QUANTIZER_SRC = "torchao"
except Exception:
    try:
        from torch.ao.quantization.pt2e.quantizer.qnnpack_quantizer import XNNPACKQuantizer as _XQ
        XNNPACKQuantizer = _XQ
        _QUANTIZER_SRC = "torch.ao"
    except Exception:
        XNNPACKQuantizer = None
        _QUANTIZER_SRC = None

# --- ExecuTorch modern API ---
from executorch.exir import to_edge_transform_and_lower
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner

# --- HF ---
from transformers import AutoTokenizer, AutoModelForTokenClassification, AutoConfig


def parse_args():
    p = argparse.ArgumentParser(description="Export HF token-classification NER to ExecuTorch .pte")
    p.add_argument("--model-dir", type=str, default="ner_model",
                   help="Path to saved token-classification model (your training script saved 'ner_model').")
    p.add_argument("--seq-len", type=int, default=32,
                   help="Static sequence length to lock during export.")
    p.add_argument("--quant", type=str, default="int8", choices=["int8", "fp32"],
                   help="Prefer INT8 (PT2E); fall back to FP32 if quant toolchain is missing.")
    p.add_argument("--out-dir", type=str, default="export_out_ner",
                   help="Where to write .pte + tokenizer + manifest.")
    p.add_argument("--outfile", type=str, default=None,
                   help="Optional filename for the .pte.")
    return p.parse_args()


def log_env():
    print("=== Environment ===")
    print(f"Python:   {sys.version.split()[0]}")
    print(f"PyTorch:  {torch.__version__}")
    print(f"Platform: {platform.platform()}")
    print(f"PT2E:     {'ok' if (prepare_pt2e and convert_pt2e) else 'missing'}")
    print(f"Quantizer:{_QUANTIZER_SRC or 'not found'}")
    print("====================")


class LogitsModule(nn.Module):
    """Wrap token-classification model to expose forward(ids, mask) -> per-token logits [B,T,C]."""
    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner.eval()

    def forward(self, ids: torch.Tensor, mask: torch.Tensor):
        out = self.inner(input_ids=ids, attention_mask=mask)
        # HF returns a ModelOutput; logits field is [B, T, C] for token-classification
        return out.logits


@torch.no_grad()
def main():
    args = parse_args()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    log_env()

    # 1) Load token-classification model + tokenizer
    print(f"[1/6] Loading token-classification model from: {args.model_dir}")
    cfg = AutoConfig.from_pretrained(args.model_dir)
    model = AutoModelForTokenClassification.from_pretrained(args.model_dir, config=cfg).eval()
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    tok.save_pretrained(out_dir.as_posix())

    # 2) Build static inputs
    print(f"[2/6] Building static inputs (seq_len={args.seq_len})")
    enc = tok(
        "hello world",
        truncation=True,
        padding="max_length",
        max_length=args.seq_len,
        return_tensors="pt",
    )
    ids = enc["input_ids"].contiguous()
    mask = enc["attention_mask"].contiguous()

    # 3) torch.export of per-token logits module
    print("[3/6] Exporting with torch.export (token-level logits)")
    logits_mod = LogitsModule(model)
    exported = torch.export.export(logits_mod, args=(ids, mask))

    # 4) Quant choice
    want_int8 = (args.quant == "int8")
    can_int8 = (XNNPACKQuantizer is not None and prepare_pt2e is not None and convert_pt2e is not None)
    quant_mode = "int8" if (want_int8 and can_int8) else "fp32"
    if want_int8 and not can_int8:
        print("[WARN] INT8 toolchain not available; exporting FP32.")

    # 5) Apply quant or keep fp32
    if quant_mode == "int8":
        print("[4/6] PT2E INT8 quantization via XNNPACKQuantizer")
        quantizer = XNNPACKQuantizer().set_global()
        prepared = prepare_pt2e(exported, quantizer)
        deploy_ep = convert_pt2e(prepared)
    else:
        print("[4/6] FP32 path (no quantization)")
        deploy_ep = exported

    # 6) Lower to ExecuTorch (XNNPACK) and serialize
    print("[5/6] Lowering using to_edge_transform_and_lower (XNNPACK)")
    et_mgr = to_edge_transform_and_lower(deploy_ep, partitioner=[XnnpackPartitioner()]).to_executorch()

    if args.outfile is None:
        outfile = out_dir / f"ner_xnnpack_{quant_mode}.pte"
    else:
        outfile = out_dir / args.outfile

    print(f"[6/6] Writing: {outfile}")
    with open(outfile, "wb") as f:
        f.write(et_mgr.buffer)

    manifest = {
        "pte_file": outfile.name,
        "seq_len": args.seq_len,
        "backend": "xnnpack",
        "quant_mode": quant_mode,
        "env": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "quantizer_pkg": _QUANTIZER_SRC or "none",
            "platform": platform.platform(),
        },
    }
    with open(out_dir / "export_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print("\n=== Export complete (token-classification) ===")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
