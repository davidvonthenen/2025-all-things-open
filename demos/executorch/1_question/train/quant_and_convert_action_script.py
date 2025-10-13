#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Export a fine-tuned HF classifier (save_pretrained) to ExecuTorch .pte.
- Preferred: INT8 via PT2E + XNNPACKQuantizer
- Fallback:  FP32 on XNNPACK (BF16 is NOT accepted by XNNPACK for key ops like embedding/layer_norm)

Usage:
  python new.py \
    --model-dir question_model \
    --seq-len 32 \
    --quant int8 \
    --out-dir export_out
"""

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # avoid fork warning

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


# --------------------------
# TorchAO / PT2E shims
# --------------------------
try:
    from torch.ao.quantization.quantize_pt2e import prepare_pt2e, convert_pt2e
except Exception:
    prepare_pt2e = None
    convert_pt2e = None

# Try torchao first, then legacy torch.ao for XNNPACKQuantizer
XNNPACKQuantizer = None
_QUANTIZER_SRC = None
try:
    from torchao.quantization.pt2e.quantizer.xnnpack_quantizer import (
        XNNPACKQuantizer as _XQ,
    )
    XNNPACKQuantizer = _XQ
    _QUANTIZER_SRC = "torchao"
except Exception:
    try:
        from torch.ao.quantization.pt2e.quantizer.qnnpack_quantizer import (
            XNNPACKQuantizer as _XQ,
        )
        XNNPACKQuantizer = _XQ
        _QUANTIZER_SRC = "torch.ao"
    except Exception:
        XNNPACKQuantizer = None
        _QUANTIZER_SRC = None

# --------------------------
# ExecuTorch (modern API)
# --------------------------
try:
    from executorch.exir import to_edge_transform_and_lower
    from executorch.backends.xnnpack.partition.xnnpack_partitioner import (
        XnnpackPartitioner,
    )
except Exception as e:
    print("[FATAL] ExecuTorch not available or outdated for this script.")
    raise

# --------------------------
# Hugging Face
# --------------------------
try:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
except Exception:
    print("[FATAL] transformers not available. pip install transformers")
    raise


def parse_args():
    p = argparse.ArgumentParser(description="Export HF classifier to ExecuTorch .pte")
    p.add_argument("--model-dir", type=str, default="question_model",
                   help="Path to fine-tuned HF model directory (save_pretrained).")
    p.add_argument("--seq-len", type=int, default=32,
                   help="Fixed sequence length for export graph.")
    p.add_argument("--quant", type=str, default="fp32", choices=["int8", "fp32"],
                   help="Preferred quantization/backend dtype. If int8 is unavailable, falls back to fp32.")
    p.add_argument("--out-dir", type=str, default="export_out",
                   help="Output directory (.pte, tokenizer, manifest).")
    p.add_argument("--outfile", type=str, default=None,
                   help="Optional .pte filename; default derives from backend/quant.")
    return p.parse_args()


def log_env():
    print("=== Environment ===")
    print(f"Python:      {sys.version.split()[0]}")
    print(f"PyTorch:     {torch.__version__}")
    print(f"Platform:    {platform.platform()}")
    print(f"CUDA avail?: {torch.cuda.is_available()}")
    print(f"PT2E:        {'ok' if (prepare_pt2e and convert_pt2e) else 'missing'}")
    print(f"Quantizer:   {('found: ' + _QUANTIZER_SRC) if _QUANTIZER_SRC else 'not found'}")
    print("====================")


def ensure_pad_token(tokenizer):
    if tokenizer.pad_token is None:
        if tokenizer.sep_token is not None:
            tokenizer.pad_token = tokenizer.sep_token
        elif tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.pad_token = tokenizer.unk_token
    return tokenizer


class LogitsModule(nn.Module):
    """Wrap HF model so torch.export receives a proper nn.Module."""
    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, ids: torch.Tensor, mask: torch.Tensor):
        return self.inner(input_ids=ids, attention_mask=mask).logits


@torch.no_grad()
def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log_env()

    # 1) Load model/tokenizer
    print(f"[1/6] Loading model/tokenizer from: {args.model_dir}")
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).eval()
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    tok = ensure_pad_token(tok)
    tok.save_pretrained(out_dir.as_posix())  # keep tokenizer with artifact

    # 2) Build static example inputs
    print(f"[2/6] Building static example inputs (seq_len={args.seq_len})")
    example = tok(
        "hello world",
        padding="max_length",
        truncation=True,
        max_length=args.seq_len,
        return_tensors="pt",
    )
    example = {k: v.contiguous().to("cpu") for k, v in example.items()}
    input_ids, attn_mask = example["input_ids"], example["attention_mask"]

    # 3) torch.export
    print("[3/6] Exporting graph with torch.export")
    logits_mod = LogitsModule(model)
    exported = torch.export.export(
        logits_mod,
        args=(input_ids, attn_mask),
    )

    # 4) Quantization selection
    want_int8 = (args.quant == "int8")
    can_int8 = (XNNPACKQuantizer is not None and prepare_pt2e is not None and convert_pt2e is not None)
    quant_mode = "int8" if (want_int8 and can_int8) else "fp32"
    if want_int8 and not can_int8:
        print("[WARN] INT8 PT2E not available in this environment; using FP32 (XNNPACK).")
    if quant_mode == "fp32":
        print("[INFO] XNNPACK supports FP32; BF16 is not used here to avoid delegate dtype conflicts.")

    # 5) Apply quantization
    if quant_mode == "int8":
        print("[4/6] PT2E INT8 quantization via XNNPACKQuantizer")
        quantizer = XNNPACKQuantizer().set_global()
        prepared = prepare_pt2e(exported, quantizer)
        # (Optional) Insert a small calibration loop here for static PTQ.
        deploy_ep = convert_pt2e(prepared)
    else:
        print("[4/6] FP32 path (no quantization) to satisfy XNNPACK dtype support")
        deploy_ep = exported  # already an ExportedProgram in fp32

    # 6) Lower to ExecuTorch (XNNPACK) and serialize .pte
    print("[5/6] Lowering with to_edge_transform_and_lower -> to_executorch (XNNPACK)")
    et_prog_mgr = to_edge_transform_and_lower(
        deploy_ep,
        partitioner=[XnnpackPartitioner()],
    ).to_executorch()

    if args.outfile is None:
        outfile = out_dir / f"model_xnnpack_{quant_mode}.pte"
    else:
        outfile = out_dir / args.outfile

    print(f"[6/6] Saving .pte to: {outfile}")
    with open(outfile, "wb") as f:
        f.write(et_prog_mgr.buffer)

    manifest = {
        "model_dir": args.model_dir,
        "out_dir": out_dir.as_posix(),
        "pte_file": outfile.name,
        "backend": "xnnpack",
        "quant_mode": quant_mode,
        "seq_len": args.seq_len,
        "tokenizer_saved": True,
        "env": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "quantizer_pkg": _QUANTIZER_SRC or "none",
            "platform": platform.platform(),
        },
    }
    with open(out_dir / "export_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print("\n=== Export complete ===")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
