#!/usr/bin/env python3

import argparse
import sys
import types
from enum import Enum
from pathlib import Path
import platform
import warnings

import torch
import torch.nn as nn

warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.simplefilter(action="ignore", category=UserWarning)


def parse_args():
    p = argparse.ArgumentParser(description="Export Hugging Face classifier to TorchScript.")
    p.add_argument("--model-dir", type=str, default="question_model",
                   help="Path to fine-tuned HF model directory.")
    p.add_argument("--seq-len", type=int, default=32,
                   help="Sequence length used for tracing dummy inputs.")
    p.add_argument("--quant", type=str, default="dynamic",
                   choices=["none", "dynamic", "fp16", "bf16"],
                   help="Precision/quant: none | dynamic(INT8 Linear) | fp16 | bf16 (CPU-safe).")
    p.add_argument("--save-dir", type=str, default="export_ts",
                   help="Output directory for exported artifacts.")
    return p.parse_args()


# ---------- Make transformers imports robust if torchvision is absent/broken ----------
def _install_minimal_torchvision_stub():
    """
    Some transformers imports drag in torchvision even for NLP.
    If torchvision is missing/broken, a minimal stub that exposes
    transforms.InterpolationMode is sufficient for NLP code paths.
    """
    if "torchvision" in sys.modules:
        return
    tv_mod = types.ModuleType("torchvision")
    tr_mod = types.ModuleType("torchvision.transforms")

    class InterpolationMode(Enum):
        NEAREST = 0
        BILINEAR = 1
        BICUBIC = 2
        LANCZOS = 3
        HAMMING = 4
        BOX = 5
        # newer transformers sometimes references this:
        NEAREST_EXACT = 6

    tr_mod.InterpolationMode = InterpolationMode
    tv_mod.transforms = tr_mod

    sys.modules["torchvision"] = tv_mod
    sys.modules["torchvision.transforms"] = tr_mod


def _import_transformers_safely():
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore
        return AutoModelForSequenceClassification, AutoTokenizer
    except Exception as e:
        msg = str(e)
        if "torchvision" in msg or "nms" in msg or "InterpolationMode" in msg:
            _install_minimal_torchvision_stub()
            from transformers import AutoModelForSequenceClassification, AutoTokenizer  # type: ignore
            return AutoModelForSequenceClassification, AutoTokenizer
        raise


# ---------- Model wrapper ----------
class ClassifierWrapper(torch.nn.Module):
    """
    Wraps an HF sequence classifier to expose (input_ids, attention_mask) -> logits.
    """
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.logits  # [batch, num_labels]


# ---------- Quantization helpers ----------
def _select_and_show_quant_engine(prefer: str | None = None) -> str:
    """
    Choose a quantized engine if available. Return the chosen engine.
    Raises if no engine is compiled in.
    """
    supported = getattr(torch.backends.quantized, "supported_engines", ["none"])
    current = getattr(torch.backends.quantized, "engine", "none")

    # Prefer caller's hint if possible
    if prefer and prefer in supported:
        torch.backends.quantized.engine = prefer
    elif current == "none":
        # ARM first, then x86
        for cand in ("qnnpack", "fbgemm"):
            if cand in supported:
                torch.backends.quantized.engine = cand
                break

    chosen = torch.backends.quantized.engine
    print(f"[quant] supported_engines={supported}; using={chosen}")
    if chosen == "none":
        raise RuntimeError(f"No quantized backend available (supported={supported}).")
    return chosen


def _maybe_dynamic_quantize_or_fallback_bf16(m: nn.Module) -> tuple[nn.Module, str]:
    """
    Try INT8 dynamic quantization of Linear layers. If the build lacks a quant engine,
    fall back to BF16 so we still export something fast-ish and memory-light.
    """
    try:
        # Hint engine by architecture
        prefer = "qnnpack" if platform.machine().lower().startswith(("arm", "aarch64")) or "apple" in platform.platform().lower() else "fbgemm"
        engine = _select_and_show_quant_engine(prefer=prefer)
    except Exception as e:
        print(f"[quant] dynamic INT8 unavailable ({e}); falling back to BF16.")
        return m.to(torch.bfloat16), "bf16 (fallback)"

    # Try dynamic quantization
    try:
        try:
            from torch.ao.quantization import quantize_dynamic as _qd  # modern API
        except Exception:
            from torch.quantization import quantize_dynamic as _qd  # older API

        q = _qd(m, {nn.Linear}, dtype=torch.qint8)
        print(f"[quant] Applied dynamic INT8 to nn.Linear with backend={engine}.")
        return q, f"dynamic-int8(linear,{engine})"

    except Exception as e:
        msg = str(e)
        if "NoQEngine" in msg or "linear_prepack" in msg or "quantized::" in msg:
            print(f"[quant] dynamic INT8 failed ({type(e).__name__}: {e}). Falling back to BF16.")
            return m.to(torch.bfloat16), "bf16 (fallback)"
        raise


def main():
    args = parse_args()
    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Import transformers robustly
    AutoModelForSequenceClassification, AutoTokenizer = _import_transformers_safely()

    # 1) Load model
    print(f"Loading model from: {args.model_dir}")
    base_model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    base_model.eval()

    # 2) Quantization / precision choices
    quant_desc = "none"
    if args.quant == "dynamic":
        base_model, quant_desc = _maybe_dynamic_quantize_or_fallback_bf16(base_model)
    elif args.quant == "fp16":
        # if not torch.cuda.is_available():
        #     raise RuntimeError("fp16 export requires CUDA. Use --quant dynamic (INT8) or --quant bf16 on CPU.")
        base_model = base_model.half()
        quant_desc = "fp16"
        print("[quant] Converted weights to FP16.")
    elif args.quant == "bf16":
        base_model = base_model.to(torch.bfloat16)
        quant_desc = "bf16"
        print("[quant] Converted weights to BF16.")
    else:
        print("[quant] No quantization/precision change applied.")

    # 3) Wrap for clean export signature
    model_for_export = ClassifierWrapper(base_model).eval()

    # 4) Device for tracing
    # use_cuda_for_fp16 = (args.quant == "fp16" and torch.cuda.is_available())
    # device = torch.device("cuda") if use_cuda_for_fp16 else torch.device("cpu")
    device = torch.device("cpu")
    model_for_export.to(device)

    # 5) Dummy inputs (batch=1, fixed seq len)
    seq_len = int(args.seq_len)
    dummy_input_ids = torch.zeros((1, seq_len), dtype=torch.long, device=device)
    dummy_mask = torch.ones((1, seq_len), dtype=torch.long, device=device)

    # 6) Trace -> Freeze -> Save TorchScript
    print("Tracing to TorchScript...")
    with torch.inference_mode():
        ts_module = torch.jit.trace(model_for_export, (dummy_input_ids, dummy_mask), check_trace=False)
        ts_module = torch.jit.freeze(ts_module)  # generic inference optimizations

    # If we traced in FP16 on CUDA, upcast before saving CPU artifact
    if args.quant == "fp16":
        def _to_fp32(m: torch.jit.ScriptModule) -> torch.jit.ScriptModule:
            for name, p in m.named_parameters():
                if p.dtype == torch.float16:
                    with torch.no_grad():
                        p.copy_(p.float())
            for name, b in m.named_buffers():
                if b.dtype == torch.float16:
                    with torch.no_grad():
                        m._buffers[name] = b.float()
            return m
        ts_module = _to_fp32(ts_module)

    ts_module_cpu = ts_module.to("cpu")
    ts_path = out_dir / "question_model_ts.pt"
    torch.jit.save(ts_module_cpu, str(ts_path))
    print(f"TorchScript model saved: {ts_path}")

    # 8) Save tokenizer
    print("Saving tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True)
    tok_dir = out_dir / "lite_tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(tok_dir), legacy_format=False)
    print(f"Saved tokenizer to {tok_dir/'tokenizer.json'}")

    # 9) Summary
    print("\n=== Export Summary ===")
    print(f"Model dir:        {args.model_dir}")
    print(f"Quantization:     {quant_desc}")
    print(f"Seq length:       {seq_len}")
    print(f"TorchScript .pt:  {ts_path}")
    print(f"Tokenizer:        {tok_dir/'tokenizer.json'}")


if __name__ == "__main__":
    main()
