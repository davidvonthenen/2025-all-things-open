#!/usr/bin/env python3
# TorchScript export for a multi-label token classification (NER) model
# - Supports dynamic INT8 (Linear), BF16 (CPU), FP16 (CUDA)
# - Clean, stable forward signature for on-device runtimes
# - Optional sigmoid decoding (probs) or binary thresholding inside TS
# - Robust to torchvision import shenanigans via a minimal stub

import argparse
import sys
import types
import platform
from enum import Enum
from pathlib import Path
from typing import Optional
import warnings

import torch
import torch.nn as nn

warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.simplefilter(action="ignore", category=UserWarning)


# -------------------- CLI --------------------
def parse_args():
    p = argparse.ArgumentParser(description="Export HF NER (token classification) to TorchScript / Lite.")
    p.add_argument("--model-dir", type=str, default="ner_model",
                   help="Path to fine-tuned model directory saved via save_pretrained().")
    p.add_argument("--seq-len", type=int, default=32,
                   help="Sequence length for tracing dummy inputs.")
    p.add_argument("--quant", type=str, default="dynamic",
                   choices=["none", "dynamic", "fp16", "bf16"],
                   help="Precision/quant: none | dynamic(INT8 Linear) | fp16 | bf16 (CPU-safe).")
    p.add_argument("--save-dir", type=str, default="export_ts",
                   help="Output directory for exported artifacts.")
    p.add_argument("--emit-lite", action="store_true",
                   help="Also emit a Lite Interpreter .ptl optimized for mobile.")
    p.add_argument("--decoder", type=str, default="none",
                   choices=["none", "probs", "binary"],
                   help="Attach a decoder inside TorchScript: logits (none), sigmoid probs (probs), or binary via threshold (binary).")
    p.add_argument("--threshold", type=float, default=0.5,
                   help="Threshold for --decoder binary.")
    return p.parse_args()


# -------------------- TorchVision stub for text-only pipelines --------------------
def _install_minimal_torchvision_stub():
    """
    Some transformers codepaths import torchvision even for NLP.
    A tiny stub with transforms.InterpolationMode keeps things happy.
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
        NEAREST_EXACT = 6

    tr_mod.InterpolationMode = InterpolationMode
    tv_mod.transforms = tr_mod
    sys.modules["torchvision"] = tv_mod
    sys.modules["torchvision.transforms"] = tr_mod


def _import_transformers_safely():
    try:
        from transformers import AutoTokenizer, BertConfig, BertModel, BertPreTrainedModel  # type: ignore
        return AutoTokenizer, BertConfig, BertModel, BertPreTrainedModel
    except Exception as e:
        # Be tolerant to torchvision / nms issues
        msg = str(e)
        if "torchvision" in msg or "nms" in msg or "InterpolationMode" in msg:
            _install_minimal_torchvision_stub()
            from transformers import AutoTokenizer, BertConfig, BertModel, BertPreTrainedModel  # type: ignore
            return AutoTokenizer, BertConfig, BertModel, BertPreTrainedModel
        raise


# -------------------- Custom NER head (matches your training code) --------------------
def _define_ner_class(BertPreTrainedModel, BertModel, nn):  # late-bind to transformers objects
    class BertForMultiLabelTokenClassification(BertPreTrainedModel):
        """
        Multi-label token classifier: logits shape [batch, seq_len, num_labels].
        Uses BCEWithLogitsLoss during training; export returns raw logits / probs / binary.
        """
        def __init__(self, config):
            super().__init__(config)
            self.num_labels = config.num_labels
            self.bert = BertModel(config)

            classifier_dropout = getattr(config, "classifier_dropout", None) or getattr(config, "hidden_dropout_prob", 0.1)
            self.dropout = nn.Dropout(classifier_dropout)
            self.classifier = nn.Linear(config.hidden_size, config.num_labels)

            # HF changed init hook name in newer versions
            if hasattr(self, "post_init"):
                self.post_init()
            else:
                self.init_weights()

        def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
            outputs = self.bert(input_ids, attention_mask=attention_mask, **kwargs)
            sequence_output = outputs[0]
            sequence_output = self.dropout(sequence_output)
            logits = self.classifier(sequence_output)
            out = (logits,) + outputs[2:]  # (hidden/attn pass-through)
            if labels is not None:
                loss_fct = nn.BCEWithLogitsLoss()
                num_labels = self.num_labels
                active_loss = labels.view(-1, num_labels) != -100
                active_logits = logits.view(-1, num_labels)[active_loss]
                active_labels = labels.view(-1, num_labels)[active_loss]
                loss = loss_fct(active_logits, active_labels)
                out = (loss,) + out
            return out  # (loss?), logits, (hidden_states), (attentions)
    return BertForMultiLabelTokenClassification


# -------------------- Export-time wrappers --------------------
class TokenClassifierWrapper(torch.nn.Module):
    """
    Exposes (input_ids, attention_mask) -> logits [B, T, C]
    """
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        # Your training head returns a tuple; first element = logits
        return outputs[0]


class TokenClassifierWithSigmoid(torch.nn.Module):
    """
    Exposes (input_ids, attention_mask) -> probs [B, T, C] via sigmoid
    """
    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        logits = self.inner(input_ids, attention_mask)
        return torch.sigmoid(logits)


class TokenClassifierBinary(torch.nn.Module):
    """
    Exposes (input_ids, attention_mask) -> binary [B, T, C] via sigmoid > threshold
    """
    def __init__(self, inner: nn.Module, threshold: float = 0.5):
        super().__init__()
        self.inner = inner
        self.threshold = threshold

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        logits = self.inner(input_ids, attention_mask)
        probs = torch.sigmoid(logits)
        return (probs > self.threshold).to(torch.int32)


# -------------------- Quantization helpers --------------------
def _select_and_show_quant_engine(prefer: Optional[str] = None) -> str:
    supported = getattr(torch.backends.quantized, "supported_engines", ["none"])
    current = getattr(torch.backends.quantized, "engine", "none")
    # Prefer hint if available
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
    Try INT8 dynamic quant of nn.Linear. If unavailable on this build, return BF16 fallback.
    """
    try:
        prefer = "qnnpack" if platform.machine().lower().startswith(("arm", "aarch64")) or "apple" in platform.platform().lower() else "fbgemm"
        engine = _select_and_show_quant_engine(prefer=prefer)
    except Exception as e:
        print(f"[quant] dynamic INT8 unavailable ({e}); falling back to BF16.")
        return m.to(torch.bfloat16), "bf16 (fallback)"

    try:
        try:
            from torch.ao.quantization import quantize_dynamic as _qd  # PyTorch >=1.13
        except Exception:
            from torch.quantization import quantize_dynamic as _qd          # Older API
        q = _qd(m, {nn.Linear}, dtype=torch.qint8)
        print(f"[quant] Applied dynamic INT8 to nn.Linear with backend={engine}.")
        return q, f"dynamic-int8(linear,{engine})"
    except Exception as e:
        msg = str(e)
        if "NoQEngine" in msg or "linear_prepack" in msg or "quantized::" in msg:
            print(f"[quant] dynamic INT8 failed ({type(e).__name__}: {e}). Falling back to BF16.")
            return m.to(torch.bfloat16), "bf16 (fallback)"
        raise


# -------------------- Main --------------------
def main():
    args = parse_args()
    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Import transformers components safely
    AutoTokenizer, BertConfig, BertModel, BertPreTrainedModel = _import_transformers_safely()
    BertForMultiLabelTokenClassification = _define_ner_class(BertPreTrainedModel, BertModel, nn)

    # 1) Load model
    print(f"Loading NER model from: {args.model_dir}")
    base_model = BertForMultiLabelTokenClassification.from_pretrained(args.model_dir)
    base_model.eval()

    # 2) Precision / quantization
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

    # 3) Wrap for a stable on-device signature
    model_for_export: nn.Module = TokenClassifierWrapper(base_model).eval()
    if args.decoder == "probs":
        model_for_export = TokenClassifierWithSigmoid(model_for_export).eval()
    elif args.decoder == "binary":
        model_for_export = TokenClassifierBinary(model_for_export, threshold=float(args.threshold)).eval()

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
        ts_module = torch.jit.freeze(ts_module)

    # For FP16 traced on CUDA, upcast before saving CPU artifact for broad compatibility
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
    head = "logits" if args.decoder == "none" else ("probs" if args.decoder == "probs" else "binary")
    # ts_path = out_dir / f"ner_token_classifier_{head}.pt"
    ts_path = out_dir / f"ner_model_ts.pt"
    torch.jit.save(ts_module_cpu, str(ts_path))
    print(f"TorchScript model saved: {ts_path}")

    # 7) (Optional) Lite Interpreter
    if args.emit_lite:
        try:
            from torch.utils.mobile_optimizer import optimize_for_mobile
            lite_optimized = optimize_for_mobile(ts_module_cpu)
            # ptl_path = out_dir / f"ner_token_classifier_{head}_mobile.ptl"
            ptl_path = out_dir / f"ner_model_ts_mobile.ptl"
            lite_optimized._save_for_lite_interpreter(str(ptl_path))
            print(f"Lite Interpreter model saved: {ptl_path}")
        except Exception as e:
            print(f"Lite optimization skipped ({type(e).__name__}: {e})")

    # 8) Save tokenizer alongside artifacts for edge stacks
    print("Saving tokenizer...")
    from transformers import AutoTokenizer as _AutoTok  # ensure use_fast=True is honored even with stub
    tokenizer = _AutoTok.from_pretrained(args.model_dir, use_fast=True)
    tok_dir = out_dir / "lite_tokenizer"
    tok_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(tok_dir), legacy_format=False)
    print(f"Saved tokenizer to {tok_dir/'tokenizer.json'}")

    # 9) Summary
    print("\n=== Export Summary ===")
    print(f"Model dir:        {args.model_dir}")
    print(f"Quantization:     {quant_desc}")
    print(f"Decoder:          {head}")
    print(f"Seq length:       {seq_len}")
    print(f"TorchScript .pt:  {ts_path}")
    if args.emit_lite:
        print(f"Lite .ptl:        {out_dir / f'ner_token_classifier_{head}_mobile.ptl'}")
    print(f"Tokenizer:        {tok_dir/'tokenizer.json'}")


if __name__ == "__main__":
    main()
