#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ExecuTorch inference for text classification (.pte + tokenizer), batch_size=1 (static).
Runs sentences sequentially to satisfy the exported static shape (1, seq_len).

Example:
  python inference.py \
    --pte export_out/model_xnnpack_fp32.pte \
    --tokdir export_out \
    --seq-len 32 \
    --s "What time is the meeting?" \
    --s "The meeting is at 3 pm."
"""

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # avoid fork warning

import argparse
from pathlib import Path
from typing import List
import warnings

import torch
from transformers import AutoTokenizer
from executorch.runtime import Verification, Runtime

warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.simplefilter(action="ignore", category=UserWarning)


def parse_args():
    p = argparse.ArgumentParser("ExecuTorch .pte text classifier inference")
    p.add_argument("--pte", type=str, default="export_out/model_xnnpack_fp32.pte", help="Path to .pte file")
    p.add_argument("--tokdir", type=str, default="export_out",
                   help="Directory containing the saved tokenizer")
    p.add_argument("--seq-len", type=int, default=32, help="Fixed sequence length used at export")
    p.add_argument("--method", type=str, default="forward", help="Method name inside the program")
    p.add_argument("--verification", type=str, default="Minimal",
                   choices=["Minimal", "InternalConsistency"],
                   help="ExecuTorch verification level")
    p.add_argument("--s", dest="sentences", action="append", default=None,
                   help="Add an input sentence (use multiple times)")
    return p.parse_args()


def label_from_id(i: int) -> str:
    return "Question" if i == 1 else "Not a Question"


def tokenize_one(tokenizer: AutoTokenizer, seq_len: int, sentence: str):
    enc = tokenizer(
        sentence,
        padding="max_length",
        truncation=True,
        max_length=seq_len,
        return_tensors="pt",
    )
    # Ensure shapes are exactly (1, seq_len) and dtypes are correct
    input_ids = enc["input_ids"].to(dtype=torch.int64, device="cpu").contiguous()
    attn_mask = enc["attention_mask"].to(dtype=torch.int64, device="cpu").contiguous()
    assert input_ids.shape[0] == 1 and attn_mask.shape[0] == 1, "Export expects batch=1"
    return input_ids, attn_mask


def main():
    args = parse_args()

    # Load tokenizer
    tok = AutoTokenizer.from_pretrained(args.tokdir)

    # Default two samples if none provided
    sentences: List[str] = args.sentences or [
        "What time is the meeting?",
        "The meeting is at 3 pm.",
    ]

    # Load ExecuTorch program + method
    runtime = Runtime.get()
    verification = getattr(Verification, args.verification)
    program = runtime.load_program(Path(args.pte), verification=verification)
    method = program.load_method(args.method)

    # Run each sentence separately (batch size = 1)
    for s in sentences:
        input_ids, attn_mask = tokenize_one(tok, args.seq_len, s)
        outputs = method.execute((input_ids, attn_mask))
        # ExecuTorch returns a list/tuple; first item is logits [1, num_labels]
        logits = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
        pred_id = int(torch.argmax(logits, dim=-1).item())
        print(f"{label_from_id(pred_id):>14} | {s}")


if __name__ == "__main__":
    main()
