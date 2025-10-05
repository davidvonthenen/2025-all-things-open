#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ExecuTorch NER inference (token-level)
- Loads .pte and tokenizer
- Verifies logits are [1, T, C] with T>1 (token classification)
- Sigmoid + threshold -> multi-label tags per token
"""

import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import json
from pathlib import Path
from typing import List, Tuple
import warnings

import torch
from transformers import AutoTokenizer
from executorch.runtime import Runtime, Verification

warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.simplefilter(action="ignore", category=UserWarning)


INDEX_TO_TAG: List[str] = [
    "B-AFFILIATION","I-AFFILIATION",
    "B-ANATOMICAL","I-ANATOMICAL",
    "B-ATTRIBUTE","I-ATTRIBUTE",
    "B-BRANDS","I-BRANDS",
    "B-DATE","I-DATE",
    "B-DOCUMENT","I-DOCUMENT",
    "B-DRUG","I-DRUG",
    "B-DURATION","I-DURATION",
    "B-EVENT","I-EVENT",
    "B-FAMILY_NAME","I-FAMILY_NAME",
    "B-GIVEN_NAME","I-GIVEN_NAME",
    "B-LOCATION","I-LOCATION",
    "B-MEDICAL-CONDITION","I-MEDICAL-CONDITION",
    "B-MONEY","I-MONEY",
    "B-NAME","I-NAME",
    "B-NUMERIC","I-NUMERIC",
    "B-ORGANIZATION","I-ORGANIZATION",
    "B-OTHER","I-OTHER",
    "B-PRICE","I-PRICE",
    "B-STATUS","I-STATUS",
    "B-TIME","I-TIME",
    "B-MISC","I-MISC",
    "O",
]

DEFAULT_SENTENCE = "The Eiffel Tower is one of the most famous landmarks in Paris, France."


def parse_args():
    ap = argparse.ArgumentParser(description="ExecuTorch NER inference")
    ap.add_argument("--pte", type=str, default=None,
                    help="Path to .pte. If omitted, use --out-dir/export_manifest.json")
    ap.add_argument("--out-dir", type=str, default="export_out_ner",
                    help="Dir with tokenizer and export_manifest.json")
    ap.add_argument("--tokenizer-dir", type=str, default=None,
                    help="Tokenizer directory (defaults to --out-dir)")
    ap.add_argument("--seq-len", type=int, default=None,
                    help="Override seq_len (discouraged). If omitted, read from manifest.")
    ap.add_argument("--text", type=str, default=DEFAULT_SENTENCE,
                    help="Sentence to analyze.")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="Sigmoid threshold.")
    ap.add_argument("--debug", action="store_true", help="Print tensor shapes.")
    return ap.parse_args()


def load_manifest(out_dir: Path) -> Tuple[Path, int]:
    mp = out_dir / "export_manifest.json"
    if not mp.is_file():
        return out_dir / "ner_xnnpack_fp32.pte", 32
    with open(mp, "r") as f:
        m = json.load(f)
    return out_dir / m.get("pte_file", "ner_xnnpack_fp32.pte"), int(m.get("seq_len", 32))


def tokenize(tokenizer, text: str, seq_len: int):
    tokens = text.split()
    enc = tokenizer(
        tokens,
        is_split_into_words=True,
        truncation=True,
        padding="max_length",
        max_length=seq_len,
        return_tensors="pt",
    )
    return enc["input_ids"].contiguous(), enc["attention_mask"].contiguous()


def ensure_btC(logits: torch.Tensor) -> torch.Tensor:
    """Normalize to [1, T, C]; *and* assert T > 1 for token classification."""
    if not isinstance(logits, torch.Tensor):
        logits = torch.as_tensor(logits)
    if logits.ndim == 2:
        logits = logits.unsqueeze(0)       # [T, C] -> [1, T, C]
    elif logits.ndim == 1:
        logits = logits.view(1, 1, -1)     # [C] -> [1, 1, C]
    elif logits.ndim != 3:
        raise RuntimeError(f"Unexpected logits ndim={logits.ndim}, shape={tuple(logits.shape)}")

    B, T, C = logits.shape
    if T == 1:
        raise RuntimeError(
            f"Received logits of shape [1, 1, {C}] → this is a *sequence* head.\n"
            f"Re-export your model with a *token-classification* head using export_ner_to_pte.py."
        )
    return logits


def decode(tokenizer, input_ids: torch.Tensor, attention_mask: torch.Tensor, pred_bin: torch.Tensor):
    toks = tokenizer.convert_ids_to_tokens(input_ids[0])
    am = attention_mask[0]
    preds = pred_bin[0]

    out = []
    specials = {"[CLS]", "[SEP]", "[PAD]"}
    for i, (tok, m) in enumerate(zip(toks, am)):
        if m.item() == 0:
            break
        if tok in specials:
            continue
        if tok.startswith("##"):
            if out:
                prev_tok, prev_tags = out[-1]
                out[-1] = (prev_tok + tok[2:], prev_tags)
            else:
                active = [INDEX_TO_TAG[j] for j, v in enumerate(preds[i]) if v.item() == 1]
                out.append((tok[2:], active if active else ["O"]))
            continue
        active = [INDEX_TO_TAG[j] for j, v in enumerate(preds[i]) if v.item() == 1]
        out.append((tok, active if active else ["O"]))
    return out


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    tok_dir = Path(args.tokenizer_dir) if args.tokenizer_dir else out_dir

    # Resolve PTE + seq_len
    if args.pte:
        pte = Path(args.pte)
        seq_len = args.seq_len if args.seq_len is not None else load_manifest(out_dir)[1]
    else:
        pte, seq_len_from_manifest = load_manifest(out_dir)
        seq_len = args.seq_len if args.seq_len is not None else seq_len_from_manifest

    if not pte.is_file():
        raise FileNotFoundError(f"PTE not found: {pte}")

    tokenizer = AutoTokenizer.from_pretrained(tok_dir.as_posix())
    input_ids, attention_mask = tokenize(tokenizer, args.text, seq_len)

    rt = Runtime.get()
    program = rt.load_program(pte, verification=Verification.Minimal)
    method = "forward" if "forward" in program.method_names else next(iter(program.method_names))
    fwd = program.load_method(method)

    outputs = fwd.execute((input_ids, attention_mask))
    logits = outputs[0] if isinstance(outputs, (list, tuple)) else outputs

    logits = ensure_btC(logits).contiguous().to(dtype=torch.float32)
    if args.debug:
        print(f"input_ids={tuple(input_ids.shape)} mask={tuple(attention_mask.shape)} logits={tuple(logits.shape)}")

    probs = torch.sigmoid(logits)
    pred_bin = (probs > args.threshold).to(torch.int)

    decoded = decode(tokenizer, input_ids, attention_mask, pred_bin)

    print(f"\nSentence: {args.text}")
    print("Detected Named Entities:")
    for tok, tags in decoded:
        print(f"  {tok}: {tags}")


if __name__ == "__main__":
    main()
