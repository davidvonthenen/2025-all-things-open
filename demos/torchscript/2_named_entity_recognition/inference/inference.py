#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Single‑sentence NER inference on CPU (Raspberry Pi 4 friendly) for a TorchScript multi‑label token classifier.

Highlights
----------
- Loads a TorchScript NER model exported with the accompanying exporter:
    (input_ids: Long[B, T], attention_mask: Long[B, T]) -> [B, T, C]
  where the head can be:
    * logits : raw scores (apply sigmoid)
    * probs  : sigmoid(logits) in [0, 1]
    * binary : 0/1 ints (thresholding was done at export)
- Uses the fast tokenizer.json directly (no transformers import).
- Forces QNNPACK on ARM if available for quantized ops.
- Merges WordPiece subwords into words, then decodes BIO-style spans per label type.
- Optionally prints per-word tags and aggregated entity spans.

Usage
-----
python3 infer_ner_torchscript.py \
  --model export_ner_ts/ner_token_classifier_probs.pt \
  --tokenizer export_ner_ts/lite_tokenizer/tokenizer.json \
  --seq-len 128 \
  --text "Dr. Alice Smith from Stanford University will attend the conference on July 20th." \
  --head auto \
  --threshold 0.5 \
  --agg max \
  --threads 2
"""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import warnings

import torch
from tokenizers import Tokenizer

warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.simplefilter(action="ignore", category=UserWarning)


# =========================
# Label map (id -> tag str)
# Matches the training script indices.
# =========================
ID2LABEL: List[str] = [
    "B-AFFILIATION", "I-AFFILIATION",
    "B-ANATOMICAL", "I-ANATOMICAL",
    "B-ATTRIBUTE", "I-ATTRIBUTE",
    "B-BRANDS", "I-BRANDS",
    "B-DATE", "I-DATE",
    "B-DOCUMENT", "I-DOCUMENT",
    "B-DRUG", "I-DRUG",
    "B-DURATION", "I-DURATION",
    "B-EVENT", "I-EVENT",
    "B-FAMILY_NAME", "I-FAMILY_NAME",
    "B-GIVEN_NAME", "I-GIVEN_NAME",
    "B-LOCATION", "I-LOCATION",
    "B-MEDICAL-CONDITION", "I-MEDICAL-CONDITION",
    "B-MONEY", "I-MONEY",
    "B-NAME", "I-NAME",
    "B-NUMERIC", "I-NUMERIC",
    "B-ORGANIZATION", "I-ORGANIZATION",
    "B-OTHER", "I-OTHER",
    "B-PRICE", "I-PRICE",
    "B-STATUS", "I-STATUS",
    "B-TIME", "I-TIME",
    "B-MISC", "I-MISC",
    "O",
]


# Build BIO helpers: base type -> indices of B and I
def build_bio_indices(id2label: List[str]) -> Dict[str, Dict[str, Optional[int]]]:
    """
    Returns dict like: {"PERSON": {"B": idxB, "I": idxI}, ...}
    Skips "O".
    """
    bio: Dict[str, Dict[str, Optional[int]]] = {}
    for idx, tag in enumerate(id2label):
        if tag == "O":
            continue
        if "-" not in tag:
            # Non-BIO style not expected here, but guard anyway.
            continue
        pre, rest = tag.split("-", 1)
        if pre not in ("B", "I"):
            continue
        entry = bio.setdefault(rest, {"B": None, "I": None})
        entry[pre] = idx
    return bio


BIO_INDEX = build_bio_indices(ID2LABEL)


# =========================
# Arg parsing
# =========================
def parse_args():
    ap = argparse.ArgumentParser(description="TorchScript multi-label token NER inference (CPU).")
    ap.add_argument("--model", type=Path, default=Path("export_ts/ner_model_ts.pt"),
                    help="Path to TorchScript .pt file (logits|probs|binary head).")
    ap.add_argument("--tokenizer", type=Path, default=Path("export_ts/lite_tokenizer/tokenizer.json"),
                    help="Path to tokenizer.json")
    ap.add_argument("--seq-len", type=int, default=128, help="Sequence length used at export.")
    ap.add_argument("--threads", type=int, default=2, help="torch.set_num_threads value.")
    ap.add_argument("--text", type=str, default="Google announced a new product in San Francisco last Friday.",
                    help="Input sentence to tag.")
    ap.add_argument("--head", type=str, default="auto", choices=["auto", "logits", "probs", "binary"],
                    help="Model head: auto-detect, or specify explicitly.")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="Threshold for converting probs/logits to binary tags.")
    ap.add_argument("--agg", type=str, default="max", choices=["max", "mean"],
                    help="Aggregation across subwords when merging into words.")
    ap.add_argument("--print-tokens", action="store_true",
                    help="Print per-word tags (not only aggregated spans).")
    ap.add_argument("--labels-json", type=Path, default=None,
                    help="Optional JSON file providing id2label (list) to override built-in labels.")
    return ap.parse_args()


# =========================
# Quantized engine selection (ARM prefers QNNPACK)
# =========================
def choose_quant_engine():
    engines = getattr(torch.backends.quantized, "supported_engines", [])
    chosen = None
    if "qnnpack" in engines:
        torch.backends.quantized.engine = "qnnpack"
        chosen = "qnnpack"
    elif "x86" in engines:
        torch.backends.quantized.engine = "x86"
        chosen = "x86"
    elif "fbgemm" in engines:
        torch.backends.quantized.engine = "fbgemm"
        chosen = "fbgemm"
    else:
        chosen = "none"
    print(f"[quant] supported={engines}; using={torch.backends.quantized.engine} (chosen={chosen})")


# =========================
# Tokenizer helpers
# =========================
def find_pad_id(tok: Tokenizer) -> int:
    """
    Try common pad token spellings; fall back via tokenizer config; else 0.
    """
    for c in ("[PAD]", "<pad>", "<PAD>"):
        tid = tok.token_to_id(c)
        if tid is not None:
            return int(tid)
    try:
        cfg = tok.to_str()
        js = json.loads(cfg)
        post = js.get("post_processor", {})
        special = post.get("special_tokens", {}) or {}
        # Some configs store an entry like {"pad": {"id": 0, "ids": [0], "tokens": ["[PAD]"]}}
        pad = special.get("pad")
        if isinstance(pad, dict):
            if "id" in pad and isinstance(pad["id"], int):
                return int(pad["id"])
            ids = pad.get("ids")
            if isinstance(ids, list) and ids and isinstance(ids[0], int):
                return int(ids[0])
    except Exception:
        pass
    return 0


@dataclass
class SpecialIDs:
    pad_id: int
    cls_id: Optional[int]
    sep_id: Optional[int]


def find_special_ids(tok: Tokenizer, pad_id: int) -> SpecialIDs:
    cls_id = tok.token_to_id("[CLS]")
    sep_id = tok.token_to_id("[SEP]")
    return SpecialIDs(pad_id=pad_id, cls_id=cls_id if cls_id is not None else None, sep_id=sep_id if sep_id is not None else None)


def load_tokenizer(tokenizer_json: Path, seq_len: int) -> Tuple[Tokenizer, SpecialIDs]:
    tok = Tokenizer.from_file(str(tokenizer_json))
    pad_id = find_pad_id(tok)
    tok.enable_truncation(max_length=seq_len)
    tok.enable_padding(length=seq_len, pad_id=pad_id)
    sp = find_special_ids(tok, pad_id)
    return tok, sp


# =========================
# Decoding utilities
# =========================
def detect_head(t: torch.Tensor) -> str:
    """
    Heuristic head detection based on dtype/value range.
    - int dtype -> binary
    - float in [0,1] -> probs
    - else -> logits
    """
    if t.dtype in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
        return "binary"
    # t is floating
    tmin = float(torch.amin(t).item())
    tmax = float(torch.amax(t).item())
    if 0.0 <= tmin and tmax <= 1.0:
        return "probs"
    return "logits"


def to_probs(output: torch.Tensor, head: str) -> torch.Tensor:
    """
    Convert model output to probabilities in [0,1]: [T, C]
    - logits -> sigmoid
    - probs  -> passthrough
    - binary -> returns float probs equal to 0.0/1.0 for convenience
    """
    if head == "logits":
        return torch.sigmoid(output)
    elif head == "probs":
        return output
    elif head == "binary":
        return output.to(torch.float32)
    else:
        raise ValueError(f"Unknown head: {head}")


def to_binary(probs_or_logits: torch.Tensor, head: str, threshold: float) -> torch.Tensor:
    """
    Convert model output to 0/1 ints: [T, C]
    """
    if head == "binary":
        return probs_or_logits.to(torch.int32)
    if head == "logits":
        return (torch.sigmoid(probs_or_logits) > threshold).to(torch.int32)
    # probs
    return (probs_or_logits > threshold).to(torch.int32)


@dataclass
class WordItem:
    text: str
    start: int
    end: int
    probs: Optional[torch.Tensor]  # [C] or None
    bin: torch.Tensor  # [C] int


def merge_wordpieces_to_words(
    text: str,
    enc,
    token_level_probs: Optional[torch.Tensor],  # [T, C] or None
    token_level_bin: torch.Tensor,              # [T, C] int
    specials: SpecialIDs,
    agg: str = "max",
) -> List[WordItem]:
    """
    Merge WordPiece tokens into words using tokenizer offsets and '##' prefix hints.
    We skip special tokens and padding.
    """
    tokens: List[str] = enc.tokens
    ids: List[int] = enc.ids
    attn: List[int] = enc.attention_mask
    offs: List[Tuple[int, int]] = enc.offsets
    # special_tokens_mask is available on HF tokenizers Encodings
    try:
        special_mask: List[int] = enc.special_tokens_mask
    except Exception:
        special_mask = [0] * len(tokens)

    words: List[WordItem] = []
    current_start = None
    current_end = None
    accum_probs = None  # torch.Tensor [C] or None
    accum_bin = None    # torch.Tensor [C] ints
    token_count = 0

    def flush():
        nonlocal current_start, current_end, accum_probs, accum_bin, token_count
        if current_start is None or current_end is None:
            return
        w_text = text[current_start:current_end] if (0 <= current_start < current_end <= len(text)) else "".join([])
        words.append(WordItem(
            text=w_text,
            start=current_start,
            end=current_end,
            probs=None if accum_probs is None else (accum_probs / token_count if agg == "mean" else accum_probs),
            bin=accum_bin.clone() if accum_bin is not None else torch.zeros_like(token_level_bin[0]),
        ))
        current_start = current_end = None
        accum_probs = None
        accum_bin = None
        token_count = 0

    for i in range(len(tokens)):
        if attn[i] == 0:
            break  # padding region
        if special_mask[i] == 1:
            continue
        tid = ids[i]
        if tid == specials.pad_id or (specials.cls_id is not None and tid == specials.cls_id) or (specials.sep_id is not None and tid == specials.sep_id):
            continue

        tok = tokens[i]
        s, e = offs[i]
        if s == e:
            # Sometimes special tokens report (0,0); skip
            continue

        # Start new word if we're not currently accumulating, or if this token looks like a new word
        is_continuation = tok.startswith("##")  # WordPiece heuristic

        if current_start is None or not is_continuation:
            # Flush the previous word
            flush()
            # Start new
            current_start = s
            current_end = e
            # Initialize aggregates
            accum_bin = token_level_bin[i].to(torch.int32)
            token_count = 1
            if token_level_probs is not None:
                accum_probs = token_level_probs[i].clone()
        else:
            # Continuation of the previous word; extend span
            current_end = e
            # Aggregate bins: OR
            accum_bin = torch.maximum(accum_bin, token_level_bin[i].to(torch.int32))
            token_count += 1
            # Aggregate probs
            if token_level_probs is not None:
                if agg == "mean":
                    accum_probs = accum_probs + token_level_probs[i]
                else:  # max
                    accum_probs = torch.maximum(accum_probs, token_level_probs[i])

    # Flush tail
    flush()
    return words


@dataclass
class EntitySpan:
    type: str     # base label type, e.g., ORGANIZATION
    start: int    # char offset
    end: int      # char offset
    text: str     # substring from original text
    score: Optional[float]  # average prob over the span for that label (None if unavailable)


def decode_spans_per_label(words: List[WordItem], id2label: List[str], bio_index: Dict[str, Dict[str, Optional[int]]]) -> List[EntitySpan]:
    """
    For each base entity type, run a BIO scan independently and emit spans.
    Overlaps across types are allowed (multi-label).
    """
    spans: List[EntitySpan] = []

    for base, idxs in bio_index.items():
        idx_b = idxs.get("B")
        idx_i = idxs.get("I")

        if idx_b is None and idx_i is None:
            continue

        active = False
        cur_start: Optional[int] = None
        cur_end: Optional[int] = None
        cur_scores: List[float] = []

        def flush():
            nonlocal active, cur_start, cur_end, cur_scores
            if active and cur_start is not None and cur_end is not None:
                score = sum(cur_scores) / len(cur_scores) if cur_scores else None
                spans.append(EntitySpan(type=base, start=cur_start, end=cur_end, text="", score=score))
            active = False
            cur_start = cur_end = None
            cur_scores = []

        for w in words:
            # Decide tag for this base at this word
            tag_b = (idx_b is not None and int(w.bin[idx_b].item()) == 1)
            tag_i = (idx_i is not None and int(w.bin[idx_i].item()) == 1)

            tag = "O"
            if tag_b:
                tag = "B"
            elif tag_i:
                tag = "I"

            if tag == "B":
                # Start a new span
                flush()
                active = True
                cur_start = w.start
                cur_end = w.end
                if w.probs is not None:
                    # Prefer B prob if available, else I
                    p = 0.0
                    if idx_b is not None:
                        p = float(w.probs[idx_b].item())
                    elif idx_i is not None:
                        p = float(w.probs[idx_i].item())
                    cur_scores = [p]
                else:
                    cur_scores = []
            elif tag == "I" and active:
                # Continue span
                cur_end = w.end
                if w.probs is not None:
                    if idx_i is not None:
                        cur_scores.append(float(w.probs[idx_i].item()))
                    elif idx_b is not None:
                        cur_scores.append(float(w.probs[idx_b].item()))
            else:
                # tag == O or I without active span
                flush()

        # Close any open span
        flush()

    # Fill text substrings post-hoc (single pass over original text)
    # We don't have the original text here; fill later in main with a second pass.
    return spans


# =========================
# Pretty printing
# =========================
def format_span(span: EntitySpan, text: str) -> str:
    frag = text[span.start:span.end] if 0 <= span.start <= span.end <= len(text) else ""
    if span.score is None:
        return f"{span.type}: '{frag}'  [{span.start},{span.end}]"
    return f"{span.type}: '{frag}'  [{span.start},{span.end}]  score={span.score:.3f}"


def print_words(words: List[WordItem], id2label: List[str]):
    print("\n--- Tokens (merged to words) ---")
    for w in words:
        # Choose all positive labels except 'O'
        idxs = (w.bin == 1).nonzero(as_tuple=True)[0].tolist()
        tags = [id2label[i] for i in idxs if id2label[i] != "O"]
        if not tags:
            continue
        print(f"{w.text:>20s}  ->  {', '.join(tags)}")


# =========================
# Main
# =========================
def main():
    args = parse_args()

    # Optional external id2label override
    id2label = ID2LABEL
    bio_index = BIO_INDEX
    if args.labels_json is not None and args.labels_json.exists():
        try:
            with open(args.labels_json, "r", encoding="utf-8") as f:
                data = json.load(f)
            # Accept either {"id2label": [...]} or a raw list
            if isinstance(data, dict) and "id2label" in data and isinstance(data["id2label"], list):
                id2label = list(map(str, data["id2label"]))
            elif isinstance(data, list):
                id2label = list(map(str, data))
            bio_index = build_bio_indices(id2label)
            print(f"[labels] Loaded {len(id2label)} labels from {args.labels_json}")
        except Exception as e:
            print(f"[labels] Failed to load labels JSON ({type(e).__name__}: {e}). Using built-in map.")

    # CPU runtime setup
    device = torch.device("cpu")
    torch.set_num_threads(args.threads)
    choose_quant_engine()

    # Tokenizer
    tok, specials = load_tokenizer(args.tokenizer, seq_len=args.seq_len)
    print(f"[info] loaded tokenizer: {args.tokenizer}")

    # TorchScript module
    print(f"[info] loading TorchScript: {args.model}")
    model = torch.jit.load(str(args.model), map_location="cpu").eval()

    # Encode input
    text = args.text
    enc = tok.encode(text)
    input_ids = torch.tensor([enc.ids], dtype=torch.long, device=device)
    attn_mask = torch.tensor([enc.attention_mask], dtype=torch.long, device=device)

    # Warmup (JIT + QNNPACK settle)
    with torch.inference_mode():
        for _ in range(3):
            _ = model(input_ids, attn_mask)

    # Inference
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model(input_ids, attn_mask)  # [1, T, C]
    dt_ms = (time.perf_counter() - t0) * 1000.0

    # Squeeze batch
    out = out[0]  # [T, C]

    # Determine head type
    head = args.head
    if head == "auto":
        head = detect_head(out)
        print(f"[head] auto-detected: {head}")

    # Convert to probs and binary
    probs = to_probs(out, head) if head in ("logits", "probs") else None
    bin_tags = to_binary(out, head, threshold=float(args.threshold))  # [T, C]

    # Merge subwords -> words
    words = merge_wordpieces_to_words(
        text=text,
        enc=enc,
        token_level_probs=probs,
        token_level_bin=bin_tags,
        specials=specials,
        agg=args.agg,
    )

    # Decode BIO spans per label type
    spans = decode_spans_per_label(words, id2label, bio_index)
    # Fill text fragments now that we have original text
    for s in spans:
        s.text = text[s.start:s.end]

    # Output
    print("\n=== Inference (NER) ===")
    print(f"Text: {text}")
    print(f"Latency: {dt_ms:.2f} ms @ threads={args.threads}   Head={head}   SeqLen={args.seq_len}")

    if args.print_tokens:
        print_words(words, id2label)

    print("\n--- Entity Spans ---")
    if not spans:
        print("(none)")
    else:
        # Sort by start offset for readability
        for s in sorted(spans, key=lambda x: (x.start, x.end, x.type)):
            print(" - " + format_span(s, text))

    # Optional: show top labels (global confidence) — simple summary
    if probs is not None:
        # Average over non-padding tokens for a quick glance
        valid_len = sum(1 for m in enc.attention_mask if m == 1)
        token_probs = probs[:valid_len]  # [T_valid, C]
        mean_probs = torch.mean(token_probs, dim=0)  # [C]
        # Show top-5 non-"O" labels by mean prob
        topk = 5
        vals, idxs = torch.topk(mean_probs, k=min(topk, mean_probs.numel()))
        summary = [(id2label[int(i)], float(v)) for v, i in zip(vals, idxs) if id2label[int(i)] != "O"]
        if summary:
            print("\n--- Top label scores (mean over tokens) ---")
            for lab, sc in summary:
                print(f" * {lab:>25s}: {sc:.3f}")


if __name__ == "__main__":
    main()
