#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TorchScript NER → Flask JSON API (CPU-friendly, Pi 4 compatible)

Endpoints
---------
GET  /healthz
GET  /labels
GET  /metadata
POST /entity
    Request (JSON):
        {
          "text": "Dr. Alice Smith from Stanford University will attend on July 20.",
          "head": "auto" | "logits" | "probs" | "binary",   # optional (default: "auto")
          "threshold": 0.5,                                  # optional (for logits/probs)
          "agg": "max" | "mean",                             # optional merge of subword scores (default: "max")
          "return_tokens": false                             # optional; include per-word tags/probs
        }
    Response (JSON):
        {
          "sentence": "...",
          "head": "probs",
          "latency_ms": 2.41,
          "seq_len": 128,
          "spans": [
            {"type":"GIVEN_NAME", "text":"Alice", "start":4, "end":9, "score":0.994},
            {"type":"ORGANIZATION", "text":"Stanford University", ...}
          ],
          "normalized": ["alice","stanford university","july 20"],
          "counts": {"GIVEN_NAME": 1, "ORGANIZATION": 1, "DATE": 1},
          "top_label_scores": [{"label":"B-GIVEN_NAME","score":0.73}, ...],
          "tokens": [ ... ]    # present iff return_tokens=true
        }

Run
---
python3 ner_api_ts.py \
  --model export_ner_ts/ner_token_classifier_probs.pt \
  --tokenizer export_ner_ts/lite_tokenizer/tokenizer.json \
  --seq-len 128 \
  --head auto \
  --threshold 0.5 \
  --threads 2 \
  --host 0.0.0.0 \
  --port 4000

Test
----
curl -s -X POST http://localhost:4000/entity \
  -H 'Content-Type: application/json' \
  -d '{"text":"Dr. Alice Smith from Stanford University will attend the conference on July 20th."}'
"""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import warnings
import threading

import torch
from tokenizers import Tokenizer
from flask import Flask, request, jsonify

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


# =========================
# CLI args
# =========================
def parse_args():
    ap = argparse.ArgumentParser(description="TorchScript NER → Flask API (CPU).")
    ap.add_argument("--model", type=Path, default=Path("export_ts/ner_model_ts.pt"),
                    help="Path to TorchScript .pt file (logits | probs | binary head).")
    ap.add_argument("--tokenizer", type=Path, default=Path("export_ts/lite_tokenizer/tokenizer.json"),
                    help="Path to tokenizer.json (fast tokenizer).")
    ap.add_argument("--seq-len", type=int, default=128, help="Sequence length used at export.")
    ap.add_argument("--head", type=str, default="auto", choices=["auto", "logits", "probs", "binary"],
                    help="Model head type. 'auto' detects from model output.")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="Threshold for converting logits/probs to binary.")
    ap.add_argument("--agg", type=str, default="max", choices=["max", "mean"],
                    help="Aggregation across subwords when merging into words.")
    ap.add_argument("--threads", type=int, default=2, help="torch.set_num_threads value.")
    return ap.parse_args()


# =========================
# BIO helpers
# =========================
def build_bio_indices(id2label: List[str]) -> Dict[str, Dict[str, Optional[int]]]:
    """
    Returns dict like: {"PERSON": {"B": idxB, "I": idxI}, ...} (skips 'O').
    """
    bio: Dict[str, Dict[str, Optional[int]]] = {}
    for idx, tag in enumerate(id2label):
        if tag == "O":
            continue
        if "-" not in tag:
            continue
        pre, rest = tag.split("-", 1)
        if pre not in ("B", "I"):
            continue
        entry = bio.setdefault(rest, {"B": None, "I": None})
        entry[pre] = idx
    return bio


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
    for c in ("[PAD]", "<pad>", "<PAD>"):
        tid = tok.token_to_id(c)
        if tid is not None:
            return int(tid)
    try:
        cfg = tok.to_str()
        js = json.loads(cfg)
        post = js.get("post_processor", {})
        special = post.get("special_tokens", {}) or {}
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
    if t.dtype in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
        return "binary"
    tmin = float(torch.amin(t).item())
    tmax = float(torch.amax(t).item())
    if 0.0 <= tmin and tmax <= 1.0:
        return "probs"
    return "logits"


def to_probs(output: torch.Tensor, head: str) -> torch.Tensor:
    if head == "logits":
        return torch.sigmoid(output)
    elif head == "probs":
        return output
    elif head == "binary":
        return output.to(torch.float32)
    else:
        raise ValueError(f"Unknown head: {head}")


def to_binary(probs_or_logits: torch.Tensor, head: str, threshold: float) -> torch.Tensor:
    if head == "binary":
        return probs_or_logits.to(torch.int32)
    if head == "logits":
        return (torch.sigmoid(probs_or_logits) > threshold).to(torch.int32)
    return (probs_or_logits > threshold).to(torch.int32)


@dataclass
class WordItem:
    text: str
    start: int
    end: int
    probs: Optional[torch.Tensor]  # [C] or None
    bin: torch.Tensor              # [C] int


def merge_wordpieces_to_words(
    text: str,
    enc,
    token_level_probs: Optional[torch.Tensor],  # [T, C] or None
    token_level_bin: torch.Tensor,              # [T, C] int
    specials: SpecialIDs,
    agg: str = "max",
) -> List[WordItem]:
    tokens: List[str] = enc.tokens
    ids: List[int] = enc.ids
    attn: List[int] = enc.attention_mask
    offs: List[Tuple[int, int]] = enc.offsets
    try:
        special_mask: List[int] = enc.special_tokens_mask
    except Exception:
        special_mask = [0] * len(tokens)

    words: List[WordItem] = []
    current_start = None
    current_end = None
    accum_probs = None
    accum_bin = None
    token_count = 0

    def flush():
        nonlocal current_start, current_end, accum_probs, accum_bin, token_count
        if current_start is None or current_end is None:
            return
        w_text = text[current_start:current_end] if (0 <= current_start < current_end <= len(text)) else ""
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
            continue

        is_continuation = tok.startswith("##")
        if current_start is None or not is_continuation:
            flush()
            current_start = s
            current_end = e
            accum_bin = token_level_bin[i].to(torch.int32)
            token_count = 1
            if token_level_probs is not None:
                accum_probs = token_level_probs[i].clone()
        else:
            current_end = e
            accum_bin = torch.maximum(accum_bin, token_level_bin[i].to(torch.int32))
            token_count += 1
            if token_level_probs is not None:
                if agg == "mean":
                    accum_probs = accum_probs + token_level_probs[i]
                else:
                    accum_probs = torch.maximum(accum_probs, token_level_probs[i])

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
            tag_b = (idx_b is not None and int(w.bin[idx_b].item()) == 1)
            tag_i = (idx_i is not None and int(w.bin[idx_i].item()) == 1)

            tag = "O"
            if tag_b:
                tag = "B"
            elif tag_i:
                tag = "I"

            if tag == "B":
                flush()
                active = True
                cur_start = w.start
                cur_end = w.end
                if w.probs is not None:
                    p = 0.0
                    if idx_b is not None:
                        p = float(w.probs[idx_b].item())
                    elif idx_i is not None:
                        p = float(w.probs[idx_i].item())
                    cur_scores = [p]
                else:
                    cur_scores = []
            elif tag == "I" and active:
                cur_end = w.end
                if w.probs is not None:
                    if idx_i is not None:
                        cur_scores.append(float(w.probs[idx_i].item()))
                    elif idx_b is not None:
                        cur_scores.append(float(w.probs[idx_b].item()))
            else:
                flush()

        flush()

    return spans


# =========================
# App state
# =========================
@dataclass
class Runtime:
    model: torch.jit.ScriptModule
    tok: Tokenizer
    specials: SpecialIDs
    id2label: List[str]
    bio_index: Dict[str, Dict[str, Optional[int]]]
    args: argparse.Namespace
    lock: threading.Lock


def create_runtime(args: argparse.Namespace) -> Runtime:
    # Torch runtime
    device = torch.device("cpu")
    torch.set_num_threads(args.threads)
    choose_quant_engine()

    # Labels
    bio_index = build_bio_indices(ID2LABEL)

    # Tokenizer
    tok, specials = load_tokenizer(args.tokenizer, seq_len=args.seq_len)
    print(f"[info] loaded tokenizer: {args.tokenizer}")

    # Model
    print(f"[info] loading TorchScript: {args.model}")
    model = torch.jit.load(str(args.model), map_location="cpu").eval()

    # Warmup (shape specialization / QNNPACK settle)
    with torch.inference_mode():
        dummy_ids = torch.zeros((1, args.seq_len), dtype=torch.long, device=device)
        dummy_mask = torch.ones((1, args.seq_len), dtype=torch.long, device=device)
        for _ in range(3):
            _ = model(dummy_ids, dummy_mask)

    return Runtime(
        model=model,
        tok=tok,
        specials=specials,
        id2label=ID2LABEL,
        bio_index=bio_index,
        args=args,
        lock=threading.Lock(),
    )


# =========================
# Inference core
# =========================
def run_inference(rt: Runtime, text: str, head_opt: Optional[str], threshold: Optional[float], agg_opt: Optional[str], return_tokens: bool):
    args = rt.args
    head = head_opt if head_opt is not None else args.head
    threshold = float(threshold if threshold is not None else args.threshold)
    agg = agg_opt if agg_opt is not None else args.agg

    enc = rt.tok.encode(text)
    input_ids = torch.tensor([enc.ids], dtype=torch.long)
    attn_mask = torch.tensor([enc.attention_mask], dtype=torch.long)

    with rt.lock:  # conservative serialization (TorchScript is generally thread-safe; this avoids edge cases on low-resource boards)
        with torch.inference_mode():
            t0 = time.perf_counter()
            out = rt.model(input_ids, attn_mask)  # [1, T, C]
            dt_ms = (time.perf_counter() - t0) * 1000.0

    # Normalize output shape
    if out.dim() == 3 and out.size(0) == 1:
        out = out[0]  # [T, C]
    elif out.dim() == 2:
        pass  # already [T, C]
    else:
        raise RuntimeError(f"Unexpected model output shape: {tuple(out.size())}")

    # Determine head if auto
    if head == "auto":
        head = detect_head(out)

    probs = to_probs(out, head) if head in ("logits", "probs") else None
    bin_tags = to_binary(out, head, threshold=threshold)

    # Merge subwords → words
    words = merge_wordpieces_to_words(
        text=text,
        enc=enc,
        token_level_probs=probs,
        token_level_bin=bin_tags,
        specials=rt.specials,
        agg=agg,
    )

    # Decode spans by BIO per base label type
    spans = decode_spans_per_label(words, rt.id2label, rt.bio_index)
    for s in spans:
        s.text = text[s.start:s.end]

    # Sorted output
    spans_sorted = sorted(spans, key=lambda x: (x.start, x.end, x.type))

    print("\nDetected Named Entities:")
    for w in words:
        w_tags = []
        for s in spans_sorted:
            if w.end <= s.start or w.start >= s.end:
                continue
            tag = f"I-{s.type}"
            if w.start == s.start:
                tag = f"B-{s.type}"
            w_tags.append(tag)
        if not w_tags:
            w_tags = ["O"]
        print(f"  {w.text.lower()}: {w_tags}")

    # Normalization & counts
    norm = []
    counts: Dict[str, int] = {}
    for s in spans_sorted:
        key = s.text.strip().lower()
        if key:
            norm.append(key)
        counts[s.type] = counts.get(s.type, 0) + 1
    norm = sorted(list(dict.fromkeys(norm)))  # dedupe, stable-ish

    # Summary label scores
    top_label_scores = []
    if probs is not None:
        valid_len = sum(1 for m in enc.attention_mask if m == 1)
        token_probs = probs[:valid_len]
        mean_probs = torch.mean(token_probs, dim=0)  # [C]
        k = min(5, mean_probs.numel())
        vals, idxs = torch.topk(mean_probs, k=k)
        for v, i in zip(vals, idxs):
            lab = rt.id2label[int(i)]
            if lab != "O":
                top_label_scores.append({"label": lab, "score": float(v)})

    # Optional token-level output
    tokens_out = None
    if return_tokens:
        tokens_out = []
        for w in words:
            idxs = (w.bin == 1).nonzero(as_tuple=True)[0].tolist()
            tags = [rt.id2label[i] for i in idxs if rt.id2label[i] != "O"]
            if not tags:
                continue
            entry = {"text": w.text, "start": w.start, "end": w.end, "tags": tags}
            if w.probs is not None:
                # include only positive-tag probabilities for compactness
                scores = {rt.id2label[i]: float(w.probs[i]) for i in idxs if rt.id2label[i] != "O"}
                entry["scores"] = scores
            tokens_out.append(entry)

    # Back-compat aliases (if you want to mirror older microservice keys)
    detected_entities = [
        {"type": s.type, "text": s.text, "start": s.start, "end": s.end, "score": (None if s.score is None else float(s.score))}
        for s in spans_sorted
    ]
    merged_entities = norm  # unique, normalized strings

    result = {
        "sentence": text,
        "head": head,
        "latency_ms": dt_ms,
        "seq_len": args.seq_len,
        "spans": detected_entities,       # canonical
        "normalized": merged_entities,    # canonical
        "counts": counts,
        "top_label_scores": top_label_scores,
        "labels_size": len(rt.id2label),
    }
    if tokens_out is not None:
        result["tokens"] = tokens_out

    # Also include the legacy keys expected by the original stub (kept identical)
    result["detected_entities"] = detected_entities
    result["merged_entities"] = merged_entities

    return result


# =========================
# Flask factory
# =========================
def create_app(rt: Runtime) -> Flask:
    app = Flask(__name__)

    @app.route("/healthz", methods=["GET"])
    def healthz():
        return jsonify({"status": "ok"}), 200

    @app.route("/labels", methods=["GET"])
    def labels():
        return jsonify({"labels": rt.id2label}), 200

    @app.route("/metadata", methods=["GET"])
    def metadata():
        m = {
            "model_path": str(rt.args.model),
            "tokenizer_path": str(rt.args.tokenizer),
            "seq_len": rt.args.seq_len,
            "default_head": rt.args.head,
            "default_threshold": rt.args.threshold,
            "default_agg": rt.args.agg,
            "threads": rt.args.threads,
        }
        return jsonify(m), 200

    @app.route("/entity", methods=["POST"])
    def entity():
        if not request.is_json:
            return jsonify({"error": "Content-Type must be application/json"}), 415
        payload = request.get_json(silent=True) or {}
        sentence = payload.get("sentence", "")
        if not isinstance(sentence, str) or len(sentence.strip()) == 0:
            return jsonify({"error": "Field 'sentence' must be a non-empty string."}), 422

        head = payload.get("head")
        threshold = payload.get("threshold")
        agg = payload.get("agg")
        return_tokens = bool(payload.get("return_tokens", False))

        try:
            result = run_inference(rt, text=sentence.strip(), head_opt=head, threshold=threshold, agg_opt=agg, return_tokens=return_tokens)
            return jsonify(result), 200
        except Exception as e:
            return jsonify({"error": f"Inference failed: {type(e).__name__}: {e}"}), 500

    return app


# =========================
# Main
# =========================
if __name__ == "__main__":
    args = parse_args()
    runtime = create_runtime(args)
    app = create_app(runtime)
    # Use Flask's threaded server to allow concurrent requests on CPU
    app.run(port=4000, threaded=True)
