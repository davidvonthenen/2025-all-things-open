import argparse
import json
import time
from pathlib import Path
import warnings

import torch
from tokenizers import Tokenizer

from flask import Flask, json, request

warnings.simplefilter(action="ignore", category=FutureWarning)
warnings.simplefilter(action="ignore", category=UserWarning)


# Pi CPU runtime
device = torch.device("cpu")
torch.set_num_threads(2)


def choose_quant_engine():
    """
    Prefer QNNPACK on ARM; fall back to what's available.
    See PyTorch quantization docs: torch.backends.quantized.engine + backends.  """
    engines = getattr(torch.backends.quantized, "supported_engines", [])
    chosen = None
    if "qnnpack" in engines:
        torch.backends.quantized.engine = "qnnpack"
        chosen = "qnnpack"
    elif "x86" in engines:
        torch.backends.quantized.engine = "x86"  # modern alias for x86 backends
        chosen = "x86"
    elif "fbgemm" in engines:
        torch.backends.quantized.engine = "fbgemm"
        chosen = "fbgemm"
    else:
        # Nothing to set; some builds omit quant backends (shouldn’t happen on 64‑bit Pi wheels)
        chosen = "none"
    print(f"[quant] supported={engines}; using={torch.backends.quantized.engine} (chosen={chosen})")


def find_pad_id(tok: Tokenizer) -> int:
    """
    Try common pad token spellings; if none found, default to 0.
    """
    candidates = ["[PAD]", "<pad>", "<PAD>"]
    for c in candidates:
        tid = tok.token_to_id(c)
        if tid is not None:
            return int(tid)
    # As a last resort, try reading tokenizer config for 'padding' metadata
    try:
        cfg = tok.to_str()
        js = json.loads(cfg)
        pad_token = (js.get("post_processor", {}).get("special_tokens", {}) or {}).get("pad")
        if isinstance(pad_token, dict) and "id" in pad_token:
            return int(pad_token["id"])
    except Exception:
        pass
    return 0


def load_tokenizer(tokenizer_json: Path, seq_len: int) -> Tokenizer:
    tok = Tokenizer.from_file(str(tokenizer_json))
    pad_id = find_pad_id(tok)
    tok.enable_truncation(max_length=seq_len)
    tok.enable_padding(length=seq_len, pad_id=pad_id)
    return tok


def prepare_inputs(tok: Tokenizer, text: str, device: torch.device):
    enc = tok.encode(text)
    # Convert to 1 x seq_len int64 tensors
    input_ids = torch.tensor([enc.ids], dtype=torch.long, device=device)
    attn_mask = torch.tensor([enc.attention_mask], dtype=torch.long, device=device)
    return input_ids, attn_mask




# Define prediction function
def predict_question(sentence):
    # Prepare inputs
    input_ids, attn_mask = prepare_inputs(tok, sentence, device)

    # Warmup (helps JIT + QNNPACK settle)
    with torch.inference_mode():
        for _ in range(3):
            _ = model(input_ids, attn_mask)

    # Run once and time it
    t0 = time.perf_counter()
    with torch.inference_mode():
        logits = model(input_ids, attn_mask)  # [1, 2]
    dt_ms = (time.perf_counter() - t0) * 1000.0

    # Convert logits → probabilities
    probs = torch.softmax(logits, dim=-1)[0]
    pred = int(torch.argmax(probs).item())
    label = "Question" if pred == 1 else "Not a Question"

    print("\n=== Inference ===")
    print(f"Text: {args.text}")
    print(f"Pred: {label}   (p[Not a Question]={probs[0]:.4f}, p[Question]={probs[1]:.4f})")
    print(f"Latency: {dt_ms:.2f} ms @ threads={args.threads}")

    return True if pred == 1 else False


questionAPI = Flask(__name__)


@questionAPI.route("/question", methods=["POST"])
def question():
    # get the JSON from the request
    sentence = request.json["sentence"]

    # predict if a question
    is_question = predict_question(sentence)
    print(f"Is '{sentence}' a question? {is_question}")

    # return info in JSON format
    return json.dumps(
        {
            "sentence": sentence,
            "is_question": is_question,
        }
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="TorchScript Question → Flask API (CPU).")
    ap.add_argument("--model", type=Path, default=Path("export_ts/question_model_ts.pt"),
                    help="Path to TorchScript .pt file")
    ap.add_argument("--tokenizer", type=Path, default=Path("export_ts/lite_tokenizer/tokenizer.json"),
                    help="Path to tokenizer.json")
    ap.add_argument("--seq-len", type=int, default=32, help="Sequence length used at export")
    ap.add_argument("--threads", type=int, default=2, help="torch.set_num_threads value (latency smoothing on Pi)")
    ap.add_argument("--text", type=str, default="Is this a real question?",
                    help="Input sentence to classify")
    args = ap.parse_args()

    # Ensure we’re on the right quant backend for ARM
    choose_quant_engine()

    # Load tokenizer and model
    tok = load_tokenizer(args.tokenizer, seq_len=args.seq_len)
    print(f"[info] loaded tokenizer: {args.tokenizer}")

    print(f"[info] loading TorchScript: {args.model}")
    model = torch.jit.load(str(args.model), map_location="cpu")
    model.eval()

    questionAPI.run(port=3000, threaded=True)