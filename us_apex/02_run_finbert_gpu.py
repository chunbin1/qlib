"""US Apex Step 1b: Batch FinBERT inference on RTX 4070 Ti SUPER (win-gpu)."""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("~/code/qlib/us_apex_gpu/clean_news_for_finbert.parquet").expanduser())
    parser.add_argument("--output", type=Path, default=Path("~/code/qlib/us_apex_gpu/finbert_scored.parquet").expanduser())
    parser.add_argument("--model", default="ProsusAI/finbert")
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    t0 = time.time()
    df = pd.read_parquet(args.input)
    print(f"[FinBERT] Loaded {len(df):,} headlines from {args.input}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[FinBERT] Device={device}, model={args.model}")

    try:
        tok = AutoTokenizer.from_pretrained(args.model)
        mdl = AutoModelForSequenceClassification.from_pretrained(args.model).to(device).eval()
    except Exception as e:
        print(f"[FinBERT] Direct HF failed ({e}), retrying via hf-mirror.com...")
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        tok = AutoTokenizer.from_pretrained(args.model, mirror="https://hf-mirror.com")
        mdl = AutoModelForSequenceClassification.from_pretrained(args.model).to(device).eval()

    id2label = {int(k): v.lower() for k, v in mdl.config.id2label.items()}
    pos_idx = next(k for k, v in id2label.items() if "pos" in v)
    neg_idx = next(k for k, v in id2label.items() if "neg" in v)
    neu_idx = next(k for k, v in id2label.items() if "neu" in v)
    print(f"[FinBERT] id2label={id2label}")

    texts = df["headline"].astype(str).tolist()
    n = len(texts)
    probs_all = np.zeros((n, 3), dtype=np.float32)

    with torch.inference_mode():
        for start in range(0, n, args.batch_size):
            batch = texts[start : start + args.batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                logits = mdl(**enc).logits
                probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            probs_all[start : start + len(batch), 0] = probs[:, pos_idx]
            probs_all[start : start + len(batch), 1] = probs[:, neg_idx]
            probs_all[start : start + len(batch), 2] = probs[:, neu_idx]
            if (start // args.batch_size) % 100 == 0:
                print(f"  processed {min(start + args.batch_size, n):,}/{n:,} ({time.time() - t0:.1f}s)")

    out = df[["id", "trade_date", "symbols", "is_earnings", "is_analyst"]].copy()
    out["p_pos"] = probs_all[:, 0]
    out["p_neg"] = probs_all[:, 1]
    out["p_neu"] = probs_all[:, 2]
    out["fb_score"] = out["p_pos"] - out["p_neg"]
    out.to_parquet(args.output, index=False)
    print(f"[FinBERT] Saved {args.output} ({len(out):,} rows) in {time.time() - t0:.1f}s")

    # Sanity print top 5 positive and top 5 negative
    tmp = df[["headline"]].copy()
    tmp["fb_score"] = out["fb_score"].values
    print("\nTop 5 Positive Headlines:")
    for _, r in tmp.nlargest(5, "fb_score").iterrows():
        print(f"  [{r['fb_score']:+.3f}] {r['headline'][:100]}")
    print("\nTop 5 Negative Headlines:")
    for _, r in tmp.nsmallest(5, "fb_score").iterrows():
        print(f"  [{r['fb_score']:+.3f}] {r['headline'][:100]}")


if __name__ == "__main__":
    main()
