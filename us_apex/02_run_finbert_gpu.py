"""US Apex Step 1b: Incremental & calibrated FinBERT inference (CUDA / Apple MPS / CPU)."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

CACHE_DIR = Path(os.environ.get("CBQ_US_APEX_CACHE_DIR", "~/.qlib/us_apex_cache")).expanduser()

_PT_TO_FROM_RE = re.compile(
    r"(?:price\s*target|target\s*price|\bPT\b)(?:\b(?:Inc|Co|Corp|Ltd|No|St|Dr)\.|[^.\n]){0,80}?\bto\s*\$?\s*([\d,]+(?:\.\d+)?)\s+from\s+\$?\s*([\d,]+(?:\.\d+)?)",
    re.I,
)
_PT_FROM_TO_RE = re.compile(
    r"(?:price\s*target|target\s*price|\bPT\b)(?:\b(?:Inc|Co|Corp|Ltd|No|St|Dr)\.|[^.\n]){0,80}?\bfrom\s*\$?\s*([\d,]+(?:\.\d+)?)\s+to\s+\$?\s*([\d,]+(?:\.\d+)?)",
    re.I,
)


def _parse_num(raw: str) -> float | None:
    try:
        v = float(raw.replace(",", ""))
        return v if np.isfinite(v) and v > 0 else None
    except ValueError:
        return None


def calibrate_price_target_score(headline: str, score: float) -> float:
    """修正 FinBERT 对“Adjusts/Lowers/Raises Price Target to $X from $Y”的数字方向误判。"""
    if not headline:
        return float(score)
    m = _PT_TO_FROM_RE.search(headline)
    if m:
        new_pt, old_pt = _parse_num(m.group(1)), _parse_num(m.group(2))
    else:
        m2 = _PT_FROM_TO_RE.search(headline)
        if not m2:
            return float(score)
        old_pt, new_pt = _parse_num(m2.group(1)), _parse_num(m2.group(2))

    if new_pt is None or old_pt is None or abs(new_pt - old_pt) < 1e-6:
        return float(score)
    mag = max(abs(float(score)), 0.35)
    return -mag if new_pt < old_pt else mag


def _pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


_FINBERT_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}


def _load_finbert(model_name: str, device: str):
    key = (model_name, device)
    cached = _FINBERT_CACHE.get(key)
    if cached is not None:
        return cached

    try:
        tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        mdl = AutoModelForSequenceClassification.from_pretrained(model_name, local_files_only=True).to(device).eval()
        _FINBERT_CACHE[key] = (tok, mdl)
        return tok, mdl
    except Exception:
        pass

    try:
        tok = AutoTokenizer.from_pretrained(model_name)
        mdl = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
        _FINBERT_CACHE[key] = (tok, mdl)
        return tok, mdl
    except Exception as e:
        print(f"[FinBERT] Direct HF failed ({e}), retrying via hf-mirror.com...", file=sys.stderr)
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        tok = AutoTokenizer.from_pretrained(model_name, mirror="https://hf-mirror.com")
        mdl = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
        _FINBERT_CACHE[key] = (tok, mdl)
        return tok, mdl


def _score_headlines(
    texts: list[str],
    model_name: str,
    batch_size: int,
    device: str,
    *,
    log_stream: Any = None,
) -> np.ndarray:
    if not texts:
        return np.zeros((0, 3), dtype=np.float32)

    stream = sys.stdout if log_stream is None else log_stream
    tok, mdl = _load_finbert(model_name, device)

    id2label = {int(k): v.lower() for k, v in mdl.config.id2label.items()}
    pos_idx = next(k for k, v in id2label.items() if "pos" in v)
    neg_idx = next(k for k, v in id2label.items() if "neg" in v)
    neu_idx = next(k for k, v in id2label.items() if "neu" in v)
    print(f"[FinBERT] Device={device}, id2label={id2label}, scoring {len(texts):,} headlines...", file=stream)

    t0 = time.time()
    n = len(texts)
    probs_all = np.zeros((n, 3), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            batch = texts[start : start + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                logits = mdl(**enc).logits
                probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            probs_all[start : start + len(batch), 0] = probs[:, pos_idx]
            probs_all[start : start + len(batch), 1] = probs[:, neg_idx]
            probs_all[start : start + len(batch), 2] = probs[:, neu_idx]
            if (start // batch_size) % 100 == 0 and n > batch_size:
                print(f"  processed {min(start + batch_size, n):,}/{n:,} ({time.time() - t0:.1f}s)", file=stream)
    return probs_all


def score_records(
    records: list[dict[str, Any]],
    *,
    model_name: str = "ProsusAI/finbert",
    batch_size: int = 256,
    device: str | None = None,
    scorer: Callable[[list[str], str, int, str], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Score [{"id": int, "headline": str}, ...] with FinBERT + price-target calibration.

    All diagnostics are redirected to sys.stderr so stdout remains clean JSON.
    """
    if not isinstance(records, list):
        raise ValueError("Expected a JSON list of {'id': int, 'headline': str} records")

    headlines = [str(item.get("headline") or "") for item in records]
    ids = [int(item["id"]) for item in records]
    if not records:
        return {"model": model_name, "scores": []}

    eff_device = device or _pick_device()
    eff_bs = 512 if eff_device == "cuda" else batch_size
    with contextlib.redirect_stdout(sys.stderr):
        if scorer is not None:
            probs = scorer(headlines, model_name, eff_bs, eff_device)
        else:
            probs = _score_headlines(headlines, model_name, eff_bs, eff_device, log_stream=sys.stderr)

    scores: list[dict[str, Any]] = []
    for i, (nid, hl) in enumerate(zip(ids, headlines)):
        pp = float(probs[i, 0])
        pn = float(probs[i, 1])
        pu = float(probs[i, 2])
        fb = calibrate_price_target_score(hl, pp - pn)
        scores.append({
            "id": nid,
            "p_pos": pp,
            "p_neg": pn,
            "p_neu": pu,
            "fb_score": float(fb),
        })
    return {"model": model_name, "scores": scores}


def _run_score_stdin(model_name: str, batch_size: int) -> None:
    raw_in = sys.stdin.read().strip()
    payload = json.loads(raw_in) if raw_in else []
    result = score_records(payload, model_name=model_name, batch_size=batch_size)
    sys.stdout.write(json.dumps(result, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=CACHE_DIR / "clean_news_for_finbert.parquet")
    parser.add_argument("--output", type=Path, default=CACHE_DIR / "finbert_scored.parquet")
    parser.add_argument("--existing", type=Path, default=None, help="Existing finbert_scored.parquet for incremental reuse")
    parser.add_argument("--incremental", action="store_true", help="Reuse cached scores by news id")
    parser.add_argument("--score-stdin", action="store_true", help="Read JSON headlines from stdin and write FinBERT scores JSON to stdout")
    parser.add_argument("--model", default="ProsusAI/finbert")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    if args.score_stdin:
        _run_score_stdin(args.model, args.batch_size)
        return

    t0 = time.time()
    df = pd.read_parquet(args.input)
    print(f"[FinBERT] Loaded {len(df):,} headlines from {args.input}")

    existing_path = args.existing or (args.output if args.incremental else None)
    reused_map: dict[int, tuple[float, float, float]] = {}
    if existing_path is not None and existing_path.is_file():
        old_df = pd.read_parquet(existing_path, columns=["id", "p_pos", "p_neg", "p_neu"])
        for nid, pp, pn, pu in zip(old_df["id"], old_df["p_pos"], old_df["p_neg"], old_df["p_neu"]):
            reused_map[int(nid)] = (float(pp), float(pn), float(pu))
        print(f"[FinBERT] Loaded {len(reused_map):,} cached scores from {existing_path}")

    need_mask = ~df["id"].astype(int).isin(reused_map)
    need_df = df.loc[need_mask].reset_index(drop=True)
    if len(need_df) > 0:
        device = _pick_device()
        bs = 512 if device == "cuda" else args.batch_size
        probs_new = _score_headlines(need_df["headline"].astype(str).tolist(), args.model, bs, device)
        for idx, nid in enumerate(need_df["id"].astype(int)):
            reused_map[int(nid)] = (
                float(probs_new[idx, 0]),
                float(probs_new[idx, 1]),
                float(probs_new[idx, 2]),
            )
    else:
        print("[FinBERT] 0 new headlines to score; applying calibration on cached rows.")

    n = len(df)
    p_pos = np.empty(n, dtype=np.float32)
    p_neg = np.empty(n, dtype=np.float32)
    p_neu = np.empty(n, dtype=np.float32)
    raw_score = np.empty(n, dtype=np.float32)
    cal_score = np.empty(n, dtype=np.float32)

    headlines = df["headline"].astype(str).tolist()
    cal_hits = 0
    for i, (nid, hl) in enumerate(zip(df["id"].astype(int), headlines)):
        pp, pn, pu = reused_map[int(nid)]
        p_pos[i], p_neg[i], p_neu[i] = pp, pn, pu
        sc = pp - pn
        raw_score[i] = sc
        csc = calibrate_price_target_score(hl, sc)
        if abs(csc - sc) > 1e-6:
            cal_hits += 1
        cal_score[i] = csc

    keep_cols = ["id", "trade_date", "symbols", "is_earnings", "is_analyst"]
    for extra in ("symbols_list", "pit_ts_utc"):
        if extra in df.columns:
            keep_cols.append(extra)
    out = df[keep_cols].copy()
    out["p_pos"] = p_pos
    out["p_neg"] = p_neg
    out["p_neu"] = p_neu
    out["fb_score"] = cal_score

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_name(f"{args.output.name}.{os.getpid()}.tmp")
    out.to_parquet(tmp, index=False)
    tmp.replace(args.output)
    print(
        f"[FinBERT] Saved {args.output} ({len(out):,} rows, new={len(need_df):,}, "
        f"pt_calibrated={cal_hits:,}) in {time.time() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
