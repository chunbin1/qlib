"""独立自包含脚本：在 Colab A100-40GB 上运行 Qwen2.5-3B-Instruct 补全 2014-2024 新闻打分。

与 win-gpu Stage B1 完全同口径：
- 相同 co_map.json 脱敏词表与年份脱敏
- 相同 SYSTEM_PREFIX 与 Left-Pad Prefix KV-Cache 复用
- 相同 calibrate_price_target_score 校准逻辑
"""
from __future__ import annotations

import copy
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

WORK_DIR = Path("/content/us_apex_exp")
INPUT_PARQUET = WORK_DIR / "news_2014_2024.parquet"
CO_MAP_JSON = WORK_DIR / "co_map.json"
OUT_PARQUET = WORK_DIR / "qwen_2014_2024.parquet"
DONE_FLAG = WORK_DIR / "DONE.flag"
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

_EXCH_TAG_RE = re.compile(r"\((?:NASDAQ|NYSE|NYSE\s*American|AMEX|OTC|BATS)\s*[: ]\s*[A-Z]{1,5}\)", re.I)
_YEAR_RE = re.compile(r"\b20(?:1[4-9]|2[0-6])\b")
_PT_TO_FROM_RE = re.compile(
    r"(?:price\s*target|target\s*price|\bPT\b)(?:\b(?:Inc|Co|Corp|Ltd|No|St|Dr)\.|[^.\n]){0,80}?\bto\s*\$?\s*([\d,]+(?:\.\d+)?)\s+from\s+\$?\s*([\d,]+(?:\.\d+)?)",
    re.I,
)
_PT_FROM_TO_RE = re.compile(
    r"(?:price\s*target|target\s*price|\bPT\b)(?:\b(?:Inc|Co|Corp|Ltd|No|St|Dr)\.|[^.\n]){0,80}?\bfrom\s*\$?\s*([\d,]+(?:\.\d+)?)\s+to\s+\$?\s*([\d,]+(?:\.\d+)?)",
    re.I,
)

SYSTEM_PREFIX = (
    "<|im_start|>system\n"
    "You are an institutional equity analyst. Classify the 5-to-20 trading day stock return impact "
    "of the headline.\n"
    "Reply with exactly one letter:\n"
    "P = Positive / Bullish (beat + raised guidance, upgrade, price target raise, strong growth)\n"
    "N = Negative / Bearish (miss, guidance cut, downgrade, price target cut, dilution, probe)\n"
    "U = Neutral / Mixed / Unclear\n"
    "Note: forward guidance cuts outweigh backward-looking EPS beats.\n"
    "<|im_end|>\n"
    "<|im_start|>user\n"
)


def _parse_num(raw: str) -> float | None:
    try:
        v = float(raw.replace(",", ""))
        return v if np.isfinite(v) and v > 0 else None
    except ValueError:
        return None


def calibrate_price_target_score(headline: str, score: float) -> float:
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


def mask_headline(headline: str, symbols_str: str, co_map: dict[str, list[str]]) -> str:
    txt = str(headline)
    txt = _EXCH_TAG_RE.sub("", txt)
    syms = [s.strip().upper() for s in str(symbols_str).split("|") if s.strip()]
    for tk in syms:
        for cname in co_map.get(tk, ()):
            if len(cname) >= 4:
                txt = re.sub(rf"\b{re.escape(cname)}\b", "[COMPANY]", txt, flags=re.I)
        txt = re.sub(rf"(?:\$|\b){re.escape(tk)}\b", "[COMPANY]", txt)
    txt = _YEAR_RE.sub("[YEAR]", txt)
    txt = re.sub(r"(?:\[COMPANY\]\s*){2,}", "[COMPANY] ", txt)
    txt = re.sub(r"\s{2,}", " ", txt).strip()
    return txt


def format_suffix(masked_headline: str) -> str:
    return f"Headline: {masked_headline}\n<|im_end|>\n<|im_start|>assistant\nLabel:"


def _write_out(df: pd.DataFrame, done_map: dict[int, tuple[float, float, float]], partial: bool) -> None:
    target = df.loc[df["id"].astype(int).isin(done_map)].copy() if partial else df.copy()
    n = len(target)
    pp = np.empty(n, dtype=np.float32)
    pn = np.empty(n, dtype=np.float32)
    pu = np.empty(n, dtype=np.float32)
    qraw = np.empty(n, dtype=np.float32)
    qcal = np.empty(n, dtype=np.float32)
    for i, (nid, hl) in enumerate(zip(target["id"].astype(int), target["headline"].astype(str))):
        a, b, c = done_map[nid]
        pp[i], pn[i], pu[i] = a, b, c
        sc = a - b
        qraw[i] = sc
        qcal[i] = calibrate_price_target_score(hl, sc)
    out = target[["id", "trade_date", "symbols", "is_earnings", "is_analyst"]].copy()
    out["p_pos"] = pp
    out["p_neg"] = pn
    out["p_neu"] = pu
    out["qwen_raw"] = qraw
    out["fb_score"] = qcal
    tmp = OUT_PARQUET.with_name(f"{OUT_PARQUET.name}.{os.getpid()}.tmp")
    out.to_parquet(tmp, index=False)
    tmp.replace(OUT_PARQUET)


def main() -> None:
    t_start = time.time()
    DONE_FLAG.unlink(missing_ok=True)
    co_map = json.loads(CO_MAP_JSON.read_text(encoding="utf-8"))
    df = pd.read_parquet(INPUT_PARQUET)
    print(f"[A100-Qwen] Loaded {len(df):,} rows from {INPUT_PARQUET}", flush=True)

    done_map: dict[int, tuple[float, float, float]] = {}
    if OUT_PARQUET.is_file():
        prev = pd.read_parquet(OUT_PARQUET, columns=["id", "p_pos", "p_neg", "p_neu"])
        for nid, a, b, c in zip(prev["id"], prev["p_pos"], prev["p_neg"], prev["p_neu"]):
            done_map[int(nid)] = (float(a), float(b), float(c))
        print(f"[A100-Qwen] Resumed {len(done_map):,} rows", flush=True)

    need = df[~df["id"].astype(int).isin(done_map)].copy().reset_index(drop=True)
    if len(need) > 0:
        tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        mdl = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to("cuda").eval()

        cls_ids = {}
        for k in ("P", "N", "U"):
            ids = []
            for v in (k, f" {k}"):
                enc = tok.encode(v, add_special_tokens=False)
                if len(enc) == 1:
                    ids.append(enc[0])
            cls_ids[k] = sorted(set(ids))
        print(f"[A100-Qwen] Model loaded in {time.time()-t_start:.1f}s | cls_ids={cls_ids}", flush=True)

        prefix_ids = tok(SYSTEM_PREFIX, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda")
        l_prefix = int(prefix_ids.shape[1])
        with torch.inference_mode():
            base_kv = mdl.model(input_ids=prefix_ids, use_cache=True).past_key_values

        suffixes = [
            format_suffix(mask_headline(hl, syms, co_map))
            for syms, hl in zip(need["symbols"], need["headline"].astype(str))
        ]
        order = np.argsort([len(s) for s in suffixes])
        n = len(suffixes)
        batch_size = 128
        reusable_kv = copy.deepcopy(base_kv)
        reusable_kv.batch_repeat_interleave(batch_size)

        t0 = time.time()
        last_log = 0
        last_ckpt = 0
        start = 0
        while start < n:
            max_chars = len(suffixes[int(order[min(n - 1, start + batch_size - 1)])])
            cur_bs = min(64, batch_size) if max_chars > 260 else batch_size
            end = min(n, start + cur_bs)
            batch_s = [suffixes[idx] for idx in order[start:end]]
            cur_b = len(batch_s)
            tok.padding_side = "left"
            enc = tok(
                batch_s, padding=True, truncation=True, max_length=160, add_special_tokens=False, return_tensors="pt"
            ).to("cuda")
            kv = reusable_kv if cur_b == batch_size else copy.deepcopy(base_kv)
            if cur_b != batch_size:
                kv.batch_repeat_interleave(cur_b)
            with torch.inference_mode():
                fm = torch.cat(
                    [torch.ones((cur_b, l_prefix), dtype=enc.attention_mask.dtype, device="cuda"), enc.attention_mask],
                    dim=1,
                )
                pos = (enc.attention_mask.long().cumsum(-1) - 1).clamp(min=0) + l_prefix
                pos.masked_fill_(enc.attention_mask == 0, 1)
                l_suf = int(enc.input_ids.shape[1])
                out = mdl.model(
                    input_ids=enc.input_ids,
                    attention_mask=fm,
                    position_ids=pos,
                    past_key_values=kv,
                    use_cache=True,
                )
                lh = out.last_hidden_state[:, -1, :]
                fp = torch.softmax(mdl.lm_head(lh).float(), dim=-1)
                pr = fp[:, cls_ids["P"]].sum(dim=-1)
                nr = fp[:, cls_ids["N"]].sum(dim=-1)
                ur = fp[:, cls_ids["U"]].sum(dim=-1)
                tot = (pr + nr + ur).clamp(min=1e-8)
                p_b = (pr / tot).cpu().numpy()
                n_b = (nr / tot).cpu().numpy()
                u_b = (ur / tot).cpu().numpy()
                if cur_b == batch_size:
                    kv.crop(-l_suf)
            for off, idx_loc in enumerate(range(start, end)):
                nid = int(need["id"].iloc[int(order[idx_loc])])
                done_map[nid] = (float(p_b[off]), float(n_b[off]), float(u_b[off]))
            start = end
            if end - last_log >= 10000 or end == n:
                el = time.time() - t0
                print(f"  [A100-KV] {end:,}/{n:,} ({end/max(el,1e-3):.0f} rows/s, {el:.1f}s)", flush=True)
                last_log = end
            if end - last_ckpt >= 50000 or end == n:
                last_ckpt = end
                _write_out(df, done_map, partial=True)

    _write_out(df, done_map, partial=False)
    DONE_FLAG.write_text(f"OK {len(df)} rows in {time.time()-t_start:.1f}s\n", encoding="utf-8")
    print(f"[A100-Qwen DONE] {len(df):,} rows saved in {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
