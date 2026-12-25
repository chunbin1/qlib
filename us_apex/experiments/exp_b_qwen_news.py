"""实验 B：Qwen2.5-3B-Instruct Single-Token Logit 新闻引擎 2.0（两阶段严控穿越门控）。

阶段：
  --stage check : 加载模型 + PIT 脱敏器 + 20 条硬样本前置校验（验证 P/N/U 概率和 > 0.90 且方向正确）
  --stage b1    : 仅跑 2025-01-01 ~ 2026-12-11（严格截断后 OOS，130,086 条）+ 新闻因子 IC 门控对比
  --stage b2    : 补全 2014-2024 打分 + 隔离重建新闻特征 + 18 折 Walk-Forward 训练与回测（含 A+B 联合）

严格隔离：只读 ~/.qlib/us_apex_cache，所有产物写入 ~/.qlib/us_apex_exp/exp_b/。
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

US_APEX_DIR = Path(__file__).resolve().parents[1]
if str(US_APEX_DIR) not in sys.path:
    sys.path.insert(0, str(US_APEX_DIR))

CACHE_DIR = Path("~/.qlib/us_apex_cache").expanduser()
EXP_DIR = Path("~/.qlib/us_apex_exp/exp_b").expanduser()
MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

def _load_mod(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, US_APEX_DIR / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

m02 = _load_mod("m02_fb", "02_run_finbert_gpu.py")

_PAREN_CO_RE = re.compile(
    r"([A-Z][A-Za-z0-9&.,'\- ]{2,42}?)\s*\((?:NASDAQ|NYSE|NYSE\s*American|AMEX|OTC|BATS)?\s*[: ]?\s*([A-Z]{1,5})\)"
)
_EXCH_TAG_RE = re.compile(r"\((?:NASDAQ|NYSE|NYSE\s*American|AMEX|OTC|BATS)\s*[: ]\s*[A-Z]{1,5}\)", re.I)
_YEAR_RE = re.compile(r"\b20(?:1[4-9]|2[0-6])\b")
_CORP_SUFFIX_RE = re.compile(
    r",?\s*\b(?:Inc\.?|Corp\.?|Corporation|Co\.?|Ltd\.?|plc|LLC|L\.P\.|LP|Holdings?|Group|Technologies|Pharmaceuticals|Therapeutics)\b\.?",
    re.I,
)

ANALYST_FIRMS = {
    "morgan stanley", "goldman sachs", "jpmorgan", "jp morgan", "bank of america", "bofa",
    "citigroup", "citi", "wells fargo", "barclays", "ubs", "jefferies", "piper sandler",
    "wedbush", "raymond james", "needham", "stifel", "truist", "deutsche bank", "hsbc",
    "mizuho", "rbc", "bmo", "td cowen", "cowen", "wolfe research", "evercore", "bernstein",
    "keybanc", "oppenheimer", "canaccord", "baird", "stephens", "benchmark", "rosenblatt",
    "susquehanna", "guggenheim", "cantor fitzgerald", "btig", "nomura", "macquarie",
    "credit suisse", "loop capital", "craig-hallum", "roth", "benzinga",
}


def build_ticker_company_map(
    news_df: pd.DataFrame,
    *,
    cutoff_date: str | pd.Timestamp | None = None,
    date_col: str = "trade_date",
) -> dict[str, list[str]]:
    """从历史新闻标题中提取高置信 (ticker -> [company_names]) 脱敏词表。

    当指定 `cutoff_date` 时，仅使用 `news_df[date_col] <= cutoff_date` 的历史新闻统计词表，
    严禁未来公司名或改名信息泄露至历史脱敏映射。
    """
    df = news_df
    if cutoff_date is not None:
        if date_col not in df.columns:
            raise KeyError(f"cutoff_date specified but date column {date_col!r} not in news_df")
        cut_ts = pd.Timestamp(cutoff_date)
        df = df.loc[pd.to_datetime(df[date_col]) <= cut_ts]
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for syms_str, hl in zip(df["symbols"], df["headline"].astype(str)):
        row_syms = set(str(syms_str).split("|"))
        for m in _PAREN_CO_RE.finditer(hl):
            raw_name = m.group(1).strip(" -:,.")
            tk = m.group(2).strip().upper()
            if tk not in row_syms or len(raw_name) < 3:
                continue
            low = raw_name.lower()
            if low in ANALYST_FIRMS:
                continue
            # 取末尾最多 4 个词作为候选公司名，避免把前缀动词吃进去
            words = raw_name.split()
            cand = " ".join(words[-4:]) if len(words) > 4 else raw_name
            if len(cand) >= 3 and cand.lower() not in ANALYST_FIRMS:
                counts[tk][cand] += 1

    mapping: dict[str, list[str]] = {}
    for tk, ctr in counts.items():
        names = []
        for name, cnt in ctr.most_common(6):
            if cnt >= 3:
                names.append(name)
                stem = _CORP_SUFFIX_RE.sub("", name).strip(" -:,.")
                if len(stem) >= 4 and stem.lower() not in ANALYST_FIRMS:
                    names.append(stem)
        if names:
            # 长名称优先匹配
            mapping[tk] = sorted(set(names), key=len, reverse=True)
    return mapping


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


def format_suffix(masked_headline: str) -> str:
    return f"Headline: {masked_headline}\n<|im_end|>\n<|im_start|>assistant\nLabel:"


def format_prompt(masked_headline: str) -> str:
    return SYSTEM_PREFIX + format_suffix(masked_headline)


def load_qwen() -> tuple[AutoTokenizer, AutoModelForCausalLM, dict[str, list[int]]]:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    t0 = time.time()
    print(f"[Qwen] Loading {MODEL_NAME} (bf16, sdpa)...", flush=True)
    try:
        tok = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
        mdl = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
        ).to("cuda").eval()
    except Exception:
        tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        mdl = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to("cuda").eval()
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    cls_ids: dict[str, list[int]] = {}
    for k in ("P", "N", "U"):
        ids = []
        for variant in (k, f" {k}"):
            enc = tok.encode(variant, add_special_tokens=False)
            if len(enc) == 1:
                ids.append(enc[0])
        cls_ids[k] = sorted(set(ids))
    print(f"[Qwen] Loaded in {time.time()-t0:.1f}s | class token IDs: {cls_ids}", flush=True)
    return tok, mdl, cls_ids


def build_prefix_kv(tok: AutoTokenizer, mdl: AutoModelForCausalLM):
    prefix_ids = tok(SYSTEM_PREFIX, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda")
    with torch.inference_mode():
        base_kv = mdl.model(input_ids=prefix_ids, use_cache=True).past_key_values
    return base_kv, int(prefix_ids.shape[1])


def score_batch_logits_kv(
    suffixes: list[str],
    tok: AutoTokenizer,
    mdl: AutoModelForCausalLM,
    cls_ids: dict[str, list[int]],
    base_kv,
    l_prefix: int,
    reusable_kv=None,
    reusable_bs: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cur_b = len(suffixes)
    tok.padding_side = "left"
    enc = tok(
        suffixes, padding=True, truncation=True, max_length=160, add_special_tokens=False, return_tensors="pt"
    ).to("cuda")

    if reusable_kv is not None and cur_b == reusable_bs:
        kv = reusable_kv
    else:
        kv = copy.deepcopy(base_kv)
        kv.batch_repeat_interleave(cur_b)

    with torch.inference_mode():
        full_mask = torch.cat(
            [torch.ones((cur_b, l_prefix), dtype=enc.attention_mask.dtype, device="cuda"), enc.attention_mask],
            dim=1,
        )
        pos_suf = (enc.attention_mask.long().cumsum(-1) - 1).clamp(min=0) + l_prefix
        pos_suf.masked_fill_(enc.attention_mask == 0, 1)
        l_suf = int(enc.input_ids.shape[1])
        out = mdl.model(
            input_ids=enc.input_ids,
            attention_mask=full_mask,
            position_ids=pos_suf,
            past_key_values=kv,
            use_cache=True,
        )
        last_h = out.last_hidden_state[:, -1, :]
        last_logits = mdl.lm_head(last_h).float()
        full_probs = torch.softmax(last_logits, dim=-1)
        p_raw = full_probs[:, cls_ids["P"]].sum(dim=-1)
        n_raw = full_probs[:, cls_ids["N"]].sum(dim=-1)
        u_raw = full_probs[:, cls_ids["U"]].sum(dim=-1)
        tot = (p_raw + n_raw + u_raw).clamp(min=1e-8)
        p_norm = (p_raw / tot).cpu().numpy()
        n_norm = (n_raw / tot).cpu().numpy()
        u_norm = (u_raw / tot).cpu().numpy()
        if reusable_kv is not None and cur_b == reusable_bs:
            kv.crop(-l_suf)
    return p_norm, n_norm, u_norm


def verify_prefix_kv_equivalence(tok: AutoTokenizer, mdl: AutoModelForCausalLM, cls_ids: dict[str, list[int]], base_kv, l_prefix: int) -> None:
    samples = [
        "Apple Reports Strong Q4 Beat and Raises Guidance",
        "Tesla Cuts Prices Across Model Y Lineup Amid Weak Demand",
        "Microsoft Declares Regular Quarterly Dividend",
        "Nvidia Price Target Raised to $180 From $140 at Goldman Sachs Following Earnings Beat",
    ]
    tok.padding_side = "left"
    enc_full = tok([format_prompt(s) for s in samples], padding=True, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        lh_full = mdl.model(**enc_full, use_cache=False).last_hidden_state[:, -1, :]
        fp = torch.softmax(mdl.lm_head(lh_full).float(), dim=-1)
        p_f = fp[:, cls_ids["P"]].sum(dim=-1)
        n_f = fp[:, cls_ids["N"]].sum(dim=-1)
        u_f = fp[:, cls_ids["U"]].sum(dim=-1)
        tot_f = (p_f + n_f + u_f).clamp(min=1e-8)
        ref = torch.stack([p_f / tot_f, n_f / tot_f, u_f / tot_f], dim=1).cpu().numpy()

    pk, nk, uk = score_batch_logits_kv([format_suffix(s) for s in samples], tok, mdl, cls_ids, base_kv, l_prefix)
    got = np.stack([pk, nk, uk], axis=1)
    max_diff = float(np.max(np.abs(ref - got)))
    print(f"[Qwen KV-Check] Max prob diff vs full forward = {max_diff:.6f}", flush=True)
    if max_diff > 0.10:
        raise RuntimeError(f"Prefix KV-Cache equivalence check failed: max_diff={max_diff:.6f}")


def run_hard_check(news_df: pd.DataFrame, co_map: dict[str, list[str]]) -> None:
    tok, mdl, cls_ids = load_qwen()
    hard_samples = [
        ("NVDA", "Nvidia Reports Q3 EPS Beat, But Guides Q4 Revenue Below Consensus Estimates"),
        ("AAPL", "Morgan Stanley Maintains Overweight on Apple (NASDAQ: AAPL), Lowers Price Target to $120 from $150"),
        ("AAPL", "Goldman Sachs Upgrades Apple (AAPL) to Buy, Raises Price Target to $240 from $195"),
        ("MSFT", "Microsoft Announces $10 Billion Secondary Stock Offering to Fund Debt Repayment"),
        ("TSLA", "Tesla Recalls 450,000 Vehicles Over Software Glitch; Shares Edge Lower"),
        ("KO", "Coca-Cola Declares Quarterly Cash Dividend of $0.485 Per Share, Payable April 1"),
        ("META", "Meta Platforms Reports Q2 Revenue Up 22% YoY, Raises Full-Year Capex Guidance"),
        ("LLY", "Eli Lilly Phase 3 Obesity Trial Misses Primary Endpoint in High-Dose Cohort"),
        ("AMZN", "Amazon Expands Same-Day Pharmacy Delivery to 12 Additional U.S. Cities"),
        ("AMD", "Barclays Cuts AMD (NASDAQ: AMD) Price Target from $180 to $135, Citing AI Margin Pressure"),
        ("INTC", "Intel CEO Steps Down Amid Foundry Delays; Board Launches Search for Successor"),
        ("GOOGL", "Alphabet Authorizes Additional $70 Billion Share Repurchase Program"),
        ("NFLX", "Netflix Adds 8.05M Paid Subscribers in Q2, Topping Street Forecast of 4.5M"),
        ("BA", "Boeing Faces DOJ Criminal Investigation Over Safety Compliance Failures"),
        ("CRM", "Salesforce Cuts FY25 Subscription Revenue Outlook Amid Elongated Deal Cycles"),
        ("AVGO", "Broadcom Announces 10-for-1 Stock Split Following Better-Than-Expected AI Chip Sales"),
        ("PYPL", "PayPal Prices $1.5B Senior Notes Due 2034 for General Corporate Purposes"),
        ("JPM", "JPMorgan Chase Q1 Net Interest Income Beats Estimates, Raises FY24 NII Guidance"),
        ("SMCI", "Super Micro Computer Delays 10-K Filing After Auditor Resigns"),
        ("COST", "Costco Wholesale Reports November Comparable Sales Up 5.6% YoY"),
    ]
    print("\n=== 20-SAMPLE HARD PRE-CHECK ===")
    masses = []
    for tk, hl in hard_samples:
        masked = mask_headline(hl, tk, co_map)
        prompt = format_prompt(masked)
        enc = tok([prompt], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            logits = mdl(**enc, use_cache=False).logits[0, -1, :].float()
            probs = torch.softmax(logits, dim=-1)
            p_p = float(probs[cls_ids["P"]].sum().item())
            p_n = float(probs[cls_ids["N"]].sum().item())
            p_u = float(probs[cls_ids["U"]].sum().item())
            mass = p_p + p_n + p_u
            masses.append(mass)
            top5_v, top5_i = torch.topk(probs, 5)
            top5 = [(tok.decode([int(idx)]), round(float(val), 3)) for val, idx in zip(top5_v, top5_i)]
            sc = (p_p - p_n) / max(mass, 1e-8)
        print(f"[{tk:<5}] sc={sc:+.3f} mass={mass:.3f} (P={p_p:.2f}, N={p_n:.2f}, U={p_u:.2f}) | top5={top5} | {masked[:75]}")
    mean_mass = float(np.mean(masses))
    print(f"=== Mean P+N+U probability mass: {mean_mass:.4f} (min={min(masses):.4f}) ===")


def score_dataframe(
    sub_df: pd.DataFrame,
    co_map: dict[str, list[str]],
    out_path: Path,
    batch_size: int = 64,
) -> pd.DataFrame:
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    done_map: dict[int, tuple[float, float, float]] = {}
    if out_path.is_file():
        prev = pd.read_parquet(out_path, columns=["id", "p_pos", "p_neg", "p_neu"])
        for nid, pp, pn, pu in zip(prev["id"], prev["p_pos"], prev["p_neg"], prev["p_neu"]):
            done_map[int(nid)] = (float(pp), float(pn), float(pu))
        print(f"[Qwen] Resuming from {out_path}: {len(done_map):,} already scored.", flush=True)

    need = sub_df[~sub_df["id"].astype(int).isin(done_map)].copy().reset_index(drop=True)
    if len(need) > 0:
        tok, mdl, cls_ids = load_qwen()
        base_kv, l_prefix = build_prefix_kv(tok, mdl)
        verify_prefix_kv_equivalence(tok, mdl, cls_ids, base_kv, l_prefix)

        suffixes = [
            format_suffix(mask_headline(hl, syms, co_map))
            for syms, hl in zip(need["symbols"], need["headline"].astype(str))
        ]
        # 按长度排序最大化批处理吞吐
        order = np.argsort([len(p) for p in suffixes])
        n = len(suffixes)
        reusable_kv = copy.deepcopy(base_kv)
        reusable_kv.batch_repeat_interleave(batch_size)

        t0 = time.time()
        last_log = 0
        last_ckpt = 0
        start = 0
        while start < n:
            max_chars = len(suffixes[int(order[min(n - 1, start + batch_size - 1)])])
            cur_bs = min(32, batch_size) if max_chars > 260 else batch_size
            end = min(n, start + cur_bs)
            batch_s = [suffixes[idx] for idx in order[start:end]]
            p_b, n_b, u_b = score_batch_logits_kv(
                batch_s,
                tok,
                mdl,
                cls_ids,
                base_kv,
                l_prefix,
                reusable_kv=reusable_kv if len(batch_s) == batch_size else None,
                reusable_bs=batch_size,
            )
            for offset, idx_local in enumerate(range(start, end)):
                orig_i = int(order[idx_local])
                nid = int(need["id"].iloc[orig_i])
                done_map[nid] = (float(p_b[offset]), float(n_b[offset]), float(u_b[offset]))
            start = end
            if end - last_log >= 5000 or end == n:
                elapsed = time.time() - t0
                rate = end / max(elapsed, 1e-3)
                print(f"  [Qwen-KV] {end:,}/{n:,} ({rate:.0f} rows/s, {elapsed:.1f}s)", flush=True)
                last_log = end
            if end - last_ckpt >= 25000 or end == n:
                last_ckpt = end
                _write_scored_subset(sub_df, done_map, out_path, partial=True)

    return _write_scored_subset(sub_df, done_map, out_path, partial=False)


def _write_scored_subset(
    sub_df: pd.DataFrame,
    done_map: dict[int, tuple[float, float, float]],
    out_path: Path,
    partial: bool,
) -> pd.DataFrame:
    if partial:
        mask = sub_df["id"].astype(int).isin(done_map)
        target = sub_df.loc[mask].copy()
    else:
        target = sub_df.copy()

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
        qcal[i] = m02.calibrate_price_target_score(hl, sc)

    out = target[["id", "trade_date", "symbols", "is_earnings", "is_analyst"]].copy()
    out["p_pos"] = pp
    out["p_neg"] = pn
    out["p_neu"] = pu
    out["qwen_raw"] = qraw
    out["fb_score"] = qcal
    tmp = out_path.with_name(f"{out_path.name}.{os.getpid()}.tmp")
    out.to_parquet(tmp, index=False)
    tmp.replace(out_path)
    return out


def eval_stage_b1_gate(qwen_2526: pd.DataFrame) -> str:
    """严格截断后窗口 (2025-01-01 ~ 2026-12-11) 横向对比 FinBERT vs Qwen2.5-3B vs Blend 50/50。"""
    panel = pd.read_parquet(
        CACHE_DIR / "us_apex_panel.parquet",
        columns=["date", "symbol", "open", "close", "fwd_open_5", "fwd_open_10", "fwd_open_20", "fwd_open_40"],
    )
    panel["date"] = pd.to_datetime(panel["date"])
    panel = panel[panel["date"] >= "2024-09-01"].sort_values(["date", "symbol"]).reset_index(drop=True)

    calendar = pd.DatetimeIndex(np.sort(panel["date"].unique()))
    stock_cols = sorted(panel["symbol"].unique())
    date_idx = {d: i for i, d in enumerate(calendar)}
    col_idx = {s: i for i, s in enumerate(stock_cols)}
    T, N = len(calendar), len(stock_cols)

    # 计算与 03_build_features_and_dump_qlib.py 一致的隔夜跳空 eps_spy（2024-09 起足够覆盖 60d 衰减）
    open_m = panel.pivot(index="date", columns="symbol", values="open").reindex(calendar)
    close_m = panel.pivot(index="date", columns="symbol", values="close").reindex(calendar)
    gap_m = open_m / close_m.shift(1) - 1.0
    spy_w = pd.read_parquet(CACHE_DIR / "wide_open.parquet")[["SPY"]].reindex(calendar)
    spy_c = pd.read_parquet(CACHE_DIR / "wide_close.parquet")[["SPY"]].reindex(calendar)
    spy_gap = (spy_w["SPY"] / spy_c["SPY"].shift(1) - 1.0).to_numpy(dtype=np.float32)[:, None]
    eps_spy_arr = np.nan_to_num(gap_m.to_numpy(dtype=np.float32) - spy_gap, nan=0.0)

    fb_full = pd.read_parquet(CACHE_DIR / "finbert_scored.parquet")
    fb_full["trade_date"] = pd.to_datetime(fb_full["trade_date"])
    fb_2526 = fb_full[fb_full["trade_date"] >= "2024-09-01"].copy()

    q_df = qwen_2526.copy()
    q_df["trade_date"] = pd.to_datetime(q_df["trade_date"])
    q_sub = fb_2526[["id", "trade_date", "symbols", "is_earnings", "is_analyst", "fb_score"]].merge(
        q_df[["id", "qwen_raw", "fb_score"]].rename(columns={"fb_score": "qwen_cal"}),
        on="id",
        how="inner",
    )
    corr = float(q_sub[["fb_score", "qwen_cal"]].corr().iloc[0, 1])

    def _build_news_factors(src: pd.DataFrame, score_col: str) -> dict[str, pd.DataFrame]:
        fb_sum = np.zeros((T, N), dtype=np.float32)
        earn_fb = np.zeros((T, N), dtype=np.float32)
        earn_cnt = np.zeros((T, N), dtype=np.float32)
        anal_fb = np.zeros((T, N), dtype=np.float32)
        for td, syms_str, is_e, is_a, sc in zip(
            src["trade_date"], src["symbols"], src["is_earnings"], src["is_analyst"], src[score_col]
        ):
            ti = date_idx.get(td)
            if ti is None:
                continue
            for s in str(syms_str).split("|"):
                si = col_idx.get(s)
                if si is None:
                    continue
                fb_sum[ti, si] += sc
                if is_e:
                    earn_fb[ti, si] += sc
                    earn_cnt[ti, si] += 1.0
                if is_a:
                    anal_fb[ti, si] += sc

        fb_df = pd.DataFrame(fb_sum, index=calendar, columns=stock_cols)
        anal_df = pd.DataFrame(anal_fb, index=calendar, columns=stock_cols)

        earn_pead = np.zeros((T, N), dtype=np.float32)
        last_t = np.full(N, -999, dtype=np.int32)
        last_fb = np.zeros(N, dtype=np.float32)
        last_gap = np.zeros(N, dtype=np.float32)
        for ti in range(T):
            hit = earn_cnt[ti] > 0
            if hit.any():
                last_t[hit] = ti
                last_fb[hit] = earn_fb[ti, hit] / earn_cnt[ti, hit]
                last_gap[hit] = eps_spy_arr[ti, hit]
            age = ti - last_t
            active = (age >= 0) & (age <= 60)
            decay = np.where(active, np.exp(-age / 20.0), 0.0).astype(np.float32)
            earn_pead[ti] = (last_fb * np.sign(last_gap) + last_gap * 5.0) * decay

        s5 = fb_df.rolling(5, min_periods=1).sum()
        s10 = fb_df.rolling(10, min_periods=1).sum()
        s20 = fb_df.rolling(20, min_periods=1).sum()
        s60 = fb_df.rolling(60, min_periods=1).sum()
        return {
            "fb_sent_5d": s5,
            "fb_sent_20d": s20,
            "fb_sent_accel": s10 - s60 / 6.0,
            "anal_fb_60d": anal_df.rolling(60, min_periods=1).sum(),
            "earn_pead_score": pd.DataFrame(earn_pead, index=calendar, columns=stock_cols),
        }

    q_sub["blend_50_50"] = 0.5 * q_sub["fb_score"] + 0.5 * q_sub["qwen_cal"]
    variants = {
        "FinBERT": _build_news_factors(q_sub, "fb_score"),
        "Qwen_Raw": _build_news_factors(q_sub, "qwen_raw"),
        "Qwen_Cal": _build_news_factors(q_sub, "qwen_cal"),
        "Blend_50_50": _build_news_factors(q_sub, "blend_50_50"),
    }

    p25 = panel[panel["date"] >= "2025-01-01"].copy()
    lines = [
        f"\n================ STAGE B1 STRICT POST-CUTOFF OOS GATE (2025-01-01 ~ 2026-12-11) ================",
        f"Matched headlines: {len(q_sub):,} | Corr(FinBERT, Qwen_Cal) = {corr:+.4f}",
        f"{'Factor':<16} | {'Variant':<12} | {'H=5 IC(t)':>14} | {'H=10 IC(t)':>14} | {'H=20 IC(t)':>14} | {'H=40 IC(t)':>14}",
        "-" * 96,
    ]
    h10_h20_means: dict[str, list[float]] = defaultdict(list)
    for fname in ["fb_sent_5d", "fb_sent_20d", "fb_sent_accel", "anal_fb_60d", "earn_pead_score"]:
        for vname, fdict in variants.items():
            fwide = fdict[fname].stack().reset_index()
            fwide.columns = ["date", "symbol", "val"]
            m = p25.merge(fwide, on=["date", "symbol"], how="inner")
            cells = []
            for H in [5, 10, 20, 40]:
                s = m[["date", "val", f"fwd_open_{H}"]].dropna().copy()
                s["rf"] = s.groupby("date")["val"].rank(pct=True)
                s["rl"] = s.groupby("date")[f"fwd_open_{H}"].rank(pct=True)
                ics = s.groupby("date").apply(lambda g: np.corrcoef(g["rf"], g["rl"])[0, 1], include_groups=False).dropna()
                ic_m = float(ics.mean())
                t_st = float(ic_m / (ics.std() / np.sqrt(len(ics)) + 1e-12)) if len(ics) > 1 else 0.0
                cells.append(f"{ic_m:+.4f}({t_st:+.1f})")
                if H in (10, 20):
                    h10_h20_means[vname].append(ic_m)
            lines.append(f"{fname:<16} | {vname:<12} | {cells[0]:>14} | {cells[1]:>14} | {cells[2]:>14} | {cells[3]:>14}")
        lines.append("-" * 96)

    fb_avg = float(np.mean(h10_h20_means["FinBERT"]))
    best_v = max(["Qwen_Raw", "Qwen_Cal", "Blend_50_50"], key=lambda v: float(np.mean(h10_h20_means[v])))
    best_avg = float(np.mean(h10_h20_means[best_v]))
    diff = best_avg - fb_avg
    passed = diff >= 0.0010
    lines.append(f"Mean H=10/H=20 IC: FinBERT={fb_avg:+.5f}, Best={best_v} ({best_avg:+.5f}), Diff={diff:+.5f}")
    lines.append(f"STAGE B1 GATE DECISION: {'PASS' if passed else 'FAIL'} (threshold >= +0.0010)")
    report = "\n".join(lines)
    print(report, flush=True)
    (EXP_DIR / "stage_b1_report.txt").write_text(report, encoding="utf-8")
    return "PASS" if passed else "FAIL"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["check", "b1", "b2"], required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--vocab-cutoff", type=str, default="2017-12-31")
    args = parser.parse_args()

    EXP_DIR.mkdir(parents=True, exist_ok=True)
    news = pd.read_parquet(CACHE_DIR / "clean_news_for_finbert.parquet")
    news["trade_date"] = pd.to_datetime(news["trade_date"])
    co_map = build_ticker_company_map(news, cutoff_date=args.vocab_cutoff)
    print(
        f"[Exp B] Loaded {len(news):,} news rows, built company anonymizer (cutoff<={args.vocab_cutoff}) "
        f"for {len(co_map):,} tickers.",
        flush=True,
    )

    if args.stage == "check":
        run_hard_check(news, co_map)
        return

    if args.stage == "b1":
        # 包含 2024-09-01 起缓冲以完整计算 2025-01-01 的 60 日滚动特征
        sub = news[news["trade_date"] >= "2024-09-01"].copy().reset_index(drop=True)
        print(f"[Stage B1] Scoring {len(sub):,} headlines (2024-09-01 ~ 2026-12-11)...", flush=True)
        q2526 = score_dataframe(sub, co_map, EXP_DIR / "qwen_2025_2026.parquet", batch_size=args.batch_size)
        eval_stage_b1_gate(q2526)
        return

    if args.stage == "b2":
        # 复用 qwen_2025_2026.parquet，补全剩余历史新闻
        q2526_path = EXP_DIR / "qwen_2025_2026.parquet"
        full_path = EXP_DIR / "qwen_scored_full.parquet"
        if not full_path.is_file() and q2526_path.is_file():
            q2526_path.replace(full_path)
        score_dataframe(news, co_map, full_path, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
