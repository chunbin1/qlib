#!/usr/bin/env python3
"""Daily CSI300 data updater & Qlib stock recommendation script.

Workflow:
1. Refresh current CSI300 constituent list & Chinese names via BaoStock.
2. Incrementally update historical daily bars (post-adjusted, adjustflag='1') via BaoStock,
   overwriting any previously Tencent-patched dates once BaoStock official bars arrive,
   and verifying overlap continuity (auto full re-fetch if historical factor shifted).
3. If target date (default: today) is a trading day whose official BaoStock bars are not
   yet published (e.g. 15:00-18:00 right after market close), seamlessly patch today's
   bars from Tencent real-time close quotes with exact post-adjustment continuity.
4. Rebuild Qlib bin data & extend active constituents' end_date in instruments/csi300.txt
   without altering historical dynamic intervals.
5. Run inference with the trained Transformer (20-factor 20-day sequence) and LightGBM
   (Alpha158) models, print actionable recommendations (Top-K, dual-model consensus,
   limit-up/liquidity flags, optional rebalance diff against current holdings), and save
   Markdown + CSV reports to outputs/daily_picks/.
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import pickle
import subprocess
import sys
import time
import urllib.request
import warnings
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore", category=FutureWarning)

import baostock as bs
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

TRANSFORMER_20_COLS = [
    "RESI5", "WVMA5", "RSQR5", "KLEN", "RSQR10", "CORR5", "CORD5", "CORR10",
    "ROC60", "RESI10", "VSTD5", "RSQR60", "CORR60", "WVMA60", "STD5",
    "RSQR20", "CORD60", "CORD10", "CORR20", "KLOW",
]


def bs_code_to_qlib(code: str) -> str:
    ex, num = code.split(".")
    return f"{ex.upper()}{num}"


def qlib_to_bs_code(qcode: str) -> str:
    return f"{qcode[:2].lower()}.{qcode[2:]}"


def qlib_to_tx_code(qcode: str) -> str:
    return qcode.lower()


def baostock_login_with_retry(
    max_attempts: int = 4,
    base_delay: float = 2.0,
    sleep_fn=None,
) -> None:
    """Log into BaoStock with exponential backoff on transient socket/login errors."""
    sleeper = sleep_fn or time.sleep
    last_err = ""
    for attempt in range(1, max(1, max_attempts) + 1):
        try:
            lg = bs.login()
            if lg.error_code == "0":
                return
            last_err = str(lg.error_msg or f"error_code={lg.error_code}")
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        try:
            bs.logout()
        except Exception:
            pass
        if attempt < max_attempts:
            delay = base_delay * (2 ** (attempt - 1))
            print(
                f"[警告] BaoStock 登录失败（第 {attempt}/{max_attempts} 次：{last_err}），{delay:.0f}s 后重试...",
                file=sys.stderr,
            )
            sleeper(delay)
    raise RuntimeError(f"BaoStock login failed after {max_attempts} attempts: {last_err}")


def _load_local_active_constituents(qlib_dir: Path) -> list[str]:
    """Read currently active CSI300 constituents from local instruments/csi300.txt."""
    inst_file = qlib_dir / "instruments" / "csi300.txt"
    if not inst_file.exists():
        return []
    intervals: list[tuple[str, str]] = []
    for line in inst_file.read_text(encoding="utf-8").strip().splitlines():
        parts = line.strip().split("\t")
        if len(parts) == 3:
            intervals.append((parts[0], parts[2]))
    if not intervals:
        return []
    max_end = max(end_dt for _, end_dt in intervals)
    return sorted({code for code, end_dt in intervals if end_dt >= max_end})


def _fetch_hs300_constituents_with_retry(
    max_attempts: int = 3,
    sleep_fn=None,
) -> tuple[list[str], dict[str, str]]:
    """Query current CSI300 constituents from BaoStock with retry on transient errors."""
    sleeper = sleep_fn or time.sleep
    last_err = ""
    for attempt in range(1, max(1, max_attempts) + 1):
        try:
            rs = bs.query_hs300_stocks()
            if rs.error_code == "0":
                qcodes: list[str] = []
                names: dict[str, str] = {}
                while rs.next():
                    row = rs.get_row_data()
                    qcode = bs_code_to_qlib(row[1])
                    qcodes.append(qcode)
                    names[qcode] = row[2]
                if qcodes:
                    return qcodes, names
                last_err = "empty constituent list"
            else:
                last_err = str(getattr(rs, "error_msg", "") or f"error_code={rs.error_code}")
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        if attempt < max_attempts:
            delay = 1.0 * attempt
            print(
                f"[警告] BaoStock 沪深300成分股查询失败（第 {attempt}/{max_attempts} 次：{last_err}），{delay:.0f}s 后重试...",
                file=sys.stderr,
            )
            sleeper(delay)
    raise RuntimeError(f"Failed to fetch current CSI300 constituent list from BaoStock: {last_err}")


def fetch_baostock_bars(
    code: str,
    start_date: str,
    end_date: str,
    adjustflag: str = "1",
    max_attempts: int = 3,
) -> pd.DataFrame:
    fields = "date,open,high,low,close,volume,amount"
    rows: list[list[str]] = []
    last_err = ""
    for attempt in range(1, max(1, max_attempts) + 1):
        try:
            rs = bs.query_history_k_data_plus(
                code,
                fields,
                start_date=start_date,
                end_date=end_date,
                frequency="d",
                adjustflag=adjustflag,
            )
            if rs.error_code == "0":
                batch_rows: list[list[str]] = []
                while rs.next():
                    batch_rows.append(rs.get_row_data())
                rows = batch_rows
                last_err = ""
                break
            last_err = str(getattr(rs, "error_msg", "") or f"error_code={rs.error_code}")
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        if attempt < max_attempts:
            time.sleep(0.5 * attempt)
    if last_err:
        print(
            f"[警告] BaoStock 拉取 {code} ({start_date}~{end_date}) 失败（已重试 {max_attempts} 次）：{last_err}",
            file=sys.stderr,
        )
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=fields.split(","))
    for col in ["open", "high", "low", "close", "volume", "amount"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["date", "open", "high", "low", "close", "volume"]).copy()
    df = df[df["volume"] > 0].copy()
    if df.empty:
        return df
    df["vwap"] = (df["amount"] / df["volume"]).where(df["volume"] > 0, df["close"])
    df["factor"] = 1.0
    return df[["date", "open", "high", "low", "close", "volume", "vwap", "factor"]]


def fetch_tencent_quotes(qcodes: list[str], batch_size: int = 60) -> dict[str, dict]:
    """Fetch latest daily snapshot from Tencent quote API in batches."""
    results: dict[str, dict] = {}
    for i in range(0, len(qcodes), batch_size):
        batch = qcodes[i : i + batch_size]
        query = ",".join(qlib_to_tx_code(c) for c in batch)
        url = f"https://qt.gtimg.cn/q={query}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw_text = resp.read().decode("gbk", errors="ignore")
        for line in raw_text.strip().splitlines():
            if '="' not in line:
                continue
            prefix, body = line.split('="', 1)
            tx_code = prefix.split("v_")[-1].strip()
            qcode = tx_code.upper()
            parts = body.rstrip('";').split("~")
            if len(parts) < 38:
                continue
            try:
                close = float(parts[3])
                pre_close = float(parts[4])
                open_p = float(parts[5])
                raw_vol = float(parts[6])
                high = float(parts[33])
                low = float(parts[34])
                ts = parts[30].strip()
                pva = parts[35].split("/")
                amount = float(pva[2]) if len(pva) >= 3 and pva[2] else float(parts[37]) * 10000.0
                pct_chg = float(parts[32]) if parts[32] else (
                    (close / pre_close - 1.0) * 100.0 if pre_close > 0 else 0.0
                )
            except (ValueError, IndexError):
                continue
            if len(ts) < 8:
                continue
            trade_date = f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}"
            if qcode == "SH000300":
                vol_shares = raw_vol * 100.0
            else:
                # STAR Market (688xxx) reports volume in shares; Main/ChiNext report in lots (100 shares).
                if raw_vol > 0 and close > 0 and amount > 0:
                    ratio = (amount / raw_vol) / close
                    vol_shares = raw_vol * 100.0 if ratio > 20.0 else raw_vol
                else:
                    vol_shares = raw_vol * 100.0
            results[qcode] = {
                "name": parts[1].strip(),
                "date": trade_date,
                "open": open_p,
                "high": high,
                "low": low,
                "close": close,
                "pre_close": pre_close,
                "volume": vol_shares,
                "amount": amount,
                "pct_chg": pct_chg,
                "timestamp": ts,
            }
    return results


def update_csi300_data(
    target_date: str,
    csv_dir: Path,
    qlib_dir: Path,
    repo_root: Path,
    start_history: str = "2015-01-01",
    allow_tencent_patch: bool = True,
) -> dict:
    """Incrementally update CSI300 CSVs via BaoStock (+ Tencent today patch if needed) and dump Qlib bin."""
    csv_dir.mkdir(parents=True, exist_ok=True)
    patch_meta_path = csv_dir / ".tencent_patched.json"
    patched_dates: list[str] = []
    if patch_meta_path.exists():
        try:
            patched_dates = json.loads(patch_meta_path.read_text(encoding="utf-8")).get("dates", [])
        except Exception:
            patched_dates = []
    patched_set = set(patched_dates)

    names_path = qlib_dir / "stock_names.json"
    stock_names: dict[str, str] = {}
    if names_path.exists():
        stock_names = json.loads(names_path.read_text(encoding="utf-8"))

    current_qcodes: list[str] = []
    bs_latest_index_date = ""
    full_refetch_count = 0
    inc_updated_count = 0
    baostock_available = True
    baostock_error = ""
    bs_logged_in = False

    # 仅在 BaoStock 登录与成分股/指数探测阶段允许降级到本地名单+腾讯行情；
    # 进入逐股增量更新阶段后若发生 CSV/磁盘等异常应直接暴露，避免半更新状态被误判成数据源降级。
    try:
        try:
            baostock_login_with_retry()
            bs_logged_in = True
            fetched_qcodes, fetched_names = _fetch_hs300_constituents_with_retry()
            current_qcodes = fetched_qcodes
            stock_names.update(fetched_names)

            probe_start = (dt.date.fromisoformat(target_date) - dt.timedelta(days=14)).isoformat()
            idx_df = fetch_baostock_bars("sh.000300", probe_start, target_date, adjustflag="3")
            if not idx_df.empty:
                bs_latest_index_date = str(idx_df["date"].iloc[-1])
        except Exception as exc:
            local_codes = _load_local_active_constituents(qlib_dir)
            idx_csv = csv_dir / "SH000300.csv"
            if not (allow_tencent_patch and local_codes and idx_csv.exists()):
                raise
            baostock_available = False
            baostock_error = str(exc)
            current_qcodes = local_codes
            idx_local = pd.read_csv(idx_csv)
            official_idx = idx_local[~idx_local["date"].isin(patched_set)]
            if not official_idx.empty:
                bs_latest_index_date = str(official_idx["date"].iloc[-1])
            elif not idx_local.empty:
                bs_latest_index_date = str(idx_local["date"].iloc[-1])
            print(
                f"[警告] BaoStock 不可用（{baostock_error}），未刷新官方成分股，回退本地沪深300成分股（{len(current_qcodes)}只）并通过腾讯行情补齐今日数据。",
                file=sys.stderr,
            )

        if baostock_available:
            codes_to_update = ["SH000300"] + sorted(set(current_qcodes))
            for qcode in tqdm(codes_to_update, desc="BaoStock 增量更新"):
                bcode = qlib_to_bs_code(qcode)
                adj = "3" if qcode == "SH000300" else "1"
                out_csv = csv_dir / f"{qcode}.csv"

                if not out_csv.exists() or out_csv.stat().st_size <= 100:
                    df_full = fetch_baostock_bars(bcode, start_history, target_date, adjustflag=adj)
                    if not df_full.empty:
                        df_full.to_csv(out_csv, index=False)
                        full_refetch_count += 1
                    continue

                existing = pd.read_csv(out_csv)
                if existing.empty:
                    df_full = fetch_baostock_bars(bcode, start_history, target_date, adjustflag=adj)
                    if not df_full.empty:
                        df_full.to_csv(out_csv, index=False)
                        full_refetch_count += 1
                    continue

                official_existing = existing[~existing["date"].isin(patched_set)].copy()
                if official_existing.empty:
                    df_full = fetch_baostock_bars(bcode, start_history, target_date, adjustflag=adj)
                    if not df_full.empty:
                        df_full.to_csv(out_csv, index=False)
                        full_refetch_count += 1
                    continue

                last_official_date = str(official_existing["date"].iloc[-1])
                if bs_latest_index_date and last_official_date >= bs_latest_index_date and len(official_existing) == len(existing):
                    continue

                new_df = fetch_baostock_bars(bcode, last_official_date, target_date, adjustflag=adj)
                if new_df.empty:
                    continue

                overlap = new_df[new_df["date"] == last_official_date]
                need_full = False
                if not overlap.empty:
                    old_close = float(official_existing["close"].iloc[-1])
                    new_close = float(overlap["close"].iloc[0])
                    if old_close > 0 and abs(new_close - old_close) / old_close > 1e-3:
                        need_full = True

                if need_full:
                    df_full = fetch_baostock_bars(bcode, start_history, target_date, adjustflag=adj)
                    if not df_full.empty:
                        df_full.to_csv(out_csv, index=False)
                        full_refetch_count += 1
                else:
                    merged = pd.concat([official_existing, new_df], ignore_index=True)
                    merged = merged.drop_duplicates(subset=["date"], keep="last").sort_values("date")
                    merged.to_csv(out_csv, index=False)
                    inc_updated_count += 1
    finally:
        if bs_logged_in:
            try:
                bs.logout()
            except Exception:
                pass

    remaining_patched: set[str] = set() if baostock_available else set(patched_set)
    tencent_patched_today = False
    tencent_patched_stocks = 0
    latest_quotes: dict[str, dict] = {}
    idx_q: dict | None = None

    if allow_tencent_patch:
        latest_quotes = fetch_tencent_quotes(["SH000300"] + sorted(set(current_qcodes)))
        idx_q = latest_quotes.get("SH000300")
        if idx_q and idx_q["date"] == target_date and bs_latest_index_date < target_date:
            idx_csv = csv_dir / "SH000300.csv"
            idx_hist = pd.read_csv(idx_csv)
            prev_idx_close = float(idx_hist[idx_hist["date"] < target_date]["close"].iloc[-1])
            if abs(prev_idx_close - idx_q["pre_close"]) / max(prev_idx_close, 1e-6) > 0.005:
                print(
                    f"[警告] 沪深300 上一官方收盘价 ({prev_idx_close:.2f}) 与腾讯昨收 ({idx_q['pre_close']:.2f}) "
                    f"偏差较大，说明中间可能缺失交易日，暂跳过腾讯当日补齐。",
                    file=sys.stderr,
                )
            else:
                for qcode in ["SH000300"] + sorted(set(current_qcodes)):
                    q = latest_quotes.get(qcode)
                    if not q or q["date"] != target_date:
                        continue
                    if q["volume"] <= 0 or q["close"] <= 0 or q["pre_close"] <= 0:
                        continue
                    out_csv = csv_dir / f"{qcode}.csv"
                    if not out_csv.exists():
                        continue
                    hist = pd.read_csv(out_csv)
                    prev_rows = hist[hist["date"] < target_date]
                    if prev_rows.empty:
                        continue
                    if qcode == "SH000300":
                        scale = 1.0
                    else:
                        prev_close_hfq = float(prev_rows["close"].iloc[-1])
                        scale = prev_close_hfq / q["pre_close"]
                    vwap = q["amount"] / q["volume"] if q["volume"] > 0 else q["close"]
                    new_row = pd.DataFrame(
                        [
                            {
                                "date": target_date,
                                "open": q["open"] * scale,
                                "high": q["high"] * scale,
                                "low": q["low"] * scale,
                                "close": q["close"] * scale,
                                "volume": q["volume"],
                                "vwap": vwap * scale,
                                "factor": 1.0,
                            }
                        ]
                    )
                    merged = pd.concat([prev_rows, new_row], ignore_index=True)
                    merged = merged.drop_duplicates(subset=["date"], keep="last").sort_values("date")
                    merged.to_csv(out_csv, index=False)
                    tencent_patched_stocks += 1
                if tencent_patched_stocks > 0:
                    tencent_patched_today = True
                    remaining_patched.add(target_date)

    if not baostock_available:
        idx_local_latest = str(pd.read_csv(csv_dir / "SH000300.csv")["date"].iloc[-1])
        if idx_local_latest < target_date and not tencent_patched_today:
            tx_date = idx_q.get("date") if isinstance(idx_q, dict) else None
            raise RuntimeError(
                f"BaoStock 不可用且腾讯行情未能补齐今日({target_date})数据"
                f"（腾讯指数日期={tx_date or '空'}，本地最新={idx_local_latest}）：{baostock_error}"
            )

    patch_meta_path.write_text(
        json.dumps({"dates": sorted(remaining_patched)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    dump_script = repo_root / "scripts" / "dump_bin.py"
    subprocess.run(
        [
            sys.executable,
            str(dump_script),
            "dump_all",
            "--data_path",
            str(csv_dir),
            "--qlib_dir",
            str(qlib_dir),
            "--freq",
            "day",
            "--date_field_name",
            "date",
            "--include_fields",
            "open,high,low,close,volume,vwap,factor",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )

    cal_lines = (qlib_dir / "calendars" / "day.txt").read_text(encoding="utf-8").strip().splitlines()
    latest_cal_date = cal_lines[-1].strip()

    inst_file = qlib_dir / "instruments" / "csi300.txt"
    active_set = set(current_qcodes)
    existing_intervals: list[tuple[str, str, str]] = []
    if inst_file.exists():
        for line in inst_file.read_text(encoding="utf-8").strip().splitlines():
            parts = line.strip().split("\t")
            if len(parts) == 3:
                existing_intervals.append((parts[0], parts[1], parts[2]))

    prev_max_end = max((e for _, _, e in existing_intervals), default="")
    seen_active: set[str] = set()
    updated_intervals: list[tuple[str, str, str]] = []
    for code, s_dt, e_dt in existing_intervals:
        if code in active_set and e_dt >= prev_max_end:
            updated_intervals.append((code, s_dt, latest_cal_date))
            seen_active.add(code)
        else:
            updated_intervals.append((code, s_dt, e_dt))

    for code in sorted(active_set - seen_active):
        csv_path = csv_dir / f"{code}.csv"
        if csv_path.exists():
            first_dt = str(pd.read_csv(csv_path, usecols=["date"])["date"].iloc[0])
            updated_intervals.append((code, max(first_dt, prev_max_end or latest_cal_date), latest_cal_date))

    with inst_file.open("w", encoding="utf-8") as f:
        for code, s_dt, e_dt in sorted(updated_intervals):
            f.write(f"{code}\t{s_dt}\t{e_dt}\n")

    names_path.write_text(json.dumps(stock_names, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "latest_date": latest_cal_date,
        "baostock_latest_date": bs_latest_index_date,
        "tencent_patched_today": tencent_patched_today,
        "tencent_patched_stocks": tencent_patched_stocks,
        "inc_updated_count": inc_updated_count,
        "full_refetch_count": full_refetch_count,
        "active_count": len(active_set),
        "latest_quotes": latest_quotes,
    }


class CPUUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if module == "torch.storage" and name == "_load_from_bytes":
            return lambda b: torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)
        return super().find_class(module, name)


def load_model_meta(models_dir: Path) -> dict:
    """Load model_meta.json (if present) for exact RobustZScoreNorm fit bounds and report metadata."""
    fallback = {
        "version": "static-2021",
        "trained_at": None,
        "data_latest_date": None,
        "train_start": "2015-01-01",
        "train_end": "2021-12-31",
        "valid_start": "2022-01-01",
        "valid_end": "2022-12-31",
        "fit_start_time": "2015-01-01",
        "fit_end_time": "2021-12-31",
        "device": "local",
        "is_fallback": True,
    }
    candidates = [
        models_dir / "model_meta.json",
        Path("~/.qlib/models/model_meta.json").expanduser(),
    ]
    for p in candidates:
        if p.exists():
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                merged = {**fallback, **raw, "is_fallback": False}
                merged["fit_start_time"] = str(merged.get("fit_start_time") or merged["train_start"])
                merged["fit_end_time"] = str(merged.get("fit_end_time") or merged["train_end"])
                return merged
            except Exception as exc:
                print(f"[警告] 读取 {p} 失败，回退默认静态拟合窗口：{exc}", file=sys.stderr)
    return fallback


def resolve_model_path(models_dir: Path, subdir: str) -> Path:
    candidates = [
        models_dir / subdir / "params.pkl",
        Path("~/.qlib/models").expanduser() / subdir / "params.pkl",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Model params.pkl not found in {[str(c) for c in candidates]}")


def load_transformer_model(path: Path):
    with path.open("rb") as f:
        model = CPUUnpickler(f).load()
    model.device = torch.device("cpu")
    model.model = model.model.to("cpu")
    model.n_jobs = 0
    return model


def load_lightgbm_model(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def run_models(
    qlib_dir: Path,
    eval_date: str,
    prev_date: str,
    models_root: Path,
    model_mode: str,
    model_meta: dict | None = None,
) -> dict[str, pd.Series]:
    import qlib
    from qlib.constant import REG_CN
    from qlib.utils import init_instance_by_config

    meta = model_meta if model_meta is not None else load_model_meta(models_root)
    fit_start_time = str(meta.get("fit_start_time") or "2015-01-01")
    fit_end_time = str(meta.get("fit_end_time") or "2021-12-31")
    handler_end_time = max(eval_date, fit_end_time)

    qlib.init(provider_uri=str(qlib_dir), region=REG_CN)
    preds: dict[str, pd.Series] = {}

    if model_mode in ("both", "transformer"):
        tr_path = resolve_model_path(models_root, "csi300_transformer")
        print(
            f"      Transformer 权重={tr_path} | 版本={meta.get('version')} | "
            f"RobustZScoreNorm 拟合区间={fit_start_time}~{fit_end_time}",
            file=sys.stderr,
        )
        tr_model = load_transformer_model(tr_path)
        tr_ds = init_instance_by_config(
            {
                "class": "TSDatasetH",
                "module_path": "qlib.data.dataset",
                "kwargs": {
                    "handler": {
                        "class": "Alpha158",
                        "module_path": "qlib.contrib.data.handler",
                        "kwargs": {
                            "start_time": fit_start_time,
                            "end_time": handler_end_time,
                            "fit_start_time": fit_start_time,
                            "fit_end_time": fit_end_time,
                            "instruments": "csi300",
                            "infer_processors": [
                                {
                                    "class": "FilterCol",
                                    "kwargs": {
                                        "fields_group": "feature",
                                        "col_list": TRANSFORMER_20_COLS,
                                    },
                                },
                                {
                                    "class": "RobustZScoreNorm",
                                    "kwargs": {"fields_group": "feature", "clip_outlier": True},
                                },
                                {
                                    "class": "Fillna",
                                    "kwargs": {"fields_group": "feature"},
                                },
                            ],
                            "learn_processors": [],
                            "label": ["Ref($close, -2) / Ref($close, -1) - 1"],
                        },
                    },
                    "segments": {"test": (prev_date, eval_date)},
                    "step_len": 20,
                },
            }
        )
        preds["transformer"] = tr_model.predict(tr_ds)

    if model_mode in ("both", "lightgbm"):
        lgb_path = resolve_model_path(models_root, "csi300_lightgbm")
        lgb_model = load_lightgbm_model(lgb_path)
        lookback_start = (dt.date.fromisoformat(eval_date) - dt.timedelta(days=180)).isoformat()
        lgb_ds = init_instance_by_config(
            {
                "class": "DatasetH",
                "module_path": "qlib.data.dataset",
                "kwargs": {
                    "handler": {
                        "class": "Alpha158",
                        "module_path": "qlib.contrib.data.handler",
                        "kwargs": {
                            "start_time": lookback_start,
                            "end_time": eval_date,
                            "fit_start_time": lookback_start,
                            "fit_end_time": eval_date,
                            "instruments": "csi300",
                        },
                    },
                    "segments": {"test": (prev_date, eval_date)},
                },
            }
        )
        preds["lightgbm"] = lgb_model.predict(lgb_ds, segment="test")

    return preds


def compute_market_stats(csv_dir: Path, qcodes: list[str], eval_date: str, latest_quotes: dict[str, dict]) -> dict[str, dict]:
    """Compute unadjusted price, 1-day return, 5-day return, and turnover (亿元) per stock."""
    stats: dict[str, dict] = {}
    for qcode in qcodes:
        csv_path = csv_dir / f"{qcode}.csv"
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        df = df[df["date"] <= eval_date]
        if df.empty:
            continue
        last = df.iloc[-1]
        if str(last["date"]) != eval_date:
            continue
        close_hfq = float(last["close"])
        ret_1d = (close_hfq / float(df.iloc[-2]["close"]) - 1.0) * 100.0 if len(df) >= 2 else np.nan
        ret_5d = (close_hfq / float(df.iloc[-6]["close"]) - 1.0) * 100.0 if len(df) >= 6 else np.nan
        vol = float(last["volume"])
        vwap = float(last["vwap"])
        amount_yi = (vol * vwap) / 1e8

        q = latest_quotes.get(qcode)
        if q and q.get("date") == eval_date and q.get("close", 0) > 0:
            raw_close = q["close"]
            amount_yi = q["amount"] / 1e8
        else:
            raw_close = close_hfq if qcode == "SH000300" else vwap

        limit_pct = 19.5 if (qcode.startswith("SH688") or qcode.startswith("SZ300") or qcode.startswith("SZ301")) else 9.5
        is_limit_up = bool(pd.notna(ret_1d) and ret_1d >= limit_pct)
        is_limit_down = bool(pd.notna(ret_1d) and ret_1d <= -limit_pct)

        stats[qcode] = {
            "price": raw_close,
            "ret_1d": ret_1d,
            "ret_5d": ret_5d,
            "amount_yi": amount_yi,
            "limit_flag": "涨停" if is_limit_up else ("跌停" if is_limit_down else ""),
        }
    return stats


def cs_zscore_series(s: pd.Series) -> pd.Series:
    std = s.std()
    if pd.isna(std) or std == 0:
        return s * 0.0
    return ((s - s.mean()) / std).clip(-3.0, 3.0)


def build_ranking_table(
    preds: dict[str, pd.Series],
    eval_date: str,
    prev_date: str,
    names: dict[str, str],
    mkt_stats: dict[str, dict],
    blend: str = "zscore70",
) -> tuple[pd.DataFrame, set[str], str, str]:
    rows: dict[str, dict] = {}
    has_both = "transformer" in preds and "lightgbm" in preds

    def _compute_day_scores(dt_str: str) -> pd.DataFrame:
        recs: dict[str, dict] = {}
        for model_name, pred_s in preds.items():
            if dt_str not in pred_s.index.get_level_values(0):
                continue
            day_s = pred_s.loc[dt_str].squeeze().dropna()
            z_s = cs_zscore_series(day_s)
            r_s = day_s.rank(pct=True)
            sorted_codes = day_s.sort_values(ascending=False).index.tolist()
            for rank, code in enumerate(sorted_codes, start=1):
                rec = recs.setdefault(code, {"code": code, "name": names.get(code, "")})
                rec[f"{model_name}_score"] = float(day_s.loc[code])
                rec[f"{model_name}_z"] = float(z_s.loc[code])
                rec[f"{model_name}_pct"] = float(r_s.loc[code])
                rec[f"{model_name}_rank"] = rank
        out = pd.DataFrame(recs.values())
        if out.empty:
            return out
        if has_both and "transformer_z" in out.columns and "lightgbm_z" in out.columns:
            out["zscore70_score"] = 0.7 * out["transformer_z"] + 0.3 * out["lightgbm_z"]
            out["zscore50_score"] = 0.5 * out["transformer_z"] + 0.5 * out["lightgbm_z"]
            out["rank50_score"] = 0.5 * out["transformer_pct"] + 0.5 * out["lightgbm_pct"]
            out["rank70_score"] = 0.7 * out["transformer_pct"] + 0.3 * out["lightgbm_pct"]
            for k in ("zscore70", "zscore50", "rank50", "rank70"):
                out[f"{k}_rank"] = out[f"{k}_score"].rank(ascending=False, method="first").astype(int)
            out["avg_rank"] = (out["transformer_rank"] + out["lightgbm_rank"]) / 2.0
            out["consensus"] = (out["transformer_rank"] <= 50) & (out["lightgbm_rank"] <= 50)
        return out

    df = _compute_day_scores(eval_date)
    prev_df = _compute_day_scores(prev_date)

    if has_both and blend in ("zscore70", "zscore50", "rank50", "rank70"):
        primary_col = f"{blend}_rank"
        primary_score_col = f"{blend}_score"
    elif has_both and blend == "v3_v1_open50":
        primary_col = "zscore70_rank"
        primary_score_col = "zscore70_score"
    elif "transformer_rank" in df.columns and blend != "lightgbm":
        primary_col = "transformer_rank"
        primary_score_col = "transformer_score"
    else:
        primary_col = "lightgbm_rank"
        primary_score_col = "lightgbm_score"

    if "consensus" not in df.columns:
        df["consensus"] = False
    if "avg_rank" not in df.columns:
        df["avg_rank"] = df[primary_col].astype(float)

    df = df.sort_values([primary_col, "avg_rank"]).reset_index(drop=True)
    prev_top50: set[str] = set()
    if not prev_df.empty and primary_col in prev_df.columns:
        prev_top50 = set(prev_df.sort_values(primary_col).head(50)["code"].tolist())

    df["price"] = df["code"].map(lambda c: mkt_stats.get(c, {}).get("price", np.nan))
    df["ret_1d"] = df["code"].map(lambda c: mkt_stats.get(c, {}).get("ret_1d", np.nan))
    df["ret_5d"] = df["code"].map(lambda c: mkt_stats.get(c, {}).get("ret_5d", np.nan))
    df["amount_yi"] = df["code"].map(lambda c: mkt_stats.get(c, {}).get("amount_yi", np.nan))
    df["limit_flag"] = df["code"].map(lambda c: mkt_stats.get(c, {}).get("limit_flag", ""))
    df["in_prev_top50"] = df["code"].isin(prev_top50)
    return df, prev_top50, primary_col, primary_score_col


def load_holdings(explicit_path: str | None, picker_dir: Path) -> list[str]:
    candidates = []
    if explicit_path:
        candidates.append(Path(explicit_path).expanduser())
    else:
        candidates.extend([picker_dir / "holdings.txt", Path("~/.qlib/holdings.txt").expanduser()])
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        return []
    codes = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        token = raw.strip().split()[0] if raw.strip() else ""
        if not token or token.startswith("#"):
            continue
        token = token.upper().replace(".", "")
        if len(token) == 6 and token.isdigit():
            token = ("SH" if token.startswith(("6", "9")) else "SZ") + token
        codes.append(token)
    return list(dict.fromkeys(codes))


def compute_topk_dropout_orders(
    df: pd.DataFrame,
    holdings: list[str],
    topk: int = 50,
    n_drop: int = 5,
    rank_col: str = "transformer_rank",
) -> tuple[list[str], list[str]]:
    """Mirror Qlib TopkDropoutStrategy(topk, n_drop) sell/buy suggestions given current holdings.

    Never sells a held stock that ranks higher than every available unheld buy candidate.
    """
    ordered = df.sort_values(rank_col)["code"].tolist()
    rank_map = {c: i for i, c in enumerate(ordered, start=1)}
    held_set = set(holdings)
    held_valid = sorted([c for c in holdings if c in rank_map], key=lambda c: rank_map[c])
    held_delisted = [c for c in holdings if c not in rank_map]
    unheld = [c for c in ordered if c not in held_set]

    # 1. Delisted / removed from universe always sold first
    sells = list(held_delisted)

    # 2. If valid holdings exceed topk, trim worst-ranked excess first
    if len(held_valid) > topk:
        excess = len(held_valid) - topk
        sells.extend(list(reversed(held_valid))[:excess])
        held_pool = held_valid[:topk]
    else:
        held_pool = list(held_valid)

    # 3. Swap remaining valid holdings only against better-ranked unheld candidates, capped by n_drop
    remaining_swap_cap = max(0, n_drop - len(sells))
    if remaining_swap_cap > 0 and held_pool and unheld:
        n_cand = max(0, remaining_swap_cap + topk - len(held_pool))
        today_cands = unheld[:n_cand]
        comb = sorted([*held_pool, *today_cands], key=lambda c: rank_map[c])
        drop_n = min(remaining_swap_cap, max(0, len(comb) - topk))
        if drop_n > 0:
            drop_zone = set(comb[-drop_n:])
            sells.extend(c for c in reversed(held_pool) if c in drop_zone)

    remaining_count = max(0, len(holdings) - len(sells))
    buy_slots = max(0, topk - remaining_count)
    buys = unheld[:buy_slots]
    return sells, buys


BLEND_LABELS = {
    "zscore70_rank": "双模型综合评分 ZScore 70/30（70% Transformer + 30% LightGBM）",
    "zscore50_rank": "双模型综合评分 ZScore 50/50（等权截面标准化）",
    "rank50_rank": "双模型综合评分 Rank 50/50（等权排名百分位）",
    "rank70_rank": "双模型综合评分 Rank 70/30（70% Transformer + 30% LightGBM）",
    "transformer_rank": "Transformer 单模型（20因子×20日序列）",
    "lightgbm_rank": "LightGBM 单模型（Alpha158 全量158因子）",
    "v3_v1_open50_rank": "V3+V1 Open 50/50（进攻稳健主力 · 次日开盘）",
}


def format_markdown_report(
    eval_date: str,
    fetch_info: dict,
    df: pd.DataFrame,
    idx_stat: dict,
    topk: int,
    n_drop: int,
    holdings: list[str],
    primary_col: str,
    primary_score_col: str,
    model_meta: dict | None = None,
) -> str:
    lines: list[str] = []
    if fetch_info.get("skipped"):
        data_src = f"本地现有数据至 `{eval_date}`（本次跳过拉取）"
    elif fetch_info.get("tencent_patched_today"):
        data_src = (
            f"BaoStock 官方至 `{fetch_info['baostock_latest_date']}` + 腾讯盘后收盘价补齐 `{eval_date}`"
            f"（{fetch_info['tencent_patched_stocks']} 只，已严格后复权对齐）"
        )
    else:
        data_src = f"BaoStock 官方日线至 `{eval_date}`"

    primary_label = BLEND_LABELS.get(primary_col, primary_col)
    has_both = "transformer_rank" in df.columns and "lightgbm_rank" in df.columns

    lines.append(f"# A股沪深300 Qlib 每日选股推荐（{eval_date}）\n")
    lines.append(f"- **信号基准日**：`{eval_date}`（适用于下一交易日尾盘参考）")
    lines.append(f"- **数据口径**：{data_src}")
    if model_meta:
        lines.append(
            f"- **模型版本**：`{model_meta.get('version', 'static-2021')}`"
            f"（训练区间 `{model_meta.get('train_start', '2015-01-01')} ~ {model_meta.get('train_end', '2021-12-31')}`"
            f" · 验证区间 `{model_meta.get('valid_start', '2022-01-01')} ~ {model_meta.get('valid_end', '2022-12-31')}`"
            f" · 设备 `{model_meta.get('device', 'local')}`）"
        )
    if idx_stat:
        lines.append(
            f"- **沪深300（SH000300）**：收盘 `{idx_stat['price']:.2f}` | 今日 `{idx_stat['ret_1d']:+.2f}%` | 近5日 `{idx_stat['ret_5d']:+.2f}%` | 成交额 `{idx_stat['amount_yi']:.1f}` 亿元"
        )
    lines.append(f"- **主排序策略**：**{primary_label}**")
    lines.append(
        "- **历史回测参考**（动态无偏差沪深300，万一免五费率，`topk=50, n_drop=5`）："
        "`ZScore 70/30` 在 2023–2026 扣费年化超额 `+10.46%`（IR `1.20`，最大回撤 `-16.45%`），"
        "在 2020–2022 熊市年化超额 `+9.95%`（IR `1.33`）；`Rank 50/50` 在 Top20 集中持仓 2023–2026 年化超额 `+13.71%`（IR `1.11`）。\n"
    )

    show_n = min(topk, 25)
    lines.append(f"## 一、主榜 Top {show_n} 推荐清单（按 {primary_label}）\n")
    if has_both:
        lines.append("| 综合排 | 代码 | 名称 | 收盘价 | 今日涨跌 | 近5日 | 成交额(亿) | 综合分 | TR排 | LGB排 | Rank50排 | 状态 |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    else:
        lines.append("| 排名 | 代码 | 名称 | 收盘价 | 今日涨跌 | 近5日 | 成交额(亿) | 模型分 | 状态 |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---|")

    for r in df.head(show_n).itertuples():
        tags = []
        if getattr(r, "consensus", False):
            tags.append("双模型共振")
        if r.limit_flag:
            tags.append(f"⚠️{r.limit_flag}")
        if not r.in_prev_top50:
            tags.append("新晋Top50")
        tag_str = " / ".join(tags) if tags else "延续Top50"
        rank = int(getattr(r, primary_col))
        score = float(getattr(r, primary_score_col))
        if has_both:
            r50 = int(getattr(r, "rank50_rank", rank))
            lines.append(
                f"| {rank} | `{r.code}` | {r.name} | {r.price:.2f} | {r.ret_1d:+.2f}% | "
                f"{r.ret_5d:+.2f}% | {r.amount_yi:.1f} | {score:+.3f} | #{int(r.transformer_rank)} | "
                f"#{int(r.lightgbm_rank)} | #{r50} | {tag_str} |"
            )
        else:
            lines.append(
                f"| {rank} | `{r.code}` | {r.name} | {r.price:.2f} | {r.ret_1d:+.2f}% | "
                f"{r.ret_5d:+.2f}% | {r.amount_yi:.1f} | {score:+.4f} | {tag_str} |"
            )
    lines.append("")

    if has_both and "consensus" in df.columns and df["consensus"].any():
        cons = df[df["consensus"]].sort_values("rank50_rank")
        lines.append(f"## 二、双模型共振精选（同时进入 Transformer 与 LightGBM Top 50，共 {len(cons)} 只）\n")
        lines.append("| Rank50序 | 代码 | 名称 | 收盘价 | 今日涨跌 | 近5日 | 成交额(亿) | Transformer排/分 | LightGBM排/分 | 备注 |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---|---|---|")
        for r in cons.head(20).itertuples():
            note = []
            if r.limit_flag:
                note.append(f"⚠️{r.limit_flag}")
            if not r.in_prev_top50:
                note.append("新晋")
            lines.append(
                f"| #{int(r.rank50_rank)} | `{r.code}` | {r.name} | {r.price:.2f} | {r.ret_1d:+.2f}% | {r.ret_5d:+.2f}% | "
                f"{r.amount_yi:.1f} | #{int(r.transformer_rank)} ({r.transformer_score:+.4f}) | "
                f"#{int(r.lightgbm_rank)} ({r.lightgbm_score:+.4f}) | {' '.join(note) or '-'} |"
            )
        lines.append("")

    if has_both:
        lgb_top = df.sort_values("lightgbm_rank").head(10)
        lines.append("## 三、LightGBM（Alpha158 全量158因子）Top 10 独立参考\n")
        lines.append("| 排名 | 代码 | 名称 | 收盘价 | 今日涨跌 | 近5日 | LightGBM分 | Transformer排 | 状态 |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---|")
        for r in lgb_top.itertuples():
            tags = []
            if r.consensus:
                tags.append("双模型共振")
            if r.limit_flag:
                tags.append(f"⚠️{r.limit_flag}")
            lines.append(
                f"| {int(r.lightgbm_rank)} | `{r.code}` | {r.name} | {r.price:.2f} | {r.ret_1d:+.2f}% | "
                f"{r.ret_5d:+.2f}% | {r.lightgbm_score:+.4f} | #{int(r.transformer_rank)} | {' / '.join(tags) or '-'} |"
            )
        lines.append("")

    curr_top50 = set(df.head(topk)["code"].tolist())
    newly_entered = df[df["code"].isin(curr_top50) & (~df["in_prev_top50"])]
    if not newly_entered.empty:
        lines.append(f"## 四、相比上一交易日新晋 Top {topk} 标的（共 {len(newly_entered)} 只）\n")
        items = [f"`{r.code}` {r.name} (#{int(getattr(r, primary_col))}, 今日{r.ret_1d:+.2f}%)" for r in newly_entered.head(15).itertuples()]
        lines.append("、".join(items) + "\n")

    if holdings:
        sells, buys = compute_topk_dropout_orders(df, holdings, topk=topk, n_drop=n_drop, rank_col=primary_col)
        name_map = dict(zip(df["code"], df["name"]))
        lines.append(f"## 五、基于当前持仓的 TopkDropout(topk={topk}, n_drop={n_drop}) 调仓建议\n")
        lines.append(f"- 当前持仓数：`{len(holdings)}` 只")
        lines.append("- **建议卖出**：" + ("、".join(f"`{c}` {name_map.get(c, '')}" for c in sells) if sells else "无"))
        lines.append("- **建议买入**：" + ("、".join(f"`{c}` {name_map.get(c, '')}" for c in buys) if buys else "无"))
        lines.append("")

    lines.append("> 风险提示：模型基于历史量价因子（Alpha158 / 精选20因子）生成日频截面打分，回测超额对应分散持仓（`topk=50, n_drop=5` 或双模型 `topk=20, n_drop=2`）；单票/极度集中持仓波动显著放大，涨停股注意次日成交可行性。")
    return "\n".join(lines)


def main() -> None:
    picker_dir = Path(__file__).resolve().parent
    repo_root = picker_dir.parent

    parser = argparse.ArgumentParser(description="每日更新沪深300数据并运行 Qlib A股选股策略")
    parser.add_argument("--date", default=dt.date.today().isoformat(), help="目标日期 YYYY-MM-DD（默认今天）")
    parser.add_argument("--skip-fetch", action="store_true", help="跳过拉取数据，直接用本地最新数据推理")
    parser.add_argument("--no-tencent-patch", action="store_true", help="禁用腾讯盘后当日补齐（仅用 BaoStock 官方数据）")
    parser.add_argument("--model", choices=["both", "transformer", "lightgbm"], default="both", help="运行的模型（默认 both）")
    parser.add_argument(
        "--blend",
        choices=["zscore70", "rank50", "zscore50", "rank70", "transformer", "lightgbm", "v3_v1_open50"],
        default="zscore70",
        help="主排序综合评分方式（默认 zscore70；Top20 进攻稳健主力推荐 v3_v1_open50）",
    )
    parser.add_argument("--topk", type=int, default=50, help="组合持股数（默认 50，与动态池最优回测口径一致）")
    parser.add_argument("--n-drop", type=int, default=5, help="单日最大换股数（默认 5）")
    parser.add_argument("--holdings", default=None, help="可选：当前持仓文件路径（默认读 daily_picker/holdings.txt）")
    parser.add_argument("--csv-dir", default="~/.qlib/stock_data/baostock_csi300")
    parser.add_argument("--qlib-dir", default="~/.qlib/qlib_data/cn_data_csi300")
    parser.add_argument("--models-dir", default=str(picker_dir / "models"))
    parser.add_argument("--out-dir", default="outputs/daily_picks")
    args = parser.parse_args()

    csv_dir = Path(args.csv_dir).expanduser()
    qlib_dir = Path(args.qlib_dir).expanduser()
    models_dir = Path(args.models_dir).expanduser()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = repo_root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    fetch_info: dict = {
        "skipped": args.skip_fetch,
        "latest_date": "",
        "baostock_latest_date": "",
        "tencent_patched_today": False,
        "tencent_patched_stocks": 0,
        "latest_quotes": {},
    }

    if not args.skip_fetch:
        print(f"[1/3] 正在更新沪深300数据至 {args.date} ...", file=sys.stderr)
        fetch_info = update_csi300_data(
            target_date=args.date,
            csv_dir=csv_dir,
            qlib_dir=qlib_dir,
            repo_root=repo_root,
            allow_tencent_patch=not args.no_tencent_patch,
        )
        print(
            f"[1/3] 数据更新完成：最新交易日={fetch_info['latest_date']} "
            f"(BaoStock最新={fetch_info['baostock_latest_date']}, "
            f"腾讯补齐今日={fetch_info['tencent_patched_today']} [{fetch_info['tencent_patched_stocks']}只])",
            file=sys.stderr,
        )
    else:
        print("[1/3] 已跳过数据拉取，使用本地现有数据。", file=sys.stderr)

    cal_lines = (qlib_dir / "calendars" / "day.txt").read_text(encoding="utf-8").strip().splitlines()
    cal_dates = [d.strip() for d in cal_lines if d.strip() <= args.date]
    if len(cal_dates) < 2:
        raise RuntimeError(f"交易日历数据不足，无法推理：{qlib_dir / 'calendars' / 'day.txt'}")
    eval_date = cal_dates[-1]
    prev_date = cal_dates[-2]

    model_meta = load_model_meta(models_dir)
    print(f"[2/3] 正在运行 Qlib 模型推理（{args.model}，信号日={eval_date}，模型={model_meta.get('version')}）...", file=sys.stderr)
    preds = run_models(
        qlib_dir=qlib_dir,
        eval_date=eval_date,
        prev_date=prev_date,
        models_root=models_dir,
        model_mode=args.model,
        model_meta=model_meta,
    )

    names = json.loads((qlib_dir / "stock_names.json").read_text(encoding="utf-8"))
    all_pred_codes = sorted({c for s in preds.values() for c in s.loc[eval_date].index.tolist()})
    mkt_stats = compute_market_stats(csv_dir, ["SH000300"] + all_pred_codes, eval_date, fetch_info.get("latest_quotes", {}))
    idx_stat = mkt_stats.get("SH000300", {})

    df, _, primary_col, primary_score_col = build_ranking_table(
        preds, eval_date, prev_date, names, mkt_stats, blend=args.blend
    )
    holdings = load_holdings(args.holdings, picker_dir)

    md_path = out_dir / f"picks_{eval_date}.md"
    csv_path = out_dir / f"picks_{eval_date}.csv"
    tmp_csv = csv_path.with_name(f".{csv_path.name}.tmp.{os.getpid()}")
    df.to_csv(tmp_csv, index=False, encoding="utf-8-sig")
    os.replace(tmp_csv, csv_path)

    # Refresh V3+V1 Open50/50 live signals & enrich picks CSV when V3 live-fold models are installed
    v3_models_dir = Path(os.environ.get("CSI300_V3_MODELS_DIR", "~/.qlib/csi300_v2_models")).expanduser()
    v3_cache_dir = Path(os.environ.get("CSI300_V3_CACHE_DIR", "~/.qlib/csi300_v2_cache")).expanduser()
    v3_script = repo_root / "csi300_v2" / "export_v3_live.py"
    _out_str = str(out_dir.resolve())
    _is_tmp_out = _out_str.startswith(("/tmp/", "/private/tmp/", "/var/folders/"))
    _require_v3 = args.blend == "v3_v1_open50"

    if _require_v3 or (not _is_tmp_out and (v3_models_dir / "v3_live_meta.json").is_file() and v3_script.is_file()):
        if _require_v3 and not ((v3_models_dir / "v3_live_meta.json").is_file() and v3_script.is_file()):
            raise RuntimeError(
                f"--blend v3_v1_open50 需要已安装的 V3 实盘模型与导出脚本，但缺失: "
                f"meta={v3_models_dir / 'v3_live_meta.json'}, script={v3_script}"
            )
        try:
            sys.path.insert(0, str(repo_root / "csi300_v2"))
            import export_v3_live as ev3

            v3_res = ev3.run_export(
                qlib_data_dir=qlib_dir,
                cache_dir=v3_cache_dir,
                models_dir=v3_models_dir,
                rolling_dir=Path("~/.qlib/models/rolling_2020_2026").expanduser(),
                small_cap_panels_dir=Path("~/.qlib/qlib_data/cn_data_full/small_cap_cache/panels").expanduser(),
                picks_dir=out_dir,
                end_date=eval_date,
                enrich_picks=True,
            )
            print(
                f"[V3] 已同步 V3+V1 Open50/50 实时信号至 {v3_res['date_max']} "
                f"（耗时 {v3_res['elapsed_sec']}s，已补齐 {len(v3_res['enriched_picks_dates'])} 日 CSV）",
                file=sys.stderr,
            )
        except Exception as exc:
            if _require_v3:
                raise RuntimeError(f"--blend v3_v1_open50 实时信号同步失败，禁止静默降级为 V1：{exc}") from exc
            print(f"[警告] V3+V1 Open50/50 实时信号同步失败（不影响 V1 推荐）：{exc}", file=sys.stderr)

    if _require_v3:
        enriched_df = pd.read_csv(csv_path, encoding="utf-8-sig")
        if (
            "v3_v1_open50_rank" not in enriched_df.columns
            or "v3_v1_open50_score" not in enriched_df.columns
            or enriched_df["v3_v1_open50_rank"].notna().sum() == 0
        ):
            raise RuntimeError(
                f"--blend v3_v1_open50 导出后 {csv_path.name} 仍缺少有效 v3_v1_open50_rank/score，禁止静默降级！"
            )
        df = enriched_df.sort_values(["v3_v1_open50_rank", "avg_rank"]).reset_index(drop=True)
        primary_col = "v3_v1_open50_rank"
        primary_score_col = "v3_v1_open50_score"

    report_md = format_markdown_report(
        eval_date=eval_date,
        fetch_info=fetch_info,
        df=df,
        idx_stat=idx_stat,
        topk=args.topk,
        n_drop=args.n_drop,
        holdings=holdings,
        primary_col=primary_col,
        primary_score_col=primary_score_col,
        model_meta=model_meta,
    )
    tmp_md = md_path.with_name(f".{md_path.name}.tmp.{os.getpid()}")
    tmp_md.write_text(report_md, encoding="utf-8")
    os.replace(tmp_md, md_path)

    print(f"[3/3] 已生成报告：\n  - {md_path}\n  - {csv_path}\n", file=sys.stderr)
    print(report_md)


if __name__ == "__main__":
    main()
