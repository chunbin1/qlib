"""On-demand strictly-causal cross-sectional live scorer for any US ticker (`us_supercore` + `us_apex`).

Safety & Architecture Guarantees:
1. 100% Read-Only on Production Caches:
   - NEVER mutates `~/.qlib/us_supercore_cache/`, `~/.qlib/us_apex_cache/`, or any model/hub directory.
   - Appends the target out-of-pool ticker in memory onto the requested date(s)' 514-stock cross-section
     (`514 + 1 = 515` stocks), running the exact `SuperCore 100` (`z_rule_35` + `z_tree_mh_35` + `z_mg20_ap_30`
     + `pit_quality_veto`) and `US Apex` (`zero_ml_rule_z` + `trees_mono_z` + `pred_master_gate_z`) pipelines.
2. Strict Point-in-Time (PIT) & Zero-Lookahead:
   - Causal split adjustment uses only splits with `date <= eff_date`, normalized so `eff_date` price
     equals actual market dollar close while preserving 100% exact historical return ratios.
   - AlphaPilot Form 4 insider (`filing_date + 1td`), earnings SUE (`date + 1td`), trade-size (`D-1`),
     CBOE options IV (`D-1`), and Treasury/Macro (`D-1`) strictly match `us_supercore.daily_refresh`.
3. Resilient 2-Tier Daily Bar Loader:
   - Tier 1 (Local AlphaPilot 14,300+ US symbol shard): PyArrow predicate pushdown on `kline_1d_us/*.parquet`.
   - Tier 2 (Optional live HTTP fallback): Yahoo Finance v8 chart JSON / Stooq CSV strictly truncated to `<= eff_date`.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence
from urllib.request import Request, urlopen

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

_QLIB_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_QLIB_REPO_ROOT) not in sys.path:
    sys.path.append(str(_QLIB_REPO_ROOT))

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from catboost import CatBoostRegressor

from us_apex.daily_refresh import _build_opt_iv_features_for_refresh
from us_data_hub.v1.alphapilot_us import (
    FG_SUE_COLS,
    apply_causal_split_adjustment,
    build_earnings_sue_features,
    build_insider_features,
    build_one_sided_quality_veto,
    build_tradesize_features_from_wide,
)
from us_data_hub.v1.hub import LEGACY_SUPERCORE_CACHE
from us_supercore.daily_refresh import (
    DEFAULT_STAGE3_ORTH_PATH,
    DEFAULT_SUPERCORE_CACHE_DIR,
    DEFAULT_SUPERCORE_MODELS_DIR,
    LEGACY_APEX_CACHE,
    MASTERFactorGateNet,
    SuperCoreRefreshError,
    ZERO_ML_RULE_COLS,
    _compose_fundamental_signals_df,
    _compose_overnight_signals_df,
    _compute_mkt_z_matrix,
    _cs_z_series_by_date,
    _infer_fundamental_models_on_dates,
    _infer_overnight_models_on_dates,
    _norm_iso,
    verify_pt_checkpoint_finite,
)
from us_supercore.fundamental_demand import (
    DEMAND_CYCLE_LABELS,
    PIT_DEMAND_RAW_COLS,
    SC_RESONANCE_COLS,
    build_single_ticker_pit_demand,
    compute_supply_chain_resonance,
    describe_blowoff_and_demand,
)
from us_supercore.supply_chain_graph import (
    ECOSYSTEM_DEFS,
    load_supply_chain_map,
    resolve_symbol_ecosystem,
)
from us_supercore.dynamic_cluster_engine import attach_ticker_to_dynamic_cluster_on_date

DEFAULT_APEX_MODELS_DIR = Path(
    os.environ.get("CBQ_US_APEX_MODELS_DIR", str(Path.home() / ".qlib" / "us_apex_models"))
).expanduser()

SYMBOL_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")
MIN_REQUIRED_BARS = 25

BASE_PANEL_COLS: tuple[str, ...] = (
    "date",
    "symbol",
    "close",
    "beta_spy_60",
    "vol_20d",
    "log_dv_20d",
    "idio_mom_120d",
    "fip_cont_60d",
    "fip_cont_120d",
    "mom_252_21",
    "sharpe_mom_120d",
    "high_252_ratio",
    "m5_late_early_diff_20d_fill",
    "anal_fb_60d",
    "fb_sent_20d",
    "fb_sent_accel",
    "earn_pead_score",
    "earn_fb_decay",
    "m5_amihud_20d_fill",
    "ivol_60d",
    "max_ret_20d",
)


class SingleTickerScoreError(RuntimeError):
    """Fail-closed error during on-demand single-ticker feature build or model inference."""


def normalize_us_symbol(raw: str) -> str:
    sym = str(raw or "").strip().upper()
    if not SYMBOL_RE.match(sym):
        raise ValueError(f"无效美股代码格式：{raw!r}（仅允许 1-10 位字母/数字/点/横杠）")
    return sym


def _symbol_variants(sym: str) -> list[str]:
    out = [sym]
    if "." in sym:
        out.append(sym.replace(".", "-"))
    if "-" in sym:
        out.append(sym.replace("-", "."))
    return list(dict.fromkeys(out))


def _safe_float(val: Any, digits: int | None = 4) -> float | None:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, digits) if digits is not None else f


def _read_parquet_date_window(
    path: Path,
    min_ts: pd.Timestamp,
    max_ts: pd.Timestamp,
    *,
    columns: Sequence[str] | None = None,
    date_col: str = "date",
) -> pd.DataFrame:
    """Fast PyArrow date-window read handling string, date32, or timestamp date columns."""
    schema = pq.read_schema(path)
    avail = set(schema.names)
    read_cols = [c for c in columns if c in avail] if columns is not None else None
    if read_cols is not None and date_col not in read_cols and date_col in avail:
        read_cols = [date_col, *read_cols]
    date_type = schema.field(date_col).type
    val_type = date_type.value_type if pa.types.is_dictionary(date_type) else date_type
    min_iso = min_ts.strftime("%Y-%m-%d")
    max_iso = max_ts.strftime("%Y-%m-%d")
    max_ts_end = max_ts + pd.Timedelta(hours=23, minutes=59, seconds=59)
    try:
        if pa.types.is_string(val_type) or pa.types.is_large_string(val_type):
            tbl = pq.read_table(
                path,
                columns=read_cols,
                filters=[(date_col, ">=", min_iso), (date_col, "<=", max_iso + "T23:59:59")],
            )
        elif pa.types.is_date(val_type):
            tbl = pq.read_table(
                path,
                columns=read_cols,
                filters=[(date_col, ">=", min_ts.date()), (date_col, "<=", max_ts.date())],
            )
        elif pa.types.is_timestamp(val_type) and val_type.tz:
            tbl = pq.read_table(
                path,
                columns=read_cols,
                filters=[
                    (date_col, ">=", min_ts.tz_localize(val_type.tz)),
                    (date_col, "<=", max_ts_end.tz_localize(val_type.tz)),
                ],
            )
        else:
            tbl = pq.read_table(
                path,
                columns=read_cols,
                filters=[(date_col, ">=", min_ts), (date_col, "<=", max_ts_end)],
            )
        df = tbl.to_pandas()
    except Exception as exc:
        print(f"[score_single_ticker][WARN] pyarrow filter read fallback on {path.name}: {exc}", file=sys.stderr)
        df = pd.read_parquet(path, columns=read_cols)
    ts_s = pd.to_datetime(df[date_col], errors="coerce")
    if getattr(ts_s.dt, "tz", None) is not None:
        ts_s = ts_s.dt.tz_localize(None)
    df[date_col] = ts_s.dt.normalize()
    return df[(df[date_col] >= min_ts) & (df[date_col] <= max_ts)].reset_index(drop=True)


def _lookup_profiles_batch(raw_dir: Path, symbols: Sequence[str]) -> dict[str, str]:
    """Read-only batch companyName lookup for supply-chain node labels."""
    prof_p = raw_dir / "profile_us.parquet"
    if not prof_p.is_file() or not symbols:
        return {}
    syms = sorted({str(s).strip().upper() for s in symbols if s})
    if not syms:
        return {}
    try:
        df = pq.read_table(
            prof_p,
            columns=["symbol", "companyName"],
            filters=[("symbol", "in", syms)],
        ).to_pandas()
        if df.empty:
            return {}
        return {
            str(r.symbol).strip().upper(): str(r.companyName or "").strip()
            for r in df.itertuples(index=False)
        }
    except Exception as exc:
        print(f"[score_single_ticker][WARN] failed to load company name map: {exc}", file=sys.stderr)
        return {}


def _build_live_fundamental_block(
    *,
    sym: str,
    profile: dict[str, Any],
    eff_ts: pd.Timestamp,
    eff_iso: str,
    valid_target_ts: Sequence[pd.Timestamp],
    infer_panel: pd.DataFrame,
    sc_signals: pd.DataFrame,
    mkt_all: pd.DataFrame,
    cache_dir: Path,
    models_dir: Path,
    raw_dir: Path,
    allow_network: bool,
    ticker_close_series: pd.Series | None = None,
    wide_close_path: Path | None = None,
) -> dict[str, Any]:
    """Build strictly causal read-only `"fundamental"` payload for `sym` on the (514 + 1) cross-section."""
    sc_map = load_supply_chain_map(cache_dir=cache_dir)
    eco_key, eco_meta = resolve_symbol_ecosystem(
        sym,
        company_name=profile.get("company_name", ""),
        is_etf=bool(profile.get("is_etf", False)),
        sc_map=sc_map,
        as_of_date=eff_iso,
    )

    # Read peer PIT SEC demand raw metrics strictly on valid_target_ts (read-only!)
    fund_p = cache_dir / "supercore_fundamental_signals.parquet"
    if not fund_p.is_file():
        alt_fp = LEGACY_SUPERCORE_CACHE / "supercore_fundamental_signals.parquet"
        if alt_fp.is_file():
            fund_p = alt_fp

    peer_pit_cols = ["date", "symbol", *PIT_DEMAND_RAW_COLS]
    if fund_p.is_file():
        try:
            fund_peers = _read_parquet_date_window(
                fund_p,
                valid_target_ts[0],
                eff_ts,
                columns=peer_pit_cols,
            )
            fund_peers["symbol"] = fund_peers["symbol"].astype(str).str.strip().str.upper()
            fund_peers = fund_peers[fund_peers["symbol"] != sym].copy()
        except Exception as exc:
            print(f"[score_single_ticker][WARN] failed reading peer PIT demand from {fund_p.name}: {exc}", file=sys.stderr)
            fund_peers = pd.DataFrame(columns=peer_pit_cols)
    else:
        fund_peers = pd.DataFrame(columns=peer_pit_cols)

    # Compute target ticker's strictly causal PIT SEC demand metrics (filed + 1td; fail-safe NaN)
    od_dir = (cache_dir if (cache_dir / "alphapilot_raw").is_dir() else LEGACY_SUPERCORE_CACHE) / "sec_on_demand"
    sym_pit_df, sec_meta = build_single_ticker_pit_demand(
        sym,
        valid_target_ts,
        ciks_parquet_path=raw_dir / "ciks_us.parquet",
        on_demand_dir=od_dir,
        allow_network=allow_network,
        allow_cache_write=allow_network,
    )

    comb_pit = (
        pd.concat([fund_peers, sym_pit_df], ignore_index=True)
        if not fund_peers.empty
        else sym_pit_df.copy()
    )
    comb_pit = comb_pit.drop_duplicates(["date", "symbol"], keep="last")

    # Attach z_rule_35 & is_quality_vetoed from live sc_signals onto infer_panel
    sc_join = sc_signals[["date", "symbol", "z_rule_35", "is_quality_vetoed", "score_supercore", "rank"]].copy()
    sc_join["date"] = pd.to_datetime(sc_join["date"]).dt.normalize()
    sc_join["symbol"] = sc_join["symbol"].astype(str).str.strip().str.upper()

    base_for_fund = infer_panel.drop(columns=[c for c in ("z_rule_35", "is_quality_vetoed", *PIT_DEMAND_RAW_COLS) if c in infer_panel.columns])
    fund_in = (
        base_for_fund.merge(comb_pit, on=["date", "symbol"], how="left")
        .merge(sc_join[["date", "symbol", "z_rule_35", "is_quality_vetoed"]], on=["date", "symbol"], how="left")
    )
    fund_res = compute_supply_chain_resonance(
        fund_in,
        sc_map=sc_map,
        company_name_by_symbol={sym: str(profile.get("company_name") or "")},
        is_etf_by_symbol={sym: bool(profile.get("is_etf", False))},
    )

    # Run fund_v1 model inference if installed; otherwise gracefully still provide PIT demand & supply-chain!
    fund_score_val: float | None = None
    fund_raw_val: float | None = None
    fund_rank_val: int | None = None
    z_tree_cond_val: float | None = None

    if (models_dir / "fund_v1" / "fund_v1_meta.json").is_file():
        try:
            preds_f, ens_w = _infer_fundamental_models_on_dates(
                fund_res,
                mkt_all,
                valid_target_ts,
                models_dir=models_dir,
            )
            fund_sigs = _compose_fundamental_signals_df(fund_res, preds_f, ensemble_weights=ens_w)
            fund_sigs = fund_sigs.sort_values(
                ["date", "score_supercore_fund", "symbol"], ascending=[True, False, True]
            ).reset_index(drop=True)
            fund_sigs["fund_rank"] = fund_sigs.groupby("date").cumcount() + 1
            sym_f_last = fund_sigs[(fund_sigs["date"] == eff_iso) & (fund_sigs["symbol"] == sym)]
            if not sym_f_last.empty:
                r0 = sym_f_last.iloc[0]
                fund_score_val = _safe_float(r0["score_supercore_fund"], 4)
                fund_raw_val = _safe_float(r0["score_fund_raw_pre_veto"], 4)
                fund_rank_val = int(r0["fund_rank"])
                z_tree_cond_val = _safe_float(r0["z_tree_cond"], 4)
        except Exception as exc:
            print(f"[WARN] score_single_ticker fundamental inference failed for {sym}: {exc}", file=sys.stderr, flush=True)

    eff_rows = fund_res[fund_res["date"] == eff_ts].copy()
    sym_last_df = eff_rows[eff_rows["symbol"] == sym]
    if sym_last_df.empty:
        return {"available": False}
    last_row = sym_last_df.iloc[0].to_dict()

    blowoff_reason, demand_summary = describe_blowoff_and_demand(last_row)
    stage = str(last_row.get("demand_cycle_stage") or "neutral")
    stage_label = DEMAND_CYCLE_LABELS.get(stage, "供需中性")

    metrics: dict[str, float | None] = {}
    for mk in (*PIT_DEMAND_RAW_COLS, *SC_RESONANCE_COLS):
        metrics[mk] = _safe_float(last_row.get(mk), 4)

    # Assemble top-6 representative supply-chain nodes (downstream / upstream / peers) on eff_ts
    eff_sc_map = {
        str(r.symbol): {"score_supercore": r.score_supercore, "rank": int(r.rank)}
        for r in sc_join[sc_join["date"] == eff_ts].itertuples(index=False)
    }
    eff_feat_map = {
        str(r.symbol): {
            "pit_capex_yoy": getattr(r, "pit_capex_yoy", np.nan),
            "idio_mom_120d": getattr(r, "idio_mom_120d", np.nan),
            "anal_fb_60d": getattr(r, "anal_fb_60d", np.nan),
        }
        for r in eff_rows.itertuples(index=False)
    }

    rel_syms_all: list[str] = []
    for bucket in ("downstream", "upstream", "peers"):
        rel_syms_all.extend(str(s).strip().upper() for s in (eco_meta.get(bucket) or []) if s)
    cname_lookup = _lookup_profiles_batch(raw_dir, rel_syms_all)

    supply_chain: dict[str, list[dict[str, Any]]] = {"downstream": [], "upstream": [], "peers": []}
    filter_to_listed_pool = len(eff_feat_map) >= 20
    for bucket in ("downstream", "upstream", "peers"):
        nodes: list[dict[str, Any]] = []
        seen: set[str] = set()
        for raw_s in eco_meta.get(bucket) or []:
            s = str(raw_s).strip().upper()
            if not s or s == sym or s in seen:
                continue
            if filter_to_listed_pool and s not in eff_sc_map and s not in eff_feat_map:
                continue
            seen.add(s)
            sc_i = eff_sc_map.get(s) or {}
            ft_i = eff_feat_map.get(s) or {}
            nodes.append(
                {
                    "symbol": s,
                    "company_name": cname_lookup.get(s, ""),
                    "score_supercore": _safe_float(sc_i.get("score_supercore"), 4),
                    "rank": sc_i.get("rank"),
                    "pit_capex_yoy": _safe_float(ft_i.get("pit_capex_yoy"), 4),
                    "idio_mom_120d": _safe_float(ft_i.get("idio_mom_120d"), 3),
                    "anal_fb_60d": _safe_float(ft_i.get("anal_fb_60d"), 3),
                }
            )
        nodes.sort(key=lambda n: (n["rank"] is None, n["rank"] if n["rank"] is not None else 999999, n["symbol"]))
        supply_chain[bucket] = nodes[:6]

    eco_label = str(last_row.get("sc_ecosystem_label") or eco_meta.get("label") or eco_key)
    demand_focus = str(eco_meta.get("demand_focus") or ECOSYSTEM_DEFS.get(eco_key, {}).get("demand_focus") or "")

    dyn_cluster_payload: dict[str, Any] | None = None
    try:
        att_kwargs: dict[str, Any] = {"cache_dir": cache_dir}
        if wide_close_path is not None:
            att_kwargs["wide_close_path"] = wide_close_path
        att = attach_ticker_to_dynamic_cluster_on_date(
            sym,
            ticker_close_series if ticker_close_series is not None else pd.Series(dtype=np.float64),
            eff_ts,
            **att_kwargs,
        )
        if att is not None:
            dc_id, dc_meta, near_peers = att
            dyn_cluster_payload = {
                "cluster_id": dc_id,
                "anchor_date": dc_meta.get("anchor_date"),
                "label": dc_meta.get("label"),
                "short_label": dc_meta.get("short_label"),
                "demand_focus": dc_meta.get("demand_focus"),
                "chain_tier": dc_meta.get("chain_tier"),
                "cohesion": dc_meta.get("cohesion"),
                "lifecycle": dc_meta.get("lifecycle"),
                "lifecycle_label": dc_meta.get("lifecycle_label"),
                "age_anchors": dc_meta.get("age_anchors"),
                "leaders": dc_meta.get("leaders") or [],
                "nearest_peers": [{"symbol": p, "corr": c} for p, c in near_peers[:6]],
            }
    except Exception as exc:
        print(f"[score_single_ticker][WARN] dynamic cluster lookup skipped for {sym}: {exc}", file=sys.stderr)
        dyn_cluster_payload = None

    return {
        "available": True,
        "score_supercore_fund": fund_score_val,
        "score_fund_raw_pre_veto": fund_raw_val,
        "fund_rank": fund_rank_val,
        "z_demand_fund": _safe_float(last_row.get("z_demand_fund"), 4),
        "z_tree_cond": z_tree_cond_val,
        "is_blowoff_reversal": bool(last_row.get("is_blowoff_reversal", False)),
        "blowoff_reason": blowoff_reason,
        "demand_cycle_stage": stage,
        "demand_cycle_label": stage_label,
        "demand_summary": demand_summary,
        "ecosystem_key": eco_key,
        "ecosystem_label": eco_label,
        "sc_ecosystem": eco_key,
        "sc_ecosystem_label": eco_label,
        "demand_focus": demand_focus,
        "has_sec_demand_facts": bool(sec_meta.get("has_sec_facts", False)),
        "sec_last_filed": sec_meta.get("last_filed"),
        "metrics": metrics,
        "supply_chain": supply_chain,
        "dynamic_cluster": dyn_cluster_payload,
    }


def _lookup_profile(raw_dir: Path, sym: str) -> dict[str, Any]:
    prof_p = raw_dir / "profile_us.parquet"
    if not prof_p.is_file():
        return {"company_name": "", "is_etf": False}
    try:
        variants = _symbol_variants(sym)
        df = pq.read_table(
            prof_p,
            columns=["symbol", "companyName", "isEtf"],
            filters=[("symbol", "in", variants)],
        ).to_pandas()
        if df.empty:
            return {"company_name": "", "is_etf": False}
        row = df.iloc[-1]
        return {
            "company_name": str(row.get("companyName") or "").strip(),
            "is_etf": bool(row.get("isEtf")) if pd.notna(row.get("isEtf")) else False,
        }
    except Exception as exc:
        print(f"[score_single_ticker][WARN] failed to load single ticker profile: {exc}", file=sys.stderr)
        return {"company_name": "", "is_etf": False}


def _fetch_http_daily_bars(
    sym: str,
    min_ts: pd.Timestamp,
    max_ts: pd.Timestamp,
    *,
    timeout: int = 8,
) -> tuple[pd.DataFrame, str]:
    """Fallback adjusted daily OHLCV fetcher (Yahoo Finance v8 chart JSON -> Stooq CSV), strictly <= max_ts."""
    yahoo_sym = sym.replace(".", "-")
    p1 = int((min_ts - pd.Timedelta(days=10)).timestamp())
    p2 = int((max_ts + pd.Timedelta(days=2)).timestamp())
    y_url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{yahoo_sym}"
        f"?period1={p1}&period2={p2}&interval=1d&includeAdjustedClose=true"
    )
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) cb-quant-research/1.0"}
    try:
        req = Request(y_url, headers=headers)
        with urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        res0 = ((payload.get("chart") or {}).get("result") or [None])[0]
        if res0 and res0.get("timestamp"):
            ts_list = res0["timestamp"]
            quote0 = ((res0.get("indicators") or {}).get("quote") or [{}])[0]
            dates = pd.to_datetime(ts_list, unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize()
            df = pd.DataFrame(
                {
                    "date": dates,
                    "open": pd.to_numeric(quote0.get("open"), errors="coerce"),
                    "high": pd.to_numeric(quote0.get("high"), errors="coerce"),
                    "low": pd.to_numeric(quote0.get("low"), errors="coerce"),
                    "close": pd.to_numeric(quote0.get("close"), errors="coerce"),
                    "volume": pd.to_numeric(quote0.get("volume"), errors="coerce"),
                }
            )
            df = df.dropna(subset=["close"]).drop_duplicates("date", keep="last")
            df = df[(df["date"] >= min_ts) & (df["date"] <= max_ts)].sort_values("date").reset_index(drop=True)
            if not df.empty:
                df["open"] = df["open"].fillna(df["close"])
                df["high"] = df["high"].fillna(df[["open", "close"]].max(axis=1))
                df["low"] = df["low"].fillna(df[["open", "close"]].min(axis=1))
                df["volume"] = df["volume"].fillna(0.0)
                df["dv"] = df["close"] * df["volume"]
                df["trade_count"] = np.nan
                df["already_split_adjusted"] = True
                return df, "yahoo_finance_v8"
    except Exception as exc:
        print(f"[WARN] Yahoo Finance fetch failed for {sym}: {exc}", file=sys.stderr, flush=True)

    stooq_sym = sym.replace(".", "-").lower()
    s_url = f"https://stooq.com/q/d/l/?s={stooq_sym}.us&i=d"
    try:
        req = Request(s_url, headers=headers)
        with urlopen(req, timeout=timeout) as resp:
            csv_txt = resp.read().decode("utf-8", errors="replace")
        if "Date,Open,High,Low,Close" in csv_txt:
            sdf = pd.read_csv(io.StringIO(csv_txt))
            sdf["date"] = pd.to_datetime(sdf["Date"], errors="coerce").dt.normalize()
            sdf = sdf.dropna(subset=["date", "Close"])
            df = pd.DataFrame(
                {
                    "date": sdf["date"],
                    "open": pd.to_numeric(sdf["Open"], errors="coerce"),
                    "high": pd.to_numeric(sdf["High"], errors="coerce"),
                    "low": pd.to_numeric(sdf["Low"], errors="coerce"),
                    "close": pd.to_numeric(sdf["Close"], errors="coerce"),
                    "volume": pd.to_numeric(sdf.get("Volume", 0.0), errors="coerce").fillna(0.0),
                }
            )
            df = df[(df["date"] >= min_ts) & (df["date"] <= max_ts)].drop_duplicates("date", keep="last")
            df = df.sort_values("date").reset_index(drop=True)
            if not df.empty:
                df["dv"] = df["close"] * df["volume"]
                df["trade_count"] = np.nan
                df["already_split_adjusted"] = True
                return df, "stooq_daily_csv"
    except Exception as exc:
        print(f"[WARN] Stooq fetch failed for {sym}: {exc}", file=sys.stderr, flush=True)

    return pd.DataFrame(), "none"


def _load_ticker_bars(
    *,
    sym: str,
    raw_dir: Path,
    min_bar_ts: pd.Timestamp,
    eff_ts: pd.Timestamp,
    allow_network: bool = True,
    http_fetch_fn: Callable[[str, pd.Timestamp, pd.Timestamp], tuple[pd.DataFrame, str]] | None = None,
) -> tuple[pd.DataFrame, str]:
    """Load and causally split-adjust daily OHLCV + dollar volume + trade_count for `sym` strictly <= `eff_ts`."""
    variants = _symbol_variants(sym)
    kline_dir = raw_dir / "kline_1d_us"
    parts: list[pd.DataFrame] = []
    if kline_dir.is_dir():
        for kf in sorted(kline_dir.glob("*.parquet")):
            if kf.stem.isdigit():
                yr = int(kf.stem)
                if yr < min_bar_ts.year or yr > eff_ts.year:
                    continue
            try:
                tbl = pq.read_table(
                    kf,
                    columns=["datetime", "coin", "open", "high", "low", "close", "volume", "trade_count", "vwap"],
                    filters=[("coin", "in", variants)],
                )
                kdf = tbl.to_pandas()
            except Exception as exc:
                print(f"[WARN] Failed reading kline shard {kf.name} for {sym}: {exc}", file=sys.stderr, flush=True)
                continue
            if kdf.empty:
                continue
            kdf["date"] = pd.to_datetime(kdf["datetime"]).dt.normalize()
            kdf = kdf[(kdf["date"] >= min_bar_ts) & (kdf["date"] <= eff_ts)]
            if not kdf.empty:
                parts.append(kdf)

    local_df = pd.DataFrame()
    if parts:
        kl = pd.concat(parts, ignore_index=True).sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
        for col in ("open", "high", "low", "close", "volume", "trade_count", "vwap"):
            kl[col] = pd.to_numeric(kl[col], errors="coerce")
        kl = kl.dropna(subset=["close"]).reset_index(drop=True)
        if not kl.empty:
            kl["open"] = kl["open"].fillna(kl["close"])
            kl["high"] = kl["high"].fillna(kl[["open", "close"]].max(axis=1))
            kl["low"] = kl["low"].fillna(kl[["open", "close"]].min(axis=1))
            kl["volume"] = kl["volume"].fillna(0.0)
            # True historical dollar volume is split-invariant
            kl["dv"] = np.where(
                np.isfinite(kl["vwap"]) & (kl["vwap"] > 0.0),
                kl["vwap"] * kl["volume"],
                kl["close"] * kl["volume"],
            )
            kl["already_split_adjusted"] = False
            local_df = kl

    local_fresh = (
        not local_df.empty
        and (eff_ts - pd.Timestamp(local_df["date"].max())).days <= 5
        and len(local_df) >= MIN_REQUIRED_BARS
    )

    bar_source = "alphapilot_kline_1d"
    chosen = local_df
    if not local_fresh and allow_network:
        fetcher = http_fetch_fn or (lambda s, mn, mx: _fetch_http_daily_bars(s, mn, mx))
        net_df, net_src = fetcher(sym, min_bar_ts, eff_ts)
        if not net_df.empty and (local_df.empty or net_df["date"].max() >= local_df["date"].max()):
            # Preserve trade_count from local AlphaPilot kline on overlapping dates if available
            if not local_df.empty and "trade_count" in local_df.columns:
                tc_map = local_df.set_index("date")["trade_count"]
                net_df["trade_count"] = net_df["date"].map(tc_map)
            chosen = net_df
            bar_source = net_src

    if chosen.empty or len(chosen) < MIN_REQUIRED_BARS:
        found_n = len(chosen)
        raise SingleTickerScoreError(
            f"未找到标的 {sym} 在 {eff_ts.strftime('%Y-%m-%d')} 前足够的历史日线数据（仅 {found_n} 个交易日，至少需要 {MIN_REQUIRED_BARS} 天；请检查美股代码是否正确）"
        )

    max_bar_d = pd.Timestamp(chosen["date"].max())
    if (eff_ts - max_bar_d).days > 14:
        raise SingleTickerScoreError(
            f"标的 {sym} 最新可用行情停留在 {max_bar_d.strftime('%Y-%m-%d')}，早于目标信号日 {eff_ts.strftime('%Y-%m-%d')} 超过 14 天（可能已退市或更名）"
        )

    # Apply strictly causal split adjustment (<= eff_ts) normalized so eff_ts price == real market dollar price
    if not bool(chosen["already_split_adjusted"].iloc[0]):
        splits_p = raw_dir / "splits_us.parquet"
        if splits_p.is_file():
            try:
                sp = pq.read_table(splits_p, filters=[("symbol", "in", variants)]).to_pandas()
            except Exception as exc:
                print(f"[score_single_ticker][WARN] pyarrow splits filter fallback: {exc}", file=sys.stderr)
                sp = pd.read_parquet(splits_p)
                sp = sp[sp["symbol"].isin(variants)]
            if not sp.empty:
                sp = sp.copy()
                sp["symbol"] = sym
                sp["_sd"] = pd.to_datetime(sp["date"], errors="coerce").dt.normalize()
                sp = sp[sp["_sd"].notna() & (sp["_sd"] <= eff_ts)]
                if not sp.empty:
                    idx = pd.DatetimeIndex(chosen["date"])
                    raw_o = pd.DataFrame({sym: chosen["open"].to_numpy(dtype=np.float64)}, index=idx)
                    raw_c = pd.DataFrame({sym: chosen["close"].to_numpy(dtype=np.float64)}, index=idx)
                    raw_h = pd.DataFrame({sym: chosen["high"].to_numpy(dtype=np.float64)}, index=idx)
                    raw_l = pd.DataFrame({sym: chosen["low"].to_numpy(dtype=np.float64)}, index=idx)
                    adj_o, adj_c = apply_causal_split_adjustment(raw_o, raw_c, sp)
                    adj_h, adj_l = apply_causal_split_adjustment(raw_h, raw_l, sp)
                    # Normalize by last cumulative factor so latest close == real dollar close
                    last_ratio = float(adj_c[sym].iloc[-1] / max(float(raw_c[sym].iloc[-1]), 1e-9))
                    if math.isfinite(last_ratio) and last_ratio > 0.0:
                        chosen = chosen.copy()
                        chosen["open"] = (adj_o[sym].to_numpy(dtype=np.float64) / last_ratio)
                        chosen["close"] = (adj_c[sym].to_numpy(dtype=np.float64) / last_ratio)
                        chosen["high"] = (adj_h[sym].to_numpy(dtype=np.float64) / last_ratio)
                        chosen["low"] = (adj_l[sym].to_numpy(dtype=np.float64) / last_ratio)

    return chosen, bar_source


def _build_single_ticker_finbert_series(
    *,
    sym: str,
    apex_cache_dir: Path,
    cal_window: pd.DatetimeIndex,
    eps_spy_s: pd.Series,
) -> dict[str, pd.Series]:
    """Extract strictly PIT FinBERT news & PEAD features for `sym` on `cal_window` if present in cache."""
    T = len(cal_window)
    zeros = lambda: pd.Series(np.zeros(T, dtype=np.float32), index=cal_window)
    fb_p = apex_cache_dir / "finbert_scored.parquet"
    if not fb_p.is_file():
        return {
            "anal_fb_60d": zeros(),
            "fb_sent_20d": zeros(),
            "fb_sent_accel": zeros(),
            "earn_fb_decay": zeros(),
            "earn_pead_score": zeros(),
        }

    try:
        fb = _read_parquet_date_window(
            fb_p,
            cal_window[0],
            cal_window[-1],
            columns=["trade_date", "symbols", "is_earnings", "is_analyst", "fb_score"],
            date_col="trade_date",
        )
    except Exception as exc:
        print(f"[score_single_ticker][WARN] failed reading {fb_p.name} for {sym}: {exc}", file=sys.stderr)
        fb = pd.DataFrame()

    if fb.empty:
        return {
            "anal_fb_60d": zeros(),
            "fb_sent_20d": zeros(),
            "fb_sent_accel": zeros(),
            "earn_fb_decay": zeros(),
            "earn_pead_score": zeros(),
        }

    pat = "|".join(re.escape(v) for v in _symbol_variants(sym))
    fb = fb[fb["symbols"].astype(str).str.contains(pat, regex=True, na=False)]
    if fb.empty:
        return {
            "anal_fb_60d": zeros(),
            "fb_sent_20d": zeros(),
            "fb_sent_accel": zeros(),
            "earn_fb_decay": zeros(),
            "earn_pead_score": zeros(),
        }

    date_idx = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(cal_window)}
    fb_sum = np.zeros(T, dtype=np.float32)
    earn_fb = np.zeros(T, dtype=np.float32)
    earn_cnt = np.zeros(T, dtype=np.float32)
    anal_fb = np.zeros(T, dtype=np.float32)
    variants = set(_symbol_variants(sym))

    for td, syms_str, is_e, is_a, sc in zip(
        fb["trade_date"], fb["symbols"], fb["is_earnings"], fb["is_analyst"], fb["fb_score"]
    ):
        td_key = str(td)[:10]
        ti = date_idx.get(td_key)
        if ti is None:
            continue
        tokens = set(str(syms_str).split("|"))
        if not (tokens & variants):
            continue
        sc_f = float(sc) if pd.notna(sc) else 0.0
        fb_sum[ti] += sc_f
        if bool(is_e):
            earn_fb[ti] += sc_f
            earn_cnt[ti] += 1.0
        if bool(is_a):
            anal_fb[ti] += sc_f

    fb_sum_s = pd.Series(fb_sum, index=cal_window)
    anal_fb_s = pd.Series(anal_fb, index=cal_window)
    fb_sent_10d = fb_sum_s.rolling(10, min_periods=1).sum()
    fb_sent_20d = fb_sum_s.rolling(20, min_periods=1).sum()
    fb_sent_60d = fb_sum_s.rolling(60, min_periods=1).sum()
    fb_sent_accel = fb_sent_10d - fb_sent_60d / 6.0
    anal_fb_60d = anal_fb_s.rolling(60, min_periods=1).sum()

    eps_arr = eps_spy_s.fillna(0.0).to_numpy(dtype=np.float32)
    earn_fb_decay = np.zeros(T, dtype=np.float32)
    earn_pead_score = np.zeros(T, dtype=np.float32)
    last_t = -999
    last_fb = 0.0
    last_gap = 0.0
    for ti in range(T):
        if earn_cnt[ti] > 0:
            last_t = ti
            last_fb = float(earn_fb[ti] / earn_cnt[ti])
            last_gap = float(eps_arr[ti])
        age = ti - last_t
        if 0 <= age <= 60:
            decay = float(math.exp(-age / 20.0))
            earn_fb_decay[ti] = last_fb * decay
            fb_term = last_fb * math.copysign(1.0, last_gap) if last_gap != 0.0 else 0.0
            earn_pead_score[ti] = (fb_term + last_gap * 5.0) * decay

    return {
        "anal_fb_60d": anal_fb_60d.astype(np.float32),
        "fb_sent_20d": fb_sent_20d.astype(np.float32),
        "fb_sent_accel": fb_sent_accel.astype(np.float32),
        "earn_fb_decay": pd.Series(earn_fb_decay, index=cal_window, dtype=np.float32),
        "earn_pead_score": pd.Series(earn_pead_score, index=cal_window, dtype=np.float32),
    }


def _infer_us_apex_on_dates(
    panel_df: pd.DataFrame,
    mkt_state: pd.DataFrame,
    target_dates: Sequence[pd.Timestamp],
    *,
    apex_models_dir: Path,
) -> pd.DataFrame:
    """Compute US Apex (`apex_ens`, `zero_ml_rule_z`, `trees_mono_z`, `pred_master_gate_z`) on `target_dates`."""
    t_set = {pd.Timestamp(d).normalize() for d in target_dates}
    sub = panel_df[panel_df["date"].isin(t_set)].sort_values(["date", "symbol"]).reset_index(drop=True)
    out = sub[["date", "symbol"]].copy()

    # 1. Canonical 5-factor zero_ml_rule
    grp = sub.groupby("date", sort=False)
    rks = {c: grp[c].rank(pct=True).fillna(0.5) for c in ZERO_ML_RULE_COLS}
    out["zero_ml_rule"] = (
        (1.0 - rks["m5_amihud_20d_fill"])
        + rks["idio_mom_120d"]
        + rks["fip_cont_60d"]
        + 0.5 * rks["anal_fb_60d"]
        + 0.5 * rks["fb_sent_20d"]
    ).astype(np.float64)
    out["zero_ml_rule_z"] = _cs_z_series_by_date(out, "zero_ml_rule").fillna(0.0)

    tmeta_p = apex_models_dir / "trees_meta.json"
    lgb_p = apex_models_dir / "lgb_mono.txt"
    cat_p = apex_models_dir / "cat_mono.cbm"
    if not (tmeta_p.is_file() and lgb_p.is_file() and cat_p.is_file()):
        out["trees_mono_z"] = out["zero_ml_rule_z"]
        out["pred_master_gate_z"] = 0.0
        out["apex_ens"] = out["zero_ml_rule_z"]
        return out

    tmeta = json.loads(tmeta_p.read_text(encoding="utf-8"))
    tree_feats = [str(f) for f in tmeta["feats"]]
    rk_df = pd.DataFrame(index=sub.index)
    for c in tree_feats:
        rk = grp[c].rank(pct=True)
        rk_df[c] = (rk * 2.0 - 1.0).fillna(0.0).astype(np.float32)

    x_tree = rk_df[tree_feats].to_numpy(dtype=np.float32)
    m_lgb = lgb.Booster(model_file=str(lgb_p))
    m_cat = CatBoostRegressor()
    m_cat.load_model(str(cat_p))
    out["pred_lgb_mono"] = np.asarray(m_lgb.predict(x_tree), dtype=np.float64)
    out["pred_cat_mono"] = np.asarray(m_cat.predict(x_tree), dtype=np.float64)
    out["pred_lgb_mono_z"] = _cs_z_series_by_date(out, "pred_lgb_mono").fillna(0.0)
    out["pred_cat_mono_z"] = _cs_z_series_by_date(out, "pred_cat_mono").fillna(0.0)
    out["trees_mono_z"] = 0.5 * (out["pred_lgb_mono_z"] + out["pred_cat_mono_z"])

    mg_p = apex_models_dir / "master_gate.pt"
    if mg_p.is_file():
        verify_pt_checkpoint_finite(mg_p)
        ckpt = torch.load(mg_p, map_location="cpu", weights_only=False)
        mg_spec = [(str(f), int(s)) for f, s in ckpt["mono_spec"]]
        mg_mkt_cols = [str(c) for c in ckpt["mkt_cols"]]
        train_start = pd.Timestamp(ckpt.get("train_start_date", "2015-06-01"))
        max_t = max(t_set)
        ms_hist = mkt_state.copy()
        ms_hist.index = pd.to_datetime(ms_hist.index).normalize()
        ms_hist = ms_hist.sort_index()
        mkt_cal = ms_hist.index[(ms_hist.index >= train_start) & (ms_hist.index <= max_t)]
        mkt_z_all = _compute_mkt_z_matrix(ms_hist.loc[mkt_cal], mkt_cal, mg_mkt_cols)
        mkt_z_by_date = {pd.Timestamp(d).normalize(): mkt_z_all[i] for i, d in enumerate(mkt_cal)}

        net = MASTERFactorGateNet(d_feat=len(mg_spec), d_mkt=len(mg_mkt_cols), d_model=32, nhead=4, dropout=0.2)
        sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt["state_dicts"][0]
        net.load_state_dict(sd)
        net.eval()

        x_mg_all = np.column_stack([rk_df[f].to_numpy(dtype=np.float32) * float(sgn) for f, sgn in mg_spec])
        mg_preds = np.zeros(len(sub), dtype=np.float32)
        with torch.no_grad():
            for d_val, idxs in sub.groupby("date", sort=True).groups.items():
                d_ts = pd.Timestamp(d_val).normalize()
                if d_ts not in mkt_z_by_date:
                    continue
                pos = np.asarray(idxs, dtype=np.int64)
                xt = torch.from_numpy(x_mg_all[pos]).float().unsqueeze(0)
                mt = torch.from_numpy(mkt_z_by_date[d_ts]).float().unsqueeze(0)
                pm = torch.zeros((1, len(pos)), dtype=torch.bool)
                mg_preds[pos] = net(xt, mt, pm).squeeze(0).cpu().numpy()
        out["pred_master_gate"] = mg_preds.astype(np.float64)
        out["pred_master_gate_z"] = _cs_z_series_by_date(out, "pred_master_gate").fillna(0.0)
        out["apex_ens"] = (
            0.50 * out["zero_ml_rule_z"] + 0.25 * out["pred_master_gate_z"] + 0.25 * out["trees_mono_z"]
        )
    else:
        out["pred_master_gate_z"] = 0.0
        out["apex_ens"] = 0.50 * out["zero_ml_rule_z"] + 0.50 * out["trees_mono_z"]

    return out


def score_single_ticker(
    symbol: str,
    *,
    as_of: str | None = None,
    history_days: int = 60,
    cache_dir: Path = DEFAULT_SUPERCORE_CACHE_DIR,
    models_dir: Path = DEFAULT_SUPERCORE_MODELS_DIR,
    apex_cache_dir: Path = LEGACY_APEX_CACHE,
    apex_models_dir: Path = DEFAULT_APEX_MODELS_DIR,
    stage3_orth_path: Path = DEFAULT_STAGE3_ORTH_PATH,
    allow_network: bool = True,
    http_fetch_fn: Callable[[str, pd.Timestamp, pd.Timestamp], tuple[pd.DataFrame, str]] | None = None,
) -> dict[str, Any]:
    """Score any US stock (`symbol`) causally against the 514-stock SuperCore + Apex cross-section."""
    t0 = time.monotonic()
    sym = normalize_us_symbol(symbol)
    hist_n = max(1, min(int(history_days), 252))

    cache_dir = Path(cache_dir).expanduser()
    models_dir = Path(models_dir).expanduser()
    apex_cache_dir = Path(apex_cache_dir).expanduser()
    apex_models_dir = Path(apex_models_dir).expanduser()

    def _pick_file(primary_root: Path, fallback_root: Path, rel: str) -> Path:
        cand = primary_root / rel
        if cand.is_file():
            return cand
        alt = fallback_root / rel
        return alt if alt.is_file() else cand

    def _pick_dir(primary_root: Path, fallback_root: Path, rel: str) -> Path:
        cand = primary_root / rel
        if cand.is_dir():
            return cand
        alt = fallback_root / rel
        return alt if alt.is_dir() else cand

    raw_dir = _pick_dir(cache_dir, LEGACY_SUPERCORE_CACHE, "alphapilot_raw")
    ov_path = _pick_file(cache_dir, LEGACY_SUPERCORE_CACHE, "supercore_overnight_signals.parquet")
    orth_path = _pick_file(cache_dir, LEGACY_SUPERCORE_CACHE, "internal/alphapilot_stock_orth_d1.parquet")
    oiv_stock_path = _pick_file(cache_dir, LEGACY_SUPERCORE_CACHE, "internal/opt_iv_stock_d1.parquet")
    tm_path = _pick_file(cache_dir, LEGACY_SUPERCORE_CACHE, "internal/market_treasury_macro_d1.parquet")
    panel_p = _pick_file(apex_cache_dir, LEGACY_APEX_CACHE, "us_apex_panel.parquet")
    wc_p = _pick_file(apex_cache_dir, LEGACY_APEX_CACHE, "wide_close.parquet")
    ms_p = _pick_file(apex_cache_dir, LEGACY_APEX_CACHE, "market_state.parquet")
    mkt_iv_p = _pick_file(apex_cache_dir, LEGACY_APEX_CACHE, "market_opt_iv_d1.parquet")
    cboe_dir = _pick_dir(apex_cache_dir, LEGACY_APEX_CACHE, "raw_cboe")
    if not cboe_dir.is_dir():
        cboe_dir = DEFAULT_STAGE3_ORTH_PATH.parents[1] / "raw_cboe"
    fb_root = apex_cache_dir if (apex_cache_dir / "finbert_scored.parquet").is_file() else LEGACY_APEX_CACHE

    for req_p in (ov_path, orth_path, oiv_stock_path, tm_path, panel_p, wc_p, ms_p, mkt_iv_p):
        if not req_p.is_file():
            raise SingleTickerScoreError(f"缺少实时推理所需只读缓存文件：{req_p}")

    # Resolve effective signal calendar strictly from wide_close & supercore_overnight_signals
    ov_dates_raw = pq.read_table(ov_path, columns=["date"]).column("date").to_pylist()
    avail_dates = sorted({str(d)[:10] for d in ov_dates_raw if d})
    if not avail_dates:
        raise SingleTickerScoreError("supercore_overnight_signals.parquet 无有效交易日")

    if as_of:
        req_iso = _norm_iso(as_of)
        cands = [d for d in avail_dates if d <= req_iso]
        if not cands:
            raise SingleTickerScoreError(f"请求日期 {req_iso} 早于超核最早信号日 {avail_dates[0]}")
        eff_iso = cands[-1]
    else:
        eff_iso = avail_dates[-1]

    eff_idx = avail_dates.index(eff_iso)
    target_iso_list = avail_dates[max(0, eff_idx - hist_n + 1) : eff_idx + 1]
    target_ts_list = [pd.Timestamp(d).normalize() for d in target_iso_list]
    min_target_ts = target_ts_list[0]
    eff_ts = target_ts_list[-1]

    # Load SPY close series for trading calendar & beta/opt_iv calculation
    wc_spy = pd.read_parquet(wc_p, columns=["SPY"])
    wc_spy.index = pd.to_datetime(wc_spy.index).normalize()
    wc_spy = wc_spy.sort_index()
    wc_spy = wc_spy[wc_spy.index <= eff_ts]
    if wc_spy.empty or "SPY" not in wc_spy.columns:
        raise SingleTickerScoreError("wide_close.parquet 缺少 SPY 基准列")

    # Need ~300 trading days (~460 calendar days) before min_target_ts for 252d rolling windows
    min_bar_ts = min_target_ts - pd.Timedelta(days=460)
    cal_window = wc_spy.index[(wc_spy.index >= min_bar_ts) & (wc_spy.index <= eff_ts)]
    if len(cal_window) < MIN_REQUIRED_BARS:
        raise SingleTickerScoreError(f"SPY 基准日历在 {eff_iso} 前交易日不足")

    profile = _lookup_profile(raw_dir, sym)
    bars_df, bar_source = _load_ticker_bars(
        sym=sym,
        raw_dir=raw_dir,
        min_bar_ts=cal_window[0],
        eff_ts=eff_ts,
        allow_network=allow_network,
        http_fetch_fn=http_fetch_fn,
    )

    bars_idx = bars_df.set_index("date").reindex(cal_window)
    close_s = bars_idx["close"].ffill(limit=3)
    high_s = bars_idx["high"].fillna(close_s)
    dv_s = bars_idx["dv"].fillna(0.0)
    tc_s = bars_idx["trade_count"]

    if close_s.loc[target_ts_list].isna().all():
        raise SingleTickerScoreError(f"标的 {sym} 在目标日期区间 {target_iso_list[0]}..{eff_iso} 无有效收盘价")

    # Keep only target_dates where sym has valid close
    valid_target_ts = [d for d in target_ts_list if pd.notna(close_s.get(d)) and float(close_s.loc[d]) > 0.0]
    if not valid_target_ts or valid_target_ts[-1] != eff_ts:
        raise SingleTickerScoreError(f"标的 {sym} 在信号日 {eff_iso} 缺少有效收盘价")

    # 1. Compute 16 base technical/sentiment features on cal_window
    ret_1d = close_s / close_s.shift(1) - 1.0
    spy_close_s = wc_spy.reindex(cal_window)["SPY"]
    spy_ret = spy_close_s / spy_close_s.shift(1) - 1.0

    mom_60d = close_s / close_s.shift(60) - 1.0
    mom_120d = close_s / close_s.shift(120) - 1.0
    mom_252_21 = (close_s.shift(21) / close_s.shift(252) - 1.0).fillna(mom_120d).fillna(mom_60d).fillna(0.0)

    vol20 = ret_1d.rolling(20, min_periods=10).std()
    vol120 = ret_1d.rolling(120, min_periods=20).std()
    sharpe_mom_120d = (mom_120d.fillna(mom_60d).fillna(0.0) / (vol120 * math.sqrt(120.0) + 1e-6)).fillna(0.0)

    pos_day = (ret_1d > 0).astype(np.float32)
    neg_day = (ret_1d < 0).astype(np.float32)
    fip_cont_60d = (
        np.sign(mom_60d.fillna(0.0))
        * (pos_day.rolling(60, min_periods=20).mean() - neg_day.rolling(60, min_periods=20).mean())
    ).fillna(0.0)
    fip_cont_120d = (
        np.sign(mom_120d.fillna(mom_60d).fillna(0.0))
        * (pos_day.rolling(120, min_periods=20).mean() - neg_day.rolling(120, min_periods=20).mean())
    ).fillna(fip_cont_60d)

    high_252_ratio = (close_s / (high_s.rolling(252, min_periods=20).max() + 1e-6)).fillna(1.0)
    log_dv_20d = np.log1p(dv_s.rolling(20, min_periods=5).mean().clip(lower=0.0)).fillna(0.0)

    spy_var60 = spy_ret.rolling(60, min_periods=20).var()
    beta_spy_60 = (ret_1d.rolling(60, min_periods=20).cov(spy_ret) / (spy_var60 + 1e-12)).clip(-1.0, 3.5).fillna(1.0)
    eps_spy = ret_1d - beta_spy_60 * spy_ret
    ivol60 = eps_spy.rolling(60, min_periods=20).std().fillna(vol20).fillna(0.02)
    idio_mom_120d = (
        eps_spy.rolling(120, min_periods=20).sum() / (ivol60 * math.sqrt(120.0) + 1e-6)
    ).fillna(0.0)
    max_ret_20d = ret_1d.rolling(20, min_periods=10).max().fillna(0.0)

    fb_feats = _build_single_ticker_finbert_series(
        sym=sym,
        apex_cache_dir=fb_root,
        cal_window=cal_window,
        eps_spy_s=eps_spy,
    )

    # Read 514-stock base panel on valid_target_ts ONLY (PyArrow pushdown <40ms)
    base_514 = _read_parquet_date_window(
        panel_p,
        valid_target_ts[0],
        eff_ts,
        columns=BASE_PANEL_COLS,
    )
    # Remove `sym` if caller passed an in-pool symbol so 514 + 1 never duplicates
    base_514["symbol"] = base_514["symbol"].astype(str).str.strip().str.upper()
    was_in_pool = bool((base_514["symbol"] == sym).any())
    base_peers = base_514[base_514["symbol"] != sym].copy()

    # Cross-sectional neutral median for 5m microstructure (matches 03_build_features_and_dump_qlib.py line 448)
    m5_late_med = base_peers.groupby("date")["m5_late_early_diff_20d_fill"].median().to_dict()
    m5_amihud_med = base_peers.groupby("date")["m5_amihud_20d_fill"].median().to_dict()

    sym_base_rows: list[dict[str, Any]] = []
    for d_ts in valid_target_ts:
        sym_base_rows.append(
            {
                "date": d_ts,
                "symbol": sym,
                "close": float(close_s.loc[d_ts]),
                "beta_spy_60": float(beta_spy_60.loc[d_ts]),
                "vol_20d": float(vol20.fillna(0.02).loc[d_ts]),
                "log_dv_20d": float(log_dv_20d.loc[d_ts]),
                "idio_mom_120d": float(idio_mom_120d.loc[d_ts]),
                "fip_cont_60d": float(fip_cont_60d.loc[d_ts]),
                "fip_cont_120d": float(fip_cont_120d.loc[d_ts]),
                "mom_252_21": float(mom_252_21.loc[d_ts]),
                "sharpe_mom_120d": float(sharpe_mom_120d.loc[d_ts]),
                "high_252_ratio": float(high_252_ratio.loc[d_ts]),
                "m5_late_early_diff_20d_fill": float(m5_late_med.get(d_ts, 0.0)),
                "anal_fb_60d": float(fb_feats["anal_fb_60d"].loc[d_ts]),
                "fb_sent_20d": float(fb_feats["fb_sent_20d"].loc[d_ts]),
                "fb_sent_accel": float(fb_feats["fb_sent_accel"].loc[d_ts]),
                "earn_pead_score": float(fb_feats["earn_pead_score"].loc[d_ts]),
                "earn_fb_decay": float(fb_feats["earn_fb_decay"].loc[d_ts]),
                "m5_amihud_20d_fill": float(m5_amihud_med.get(d_ts, 0.0)),
                "ivol_60d": float(ivol60.loc[d_ts]),
                "max_ret_20d": float(max_ret_20d.loc[d_ts]),
            }
        )
    sym_base_df = pd.DataFrame(sym_base_rows)

    # 2. CBOE Options IV 60d orthogonal betas (D-1 lagged; use alias so ETFs in OPT_IV_EXCLUDED_ETFS are scored too)
    target_alias = "__TARGET__"
    wc_2col = pd.DataFrame({"SPY": spy_close_s, target_alias: close_s}, index=cal_window)
    _, opt_wide_feats, _ = _build_opt_iv_features_for_refresh(
        wc_2col,
        cboe_dir,
        min_stock_date=valid_target_ts[0],
    )
    opt_peers = _read_parquet_date_window(oiv_stock_path, valid_target_ts[0], eff_ts)
    opt_peers["symbol"] = opt_peers["symbol"].astype(str).str.strip().str.upper()
    opt_peers = opt_peers[opt_peers["symbol"] != sym].copy()

    sym_opt_rows: list[dict[str, Any]] = []
    for d_ts in valid_target_ts:
        r_opt: dict[str, Any] = {"date": d_ts, "symbol": sym}
        for ocol, wdf in opt_wide_feats.items():
            val = wdf[target_alias].get(d_ts, np.nan) if target_alias in wdf.columns else np.nan
            r_opt[ocol] = float(val) if pd.notna(val) and math.isfinite(float(val)) else np.nan
        sym_opt_rows.append(r_opt)
    sym_opt_df = pd.DataFrame(sym_opt_rows)

    # 3. AlphaPilot PIT Insider, Earnings SUE, Trade-Size & Quality Veto
    cal_dates = [d.date() for d in cal_window]
    variants = _symbol_variants(sym)

    ins_parts: list[pd.DataFrame] = []
    ins_dir = raw_dir / "insider_us"
    if ins_dir.is_dir():
        for ip in sorted(ins_dir.glob("*.parquet")):
            try:
                idf = pq.read_table(ip, filters=[("symbol", "in", variants)]).to_pandas()
                if not idf.empty:
                    idf["symbol"] = sym
                    ins_parts.append(idf)
            except Exception as exc:
                print(f"[WARN] Failed reading insider shard {ip.name} for {sym}: {exc}", file=sys.stderr, flush=True)
                continue
    insider_sym_df = pd.concat(ins_parts, ignore_index=True) if ins_parts else pd.DataFrame(
        columns=[
            "symbol",
            "filing_date",
            "transaction_date",
            "code",
            "shares",
            "price",
            "owner_cik",
            "owner",
            "officer",
            "director",
            "ten_percent_owner",
            "title",
            "direct",
        ]
    )

    earn_p = raw_dir / "earnings_us.parquet"
    if earn_p.is_file():
        try:
            earn_sym_df = pq.read_table(earn_p, filters=[("symbol", "in", variants)]).to_pandas()
            if not earn_sym_df.empty:
                earn_sym_df["symbol"] = sym
        except Exception as exc:
            print(f"[score_single_ticker][WARN] failed reading {earn_p.name} for {sym}: {exc}", file=sys.stderr)
            earn_sym_df = pd.DataFrame()
    else:
        earn_sym_df = pd.DataFrame()

    adv20_d1 = pd.DataFrame({sym: dv_s.rolling(20, min_periods=5).mean().shift(1)}, index=cal_window)
    dd60_d1 = pd.DataFrame(
        {sym: (close_s / close_s.rolling(60, min_periods=15).max() - 1.0).shift(1)},
        index=cal_window,
    )

    fg_insider = build_insider_features(
        insider_sym_df,
        cal_dates,
        [sym],
        adv20_d1_wide=adv20_d1,
        drawdown60_d1_wide=dd60_d1,
        cutoff_date=eff_ts.date(),
    )
    if not earn_sym_df.empty:
        fg_sue = build_earnings_sue_features(earn_sym_df, cal_dates, [sym], cutoff_date=eff_ts.date())
    else:
        nan_w = lambda: pd.DataFrame({sym: np.full(len(cal_window), np.nan, dtype=np.float32)}, index=cal_window)
        fg_sue = {col: nan_w() for col in FG_SUE_COLS}

    has_trade_count = bool(tc_s.notna().sum() >= 15)
    if has_trade_count:
        dv_1 = pd.DataFrame({sym: dv_s}, index=cal_window)
        tc_1 = pd.DataFrame({sym: tc_s}, index=cal_window)
        ret_1 = pd.DataFrame({sym: ret_1d}, index=cal_window)
        fg_ts = build_tradesize_features_from_wide(dv_1, tc_1, ret_1)
    else:
        fg_ts = {}

    orth_peers = _read_parquet_date_window(orth_path, valid_target_ts[0], eff_ts)
    orth_peers["symbol"] = orth_peers["symbol"].astype(str).str.strip().str.upper()
    orth_peers = orth_peers[orth_peers["symbol"] != sym].copy()

    def _as_date_indexed(df_in: pd.DataFrame) -> pd.DataFrame:
        out_df = df_in.copy()
        if "date" in out_df.columns:
            out_df["date"] = pd.to_datetime(out_df["date"]).dt.normalize()
            out_df = out_df.set_index("date")
        else:
            out_df.index = pd.to_datetime(out_df.index).normalize()
        return out_df[~out_df.index.duplicated(keep="last")].sort_index()

    # Check if Stage-3 PIT SEC fundamentals exist for `sym` (with strictly causal ffill on all peers!)
    tm_d1 = _as_date_indexed(pd.read_parquet(tm_path))
    s3_p = stage3_orth_path if stage3_orth_path.is_file() else _pick_file(
        apex_cache_dir, LEGACY_APEX_CACHE, "stage3_orthogonal_panel.parquet"
    )
    veto_coverage = "unverified_out_of_s3"
    qv_by_date: dict[pd.Timestamp, tuple[float, float, float]] = {}
    if s3_p.is_file():
        s3_cols = [
            "date",
            "symbol",
            "pit_fcf_to_assets",
            "pit_accruals_quality",
            "pit_op_margin_ttm",
            "pit_gross_margin_stability",
            "pit_leverage_delta",
        ]
        try:
            s3_sym = pq.read_table(s3_p, columns=s3_cols, filters=[("symbol", "in", variants)]).to_pandas()
        except Exception as exc:
            print(f"[score_single_ticker][WARN] failed reading {s3_p.name} for {sym}: {exc}", file=sys.stderr)
            s3_sym = pd.DataFrame()
        if not s3_sym.empty:
            s3_sym["symbol"] = sym
            s3_sym["date"] = pd.to_datetime(s3_sym["date"]).dt.normalize()
            s3_sym = s3_sym[s3_sym["date"] <= eff_ts].sort_values("date").drop_duplicates("date", keep="last")
            if not s3_sym.empty:
                # Anchor lookback to min(valid_target_ts[0], max_s3_sym_date) - 30d so peers always get latest <= d_ts PIT SEC values
                s3_min_lookback = min(valid_target_ts[0], pd.Timestamp(s3_sym["date"].max())) - pd.Timedelta(days=30)
                s3_peers_raw = _read_parquet_date_window(s3_p, s3_min_lookback, eff_ts, columns=s3_cols)
                s3_peers_raw["symbol"] = s3_peers_raw["symbol"].astype(str).str.strip().str.upper()
                s3_peers_raw = (
                    s3_peers_raw[s3_peers_raw["symbol"] != sym]
                    .sort_values("date", kind="mergesort")
                    .drop_duplicates(["date", "symbol"], keep="last")
                )
                peer_grid = (
                    base_peers[["date", "symbol"]]
                    .drop_duplicates()
                    .sort_values("date", kind="mergesort")
                    .reset_index(drop=True)
                )
                peers_ff = pd.merge_asof(
                    peer_grid,
                    s3_peers_raw,
                    on="date",
                    by="symbol",
                    direction="backward",
                )
                sym_grid = pd.DataFrame({"date": valid_target_ts, "symbol": sym}).sort_values("date", kind="mergesort")
                sym_ff = pd.merge_asof(
                    sym_grid,
                    s3_sym.sort_values("date", kind="mergesort"),
                    on="date",
                    by="symbol",
                    direction="backward",
                )
                qv_all = build_one_sided_quality_veto(pd.concat([peers_ff, sym_ff], ignore_index=True), tm_d1)
                qv_sym = qv_all[qv_all["symbol"] == sym]
                for _, qr in qv_sym.iterrows():
                    qv_by_date[pd.Timestamp(qr["date"]).normalize()] = (
                        float(qr["pit_fragile_score"]),
                        float(qr["pit_quality_veto"]),
                        float(qr["pit_fragile_x_rate_shock"]),
                    )
                veto_coverage = "pit_sec_10q_verified"

    ts_med_by_col: dict[str, dict[pd.Timestamp, float]] = {}
    for tscol in ("ats_log_20d", "ats_ratio_5_60", "ats_ret_corr_20d", "retail_frenzy_flag", "trade_count_surge_5_60"):
        if tscol in orth_peers.columns:
            ts_med_by_col[tscol] = orth_peers.groupby("date")[tscol].median().to_dict()

    sym_orth_rows: list[dict[str, Any]] = []
    for d_ts in valid_target_ts:
        frag_v, veto_v, inter_v = qv_by_date.get(d_ts, (0.0, 0.0, 0.0))
        row_o: dict[str, Any] = {
            "date": d_ts,
            "symbol": sym,
            "pit_fragile_score": frag_v,
            "pit_quality_veto": veto_v,
            "pit_fragile_x_rate_shock": inter_v,
        }
        for fdict in (fg_insider, fg_sue):
            for col, wdf in fdict.items():
                val = wdf[sym].get(d_ts, np.nan)
                row_o[col] = float(val) if pd.notna(val) and math.isfinite(float(val)) else np.nan
        for tscol in ("ats_log_20d", "ats_ratio_5_60", "ats_ret_corr_20d", "retail_frenzy_flag", "trade_count_surge_5_60"):
            if tscol in fg_ts:
                val = fg_ts[tscol][sym].get(d_ts, np.nan)
                row_o[tscol] = float(val) if pd.notna(val) and math.isfinite(float(val)) else float(ts_med_by_col.get(tscol, {}).get(d_ts, 0.0))
            else:
                row_o[tscol] = float(ts_med_by_col.get(tscol, {}).get(d_ts, 0.0))
        sym_orth_rows.append(row_o)
    sym_orth_df = pd.DataFrame(sym_orth_rows)

    for c in sym_orth_df.columns:
        if c in orth_peers.columns and sym_orth_df[c].dtype != orth_peers[c].dtype:
            with contextlib.suppress(TypeError, ValueError):
                sym_orth_df[c] = sym_orth_df[c].astype(orth_peers[c].dtype)
    for c in sym_opt_df.columns:
        if c in opt_peers.columns and sym_opt_df[c].dtype != opt_peers[c].dtype:
            with contextlib.suppress(TypeError, ValueError):
                sym_opt_df[c] = sym_opt_df[c].astype(opt_peers[c].dtype)

    # 4. Assemble combined (514 + 1) panel & run SuperCore + US Apex inference
    comb_base = pd.concat([base_peers, sym_base_df], ignore_index=True)
    comb_orth = pd.concat([orth_peers, sym_orth_df], ignore_index=True)
    comb_opt = pd.concat([opt_peers, sym_opt_df], ignore_index=True)

    infer_panel = (
        comb_base.merge(comb_orth, on=["date", "symbol"], how="left")
        .merge(comb_opt, on=["date", "symbol"], how="left")
        .sort_values(["date", "symbol"])
        .reset_index(drop=True)
    )

    ms = _as_date_indexed(pd.read_parquet(ms_p))
    mkt_iv = _as_date_indexed(pd.read_parquet(mkt_iv_p))
    iv_new_cols = [c for c in mkt_iv.columns if c not in ms.columns]
    tm_new_cols = [c for c in tm_d1.columns if c not in ms.columns and c not in mkt_iv.columns]
    mkt_all = ms.join(mkt_iv[iv_new_cols], how="left").join(tm_d1[tm_new_cols], how="left").sort_index()
    mkt_all = mkt_all[mkt_all.index <= eff_ts]

    sc_preds = _infer_overnight_models_on_dates(
        infer_panel,
        mkt_all,
        valid_target_ts,
        models_dir=models_dir,
    )
    sc_signals = _compose_overnight_signals_df(
        base_df=comb_base,
        preds_df=sc_preds,
        orth_df=comb_orth,
        opt_beta_skew_df=comb_opt[["date", "symbol", "opt_beta_skew_60"]],
    )

    apex_signals = _infer_us_apex_on_dates(
        comb_base,
        ms[ms.index <= eff_ts],
        valid_target_ts,
        apex_models_dir=apex_models_dir,
    )

    # 5. Compute cross-sectional ranks across the 515-stock universe per date
    sc_signals = sc_signals.sort_values(["date", "score_supercore", "symbol"], ascending=[True, False, True]).reset_index(drop=True)
    sc_signals["rank"] = sc_signals.groupby("date").cumcount() + 1
    sc_signals["universe_size"] = sc_signals.groupby("date")["symbol"].transform("count")

    for sub_col, rk_name in (
        ("z_rule_35", "rule_rank"),
        ("z_tree_mh_35", "tree_rank"),
        ("z_mg20_ap_30", "neural_rank"),
    ):
        sc_signals[rk_name] = (
            sc_signals.groupby("date")[sub_col]
            .rank(ascending=False, method="min")
            .astype(int)
        )

    apex_signals["date_iso"] = pd.to_datetime(apex_signals["date"]).dt.strftime("%Y-%m-%d")
    apex_signals = apex_signals.sort_values(["date_iso", "apex_ens", "symbol"], ascending=[True, False, True]).reset_index(drop=True)
    apex_signals["apex_rank"] = apex_signals.groupby("date_iso").cumcount() + 1

    sc_sym = sc_signals[sc_signals["symbol"] == sym].sort_values("date").reset_index(drop=True)
    ap_sym = apex_signals[apex_signals["symbol"] == sym].sort_values("date_iso").reset_index(drop=True)
    base_sym_sorted = sym_base_df.assign(date_iso=sym_base_df["date"].dt.strftime("%Y-%m-%d")).set_index("date_iso")

    if sc_sym.empty:
        raise SingleTickerScoreError(f"推理完成后未生成标的 {sym} 的超核信号记录")

    last_sc = sc_sym.iloc[-1]
    ap_by_d = ap_sym.set_index("date_iso")
    last_ap = ap_by_d.loc[eff_iso] if eff_iso in ap_by_d.index else None
    last_base = base_sym_sorted.loc[eff_iso]

    univ_n = int(last_sc["universe_size"])
    rk = int(last_sc["rank"])
    pct_top = round(rk / max(univ_n, 1) * 100.0, 2)
    pct_beat = round((univ_n - rk) / max(univ_n - 1, 1) * 100.0, 1)

    ap_rk = int(last_ap["apex_rank"]) if last_ap is not None else None
    ap_pct_top = round(ap_rk / max(univ_n, 1) * 100.0, 2) if ap_rk is not None else None

    hist_dates = sc_sym["date"].tolist()
    hist_close = [_safe_float(base_sym_sorted.loc[d, "close"], 2) if d in base_sym_sorted.index else None for d in hist_dates]
    hist_sc = [_safe_float(v, 4) for v in sc_sym["score_supercore"].tolist()]
    hist_sc_rk = [int(v) for v in sc_sym["rank"].tolist()]
    hist_ap = [_safe_float(ap_by_d.loc[d, "apex_ens"], 4) if d in ap_by_d.index else None for d in hist_dates]
    hist_ap_rk = [int(ap_by_d.loc[d, "apex_rank"]) if d in ap_by_d.index else None for d in hist_dates]
    hist_veto = [bool(v) for v in sc_sym["is_quality_vetoed"].tolist()]

    fundamental_block = _build_live_fundamental_block(
        sym=sym,
        profile=profile,
        eff_ts=eff_ts,
        eff_iso=eff_iso,
        valid_target_ts=valid_target_ts,
        infer_panel=infer_panel,
        sc_signals=sc_signals,
        mkt_all=mkt_all,
        cache_dir=cache_dir,
        models_dir=models_dir,
        raw_dir=raw_dir,
        allow_network=allow_network,
        ticker_close_series=close_s,
        wide_close_path=wc_p,
    )

    elapsed_ms = int(round((time.monotonic() - t0) * 1000.0))
    return {
        "symbol": sym,
        "company_name": profile["company_name"],
        "is_etf": profile["is_etf"],
        "as_of": eff_iso,
        "ready": True,
        "found_in_pool": was_in_pool,
        "can_live_score": True,
        "source": "live_inference",
        "bar_source": bar_source,
        "veto_coverage": veto_coverage,
        "has_earnings_sue": not earn_sym_df.empty,
        "has_insider_filings": not insider_sym_df.empty,
        "has_trade_count": has_trade_count,
        "elapsed_ms": elapsed_ms,
        "close": _safe_float(last_base["close"], 2),
        "universe_size": univ_n,
        "is_top_pick": (
            rk <= 5
            and not bool(last_sc["is_quality_vetoed"])
            and veto_coverage != "unverified_out_of_s3"
        ),
        "supercore": {
            "score_supercore": _safe_float(last_sc["score_supercore"], 4),
            "score_raw_pre_veto": _safe_float(last_sc["score_raw_pre_veto"], 4),
            "rank": rk,
            "universe_size": univ_n,
            "top_pct": pct_top,
            "beat_pct": pct_beat,
            "z_rule_35": _safe_float(last_sc["z_rule_35"], 4),
            "z_tree_mh_35": _safe_float(last_sc["z_tree_mh_35"], 4),
            "z_mg20_ap_30": _safe_float(last_sc["z_mg20_ap_30"], 4),
            "rule_rank": int(last_sc["rule_rank"]),
            "tree_rank": int(last_sc["tree_rank"]),
            "neural_rank": int(last_sc["neural_rank"]),
            "is_quality_vetoed": bool(last_sc["is_quality_vetoed"]),
            "pit_fragile_score": _safe_float(last_sc["pit_fragile_score"], 2),
            "sue_std_8q": _safe_float(last_sc["sue_std_8q"], 3),
            "ins_buy_owners_60d": _safe_float(last_sc["ins_buy_owners_60d"], 0),
            "ins_net_dollar_to_dv_90d": _safe_float(last_sc["ins_net_dollar_to_dv_90d"], 4),
            "ats_ratio_5_60": _safe_float(last_sc["ats_ratio_5_60"], 3),
            "opt_beta_skew_60": _safe_float(last_sc["opt_beta_skew_60"], 3),
        },
        "fundamental": fundamental_block,
        "apex": {
            "apex_ens": _safe_float(last_ap["apex_ens"], 4) if last_ap is not None else None,
            "rank": ap_rk,
            "universe_size": univ_n,
            "top_pct": ap_pct_top,
            "zero_ml_rule_z": _safe_float(last_ap["zero_ml_rule_z"], 4) if last_ap is not None else None,
            "trees_mono_z": _safe_float(last_ap["trees_mono_z"], 4) if last_ap is not None else None,
            "pred_master_gate_z": _safe_float(last_ap["pred_master_gate_z"], 4) if last_ap is not None else None,
            "beta_spy_60": _safe_float(last_base["beta_spy_60"], 3),
            "fip_cont_60d": _safe_float(last_base["fip_cont_60d"], 3),
            "idio_mom_120d": _safe_float(last_base["idio_mom_120d"], 3),
            "mom_252_21": _safe_float(last_base["mom_252_21"], 3),
            "sharpe_mom_120d": _safe_float(last_base["sharpe_mom_120d"], 3),
            "high_252_ratio": _safe_float(last_base["high_252_ratio"], 3),
            "fb_sent_20d": _safe_float(last_base["fb_sent_20d"], 3),
            "fb_sent_accel": _safe_float(last_base["fb_sent_accel"], 3),
            "earn_pead_score": _safe_float(last_base["earn_pead_score"], 3),
            "anal_fb_60d": _safe_float(last_base["anal_fb_60d"], 3),
        },
        "intraday_short": None,
        "history": {
            "dates": hist_dates,
            "close": hist_close,
            "score_supercore": hist_sc,
            "supercore_rank": hist_sc_rk,
            "apex_ens": hist_ap,
            "apex_rank": hist_ap_rk,
            "is_quality_vetoed": hist_veto,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="On-demand SuperCore + US Apex single-ticker live scorer")
    parser.add_argument("--symbol", required=True, help="US stock ticker (e.g. BABA, SOFI, IONQ, NVDA)")
    parser.add_argument("--as-of", default=None, help="Target signal date YYYY-MM-DD (defaults to latest)")
    parser.add_argument("--history-days", type=int, default=60, help="Trailing trading days to score (1..252)")
    parser.add_argument("--cache-dir", default=None, help="Override SuperCore cache dir")
    parser.add_argument("--models-dir", default=None, help="Override SuperCore models dir")
    parser.add_argument("--apex-cache-dir", default=None, help="Override US Apex cache dir")
    parser.add_argument("--apex-models-dir", default=None, help="Override US Apex models dir")
    parser.add_argument("--no-network", action="store_true", help="Disable HTTP fallback bar fetcher")
    parser.add_argument("--out-json", default=None, help="Write JSON output to file instead of stdout")
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        res = score_single_ticker(
            args.symbol,
            as_of=args.as_of,
            history_days=args.history_days,
            cache_dir=Path(args.cache_dir).expanduser() if args.cache_dir else DEFAULT_SUPERCORE_CACHE_DIR,
            models_dir=Path(args.models_dir).expanduser() if args.models_dir else DEFAULT_SUPERCORE_MODELS_DIR,
            apex_cache_dir=Path(args.apex_cache_dir).expanduser() if args.apex_cache_dir else LEGACY_APEX_CACHE,
            apex_models_dir=Path(args.apex_models_dir).expanduser() if args.apex_models_dir else DEFAULT_APEX_MODELS_DIR,
            allow_network=not args.no_network,
        )
    except (ValueError, SingleTickerScoreError, SuperCoreRefreshError) as exc:
        err_payload = {"ok": False, "error": str(exc)}
        if args.out_json:
            from cn_data_hub import io as hub_io

            hub_io.write_text_atomic(args.out_json, json.dumps(err_payload, ensure_ascii=False))
        else:
            sys.stdout.write(json.dumps(err_payload, ensure_ascii=False) + "\n")
        return 2

    txt = json.dumps(res, ensure_ascii=False)
    if args.out_json:
        from cn_data_hub import io as hub_io

        hub_io.write_text_atomic(args.out_json, txt)
    else:
        sys.stdout.write(txt + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
