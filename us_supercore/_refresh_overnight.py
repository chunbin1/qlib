"""Incremental AlphaPilot feature builder and overnight refresh pipeline for US SuperCore."""
from __future__ import annotations

import datetime as dt
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

_QLIB_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_QLIB_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_QLIB_REPO_ROOT))

from us_apex.daily_refresh import _build_opt_iv_features_for_refresh
from us_data_hub.v1.alphapilot_us import (
    build_earnings_sue_features,
    build_insider_features,
    build_one_sided_quality_veto,
    build_tradesize_features_from_wide,
    build_treasury_macro_d1,
)
from us_data_hub.v1.hub import (
    DEFAULT_US_HUB_ROOT,
    LEGACY_APEX_CACHE,
    build_us_hub,
    verify_us_manifest,
)
from us_supercore._refresh_common import (
    DEFAULT_STAGE3_ORTH_PATH,
    DEFAULT_STAGE4_ROOT,
    DEFAULT_SUPERCORE_CACHE_DIR,
    DEFAULT_SUPERCORE_MODELS_DIR,
    OPT_IV_STOCK_COLS,
    OVERNIGHT_SIGNAL_COLS,
    OVERNIGHT_START_DATE,
    ZERO_ML_RULE_COLS,
    SuperCoreRefreshError,
    _atomic_to_parquet,
    _next_us_trading_day,
    _norm_iso,
    _publish_to_cache_and_hub,
    _record_status,
    _sync_model_meta_dates,
)
from us_supercore._refresh_inference import (
    _build_macro_gate_df,
    _compose_overnight_signals_df,
    _infer_overnight_models_on_dates,
)
from us_supercore._refresh_install import download_alphapilot_incremental
from us_supercore._refresh_pipelines import run_fundamental_refresh


def _build_incremental_alphapilot_features(
    *,
    raw_dir: Path,
    apex_panel_keys: pd.DataFrame,
    wide_close: pd.DataFrame,
    wide_vol: pd.DataFrame,
    stage3_orth_panel: pd.DataFrame,
    cutoff_date: dt.date | None = None,
    tradesize_min_date: pd.Timestamp | None = None,
    max_treasury_lag_cal_days: int = 5,
    include_next_td: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Build strictly PIT AlphaPilot stock features & Treasury/Macro D-1 panel on `apex_panel_keys` calendar.

    When `include_next_td` is supplied (strictly > latest observed trading day), appends one causal next-trading-day
    effective row computed strictly from `<= latest_obs_date` (or `<= cutoff_date`) EOD inputs so live 09:35 ET
    morning inference on T+1 reads true D-1 (not D-2) features with zero lookahead.
    """
    obs_cal_ts = sorted(pd.to_datetime(apex_panel_keys["date"]).dt.normalize().unique())
    if cutoff_date is not None:
        obs_cal_ts = [t for t in obs_cal_ts if pd.Timestamp(t).date() <= cutoff_date]
    if not obs_cal_ts:
        raise SuperCoreRefreshError("Empty calendar in _build_incremental_alphapilot_features")
    obs_calendar_dates = [pd.Timestamp(t).date() for t in obs_cal_ts]
    eff_raw_cutoff = cutoff_date if cutoff_date is not None else obs_calendar_dates[-1]

    next_ts_norm: pd.Timestamp | None = None
    if include_next_td is not None:
        cand_next = pd.Timestamp(include_next_td).normalize()
        if cand_next > obs_cal_ts[-1]:
            next_ts_norm = cand_next

    cal_ts = list(obs_cal_ts) + ([next_ts_norm] if next_ts_norm is not None else [])
    calendar_dates = [pd.Timestamp(t).date() for t in cal_ts]
    cal_index = pd.DatetimeIndex(cal_ts, name="date")
    apex_symbols = sorted(apex_panel_keys["symbol"].astype(str).unique().tolist())

    def _concat_dir(sub_name: str) -> pd.DataFrame:
        pdir = raw_dir / sub_name
        files = sorted(pdir.glob("*.parquet")) if pdir.is_dir() else []
        if not files:
            raise SuperCoreRefreshError(f"Missing AlphaPilot raw directory/files: {pdir}")
        return pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)

    treasury_df = _concat_dir("treasury_1d_us")
    macro_df = _concat_dir("macro_1d_us")
    insider_df = _concat_dir("insider_us")
    earn_p = raw_dir / "earnings_us.parquet"
    if not earn_p.is_file():
        raise SuperCoreRefreshError(f"Missing AlphaPilot raw file: {earn_p}")
    earnings_df = pd.read_parquet(earn_p)

    # Freshness audit on raw AlphaPilot Treasury trade_date (prevent silent stale ffill)
    tr_dates_s = pd.to_datetime(treasury_df["trade_date"], errors="coerce").dropna()
    tr_dates_s = tr_dates_s[tr_dates_s.dt.date <= eff_raw_cutoff]
    if tr_dates_s.empty:
        raise SuperCoreRefreshError("AlphaPilot treasury_1d_us has no valid trade_date rows (fail-closed)")
    tr_raw_max = tr_dates_s.max().date()
    ref_d_prev = obs_calendar_dates[-2] if len(obs_calendar_dates) >= 2 else obs_calendar_dates[-1]
    min_ok_tr_date = ref_d_prev - dt.timedelta(days=int(max_treasury_lag_cal_days))
    if tr_raw_max < min_ok_tr_date:
        raise SuperCoreRefreshError(
            f"AlphaPilot treasury_1d_us stale: raw_max={tr_raw_max.isoformat()} < required>={min_ok_tr_date.isoformat()} "
            f"(latest_td={obs_calendar_dates[-1].isoformat()}, prev_td={ref_d_prev.isoformat()})"
        )

    # 1. Treasury & Macro strictly D-1 (raw inputs capped <= eff_raw_cutoff; shifted onto next_ts_norm causally)
    tm_d1 = build_treasury_macro_d1(treasury_df, macro_df, calendar_dates, cutoff_date=eff_raw_cutoff)

    # 2. Insider & SUE strictly PIT
    wc = wide_close.copy()
    wv = wide_vol.copy()
    wc.index = pd.to_datetime(wc.index).normalize()
    wv.index = pd.to_datetime(wv.index).normalize()
    wc = wc[wc.index <= pd.Timestamp(eff_raw_cutoff)]
    wv = wv[wv.index <= pd.Timestamp(eff_raw_cutoff)]
    wc_a = wc.reindex(index=cal_index, columns=apex_symbols)
    wv_a = wv.reindex(index=cal_index, columns=apex_symbols)
    adv20_d1 = (wc_a * wv_a).rolling(20, min_periods=10).mean().shift(1)
    dd60_d1 = (wc_a / wc_a.rolling(60, min_periods=20).max() - 1.0).shift(1)

    fg_insider = build_insider_features(
        insider_df,
        calendar_dates,
        apex_symbols,
        adv20_d1_wide=adv20_d1,
        drawdown60_d1_wide=dd60_d1,
        cutoff_date=eff_raw_cutoff,
    )
    fg_sue = build_earnings_sue_features(earnings_df, calendar_dates, apex_symbols, cutoff_date=eff_raw_cutoff)

    # 3. Trade-size microstructure strictly D-1 (max window 60td + 1td lag -> 180 calendar days buffer is exact)
    kline_dir = raw_dir / "kline_1d_us"
    kfiles = sorted(kline_dir.glob("*.parquet")) if kline_dir.is_dir() else []
    if not kfiles:
        raise SuperCoreRefreshError(f"Missing AlphaPilot kline_1d_us files in {kline_dir}")
    sym_set = set(apex_symbols)
    kl_parts: list[pd.DataFrame] = []
    min_kline_ts = (
        tradesize_min_date - pd.Timedelta(days=180)
        if tradesize_min_date is not None
        else cal_index[0] - pd.Timedelta(days=120)
    )
    for kf in kfiles:
        if kf.stem.isdigit() and int(kf.stem) < min_kline_ts.year:
            continue
        kdf = pd.read_parquet(kf, columns=["datetime", "coin", "close", "volume", "trade_count", "vwap"])
        kdf = kdf[kdf["coin"].isin(sym_set)].copy()
        if kdf.empty:
            continue
        kdf["date"] = pd.to_datetime(kdf["datetime"]).dt.normalize()
        if tradesize_min_date is not None:
            kdf = kdf[kdf["date"] >= min_kline_ts]
        kdf = kdf[kdf["date"] <= pd.Timestamp(eff_raw_cutoff)]
        if not kdf.empty:
            kl_parts.append(kdf[["date", "coin", "close", "volume", "trade_count", "vwap"]])

    if not kl_parts:
        raise SuperCoreRefreshError("No matching Apex symbols found in AlphaPilot kline_1d_us")
    kl = pd.concat(kl_parts, ignore_index=True).drop_duplicates(["date", "coin"], keep="last")
    kl["dv"] = np.where(
        np.isfinite(kl["vwap"]) & (kl["vwap"] > 0),
        kl["vwap"] * kl["volume"],
        kl["close"] * kl["volume"],
    )
    dv_wide = kl.pivot(index="date", columns="coin", values="dv").reindex(index=cal_index, columns=apex_symbols)
    tc_wide = kl.pivot(index="date", columns="coin", values="trade_count").reindex(index=cal_index, columns=apex_symbols)
    adj_ret_wide = wc_a.pct_change(fill_method=None)
    fg_ts = build_tradesize_features_from_wide(dv_wide, tc_wide, adj_ret_wide)

    # Assemble long stock table matching apex_panel_keys (+ causal next_ts_norm keys for live morning D-1)
    keys = apex_panel_keys[["date", "symbol"]].copy()
    keys["date"] = pd.to_datetime(keys["date"]).dt.normalize()
    keys["symbol"] = keys["symbol"].astype(str)
    keys = keys[keys["date"] <= pd.Timestamp(eff_raw_cutoff)].reset_index(drop=True)
    if next_ts_norm is not None:
        last_obs_syms = sorted(keys.loc[keys["date"] == obs_cal_ts[-1], "symbol"].unique().tolist())
        if last_obs_syms:
            next_keys = pd.DataFrame({"date": next_ts_norm, "symbol": last_obs_syms})
            keys = pd.concat([keys, next_keys], ignore_index=True)

    d_pos = {ts: i for i, ts in enumerate(cal_index)}
    s_pos = {s: j for j, s in enumerate(apex_symbols)}
    ti = keys["date"].map(d_pos).to_numpy(dtype=np.int64)
    si = keys["symbol"].map(s_pos).to_numpy(dtype=np.int64)

    stock_orth = keys.copy()
    for feat_dict in (fg_insider, fg_sue, fg_ts):
        for col, wdf in feat_dict.items():
            arr = wdf.to_numpy(dtype=np.float32)
            stock_orth[col] = arr[ti, si]

    # 4. One-sided PIT quality veto (causal forward-fill of quarterly SEC filings <= eff_raw_cutoff)
    s3_cols = [
        "date",
        "symbol",
        "pit_fcf_to_assets",
        "pit_accruals_quality",
        "pit_op_margin_ttm",
        "pit_gross_margin_stability",
        "pit_leverage_delta",
    ]
    s3 = stage3_orth_panel[s3_cols].copy()
    s3["date"] = pd.to_datetime(s3["date"]).dt.normalize()
    s3["symbol"] = s3["symbol"].astype(str)
    s3 = s3[s3["date"] <= pd.Timestamp(eff_raw_cutoff)]

    # Align s3 fundamentals onto active PIT keys with strictly causal per-symbol ffill bounded by 400td (~18m staleness gate)
    s3_merged = keys.merge(s3.drop_duplicates(["date", "symbol"], keep="last"), on=["date", "symbol"], how="left")
    s3_merged = s3_merged.sort_values(["symbol", "date"])
    for fc in s3_cols[2:]:
        s3_merged[fc] = s3_merged.groupby("symbol", sort=False)[fc].ffill(limit=400)
    s3_merged = s3_merged.sort_values(["date", "symbol"]).reset_index(drop=True)
    s3_merged["in_univ"] = True

    qv = build_one_sided_quality_veto(s3_merged, tm_d1)
    stock_orth = stock_orth.merge(qv, on=["date", "symbol"], how="left")
    return stock_orth, tm_d1, tr_raw_max.isoformat()


def _resolve_overnight_oos_safe_start(models_dir: Path, cache_dir: Path) -> str | None:
    """Resolve strict OOS floor (`max(fold_start)` / `> train_end`) for Stage 4 overnight weights."""
    import json

    starts: list[str] = []
    meta_cands = (
        models_dir / "supercore_model_meta.json",
        cache_dir / "supercore_model_meta.json",
    )
    for mp in meta_cands:
        if not mp.is_file():
            continue
        try:
            doc = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"[WARN] Failed reading {mp.name}: {exc}", file=sys.stderr, flush=True)
            continue
        for k in ("oos_safe_start", "first_valid_live_score_date", "last_fold_start"):
            v = str(doc.get(k) or "").strip()
            if v:
                starts.append(_norm_iso(v))
        folds = doc.get("folds") or {}
        if isinstance(folds, dict):
            for info in folds.values():
                if isinstance(info, dict):
                    lf = info.get("last_fold") if isinstance(info.get("last_fold"), dict) else info
                    for fk in ("fold_start", "test_start"):
                        fv = str(lf.get(fk) or "").strip()
                        if fv:
                            starts.append(_norm_iso(fv))
    for tm_p in sorted(models_dir.glob("*/trees_meta.json")):
        try:
            tm = json.loads(tm_p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"[WARN] Failed reading {tm_p.name}: {exc}", file=sys.stderr, flush=True)
            continue
        for fk in ("fold_start", "test_start"):
            fv = str(tm.get(fk) or "").strip()
            if fv:
                starts.append(_norm_iso(fv))
    return max(starts) if starts else None


def run_overnight_refresh(
    *,
    as_of: str | None = None,
    skip_download: bool = False,
    recompute_dates: Sequence[str] | None = None,
    allow_insample: bool = False,
    cache_dir: Path = DEFAULT_SUPERCORE_CACHE_DIR,
    models_dir: Path = DEFAULT_SUPERCORE_MODELS_DIR,
    apex_cache_dir: Path = LEGACY_APEX_CACHE,
    stage4_root: Path = DEFAULT_STAGE4_ROOT,
    stage3_orth_path: Path = DEFAULT_STAGE3_ORTH_PATH,
    alphapilot_raw_dir: Path | None = None,
    hub_root: Path | None = DEFAULT_US_HUB_ROOT,
    sync_hub: bool = True,
    fetch_fn: Callable[[str, Path, int], None] | None = None,
) -> dict[str, Any]:
    """Incremental overnight refresh: AlphaPilot download -> PIT features -> Last-fold inference -> Atomic merge."""
    t0 = time.time()
    cache_dir = Path(cache_dir).expanduser()
    models_dir = Path(models_dir).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = Path(alphapilot_raw_dir).expanduser() if alphapilot_raw_dir is not None else (cache_dir / "alphapilot_raw")
    seed_raw_dir = stage4_root / "alphapilot" / "raw"

    ov_path = cache_dir / "supercore_overnight_signals.parquet"

    try:
        # 1. Download AlphaPilot incremental data (fail-closed on network/parquet error; NO silent stage4 raw fallback!)
        dl_info: dict[str, Any] = {}
        if not skip_download:
            dl_info = download_alphapilot_incremental(raw_dir, seed_raw_dir=seed_raw_dir, fetch_fn=fetch_fn)
        else:
            if not (raw_dir / "earnings_us.parquet").is_file():
                raise SuperCoreRefreshError(
                    f"Missing local AlphaPilot raw cache in {raw_dir} under --skip-download (refusing silent fallback to stage4 raw)"
                )

        # 2. Load read-only upstream Apex panel, wide bars, market_state, market_opt_iv_d1
        panel_p = apex_cache_dir / "us_apex_panel.parquet"
        wc_p = apex_cache_dir / "wide_close.parquet"
        wv_p = apex_cache_dir / "wide_vol.parquet"
        ms_p = apex_cache_dir / "market_state.parquet"
        iv_p = apex_cache_dir / "market_opt_iv_d1.parquet"
        s3_p = stage3_orth_path if stage3_orth_path.is_file() else (apex_cache_dir / "stage3_orthogonal_panel.parquet")
        for req_p in (panel_p, wc_p, wv_p, ms_p, iv_p, s3_p):
            if not req_p.is_file():
                raise SuperCoreRefreshError(f"Missing required upstream file: {req_p}")

        base_cols = [
            "date", "symbol", "vol_20d", "log_dv_20d",
            "idio_mom_120d", "fip_cont_60d", "fip_cont_120d", "mom_252_21", "sharpe_mom_120d",
            "high_252_ratio", "m5_late_early_diff_20d_fill", "anal_fb_60d", "fb_sent_20d",
            "fb_sent_accel", "earn_pead_score", "earn_fb_decay", "m5_amihud_20d_fill",
            "ivol_60d", "max_ret_20d",
        ]
        avail_panel = set(pq.read_schema(panel_p).names)
        missing_base = [c for c in base_cols if c not in avail_panel]
        if missing_base:
            raise SuperCoreRefreshError(f"Upstream us_apex_panel missing required columns: {missing_base}")

        apex_panel = pd.read_parquet(panel_p, columns=base_cols)
        apex_panel["date"] = pd.to_datetime(apex_panel["date"]).dt.normalize()
        apex_panel["symbol"] = apex_panel["symbol"].astype(str)
        cutoff_dt = pd.Timestamp(_norm_iso(as_of)).date() if as_of else None
        if cutoff_dt is not None:
            apex_panel = apex_panel[apex_panel["date"] <= pd.Timestamp(cutoff_dt)].copy()
        if apex_panel.empty:
            raise SuperCoreRefreshError(f"Upstream us_apex_panel empty after cutoff {cutoff_dt}")

        latest_apex_d = apex_panel["date"].max().strftime("%Y-%m-%d")
        if as_of and latest_apex_d < _norm_iso(as_of):
            raise SuperCoreRefreshError(
                f"Upstream us_apex_panel stale: latest={latest_apex_d} < requested as_of={_norm_iso(as_of)}"
            )

        wide_close = pd.read_parquet(wc_p)
        wide_vol = pd.read_parquet(wv_p)
        ms = pd.read_parquet(ms_p)
        ms.index = pd.to_datetime(ms.index).normalize()
        iv_d1 = pd.read_parquet(iv_p)
        iv_d1.index = pd.to_datetime(iv_d1.index).normalize()
        if cutoff_dt is not None:
            ms = ms[ms.index <= pd.Timestamp(cutoff_dt)]
            iv_d1 = iv_d1[iv_d1.index <= pd.Timestamp(cutoff_dt)]

        latest_iv_d = iv_d1.index.max().strftime("%Y-%m-%d") if not iv_d1.empty else ""
        if latest_iv_d < latest_apex_d:
            raise SuperCoreRefreshError(
                f"Upstream market_opt_iv_d1 stale: latest={latest_iv_d} < us_apex_panel={latest_apex_d}"
            )

        # Determine target dates needing incremental inference (Append-Only + anti-insample backfill guard)
        ov_old = pd.read_parquet(ov_path) if ov_path.is_file() else pd.DataFrame(columns=list(OVERNIGHT_SIGNAL_COLS))
        max_existing_d = str(ov_old["date"].max()) if not ov_old.empty else ""
        all_panel_dates = sorted(d for d in apex_panel["date"].unique() if d >= pd.Timestamp(OVERNIGHT_START_DATE))
        oos_safe_start = _resolve_overnight_oos_safe_start(models_dir, cache_dir)

        if recompute_dates:
            req_isos = sorted({_norm_iso(d) for d in recompute_dates})
            if not allow_insample and oos_safe_start is not None:
                bad_in = [d for d in req_isos if d < oos_safe_start]
                if bad_in:
                    raise SuperCoreRefreshError(
                        f"拒绝用 last-fold 权重重算 Stage 4 样本内历史日期 {bad_in} "
                        f"(< oos_safe_start={oos_safe_start}，fail-closed；如需调试请显式传 allow_insample=True)"
                    )
            req_set = {pd.Timestamp(d).normalize() for d in req_isos}
            target_dates = [d for d in all_panel_dates if d in req_set]
            if not target_dates:
                raise SuperCoreRefreshError(f"None of requested recompute_dates found in panel: {recompute_dates}")
        elif not max_existing_d:
            if not allow_insample and oos_safe_start is not None:
                raise SuperCoreRefreshError(
                    f"缺少 18 折 walk-forward 样本外种子表 {ov_path}，拒绝使用 last-fold 生产权重回填历史样本内区间"
                    f"（oos_safe_start={oos_safe_start}，fail-closed）"
                )
            target_dates = all_panel_dates
        else:
            target_dates = [d for d in all_panel_dates if d.strftime("%Y-%m-%d") > max_existing_d]
            if not allow_insample and oos_safe_start is not None:
                bad_new = [d.strftime("%Y-%m-%d") for d in target_dates if d.strftime("%Y-%m-%d") < oos_safe_start]
                if bad_new:
                    raise SuperCoreRefreshError(
                        f"拒绝用当前重训权重补算 < oos_safe_start={oos_safe_start} 的历史日期 {bad_new}（防样本内倒灌）"
                    )

        # Build strictly PIT AlphaPilot stock features & Treasury/Macro D-1
        # Extend internal D-1 panels by +1 US trading day (`next_td_ts`) computed strictly from <= latest_apex_d EOD
        # so live 09:35 ET morning inference on T+1 reads true D-1 (not D-2) features with zero lookahead.
        s3_orth = pd.read_parquet(s3_p)
        latest_apex_ts = pd.Timestamp(latest_apex_d).normalize()
        next_td_ts = pd.Timestamp(_next_us_trading_day(latest_apex_ts.date())).normalize()
        ts_min_date = min(target_dates) if target_dates else latest_apex_ts
        stock_orth, tm_d1, treasury_raw_max = _build_incremental_alphapilot_features(
            raw_dir=raw_dir,
            apex_panel_keys=apex_panel[["date", "symbol"]],
            wide_close=wide_close,
            wide_vol=wide_vol,
            stage3_orth_panel=s3_orth,
            cutoff_date=cutoff_dt,
            tradesize_min_date=ts_min_date,
            include_next_td=next_td_ts,
        )

        # Persist fresh strictly-D-1 orthogonal & Opt-IV panels (including next_td_ts) into cache_dir/internal/
        internal_dir = cache_dir / "internal"
        internal_dir.mkdir(parents=True, exist_ok=True)
        _atomic_to_parquet(stock_orth, internal_dir / "alphapilot_stock_orth_d1.parquet")
        _atomic_to_parquet(tm_d1.reset_index(), internal_dir / "market_treasury_macro_d1.parquet")

        internal_oiv_p = internal_dir / "opt_iv_stock_d1.parquet"
        internal_mkt_iv_p = internal_dir / "market_opt_iv_d1.parquet"
        oiv_cols_avail = [c for c in OPT_IV_STOCK_COLS if c in s3_orth.columns]
        if internal_oiv_p.is_file():
            oiv_hist = pd.read_parquet(internal_oiv_p)
        else:
            oiv_hist = s3_orth[["date", "symbol", *oiv_cols_avail]].copy()
        oiv_hist["date"] = pd.to_datetime(oiv_hist["date"]).dt.normalize()
        oiv_hist["symbol"] = oiv_hist["symbol"].astype(str)
        max_oiv_ts = oiv_hist["date"].max() if not oiv_hist.empty else pd.NaT
        oiv_need_dates = sorted(
            set(target_dates)
            | {d for d in all_panel_dates if pd.isna(max_oiv_ts) or d > max_oiv_ts}
            | {next_td_ts}
        )
        wide_iv_feats: dict[str, pd.DataFrame] | None = None
        if oiv_need_dates:
            wc_cut = wide_close.copy()
            wc_cut.index = pd.to_datetime(wc_cut.index).normalize()
            wc_cut = wc_cut[wc_cut.index <= latest_apex_ts]
            # Append one NaN-close row at next_td_ts so `.shift(1)` in _build_opt_iv_features_for_refresh
            # materializes the strictly causal D-1 row for T+1 morning 09:35 ET without reading any T+1 prices.
            wc_ext = wc_cut.reindex(wc_cut.index.union(pd.DatetimeIndex([next_td_ts])))
            mkt_iv_ext, wide_iv_feats, _ = _build_opt_iv_features_for_refresh(
                wc_ext,
                apex_cache_dir / "raw_cboe",
                min_stock_date=min(oiv_need_dates),
            )
            mkt_iv_ext.index.name = "date"
            _atomic_to_parquet(mkt_iv_ext.reset_index(), internal_mkt_iv_p)

            oiv_need_set = set(oiv_need_dates)
            oiv_obs_keys = apex_panel[apex_panel["date"].isin(oiv_need_set)][["date", "symbol"]].drop_duplicates()
            latest_syms = sorted(
                apex_panel.loc[apex_panel["date"] == latest_apex_ts, "symbol"].astype(str).unique().tolist()
            )
            if latest_syms:
                next_oiv_keys = pd.DataFrame({"date": next_td_ts, "symbol": latest_syms})
                oiv_new = (
                    next_oiv_keys.copy()
                    if oiv_obs_keys.empty
                    else pd.concat([oiv_obs_keys, next_oiv_keys], ignore_index=True).drop_duplicates(["date", "symbol"])
                )
            else:
                oiv_new = oiv_obs_keys.copy()
            for col in OPT_IV_STOCK_COLS:
                wdf_o = wide_iv_feats[col]
                ls_o = wdf_o.loc[wdf_o.index.isin(oiv_need_set)].stack().rename(col).reset_index()
                ls_o.columns = ["date", "symbol", col]
                ls_o["date"] = pd.to_datetime(ls_o["date"]).dt.normalize()
                ls_o["symbol"] = ls_o["symbol"].astype(str)
                oiv_new = oiv_new.merge(ls_o, on=["date", "symbol"], how="left")
            oiv_keep = oiv_hist[~oiv_hist["date"].isin(oiv_need_set)]
            oiv_hist = (
                pd.concat([oiv_keep, oiv_new], ignore_index=True)
                .sort_values(["date", "symbol"])
                .drop_duplicates(["date", "symbol"], keep="last")
                .reset_index(drop=True)
            )
            _atomic_to_parquet(oiv_hist, internal_oiv_p)
        elif not internal_oiv_p.is_file():
            _atomic_to_parquet(oiv_hist, internal_oiv_p)

        # Build updated macro gate table (strictly <= latest_apex_d, excluding T+1 morning-only row)
        tm_d1_obs = tm_d1[tm_d1.index <= latest_apex_ts]
        macro_new = _build_macro_gate_df(tm_d1_obs, iv_d1, start_date=OVERNIGHT_START_DATE)
        if cutoff_dt is not None:
            macro_new = macro_new[macro_new["date"] <= cutoff_dt.isoformat()].reset_index(drop=True)

        # If target_dates is empty (already fresh through latest_apex_d), still verify & update macro/status cleanly
        appended_rows = 0
        if target_dates:
            # Reuse wide_iv_feats computed above (strictly causal D-1 <= cutoff_dt)
            assert wide_iv_feats is not None
            t_set = set(target_dates)
            sub_panel = apex_panel[apex_panel["date"].isin(t_set)].copy()
            # Map each opt_beta_* feature cleanly
            for col in OPT_IV_STOCK_COLS:
                wdf = wide_iv_feats[col]
                long_s = (
                    wdf.loc[wdf.index.isin(t_set)]
                    .stack()
                    .rename(col)
                    .reset_index()
                )
                long_s.columns = ["date", "symbol", col]
                long_s["date"] = pd.to_datetime(long_s["date"]).dt.normalize()
                long_s["symbol"] = long_s["symbol"].astype(str)
                sub_panel = sub_panel.merge(long_s, on=["date", "symbol"], how="left")

            # Merge AlphaPilot stock orthogonal features for target_dates
            orth_sub = stock_orth[stock_orth["date"].isin(t_set)].drop_duplicates(["date", "symbol"], keep="last")
            orth_new_cols = ["date", "symbol"] + [c for c in orth_sub.columns if c not in sub_panel.columns]
            sub_panel = sub_panel.merge(orth_sub[orth_new_cols], on=["date", "symbol"], how="left")

            # Assemble combined market state strictly <= max(target_dates)
            tm_new_cols = [c for c in tm_d1.columns if c not in ms.columns and c not in iv_d1.columns]
            mkt_all = ms.join(iv_d1, how="left").join(tm_d1[tm_new_cols], how="left").astype(np.float32)

            preds_new = _infer_overnight_models_on_dates(
                sub_panel, mkt_all, target_dates, models_dir=models_dir
            )
            ov_new_slice = _compose_overnight_signals_df(
                sub_panel[["date", "symbol", *ZERO_ML_RULE_COLS]],
                preds_new,
                orth_sub,
                sub_panel[["date", "symbol", "opt_beta_skew_60"]],
            )
            appended_rows = int(len(ov_new_slice))

            target_iso_set = {d.strftime("%Y-%m-%d") for d in target_dates}
            if not ov_old.empty:
                ov_keep = ov_old[~ov_old["date"].isin(target_iso_set)]
                ov_merged = pd.concat([ov_keep, ov_new_slice], ignore_index=True)
            else:
                ov_merged = ov_new_slice
            ov_merged = (
                ov_merged.sort_values(["date", "symbol"])
                .drop_duplicates(["date", "symbol"], keep="last")
                .reset_index(drop=True)
            )
            _publish_to_cache_and_hub(
                ov_merged, "supercore_overnight_signals.parquet", cache_dir=cache_dir, hub_root=hub_root
            )
            latest_sig_out = str(ov_merged["date"].max())
            ov_trading_days = int(ov_merged["date"].nunique())
        else:
            latest_sig_out = max_existing_d or latest_apex_d
            ov_trading_days = int(ov_old["date"].nunique()) if not ov_old.empty else None

        _publish_to_cache_and_hub(
            macro_new, "supercore_macro_gate_d1.parquet", cache_dir=cache_dir, hub_root=hub_root
        )
        latest_macro_out = str(macro_new["date"].max())
        _sync_model_meta_dates(
            cache_dir=cache_dir,
            hub_root=hub_root,
            latest_signal_date=latest_sig_out,
            trading_days=ov_trading_days,
            latest_macro_date=latest_macro_out,
        )

        # Automatically sync fundamental (`fund_v1`) and/or dynamic (`dyn_v2`) signals when EITHER is installed
        fund_refresh_summary: dict[str, Any] | None = None
        has_fund_v1 = (models_dir / "fund_v1" / "fund_v1_meta.json").is_file() and (
            cache_dir / "supercore_fundamental_signals.parquet"
        ).is_file()
        has_dyn_v2 = (models_dir / "dyn_v2" / "dyn_v2_meta.json").is_file() and (
            cache_dir / "supercore_dynamic_signals.parquet"
        ).is_file()
        if has_fund_v1 or has_dyn_v2:
            fund_refresh_summary = run_fundamental_refresh(
                as_of=as_of,
                recompute_dates=recompute_dates,
                allow_insample=allow_insample,
                cache_dir=cache_dir,
                models_dir=models_dir,
                apex_cache_dir=apex_cache_dir,
                hub_root=hub_root,
                sync_hub=False,
            )

        # Automatically sync supercore_stage5_signals.parquet when installed; propagate degradation clearly!
        stage5_refresh_summary: dict[str, Any] | None = None
        s5_ckpt_dir = models_dir / "stage5_checkpoints"
        if (s5_ckpt_dir / "s5_g4_s5_mg20_5s" / "master_gate_5s.pt").is_file() and (
            cache_dir / "supercore_stage5_signals.parquet"
        ).is_file():
            try:
                from us_supercore._refresh_stage5 import run_stage5_incremental_refresh

                stage5_refresh_summary = run_stage5_incremental_refresh(
                    as_of=as_of,
                    target_dir=cache_dir,
                    supercore_cache_dir=cache_dir,
                    apex_cache_dir=apex_cache_dir,
                    checkpoints_dir=s5_ckpt_dir,
                    skip_download=skip_download,
                )
            except Exception as s5_exc:
                stage5_refresh_summary = {"ok": False, "error": f"{type(s5_exc).__name__}: {s5_exc}"}

        degraded_errors: list[str] = []
        if isinstance(fund_refresh_summary, dict) and fund_refresh_summary.get("dynamic_refresh_status") == "error":
            degraded_errors.append(f"dyn_v2:{fund_refresh_summary.get('dynamic_refresh_error')}")
        if isinstance(stage5_refresh_summary, dict) and stage5_refresh_summary.get("ok") is False:
            degraded_errors.append(f"stage5:{stage5_refresh_summary.get('error')}")
        is_degraded = bool(degraded_errors)
        top_status = "degraded" if is_degraded else "ok"
        top_err = "; ".join(degraded_errors) if is_degraded else None

        sources_freshness = {
            "us_apex_panel": latest_apex_d,
            "market_opt_iv_d1": latest_iv_d,
            "alphapilot_treasury_raw_max": treasury_raw_max,
            "alphapilot_treasury_macro_d1": latest_macro_out,
            "alphapilot_downloaded": list(dl_info.keys()),
        }
        _record_status(
            cache_dir=cache_dir,
            hub_root=hub_root,
            mode="overnight",
            status=top_status,
            latest_signal_date=latest_sig_out,
            latest_macro_date=latest_macro_out,
            sources_freshness=sources_freshness,
            details={
                "degraded": is_degraded,
                "degraded_errors": degraded_errors,
                "target_dates": [d.strftime("%Y-%m-%d") for d in target_dates],
                "appended_rows": appended_rows,
                "macro_rows": int(len(macro_new)),
                "fundamental_refresh": fund_refresh_summary,
                "stage5_refresh": stage5_refresh_summary,
                "elapsed_sec": round(time.time() - t0, 2),
            },
            error=top_err,
        )

        if sync_hub and hub_root is not None:
            build_us_hub(hub_root, supercore_cache=cache_dir, use_lock=True)
            ver = verify_us_manifest(hub_root)
            if not ver.get("ok"):
                raise SuperCoreRefreshError(f"us_hub_v1 manifest verification failed: {ver}")

        return {
            "ok": not is_degraded,
            "status": top_status,
            "degraded": is_degraded,
            "error": top_err,
            "mode": "overnight",
            "target_dates": [d.strftime("%Y-%m-%d") for d in target_dates],
            "appended_rows": appended_rows,
            "latest_signal_date": latest_sig_out,
            "latest_macro_date": latest_macro_out,
            "fundamental_refresh": fund_refresh_summary,
            "stage5_refresh": stage5_refresh_summary,
            "elapsed_sec": round(time.time() - t0, 2),
        }
    except BaseException as exc:
        _record_status(
            cache_dir=cache_dir,
            hub_root=hub_root,
            mode="overnight",
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
        )
        if isinstance(exc, SuperCoreRefreshError):
            raise
        raise SuperCoreRefreshError(f"Overnight refresh failed: {exc}") from exc
