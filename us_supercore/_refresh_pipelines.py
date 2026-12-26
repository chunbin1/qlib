"""Fundamental demand refresh and post-close 5m intraday refresh pipelines for US SuperCore."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

_QLIB_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_QLIB_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_QLIB_REPO_ROOT))

from us_centurion.experiments.stage4_vanguard_v25 import (
    EXIT_SPEC_BY_NAME,
    add_v25_0935_features,
    build_post_close_day_events,
    compute_causal_z_for_day,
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
    INTRADAY_ML_Z_FLOOR,
    INTRADAY_SIGNAL_COLS,
    OVERNIGHT_START_DATE,
    SuperCoreRefreshError,
    _atomic_to_parquet,
    _norm_iso,
    _norm_ymd,
    _publish_to_cache_and_hub,
    _record_status,
    _sync_model_meta_dates,
)
from us_supercore._refresh_inference import (
    _compose_fundamental_signals_df,
    _format_intraday_short_signals,
    _infer_fundamental_models_on_dates,
    _predict_intraday_short_single_day,
)
from us_supercore.fundamental_demand import (
    DEFAULT_STAGE3_CIK_MAP_PATH,
    DEFAULT_STAGE3_FACTS_DIR,
    FUNDAMENTAL_SIGNAL_COLS,
    PIT_DEMAND_RAW_COLS,
    build_pit_demand_panel,
    compute_supply_chain_resonance,
)
from us_supercore.supply_chain_graph import export_supply_chain_map


def _resolve_model_oos_safe_start(
    models_dir: Path,
    *,
    model_subdir: str = "fund_v1",
    file_prefix: str = "fund_v1",
) -> str:
    """Return strict OOS floor (`max(last_fold.fold_start)` across H40/H20/MG) so production weights never score in-sample history."""
    meta_p = Path(models_dir).expanduser() / model_subdir / f"{file_prefix}_meta.json"
    if not meta_p.is_file():
        raise SuperCoreRefreshError(f"Missing {file_prefix} model metadata: {meta_p}")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    folds = meta.get("folds") or {}
    starts: list[str] = []
    req_keys = (f"{file_prefix}_h40", f"{file_prefix}_h20", f"{file_prefix}_mg_5s")
    for key in req_keys:
        lf = (folds.get(key) or {}).get("last_fold") or {}
        fs = str(lf.get("fold_start") or "").strip()
        if fs:
            starts.append(_norm_iso(fs))
    if len(starts) < len(req_keys):
        raise SuperCoreRefreshError(
            f"{file_prefix}_meta.json missing last_fold.fold_start across {req_keys} "
            f"(fail-closed to prevent in-sample history backfill): {meta_p}"
        )
    return max(starts)


def _resolve_fund_v1_oos_safe_start(models_dir: Path) -> str:
    return _resolve_model_oos_safe_start(models_dir, model_subdir="fund_v1", file_prefix="fund_v1")


def run_fundamental_refresh(
    *,
    as_of: str | None = None,
    recompute_dates: Sequence[str] | None = None,
    allow_insample: bool = False,
    cache_dir: Path = DEFAULT_SUPERCORE_CACHE_DIR,
    models_dir: Path = DEFAULT_SUPERCORE_MODELS_DIR,
    apex_cache_dir: Path = LEGACY_APEX_CACHE,
    hub_root: Path | None = DEFAULT_US_HUB_ROOT,
    stage3_facts_dir: Path = DEFAULT_STAGE3_FACTS_DIR,
    stage3_cik_map_path: Path = DEFAULT_STAGE3_CIK_MAP_PATH,
    sync_hub: bool = True,
) -> dict[str, Any]:
    """Incremental idempotent refresh of `supercore_fundamental_signals.parquet` & `supercore_supply_chain_map.json`.

    Strictly isolated & fail-closed against in-sample leakage:
    - NEVER mutates `supercore_overnight_signals.parquet` or any upstream Apex/Centurion cache.
    - Refuses to backfill full history with last-fold production weights when the walk-forward OOS seed
      `supercore_fundamental_signals.parquet` is absent (`SuperCoreRefreshError`).
    - Refuses to overwrite any date `< max(last_fold.fold_start)` unless `allow_insample=True` is explicitly passed.
    """
    t0 = time.time()
    cache_dir = Path(cache_dir).expanduser()
    models_dir = Path(models_dir).expanduser()
    apex_cache_dir = Path(apex_cache_dir).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)

    fund_meta_p = models_dir / "fund_v1" / "fund_v1_meta.json"
    dyn_meta_chk = models_dir / "dyn_v2" / "dyn_v2_meta.json"
    has_fund_v1_models = fund_meta_p.is_file()
    if has_fund_v1_models:
        oos_safe_start = _resolve_fund_v1_oos_safe_start(models_dir)
    elif dyn_meta_chk.is_file():
        oos_safe_start = _resolve_model_oos_safe_start(models_dir, model_subdir="dyn_v2", file_prefix="dyn_v2")
    else:
        raise SuperCoreRefreshError(f"Missing both fund_v1 and dyn_v2 model metadata under {models_dir}")

    fund_path = cache_dir / "supercore_fundamental_signals.parquet"
    ov_path = cache_dir / "supercore_overnight_signals.parquet"
    internal_dir = cache_dir / "internal"
    orth_p = internal_dir / "alphapilot_stock_orth_d1.parquet"
    oiv_p = internal_dir / "opt_iv_stock_d1.parquet"
    tm_p = internal_dir / "market_treasury_macro_d1.parquet"
    panel_p = apex_cache_dir / "us_apex_panel.parquet"
    ms_p = apex_cache_dir / "market_state.parquet"
    iv_p = apex_cache_dir / "market_opt_iv_d1.parquet"

    if has_fund_v1_models and not fund_path.is_file() and not allow_insample:
        raise SuperCoreRefreshError(
            f"缺少 Colab 18折 walk-forward 样本外种子表 {fund_path}，拒绝使用 last-fold 生产权重回填历史样本内日期（fail-closed）；"
            f"请先部署 Colab 样本外种子表后再执行增量刷新（safe_oos_start={oos_safe_start}）。"
        )

    for req_p in (panel_p, orth_p, oiv_p, tm_p, ms_p, iv_p):
        if not req_p.is_file():
            raise SuperCoreRefreshError(f"Missing required upstream file for fundamental refresh: {req_p}")

    # Export / verify supply-chain graph map atomically (cache + hub gold + compat views)
    sc_map = export_supply_chain_map(cache_dir=cache_dir, hub_root=hub_root)

    base_cols = [
        "date", "symbol", "vol_20d", "log_dv_20d",
        "idio_mom_120d", "fip_cont_60d", "fip_cont_120d", "mom_252_21", "sharpe_mom_120d",
        "high_252_ratio", "m5_late_early_diff_20d_fill", "anal_fb_60d", "fb_sent_20d",
        "fb_sent_accel", "earn_pead_score", "earn_fb_decay", "m5_amihud_20d_fill",
        "ivol_60d", "max_ret_20d",
    ]
    apex_panel = pd.read_parquet(panel_p, columns=base_cols)
    apex_panel["date"] = pd.to_datetime(apex_panel["date"]).dt.normalize()
    apex_panel["symbol"] = apex_panel["symbol"].astype(str).str.strip().str.upper()

    cutoff_dt = pd.Timestamp(_norm_iso(as_of)).date() if as_of else None
    if cutoff_dt is not None:
        apex_panel = apex_panel[apex_panel["date"] <= pd.Timestamp(cutoff_dt)].copy()
    if apex_panel.empty:
        raise SuperCoreRefreshError(f"Upstream us_apex_panel empty after cutoff {cutoff_dt}")

    fund_old = (
        pd.read_parquet(fund_path)
        if fund_path.is_file()
        else pd.DataFrame(columns=list(FUNDAMENTAL_SIGNAL_COLS))
    )
    max_existing_d = str(fund_old["date"].max()) if not fund_old.empty else ""
    if has_fund_v1_models and not max_existing_d and not allow_insample:
        raise SuperCoreRefreshError(
            f"样本外种子表 {fund_path} 为空，拒绝使用 last-fold 生产权重回填历史样本内日期（fail-closed）"
        )

    all_panel_dates = sorted(d for d in apex_panel["date"].unique() if d >= pd.Timestamp(OVERNIGHT_START_DATE))

    if not has_fund_v1_models:
        target_dates = []
    elif recompute_dates:
        req_isos = sorted({_norm_iso(d) for d in recompute_dates})
        if not allow_insample:
            insample_bad = [d for d in req_isos if d < oos_safe_start]
            if insample_bad:
                raise SuperCoreRefreshError(
                    f"拒绝使用 last-fold 生产权重重算样本内历史日期 {insample_bad} "
                    f"(< last_fold.fold_start={oos_safe_start}，防回测前瞻泄漏 fail-closed；如需调试请显式传 --allow-insample)"
                )
        req_set = {pd.Timestamp(d).normalize() for d in req_isos}
        target_dates = [d for d in all_panel_dates if d in req_set]
        if not target_dates:
            raise SuperCoreRefreshError(f"None of requested recompute_dates found in panel: {recompute_dates}")
    elif not max_existing_d:
        target_dates = [d for d in all_panel_dates if d.strftime("%Y-%m-%d") >= oos_safe_start]
    else:
        target_dates = [d for d in all_panel_dates if d.strftime("%Y-%m-%d") > max_existing_d]
        if not allow_insample:
            insample_bad = [d.strftime("%Y-%m-%d") for d in target_dates if d.strftime("%Y-%m-%d") < oos_safe_start]
            if insample_bad:
                raise SuperCoreRefreshError(
                    f"现有种子表最新日 {max_existing_d} 早于 last_fold.fold_start={oos_safe_start}，"
                    f"拒绝使用生产权重补写样本内日期 {insample_bad[:5]}（fail-closed）"
                )

    appended_rows = 0
    if target_dates:
        t_set = set(target_dates)
        sub_panel = apex_panel[apex_panel["date"].isin(t_set)].copy()

        # Merge read-only D-1 Opt-IV & AlphaPilot stock orthogonal features
        oiv = pd.read_parquet(oiv_p)
        oiv["date"] = pd.to_datetime(oiv["date"]).dt.normalize()
        oiv["symbol"] = oiv["symbol"].astype(str).str.strip().str.upper()
        oiv_sub = oiv[oiv["date"].isin(t_set)].drop_duplicates(["date", "symbol"], keep="last")
        oiv_new_cols = ["date", "symbol"] + [c for c in oiv_sub.columns if c not in sub_panel.columns]
        sub_panel = sub_panel.merge(oiv_sub[oiv_new_cols], on=["date", "symbol"], how="left")

        orth = pd.read_parquet(orth_p)
        orth["date"] = pd.to_datetime(orth["date"]).dt.normalize()
        orth["symbol"] = orth["symbol"].astype(str).str.strip().str.upper()
        orth_sub = orth[orth["date"].isin(t_set)].drop_duplicates(["date", "symbol"], keep="last")
        orth_new_cols = ["date", "symbol"] + [c for c in orth_sub.columns if c not in sub_panel.columns]
        sub_panel = sub_panel.merge(orth_sub[orth_new_cols], on=["date", "symbol"], how="left")

        # Align z_rule_35 & is_quality_vetoed from read-only overnight signals when available
        if ov_path.is_file():
            ov_ref = pd.read_parquet(ov_path, columns=["date", "symbol", "z_rule_35", "is_quality_vetoed"])
            ov_ref["date"] = pd.to_datetime(ov_ref["date"]).dt.normalize()
            ov_ref["symbol"] = ov_ref["symbol"].astype(str).str.strip().str.upper()
            ov_ref = ov_ref[ov_ref["date"].isin(t_set)].drop_duplicates(["date", "symbol"], keep="last")
            sub_panel = sub_panel.merge(ov_ref, on=["date", "symbol"], how="left")

        # Build strictly causal PIT SEC demand features (filed + 1td, truncated <= max(target_dates))
        pit_df, audit_meta, _pit_stats = build_pit_demand_panel(
            sub_panel[["date", "symbol"]],
            end_date=max(target_dates),
            stage3_facts_dir=stage3_facts_dir,
            stage3_cik_map_path=stage3_cik_map_path,
            ciks_parquet_path=cache_dir / "alphapilot_raw" / "ciks_us.parquet",
            allow_network=False,
            allow_cache_write=False,
        )
        has_f = audit_meta["last_filed_ord"] > 0
        if int((audit_meta.loc[has_f, "date_ord"] <= audit_meta.loc[has_f, "last_filed_ord"]).sum()) > 0:
            raise SuperCoreRefreshError("PIT zero-lookahead violation detected in fundamental refresh (fail-closed)")

        sub_panel = sub_panel.merge(pit_df, on=["date", "symbol"], how="left")
        sub_panel = compute_supply_chain_resonance(sub_panel, sc_map=sc_map)

        def _load_mkt_df(p: Path) -> pd.DataFrame:
            m = pd.read_parquet(p)
            if "date" in m.columns:
                m["date"] = pd.to_datetime(m["date"]).dt.normalize()
                m = m.set_index("date")
            else:
                m.index = pd.to_datetime(m.index).normalize()
            return m[~m.index.duplicated(keep="last")].sort_index()

        ms = _load_mkt_df(ms_p)
        iv_d1 = _load_mkt_df(iv_p)
        tm_d1 = _load_mkt_df(tm_p)
        iv_new = [c for c in iv_d1.columns if c not in ms.columns]
        tm_new = [c for c in tm_d1.columns if c not in ms.columns and c not in iv_d1.columns]
        mkt_all = ms.join(iv_d1[iv_new], how="left").join(tm_d1[tm_new], how="left").sort_index()
        mkt_all = mkt_all[mkt_all.index <= max(target_dates)].astype(np.float32)

        preds_f, ens_w = _infer_fundamental_models_on_dates(
            sub_panel, mkt_all, target_dates, models_dir=models_dir
        )
        fund_new_slice = _compose_fundamental_signals_df(sub_panel, preds_f, ensemble_weights=ens_w)
        appended_rows = int(len(fund_new_slice))

        target_iso_set = {d.strftime("%Y-%m-%d") for d in target_dates}
        if not fund_old.empty:
            fund_keep = fund_old[~fund_old["date"].isin(target_iso_set)]
            fund_merged = pd.concat([fund_keep, fund_new_slice], ignore_index=True)
        else:
            fund_merged = fund_new_slice
        fund_merged = (
            fund_merged.sort_values(["date", "symbol"])
            .drop_duplicates(["date", "symbol"], keep="last")
            .reset_index(drop=True)
        )
        _publish_to_cache_and_hub(
            fund_merged, "supercore_fundamental_signals.parquet", cache_dir=cache_dir, hub_root=hub_root
        )
        latest_fund_out = str(fund_merged["date"].max())
    else:
        if fund_path.is_file() and hub_root is not None:
            # Ensure hub mirror stays in sync even when no new trading day was appended
            _publish_to_cache_and_hub(
                fund_old, "supercore_fundamental_signals.parquet", cache_dir=cache_dir, hub_root=hub_root
            )
        latest_fund_out = max_existing_d

    # Optional zero-disruption incremental refresh for Dynamic Self-Clustered `dyn_v2` when installed.
    # Strictly isolated in its own try/except so any dyn_v2 issue NEVER blocks fund_v1 (#23) or build_us_hub.
    dyn_meta_p = models_dir / "dyn_v2" / "dyn_v2_meta.json"
    dyn_sig_p = cache_dir / "supercore_dynamic_signals.parquet"
    dyn_anc_p = cache_dir / "supercore_dynamic_anchors.parquet"
    dyn_appended_rows = 0
    dyn_refresh_status = "skipped"
    dyn_refresh_error: str | None = None
    if dyn_meta_p.is_file() and (dyn_sig_p.is_file() or allow_insample):
        try:
            from us_supercore.dynamic_cluster_engine import (
                DYNAMIC_EXTRA_COLS,
                align_incremental_dynamic_anchors_and_signals,
                build_dynamic_clusters_and_resonance,
                publish_dynamic_artifacts,
            )

            dyn_oos_start = _resolve_model_oos_safe_start(
                models_dir, model_subdir="dyn_v2", file_prefix="dyn_v2"
            )
            dyn_old = pd.read_parquet(dyn_sig_p) if dyn_sig_p.is_file() else pd.DataFrame()
            max_dyn_d = str(dyn_old["date"].max()) if not dyn_old.empty else ""
            if recompute_dates:
                req_isos_d = sorted({_norm_iso(d) for d in recompute_dates})
                if not allow_insample:
                    bad_req_d = [d for d in req_isos_d if d < dyn_oos_start]
                    if bad_req_d:
                        raise SuperCoreRefreshError(
                            f"拒绝使用 dyn_v2 生产权重重算样本内历史日期 {bad_req_d[:5]} (< {dyn_oos_start}，fail-closed)"
                        )
                req_set_d = {pd.Timestamp(d).normalize() for d in req_isos_d}
                dyn_targets = [d for d in all_panel_dates if d in req_set_d]
            elif not max_dyn_d:
                dyn_targets = [d for d in all_panel_dates if d.strftime("%Y-%m-%d") >= dyn_oos_start]
            else:
                dyn_targets = [d for d in all_panel_dates if d.strftime("%Y-%m-%d") > max_dyn_d]

            if dyn_targets:
                if not allow_insample:
                    bad_d = [d.strftime("%Y-%m-%d") for d in dyn_targets if d.strftime("%Y-%m-%d") < dyn_oos_start]
                    if bad_d:
                        raise SuperCoreRefreshError(
                            f"拒绝使用 dyn_v2 生产权重写样本内日期 {bad_d[:5]} (< {dyn_oos_start}，fail-closed)"
                        )
                max_dt_d = max(dyn_targets)
                min_target_iso = min(d.strftime("%Y-%m-%d") for d in dyn_targets)
                full_hist = apex_panel[
                    (apex_panel["date"] >= pd.Timestamp("2015-06-01")) & (apex_panel["date"] <= max_dt_d)
                ].copy()

                # Assemble full 2015-06-01..max_dt_d PIT SEC raw demand columns (pre-2018 pack + >=2018 fund_src + missing fallback)
                pit_parts: list[pd.DataFrame] = []
                for pre_pack_p in (
                    internal_dir / "dyn_colab_pack" / "dyn_train_panel.parquet",
                    internal_dir / "fund_colab_pack" / "fund_train_panel.parquet",
                ):
                    if pre_pack_p.is_file():
                        pre_df = pd.read_parquet(pre_pack_p, columns=["date", "symbol", *PIT_DEMAND_RAW_COLS])
                        pre_df["date"] = pd.to_datetime(pre_df["date"]).dt.normalize()
                        pre_df["symbol"] = pre_df["symbol"].astype(str).str.strip().str.upper()
                        pre_df = pre_df[pre_df["date"] < pd.Timestamp(OVERNIGHT_START_DATE)]
                        if not pre_df.empty:
                            pit_parts.append(pre_df)
                            break

                fund_src = fund_merged if target_dates else fund_old
                if not fund_src.empty:
                    pit_cached = fund_src[["date", "symbol", *PIT_DEMAND_RAW_COLS]].copy()
                    pit_cached["date"] = pd.to_datetime(pit_cached["date"]).dt.normalize()
                    pit_cached["symbol"] = pit_cached["symbol"].astype(str).str.strip().str.upper()
                    pit_parts.append(pit_cached)

                pit_known = (
                    pd.concat(pit_parts, ignore_index=True).drop_duplicates(["date", "symbol"], keep="last")
                    if pit_parts
                    else pd.DataFrame(columns=["date", "symbol", *PIT_DEMAND_RAW_COLS])
                )
                covered_dates = set(pit_known["date"].unique()) if not pit_known.empty else set()
                missing_pit_slice = full_hist[~full_hist["date"].isin(covered_dates)][["date", "symbol"]]
                if not missing_pit_slice.empty:
                    pit_miss_df, audit_miss, _ = build_pit_demand_panel(
                        missing_pit_slice,
                        end_date=max_dt_d,
                        stage3_facts_dir=stage3_facts_dir,
                        stage3_cik_map_path=stage3_cik_map_path,
                        ciks_parquet_path=cache_dir / "alphapilot_raw" / "ciks_us.parquet",
                        allow_network=False,
                        allow_cache_write=False,
                    )
                    has_fm = audit_miss["last_filed_ord"] > 0
                    if int((audit_miss.loc[has_fm, "date_ord"] <= audit_miss.loc[has_fm, "last_filed_ord"]).sum()) > 0:
                        raise SuperCoreRefreshError("PIT zero-lookahead violation in dyn_v2 refresh (fail-closed)")
                    pit_known = (
                        pd.concat([pit_known, pit_miss_df], ignore_index=True)
                        .drop_duplicates(["date", "symbol"], keep="last")
                    )

                if not pit_known.empty:
                    full_hist = full_hist.merge(pit_known, on=["date", "symbol"], how="left")

                if ov_path.is_file():
                    ov_all = pd.read_parquet(ov_path, columns=["date", "symbol", "z_rule_35", "is_quality_vetoed"])
                    ov_all["date"] = pd.to_datetime(ov_all["date"]).dt.normalize()
                    ov_all["symbol"] = ov_all["symbol"].astype(str).str.strip().str.upper()
                    full_hist = full_hist.merge(
                        ov_all.drop_duplicates(["date", "symbol"], keep="last"),
                        on=["date", "symbol"],
                        how="left",
                    )

                full_dyn, dyn_anchors_raw, _ = build_dynamic_clusters_and_resonance(
                    full_hist,
                    end_date=max_dt_d,
                    wide_close_path=apex_cache_dir / "wide_close.parquet",
                    finbert_path=apex_cache_dir / "finbert_scored.parquet",
                    profile_path=cache_dir / "alphapilot_raw" / "profile_us.parquet",
                    stage3_facts_dir=stage3_facts_dir,
                    stage3_cik_map_path=stage3_cik_map_path,
                    ciks_parquet_path=cache_dir / "alphapilot_raw" / "ciks_us.parquet",
                )
                dt_set = set(dyn_targets)
                dyn_sub = full_dyn[full_dyn["date"].isin(dt_set)].copy()
                anchors_old_df = pd.read_parquet(dyn_anc_p) if dyn_anc_p.is_file() else None
                dyn_sub, anchors_aligned, latest_dyn_map = align_incremental_dynamic_anchors_and_signals(
                    dyn_sub=dyn_sub,
                    dyn_anchors_new=dyn_anchors_raw,
                    anchors_old=anchors_old_df,
                    min_target_iso=min_target_iso,
                    min_publish_anchor_iso="2015-06-01",
                )

                oiv_d = pd.read_parquet(oiv_p)
                oiv_d["date"] = pd.to_datetime(oiv_d["date"]).dt.normalize()
                oiv_d["symbol"] = oiv_d["symbol"].astype(str).str.strip().str.upper()
                oiv_ds = oiv_d[oiv_d["date"].isin(dt_set)].drop_duplicates(["date", "symbol"], keep="last")
                dyn_sub = dyn_sub.merge(
                    oiv_ds[["date", "symbol", *[c for c in oiv_ds.columns if c not in dyn_sub.columns]]],
                    on=["date", "symbol"],
                    how="left",
                )
                orth_d = pd.read_parquet(orth_p)
                orth_d["date"] = pd.to_datetime(orth_d["date"]).dt.normalize()
                orth_d["symbol"] = orth_d["symbol"].astype(str).str.strip().str.upper()
                orth_ds = orth_d[orth_d["date"].isin(dt_set)].drop_duplicates(["date", "symbol"], keep="last")
                dyn_sub = dyn_sub.merge(
                    orth_ds[["date", "symbol", *[c for c in orth_ds.columns if c not in dyn_sub.columns]]],
                    on=["date", "symbol"],
                    how="left",
                )

                def _load_mkt_dyn(p: Path) -> pd.DataFrame:
                    m = pd.read_parquet(p)
                    if "date" in m.columns:
                        m["date"] = pd.to_datetime(m["date"]).dt.normalize()
                        m = m.set_index("date")
                    else:
                        m.index = pd.to_datetime(m.index).normalize()
                    return m[~m.index.duplicated(keep="last")].sort_index()

                ms_d = _load_mkt_dyn(ms_p)
                iv_d = _load_mkt_dyn(iv_p)
                tm_d = _load_mkt_dyn(tm_p)
                mkt_dyn = (
                    ms_d.join(iv_d[[c for c in iv_d.columns if c not in ms_d.columns]], how="left")
                    .join(tm_d[[c for c in tm_d.columns if c not in ms_d.columns and c not in iv_d.columns]], how="left")
                    .sort_index()
                )
                mkt_dyn = mkt_dyn[mkt_dyn.index <= max_dt_d].astype(np.float32)

                preds_dyn, ens_w_dyn = _infer_fundamental_models_on_dates(
                    dyn_sub,
                    mkt_dyn,
                    dyn_targets,
                    models_dir=models_dir,
                    model_subdir="dyn_v2",
                    file_prefix="dyn_v2",
                )
                dyn_new_slice = _compose_fundamental_signals_df(
                    dyn_sub,
                    preds_dyn,
                    ensemble_weights=ens_w_dyn,
                    file_prefix="dyn_v2",
                    extra_cols=DYNAMIC_EXTRA_COLS,
                )
                dyn_appended_rows = int(len(dyn_new_slice))
                dyn_iso_set = {d.strftime("%Y-%m-%d") for d in dyn_targets}
                if not dyn_old.empty:
                    dyn_keep = dyn_old[~dyn_old["date"].isin(dyn_iso_set)]
                    dyn_merged = pd.concat([dyn_keep, dyn_new_slice], ignore_index=True)
                else:
                    dyn_merged = dyn_new_slice
                dyn_merged = (
                    dyn_merged.sort_values(["date", "symbol"])
                    .drop_duplicates(["date", "symbol"], keep="last")
                    .reset_index(drop=True)
                )
                publish_dynamic_artifacts(
                    anchors_df=anchors_aligned,
                    dynamic_map=latest_dyn_map,
                    dynamic_signals_df=dyn_merged,
                    cache_dir=cache_dir,
                    hub_root=hub_root,
                )
            dyn_refresh_status = "ok"
        except Exception as exc:
            dyn_refresh_status = "error"
            dyn_refresh_error = str(exc)
            print(f"[WARN] Optional dyn_v2 incremental refresh failed (fund_v1 & hub unaffected): {exc}")

    if sync_hub and hub_root is not None:
        build_us_hub(hub_root, supercore_cache=cache_dir, use_lock=True)
        ver = verify_us_manifest(hub_root)
        if not ver.get("ok"):
            raise SuperCoreRefreshError(f"us_hub_v1 manifest verification failed after fundamental refresh: {ver}")

    dyn_degraded = dyn_refresh_status == "error"
    return {
        "ok": not dyn_degraded,
        "degraded": dyn_degraded,
        "mode": "fundamental",
        "target_dates": [d.strftime("%Y-%m-%d") for d in target_dates],
        "appended_rows": appended_rows,
        "dynamic_appended_rows": dyn_appended_rows,
        "dynamic_refresh_status": dyn_refresh_status,
        "dynamic_refresh_error": dyn_refresh_error,
        "latest_fundamental_date": latest_fund_out,
        "ecosystems": len(sc_map.get("ecosystems", {})),
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 3. Daily Incremental Refresh: POST_CLOSE Mode (5m be_a50_f10)
# ---------------------------------------------------------------------------


def run_post_close_refresh(
    *,
    as_of: str | None = None,
    recompute_dates: Sequence[str] | None = None,
    allow_insample: bool = False,
    cache_dir: Path = DEFAULT_SUPERCORE_CACHE_DIR,
    models_dir: Path = DEFAULT_SUPERCORE_MODELS_DIR,
    hub_root: Path | None = DEFAULT_US_HUB_ROOT,
    stage4_root: Path = DEFAULT_STAGE4_ROOT,
    stage3_orth_path: Path = DEFAULT_STAGE3_ORTH_PATH,
    sync_hub: bool = True,
) -> dict[str, Any]:
    """Incremental post-close 5m `be_a50_f10` simulation & idempotent update of V2 & V2.5 SHORT signal tables."""
    t0 = time.time()
    cache_dir = Path(cache_dir).expanduser()
    models_dir = Path(models_dir).expanduser()
    eff_hub = Path(hub_root).expanduser() if hub_root is not None else DEFAULT_US_HUB_ROOT

    v2_sig_p = cache_dir / "supercore_intraday_be_signals.parquet"
    v25_sig_p = cache_dir / "supercore_v25_short_signals.parquet"
    v2_hist_p = cache_dir / "internal" / "v2_short_wf_hist.parquet"
    v25_hist_p = cache_dir / "internal" / "v25_short_wf_hist.parquet"

    try:
        for req_p in (
            models_dir / "vanguard_v2_live_meta.json",
            models_dir / "vanguard_v25_live_meta.json",
            v2_hist_p,
            v25_hist_p,
        ):
            if not req_p.is_file():
                raise SuperCoreRefreshError(f"Missing required post_close prerequisite: {req_p}")

        v2_meta = json.loads((models_dir / "vanguard_v2_live_meta.json").read_text("utf-8"))
        v25_meta = json.loads((models_dir / "vanguard_v25_live_meta.json").read_text("utf-8"))
        short_exit = EXIT_SPEC_BY_NAME["be_a50_f10"]
        long_exit = EXIT_SPEC_BY_NAME["be_a30_f05"]

        # Inspect available 5m dates from silver/intraday/micro_5m.parquet
        m5_p = eff_hub / "silver" / "intraday" / "micro_5m.parquet"
        if not m5_p.is_file():
            m5_p = LEGACY_APEX_CACHE / "micro_5m.parquet"
        if not m5_p.is_file():
            raise SuperCoreRefreshError(f"Missing 5m bars parquet: {m5_p}")

        m5_dates_raw = pd.read_parquet(m5_p, columns=["date"])["date"]
        m5_days = sorted({str(d).replace("-", "")[:8] for d in pd.to_datetime(m5_dates_raw).dt.strftime("%Y%m%d").unique()})
        if not m5_days:
            raise SuperCoreRefreshError("Empty micro_5m.parquet")

        v2_hist = pd.read_parquet(v2_hist_p)
        v25_hist = pd.read_parquet(v25_hist_p)
        v2_hist["d"] = v2_hist["d"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
        v25_hist["d"] = v25_hist["d"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
        max_hist_d = min(str(v2_hist["d"].max()), str(v25_hist["d"].max()))

        if recompute_dates:
            target_days = sorted({_norm_ymd(d) for d in recompute_dates})
        elif as_of:
            t_ymd = _norm_ymd(as_of)
            target_days = [d for d in m5_days if max_hist_d < d <= t_ymd]
            if not target_days and t_ymd in m5_days and allow_insample:
                target_days = [t_ymd]
        else:
            target_days = [d for d in m5_days if d > max_hist_d]

        if target_days and not allow_insample:
            train_ends = [
                _norm_ymd(str(m.get("live_train_end") or m.get("train_end_intraday") or ""))
                for m in (v2_meta, v25_meta)
                if m.get("live_train_end") or m.get("train_end_intraday")
            ]
            max_tr_end = max(train_ends) if train_ends else ""
            if max_tr_end:
                bad_in = [d for d in target_days if d <= max_tr_end]
                if bad_in:
                    raise SuperCoreRefreshError(
                        f"拒绝用重训后日内权重覆写样本内日期 {bad_in} (<= live_train_end={max_tr_end}，fail-closed)"
                    )

        missing_m5 = [d for d in target_days if d not in set(m5_days)]
        if missing_m5:
            raise SuperCoreRefreshError(f"Requested post_close dates missing from micro_5m.parquet: {missing_m5}")

        v2_sig_df = pd.read_parquet(v2_sig_p) if v2_sig_p.is_file() else pd.DataFrame(columns=list(INTRADAY_SIGNAL_COLS))
        v25_sig_df = pd.read_parquet(v25_sig_p) if v25_sig_p.is_file() else pd.DataFrame(columns=list(INTRADAY_SIGNAL_COLS))
        if not v2_sig_df.empty:
            v2_sig_df["d"] = v2_sig_df["d"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)
        if not v25_sig_df.empty:
            v25_sig_df["d"] = v25_sig_df["d"].astype(str).str.replace("-", "", regex=False).str.slice(0, 8)

        internal_dir = cache_dir / "internal"
        internal_oiv_p = internal_dir / "opt_iv_stock_d1.parquet"
        internal_ap_stock_p = internal_dir / "alphapilot_stock_orth_d1.parquet"
        internal_ap_mkt_p = internal_dir / "market_treasury_macro_d1.parquet"

        opt_iv_p = (
            internal_oiv_p
            if internal_oiv_p.is_file()
            else (
                stage3_orth_path
                if stage3_orth_path.is_file()
                else (eff_hub / "silver/fundamentals/stage3_orthogonal_panel.parquet")
            )
        )
        mkt_iv_p = eff_hub / "silver/regime/market_opt_iv_d1.parquet"
        ap_stock_p = (
            internal_ap_stock_p
            if internal_ap_stock_p.is_file()
            else (stage4_root / "alphapilot/stage4_stock_orth_panel.parquet")
        )
        ap_mkt_p = (
            internal_ap_mkt_p
            if internal_ap_mkt_p.is_file()
            else (stage4_root / "alphapilot/market_treasury_macro_d1.parquet")
        )

        processed_days: list[dict[str, Any]] = []
        for td in target_days:
            day_df = build_post_close_day_events(
                td,
                hub_dir=eff_hub,
                short_exit=short_exit,
                long_exit=long_exit,
                opt_iv_path=opt_iv_p,
                market_opt_iv_path=mkt_iv_p,
                alphapilot_stock_path=ap_stock_p,
                alphapilot_mkt_path=ap_mkt_p,
            )
            if day_df.empty:
                raise SuperCoreRefreshError(f"No 5m intraday events constructed for {td} (fail-closed)")
            day_df = add_v25_0935_features(day_df).sort_values("sym").reset_index(drop=True)
            day_df["d"] = td

            # Score V2 (28f) & compute strictly < td causal expanding ml_z
            p_cat_2, p_lgb_2, p_gate_2 = _predict_intraday_short_single_day(
                day_df,
                feats_short=v2_meta["feats_short"],
                mkt_cols=v2_meta["mkt_cols"],
                mkt_scale_div=None,
                lgb_path=models_dir / "vanguard_v2_short_lgb.txt",
                cat_path=models_dir / "vanguard_v2_short_cat.cbm",
                gate_path=models_dir / "vanguard_v2_short_gate_5s.pt",
            )
            prior_v2 = v2_hist[v2_hist["d"] < td]
            ml_z_v2 = compute_causal_z_for_day(
                prior_v2,
                {"pred_cat_short": p_cat_2, "pred_lgb_short": p_lgb_2, "pred_gate_short": p_gate_2},
                ("pred_cat_short", "pred_lgb_short", "pred_gate_short"),
                min_days=10,
            )
            v2_day_sig = _format_intraday_short_signals(
                day_df, ml_z_series=ml_z_v2, ret_col="ret_sh_ib_be_a50_f10", ml_z_floor=INTRADAY_ML_Z_FLOOR
            )

            # Score V2.5 (55f) & compute strictly < td causal expanding ml_z
            p_cat_25, p_lgb_25, p_gate_25 = _predict_intraday_short_single_day(
                day_df,
                feats_short=v25_meta["feats_short"],
                mkt_cols=v25_meta["mkt_cols"],
                mkt_scale_div=v25_meta.get("mkt_scale_div"),
                lgb_path=models_dir / "vanguard_v25_short_lgb.txt",
                cat_path=models_dir / "vanguard_v25_short_cat.cbm",
                gate_path=models_dir / "vanguard_v25_short_gate_5s.pt",
            )
            prior_v25 = v25_hist[v25_hist["d"] < td]
            ml_z_v25 = compute_causal_z_for_day(
                prior_v25,
                {"pred_cat_short": p_cat_25, "pred_lgb_short": p_lgb_25, "pred_gate_short": p_gate_25},
                ("pred_cat_short", "pred_lgb_short", "pred_gate_short"),
                min_days=10,
            )
            v25_day_sig = _format_intraday_short_signals(
                day_df, ml_z_series=ml_z_v25, ret_col="ret_sh_ib_be_a50_f10", ml_z_floor=INTRADAY_ML_Z_FLOOR
            )

            # Idempotent update of internal histories (replace d == td only)
            v2_row = pd.DataFrame(
                {"d": td, "sym": day_df["sym"].astype(str), "pred_cat_short": p_cat_2, "pred_lgb_short": p_lgb_2, "pred_gate_short": p_gate_2}
            )
            v25_row = pd.DataFrame(
                {"d": td, "sym": day_df["sym"].astype(str), "pred_cat_short": p_cat_25, "pred_lgb_short": p_lgb_25, "pred_gate_short": p_gate_25}
            )
            v2_hist = pd.concat([v2_hist[v2_hist["d"] != td], v2_row], ignore_index=True).sort_values(["d", "sym"]).reset_index(drop=True)
            v25_hist = pd.concat([v25_hist[v25_hist["d"] != td], v25_row], ignore_index=True).sort_values(["d", "sym"]).reset_index(drop=True)

            # Idempotent update of contract signal tables (replace d == td only, avoid empty concat FutureWarning)
            v2_keep = v2_sig_df[v2_sig_df["d"] != td]
            v2_sig_df = v2_keep if v2_day_sig.empty else pd.concat([v2_keep, v2_day_sig], ignore_index=True)
            v2_sig_df = v2_sig_df.sort_values(["d", "prio", "symbol"], ascending=[True, False, True]).reset_index(drop=True)
            v25_keep = v25_sig_df[v25_sig_df["d"] != td]
            v25_sig_df = v25_keep if v25_day_sig.empty else pd.concat([v25_keep, v25_day_sig], ignore_index=True)
            v25_sig_df = v25_sig_df.sort_values(["d", "prio", "symbol"], ascending=[True, False, True]).reset_index(drop=True)

            processed_days.append(
                {
                    "d": td,
                    "events": int(len(day_df)),
                    "v2_short_candidates": int(len(v2_day_sig)),
                    "v25_short_candidates": int(len(v25_day_sig)),
                }
            )

        if target_days:
            _atomic_to_parquet(v2_hist, v2_hist_p)
            _atomic_to_parquet(v25_hist, v25_hist_p)
            _publish_to_cache_and_hub(
                v2_sig_df, "supercore_intraday_be_signals.parquet", cache_dir=cache_dir, hub_root=hub_root
            )
            _publish_to_cache_and_hub(
                v25_sig_df, "supercore_v25_short_signals.parquet", cache_dir=cache_dir, hub_root=hub_root
            )

        latest_intra_iso = _norm_iso(str(v25_hist["d"].max()))
        _sync_model_meta_dates(
            cache_dir=cache_dir,
            hub_root=hub_root,
            latest_intraday_date=latest_intra_iso,
            latest_v2_short_signal_date=str(v2_sig_df["d"].max()) if not v2_sig_df.empty else None,
            latest_v25_short_signal_date=str(v25_sig_df["d"].max()) if not v25_sig_df.empty else None,
        )
        _record_status(
            cache_dir=cache_dir,
            hub_root=hub_root,
            mode="post_close",
            status="ok",
            latest_intraday_date=latest_intra_iso,
            details={
                "processed_days": processed_days,
                "v2_short_total_rows": int(len(v2_sig_df)),
                "v25_short_total_rows": int(len(v25_sig_df)),
                "elapsed_sec": round(time.time() - t0, 2),
            },
            error=None,
        )

        if sync_hub and hub_root is not None:
            build_us_hub(hub_root, supercore_cache=cache_dir, use_lock=True)
            ver = verify_us_manifest(hub_root)
            if not ver.get("ok"):
                raise SuperCoreRefreshError(f"us_hub_v1 manifest verification failed: {ver}")

        return {
            "ok": True,
            "mode": "post_close",
            "processed_days": processed_days,
            "latest_intraday_date": latest_intra_iso,
            "v2_short_total_rows": int(len(v2_sig_df)),
            "v25_short_total_rows": int(len(v25_sig_df)),
            "elapsed_sec": round(time.time() - t0, 2),
        }
    except BaseException as exc:
        _record_status(
            cache_dir=cache_dir,
            hub_root=hub_root,
            mode="post_close",
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
        )
        if isinstance(exc, SuperCoreRefreshError):
            raise
        raise SuperCoreRefreshError(f"Post-close refresh failed: {exc}") from exc
