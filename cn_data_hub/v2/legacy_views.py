"""Read-only Legacy Pipeline Compatibility Adapters for ``cn_data_hub`` v2 (``cn_data_hub.v2.legacy_views``).

Proves that all three production daily pipelines — ``small_cap_v2``, ``csi300_v2``, and
``star_picker`` (``daily_picker``) — can project their exact required inputs directly from
``~/.qlib/hub_v2/`` without touching or mutating any live ``~/.qlib/`` production directory.

Hard Safety Guardrail:
  Any optional ``out_dir`` passed to materialize sandbox views is strictly checked against
  protected production directories (``~/.qlib/qlib_data``, ``~/.qlib/stock_data``,
  ``~/.qlib/small_cap_v2_cache``, ``~/.qlib/csi300_v2_cache``, ``/Users/lee/code/cb-quant/data``)
  and immediately raises :class:`PermissionError` if a protected path is targeted.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from cn_data_hub import io as hub_io
from .contract import DEFAULT_HUB_ROOT, write_parquet_zstd_atomic
from .features import LEGACY_BASE42_FEATURES, MARKET_REGIME_COLS, MODEL_FEATURES_106
from .query import HubStore

PROTECTED_LIVE_DIRS: tuple[Path, ...] = (
    Path("~/.qlib/qlib_data").expanduser().resolve(),
    Path("~/.qlib/stock_data").expanduser().resolve(),
    Path("~/.qlib/small_cap_v2_cache").expanduser().resolve(),
    Path("~/.qlib/csi300_v2_cache").expanduser().resolve(),
    Path("~/.qlib/small_cap_v2_models").expanduser().resolve(),
    Path("~/.qlib/csi300_v2_models").expanduser().resolve(),
    Path("/Users/lee/code/cb-quant/data").resolve(),
)

CSI300_LEGACY_CSV_COLS: tuple[str, ...] = (
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "vwap",
    "factor",
)

STAR_LEGACY_BIN_FIELDS: tuple[str, ...] = (
    "open",
    "high",
    "low",
    "close",
    "vwap",
    "volume",
    "amount",
    "factor",
    "adjclose",
    "change",
)


def assert_safe_sandbox_dir(out_dir: Path | str) -> Path:
    """Refuse any write targeting live ``~/.qlib/*`` or ``cb-quant/data`` production directories."""
    resolved = Path(out_dir).expanduser().resolve()
    for protected in PROTECTED_LIVE_DIRS:
        if resolved == protected or protected in resolved.parents:
            raise PermissionError(
                f"Refusing to write legacy view inside protected live directory: {resolved} "
                f"(protected root: {protected})"
            )
    return resolved


# ---------------------------------------------------------------------------
# 1. SmallCap V2 Read-Only Projection & Bit-for-Bit Parity Verifier
# ---------------------------------------------------------------------------
def project_small_cap_v2_view(
    store_or_root: HubStore | Path | str = DEFAULT_HUB_ROOT,
    *,
    start: Any = None,
    end: Any = None,
    feature_set: str = "full106",
    as_of: Any = None,
    out_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Project ``small_cap_v2`` dataset & regime table directly from ``hub_v2`` (zero live mutation)."""
    store = store_or_root if isinstance(store_or_root, HubStore) else HubStore(store_or_root)
    feat_cols = (
        list(LEGACY_BASE42_FEATURES)
        if str(feature_set).strip().lower() in ("base42", "legacy_base42")
        else list(MODEL_FEATURES_106)
    )
    meta_req = [
        "board_id",
        "industry_id",
        "circ_mv",
        "raw_open",
        "raw_close",
        "adj_open",
        "adj_close",
        "amount_yuan",
        "listed_days",
        "is_st",
        "pit_fin_risk",
        "elig_safe",
        "mv_rank_base",
        "mv_rank_safe",
        "in_bot400",
        "in_bot800",
        "in_bot1500",
        "in_train2000",
    ]
    df = store.load_features(
        columns=meta_req + feat_cols,
        start=start,
        end=end,
        universe_mask="in_train2000",
        as_of=as_of,
    )
    assert isinstance(df, pd.DataFrame)
    df = df.rename(columns={"board_id": "board"})
    df = df.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)

    regime_df = store.load_regime(start=start, end=end, as_of=as_of)
    if not regime_df.empty:
        regime_df = regime_df.set_index("date")[list(MARKET_REGIME_COLS)]

    written: dict[str, str] = {}
    if out_dir is not None:
        sb = assert_safe_sandbox_dir(out_dir)
        sb.mkdir(parents=True, exist_ok=True)
        ds_p = sb / "small_cap_v2_dataset.parquet"
        rg_p = sb / "small_cap_v2_regime.parquet"
        write_parquet_zstd_atomic(df, ds_p)
        write_parquet_zstd_atomic(regime_df.reset_index(), rg_p)
        written = {"dataset_path": str(ds_p), "regime_path": str(rg_p)}

    return {
        "dataset": df,
        "regime": regime_df,
        "feature_cols": feat_cols,
        "written": written,
    }


def verify_small_cap_v2_parity(
    store_or_root: HubStore | Path | str = DEFAULT_HUB_ROOT,
    *,
    legacy_dataset_path: Path | str = "~/.qlib/small_cap_v2_cache/small_cap_v2_dataset.parquet",
    legacy_regime_path: Path | str = "~/.qlib/small_cap_v2_cache/small_cap_v2_regime.parquet",
    start: Any = "2024-01-01",
    end: Any = "2026-12-14",
    columns: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Read-only parity audit comparing ``hub_v2`` features against ``small_cap_v2_dataset.parquet``."""
    store = store_or_root if isinstance(store_or_root, HubStore) else HubStore(store_or_root)
    feat_cols = list(columns) if columns is not None else list(MODEL_FEATURES_106)
    leg_ds_p = Path(legacy_dataset_path).expanduser()
    leg_rg_p = Path(legacy_regime_path).expanduser()

    hub_df = store.load_features(
        columns=feat_cols,
        start=start,
        end=end,
        universe_mask="in_train2000",
    )
    assert isinstance(hub_df, pd.DataFrame)

    leg_df = pd.read_parquet(leg_ds_p, columns=["date", "code"] + feat_cols)
    leg_df["date"] = pd.to_datetime(leg_df["date"]).dt.tz_localize(None)
    if start is not None:
        leg_df = leg_df[leg_df["date"] >= pd.Timestamp(start)]
    if end is not None:
        leg_df = leg_df[leg_df["date"] <= pd.Timestamp(end)]
    leg_df = leg_df.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)
    hub_df = hub_df.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)

    merged = leg_df.merge(hub_df, on=["date", "code"], how="inner", suffixes=("_leg", "_hub"))
    per_col_max_diff: dict[str, float] = {}
    nan_mismatch_cols: dict[str, int] = {}
    for c in feat_cols:
        a = merged[f"{c}_leg"].to_numpy(dtype=np.float64)
        b = merged[f"{c}_hub"].to_numpy(dtype=np.float64)
        na_a = ~np.isfinite(a)
        na_b = ~np.isfinite(b)
        nan_mm = int(np.sum(na_a != na_b))
        if nan_mm > 0:
            nan_mismatch_cols[c] = nan_mm
        both_fin = (~na_a) & (~na_b)
        per_col_max_diff[c] = float(np.max(np.abs(a[both_fin] - b[both_fin]))) if np.any(both_fin) else 0.0

    regime_max_diff = 0.0
    if leg_rg_p.is_file():
        leg_rg = pd.read_parquet(leg_rg_p)
        if "date" in leg_rg.columns:
            leg_rg["date"] = pd.to_datetime(leg_rg["date"]).dt.tz_localize(None)
        else:
            leg_rg = leg_rg.reset_index()
            leg_rg["date"] = pd.to_datetime(leg_rg["date"]).dt.tz_localize(None)
        hub_rg = store.load_regime(start=start, end=end)
        m_rg = leg_rg.merge(hub_rg, on="date", how="inner", suffixes=("_leg", "_hub"))
        for rc in MARKET_REGIME_COLS:
            if f"{rc}_leg" in m_rg.columns and f"{rc}_hub" in m_rg.columns:
                ra = m_rg[f"{rc}_leg"].to_numpy(dtype=np.float64)
                rb = m_rg[f"{rc}_hub"].to_numpy(dtype=np.float64)
                fin = np.isfinite(ra) & np.isfinite(rb)
                if np.any(fin):
                    regime_max_diff = max(regime_max_diff, float(np.max(np.abs(ra[fin] - rb[fin]))))

    overall_max = max(per_col_max_diff.values()) if per_col_max_diff else 0.0
    return {
        "legacy_rows": int(len(leg_df)),
        "hub_rows": int(len(hub_df)),
        "matched_rows": int(len(merged)),
        "row_count_exact_match": int(len(leg_df)) == int(len(hub_df)) == int(len(merged)),
        "max_abs_diff": overall_max,
        "regime_max_abs_diff": regime_max_diff,
        "nan_mismatch_cols": nan_mismatch_cols,
        "per_col_max_diff": per_col_max_diff,
    }


# ---------------------------------------------------------------------------
# 2. CSI 300 V2 Dynamic PIT Dataset & CSV Sandbox Projection
# ---------------------------------------------------------------------------
def project_csi300_v2_view(
    store_or_root: HubStore | Path | str = DEFAULT_HUB_ROOT,
    *,
    start: Any = "2020-01-01",
    end: Any = None,
    as_of: Any = None,
    out_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Project dynamic PIT CSI 300 V2 dataset + hfq CSV view from ``hub_v2`` (zero survivor bias)."""
    store = store_or_root if isinstance(store_or_root, HubStore) else HubStore(store_or_root)
    req_cols = [
        # Bar & execution columns
        "raw_open",
        "raw_high",
        "raw_low",
        "raw_close",
        "adj_open",
        "adj_close",
        "adj_factor",
        "vol_shares",
        "amount_yuan",
        "turn_pct",
        "circ_mv",
        "limit_up_open",
        "limit_down_open",
        "industry_id",
        # Gold features mapped to CSI 300 V2 feature schema
        "raw_vwap",
        "close_vs_vwap_1d",
        "hl_range_1d",
        "overnight_ret_1d",
        "mom_60_5",
        "roc_5",
        "roc_10",
        "roc_20",
        "roc_60",
        "roc_120",
        "vol_5",
        "vol_20",
        "vol_60",
        "skew_20",
        "ma_bias_5",
        "ma_bias_20",
        "ma_bias_60",
        "log_mv",
        "turn_20",
        "turn_ratio_5_20",
        "turn_std_20",
        "log_amt_20",
        "amt_ratio_5_20",
        "illiq_20",
        "pit_ep",
        "pit_bp",
        "pit_roe_val",
        "pit_gross_margin",
        "pit_ocf_to_np",
        "pit_rev_yoy",
        "pit_np_yoy",
        "pit_np_qoq",
        "pit_np_accel",
        "pit_days_since_notice",
        "pit_pead_ret_5d",
    ]

    df = store.load_features(
        columns=req_cols,
        start=start,
        end=end,
        universe_mask="csi300",
        as_of=as_of,
    )
    assert isinstance(df, pd.DataFrame)

    if not df.empty:
        af = (df["adj_close"] / df["raw_close"].where(df["raw_close"] > 0)).replace([np.inf, -np.inf], np.nan)
        adj_high = (df["raw_high"] * af).astype("float32")
        adj_low = (df["raw_low"] * af).astype("float32")
    else:
        adj_high = pd.Series(dtype="float32")
        adj_low = pd.Series(dtype="float32")

    csi_view = pd.DataFrame(
        {
            "datetime": df["date"],
            "instrument": df["code"],
            "raw_open": df["raw_open"],
            "raw_close": df["raw_close"],
            "open": df["adj_open"],
            "high": adj_high,
            "low": adj_low,
            "adj_close": df["adj_close"],
            "vwap": df["raw_vwap"],
            "volume": df["vol_shares"],
            "amount_yuan": df["amount_yuan"],
            "industry_id": df["industry_id"],
            # Mapped CSI 300 V2 feature aliases
            "ROC5": df["roc_5"],
            "ROC10": df["roc_10"],
            "ROC20": df["roc_20"],
            "ROC60": df["roc_60"],
            "MA5": df["ma_bias_5"],
            "MA20": df["ma_bias_20"],
            "MA60": df["ma_bias_60"],
            "STD5": df["vol_5"],
            "STD20": df["vol_20"],
            "STD60": df["vol_60"],
            "vwap_close_spread": -df["close_vs_vwap_1d"],
            "intraday_range": df["hl_range_1d"],
            "overnight_gap": df["overnight_ret_1d"],
            "mom_60_5": df["mom_60_5"],
            "roc_120": df["roc_120"],
            "ret_vol_20": df["vol_20"],
            "ret_vol_60": df["vol_60"],
            "ret_skew_20": df["skew_20"],
            "log_circ_mv": df["log_mv"],
            "turn_pct": df["turn_pct"],
            "log_turn_20": np.log(df["turn_20"].where(df["turn_20"] > 0).clip(lower=1e-3)).astype("float32"),
            "turn_ratio_5_20": df["turn_ratio_5_20"],
            "turn_std_20": df["turn_std_20"],
            "log_amount_20": df["log_amt_20"],
            "amount_ratio_5_20": df["amt_ratio_5_20"],
            "amihud_20": df["illiq_20"],
            "ep_ttm": df["pit_ep"],
            "bp": df["pit_bp"],
            "roe": df["pit_roe_val"],
            "gross_margin": df["pit_gross_margin"],
            "ocf_to_np": df["pit_ocf_to_np"],
            "rev_yoy": df["pit_rev_yoy"],
            "np_yoy": df["pit_np_yoy"],
            "np_qoq": df["pit_np_qoq"],
            "earnings_accel": df["pit_np_accel"],
            "days_since_ann": df["pit_days_since_notice"],
            "post_ann_drift_5d": df["pit_pead_ret_5d"],
        }
    )
    csi_multi = csi_view.set_index(["datetime", "instrument"]).sort_index()

    bm_df = store.load_bars("benchmarks", codes=["SH000300"], start=start, end=end, as_of=as_of)
    assert isinstance(bm_df, pd.DataFrame)

    written: dict[str, Any] = {}
    if out_dir is not None:
        sb = assert_safe_sandbox_dir(out_dir)
        csv_dir = sb / "baostock_csi300"
        csv_dir.mkdir(parents=True, exist_ok=True)
        ds_p = sb / "csi300_v2_projected.parquet"
        write_parquet_zstd_atomic(csi_view, ds_p)

        csv_count = 0
        for code, grp in csi_view.groupby("instrument", sort=True):
            csv_df = pd.DataFrame(
                {
                    "date": pd.to_datetime(grp["datetime"]).dt.strftime("%Y-%m-%d"),
                    "open": grp["open"],
                    "high": grp["high"],
                    "low": grp["low"],
                    "close": grp["adj_close"],
                    "volume": grp["volume"],
                    "vwap": grp["vwap"],
                    "factor": np.float32(1.0),
                }
            )[list(CSI300_LEGACY_CSV_COLS)]
            hub_io.write_csv_atomic(csv_dir / f"{code}.csv", csv_df, index=False)
            csv_count += 1
        written = {"dataset_path": str(ds_p), "csv_dir": str(csv_dir), "csv_files": csv_count}

    return {
        "dataset": csi_multi,
        "benchmark_sh000300": bm_df,
        "unique_instruments": int(df["code"].nunique()) if not df.empty else 0,
        "written": written,
    }


# ---------------------------------------------------------------------------
# 3. STAR Market (``daily_picker``) Matrix & Isolated Qlib ``.day.bin`` View
# ---------------------------------------------------------------------------
def project_star_picker_view(
    store_or_root: HubStore | Path | str = DEFAULT_HUB_ROOT,
    *,
    start: Any = "2020-01-01",
    end: Any = None,
    codes: Sequence[str] | None = None,
    as_of: Any = None,
    out_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Project STAR Market (``SH688*``) market matrices, Gold features & optional Qlib ``.day.bin`` sandbox."""
    store = store_or_root if isinstance(store_or_root, HubStore) else HubStore(store_or_root)
    req_cols = [
        "raw_open",
        "raw_high",
        "raw_low",
        "raw_close",
        "adj_open",
        "adj_close",
        "adj_factor",
        "vol_shares",
        "amount_yuan",
        "turn_pct",
        "circ_mv",
        "listed_days",
        "limit_up_open",
        "limit_down_open",
        "raw_vwap",
    ] + list(LEGACY_BASE42_FEATURES)

    df = store.load_features(
        columns=req_cols,
        start=start,
        end=end,
        universe_mask="star",
        codes=codes,
        as_of=as_of,
    )
    assert isinstance(df, pd.DataFrame)

    if df.empty:
        return {"features": df, "matrices": {}, "written": {}}

    df = df.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)
    cal = pd.DatetimeIndex(sorted(df["date"].unique()))
    star_codes = sorted(df["code"].unique().tolist())

    close_mat = df.pivot(index="date", columns="code", values="adj_close").reindex(index=cal, columns=star_codes)
    open_mat = df.pivot(index="date", columns="code", values="adj_open").reindex(index=cal, columns=star_codes)
    vwap_mat = df.pivot(index="date", columns="code", values="raw_vwap").reindex(index=cal, columns=star_codes)
    amt_mat = df.pivot(index="date", columns="code", values="amount_yuan").reindex(index=cal, columns=star_codes)
    ret_mat = (close_mat / close_mat.shift(1) - 1.0).replace([np.inf, -np.inf], np.nan)
    ew_ret = ret_mat.mean(axis=1).fillna(0.0)
    ew_nav = (1.0 + ew_ret).cumprod()

    matrices = {
        "close": close_mat,
        "open": open_mat,
        "vwap": vwap_mat,
        "amount": amt_mat,
        "ret": ret_mat,
        "ew_nav": ew_nav,
    }

    written: dict[str, Any] = {}
    if out_dir is not None:
        sb = assert_safe_sandbox_dir(out_dir)
        qlib_sb = sb / "cn_data_full_star_view"
        cal_strs = [d.strftime("%Y-%m-%d") for d in cal]
        hub_io.write_calendar(qlib_sb, cal_strs)
        cal_to_idx = {d: i for i, d in enumerate(cal)}

        inst_rows: list[tuple[str, str, str]] = []
        for code, grp in df.groupby("code", sort=True):
            g_s = grp.sort_values("date")
            d0 = pd.Timestamp(g_s["date"].iloc[0])
            d1 = pd.Timestamp(g_s["date"].iloc[-1])
            s_idx = cal_to_idx[d0]
            e_idx = cal_to_idx[d1]
            span = e_idx - s_idx + 1
            pos = np.asarray([cal_to_idx[pd.Timestamp(d)] - s_idx for d in g_s["date"]], dtype=np.int64)

            af = (g_s["adj_close"] / g_s["raw_close"].where(g_s["raw_close"] > 0)).fillna(1.0).to_numpy(dtype=np.float32)
            rc = g_s["raw_close"].to_numpy(dtype=np.float32)
            ac = g_s["adj_close"].to_numpy(dtype=np.float32)
            ro = g_s["raw_open"].to_numpy(dtype=np.float32)
            rh = g_s["raw_high"].to_numpy(dtype=np.float32)
            rl = g_s["raw_low"].to_numpy(dtype=np.float32)
            vw = g_s["raw_vwap"].fillna(g_s["raw_close"]).to_numpy(dtype=np.float32)
            vol = g_s["vol_shares"].to_numpy(dtype=np.float32)
            amt = g_s["amount_yuan"].to_numpy(dtype=np.float32)
            chg = g_s["roc_1"].to_numpy(dtype=np.float32)

            field_data = {
                "open": ro * af,
                "high": rh * af,
                "low": rl * af,
                "close": ac,
                "vwap": vw * af,
                "volume": vol / np.where(af > 0, af, 1.0),
                "amount": amt,
                "factor": af,
                "adjclose": ac,
                "change": chg,
            }
            feat_dir = qlib_sb / "features" / code.lower()
            for fname in STAR_LEGACY_BIN_FIELDS:
                buf = np.full(span, np.nan, dtype=np.float32)
                buf[pos] = field_data[fname].astype(np.float32, copy=False)
                hub_io.write_bin_atomic(feat_dir / f"{fname}.day.bin", s_idx, buf)
            inst_rows.append((code, d0.strftime("%Y-%m-%d"), d1.strftime("%Y-%m-%d")))

        hub_io.write_instruments(qlib_sb / "instruments" / "star_market.txt", inst_rows)
        written = {"qlib_sandbox_dir": str(qlib_sb), "star_instruments": len(inst_rows)}

    return {
        "features": df,
        "matrices": matrices,
        "star_codes": star_codes,
        "written": written,
    }


__all__ = [
    "CSI300_LEGACY_CSV_COLS",
    "PROTECTED_LIVE_DIRS",
    "STAR_LEGACY_BIN_FIELDS",
    "assert_safe_sandbox_dir",
    "project_csi300_v2_view",
    "project_small_cap_v2_view",
    "project_star_picker_view",
    "verify_small_cap_v2_parity",
]
