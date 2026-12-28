"""US Centurion Step 1: Build strict Point-in-Time (zero lookahead) intraday event & short-horizon panels.

All outputs are isolated in `~/.qlib/us_centurion_cache/` and never touch `~/.qlib/us_apex_cache/`.
Strict PIT invariants:
1. Daily features & market state used on day D morning (09:35-10:05 ET) are strictly lagged from D-1 close.
2. Pre-open news (`pre_0925`) covers strictly `(D-1) 16:00:00 ET .. D 09:25:00 ET`.
   Morning news (`morning_0955`) covers strictly `D 09:25:01 ET .. D 09:55:00 ET`.
3. Intraday stop-loss labels are simulated bar-by-bar on 5m OHLC with pessimistic gap-through fills:
   - Short stop hit (`high >= stop_px`): exit = max(stop_px, bar_open)
   - Long stop hit  (`low  <= stop_px`): exit = min(stop_px, bar_open)
"""
from __future__ import annotations

import gzip
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

_CBQ_ROOT = Path(os.getenv("CBQ_ROOT", str(Path.home() / "code" / "cb-quant"))).expanduser()
_CBQ_SRC = _CBQ_ROOT / "src"
if _CBQ_SRC.is_dir() and str(_CBQ_SRC) not in sys.path:
    sys.path.insert(0, str(_CBQ_SRC))

from cb_quant import news_core

ET = news_core.ET
APEX_CACHE = Path(os.getenv("QLIB_US_APEX_CACHE", "~/.qlib/us_apex_cache")).expanduser()
EXP_DIR = Path(os.getenv("QLIB_US_APEX_EXP", "~/.qlib/us_apex_exp")).expanduser()
CENTURION_CACHE = Path(os.getenv("QLIB_US_CENTURION_CACHE", "~/.qlib/us_centurion_cache")).expanduser()
_CBQ_DATA_ROOT = Path(os.getenv("CBQ_DATA_DIR", str(_CBQ_ROOT / "data"))).expanduser()
IB_DIR = Path(os.getenv("CBQ_IB_DIR", str(_CBQ_DATA_ROOT / "ib"))).expanduser()
ALPACA_DIR = Path(os.getenv("CBQ_ALPACA_DIR", str(_CBQ_DATA_ROOT / "alpaca"))).expanduser()
NEWS_DIR = Path(os.getenv("CBQ_NEWS_DIR", str(_CBQ_DATA_ROOT / "news"))).expanduser()

START_DATE = "20161015"
END_DATE: str | None = os.getenv("US_CENTURION_END_DATE") or None

LAGGED_PANEL_COLS = [
    "mom_5d", "mom_10d", "mom_20d", "mom_60d", "idio_mom_120d",
    "vol_20d", "ivol_60d", "log_dv_20d", "beta_spy_60", "high_252_ratio",
    "pos_20d", "pos_60d", "tug_5d", "tug_20d", "skew_60d", "max_ret_20d",
    "fb_sent_20d", "fb_sent_accel", "earn_pead_score", "anal_fb_60d",
    "m5_late_early_diff_5d_fill", "m5_late_early_diff_20d_fill",
    "m5_amihud_20d_fill", "m5_smart_money_5d_fill", "m5_rsj_5d_fill",
]


def resolve_0935_entry_bar(
    t_arr: list[str] | np.ndarray,
    o_arr: np.ndarray,
    c_arr: np.ndarray,
) -> tuple[int, float, str] | None:
    """Resolve post-09:35 entry bar index & price under Bar-End 5m semantics (`[H-7]` / `[M-5]`).

    - `"09:40"` (`[09:35, 09:40) ET`) present -> `09:35:00 ET` fill (`"filled_0940"`).
    - `"09:35"` present & `"09:40"` absent (5m LULD pause) -> if `"09:45"` (`[09:40, 09:45) ET`) resumes,
      defer fill to `"09:45"` open (`"filled_0945_luld"`); else mark cancelled `"unfilled"`.
    """
    t_idx = {str(tv): idx for idx, tv in enumerate(t_arr)}
    if "09:40" in t_idx:
        i40 = t_idx["09:40"]
        px40 = float(o_arr[i40])
        if np.isfinite(px40) and px40 > 0.0:
            return i40, px40, "filled_0940"
    if "09:35" not in t_idx:
        return None
    if "09:45" in t_idx:
        i45 = t_idx["09:45"]
        px45 = float(o_arr[i45])
        if np.isfinite(px45) and px45 > 0.0:
            return i45, px45, "filled_0945_luld"
    i35 = t_idx["09:35"]
    px_ref = float(c_arr[i35]) if (np.isfinite(c_arr[i35]) and float(c_arr[i35]) > 0.0) else float(o_arr[i35])
    return -1, px_ref, "unfilled"


def simulate_bar_by_bar_stop(
    o_arr: np.ndarray,
    h_arr: np.ndarray,
    l_arr: np.ndarray,
    c_arr: np.ndarray,
    start_idx: int,
    stop_pct: float,
    side: str,
) -> float:
    """Simulate pessimistic bar-by-bar protective stop from `start_idx` open to last bar close."""
    ent = float(o_arr[start_idx])
    if ent <= 0.0:
        return 0.0
    if side == "short":
        stop_px = ent * (1.0 + stop_pct)
        ex = float(c_arr[-1])
        for j in range(start_idx, len(o_arr)):
            if h_arr[j] >= stop_px:
                ex = max(stop_px, float(o_arr[j]))
                break
        return -(ex / ent - 1.0)
    else:
        stop_px = ent * (1.0 - stop_pct)
        ex = float(c_arr[-1])
        for j in range(start_idx, len(o_arr)):
            if l_arr[j] <= stop_px:
                ex = min(stop_px, float(o_arr[j]))
                break
        return ex / ent - 1.0


def assign_news_window(
    et_dates: np.ndarray | list[str],
    et_hms: np.ndarray | list[int],
    all_tdates: list[str],
) -> tuple[list[str], list[str]]:
    """Assign each ET timestamp to strictly causal `pre_0925` or `morning_0955` buckets.

    Delegates to `cb_quant.news_core.assign_centurion_window` so NYSE 13:00 ET
    early-close half-days and regular 16:00 ET closes share one Single Source of Truth.
    """
    return news_core.assign_centurion_window(
        [str(d) for d in et_dates],
        [int(h) for h in et_hms],
        list(all_tdates),
    )


def _restore_true_fb_score(qwen: pd.DataFrame, finbert_path: Path | None = None) -> pd.DataFrame:
    """When qwen_scored_full.parquet has fb_score overwritten by qwen_raw, join true FinBERT fb_score by id."""
    if qwen.empty or "qwen_raw" not in qwen.columns:
        return qwen
    fb_p = finbert_path if finbert_path is not None else (APEX_CACHE / "finbert_scored.parquet")
    if not fb_p.is_file():
        return qwen

    needs_fix = "fb_score" not in qwen.columns
    if not needs_fix:
        qr = pd.to_numeric(qwen["qwen_raw"], errors="coerce")
        fb = pd.to_numeric(qwen["fb_score"], errors="coerce")
        valid = qr.notna() & fb.notna()
        if valid.any():
            same_rate = float(np.isclose(qr[valid], fb[valid], atol=1e-6).mean())
            needs_fix = same_rate > 0.90

    if not needs_fix:
        return qwen

    fb_df = pd.read_parquet(fb_p, columns=["id", "fb_score"]).drop_duplicates(subset=["id"], keep="last")
    fb_map = fb_df.set_index("id")["fb_score"]
    out = qwen.copy()
    joined = out["id"].map(fb_map)
    if "fb_score" in out.columns:
        out["fb_score"] = joined.where(joined.notna(), out["fb_score"])
    else:
        out["fb_score"] = joined
    return out


def _load_extra_news_renames() -> dict[str, str] | None:
    sym_path = _CBQ_DATA_ROOT / "universes" / "symbols.json"
    if not sym_path.is_file():
        sym_path = _CBQ_DATA_ROOT / "symbols.json"
    if not sym_path.is_file():
        return None
    extra: dict[str, str] = {}
    pit_known = set(getattr(news_core, "PIT_RENAMES", ()))
    try:
        raw = json.loads(sym_path.read_text(encoding="utf-8"))
        for old, info in (raw or {}).items():
            if not isinstance(info, dict):
                continue
            target = info.get("to") if info.get("kind") == "rename" else info.get("rename")
            if not target:
                continue
            k = str(old).strip().upper()
            v = str(target).strip().upper()
            if k and v and k != "BBBY" and k not in pit_known:
                extra[k] = v
    except Exception:
        return None
    return extra or None


def build_news_buckets(
    all_tdates: list[str],
    *,
    qwen_path: Path | None = None,
    finbert_path: Path | None = None,
    news_dir: Path | None = None,
    extra_renames: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Qwen+FinBERT news scores joined with PIT-cleaned raw news -> ET causal windows."""
    qp = qwen_path if qwen_path is not None else (EXP_DIR / "exp_b/qwen_scored_full.parquet")
    nd = news_dir if news_dir is not None else NEWS_DIR
    eff_extra_renames = _load_extra_news_renames() if extra_renames is None else extra_renames

    qwen = pd.read_parquet(qp)
    qwen = _restore_true_fb_score(qwen, finbert_path=finbert_path)

    seen_ids: set[int] = set()
    id_to_ts: dict[int, datetime] = {}
    id_to_syms: dict[int, list[str]] = {}
    for ym_f in sorted(nd.glob("20*.jsonl.gz")):
        ym = ym_f.name[:6]
        if ym < "201609":
            continue
        with gzip.open(ym_f, "rt", encoding="utf-8", errors="replace") as fp:
            for line in fp:
                if not line.strip():
                    continue
                try:
                    o = json.loads(line)
                except Exception:
                    continue
                raw_id = o.get("id")
                if raw_id is None:
                    continue
                try:
                    nid = int(raw_id)
                except (TypeError, ValueError):
                    continue
                if nid in seen_ids:
                    continue
                seen_ids.add(nid)
                rec = news_core.clean_news_record(
                    o,
                    file_ym=ym,
                    reject_edited_lag_sec=300.0,
                    extra_renames=eff_extra_renames,
                )
                if rec is None:
                    continue
                id_to_ts[nid] = rec["pit_ts_utc"]
                id_to_syms[nid] = rec["symbols"]

    qwen = qwen[qwen["id"].isin(id_to_ts)].copy()
    if qwen.empty:
        empty = pd.DataFrame(columns=["d", "sym"])
        return empty, empty

    et_t = pd.to_datetime(qwen["id"].map(id_to_ts), utc=True).dt.tz_convert(ET)
    qwen["is_earnings"] = qwen["is_earnings"].astype(float)
    qwen["is_analyst"] = qwen["is_analyst"].astype(float)

    et_dates = et_t.dt.strftime("%Y%m%d").to_numpy()
    et_hms = (et_t.dt.hour * 10000 + et_t.dt.minute * 100 + et_t.dt.second).to_numpy()
    pre_d, morn_d = assign_news_window(et_dates, et_hms, all_tdates)

    qwen["pre_d"] = pre_d
    qwen["morn_d"] = morn_d

    eff_end_date = END_DATE or (max(all_tdates) if all_tdates else "99991231")

    def _agg(sub: pd.DataFrame, d_col: str, prefix: str) -> pd.DataFrame:
        s2 = sub[(sub[d_col] >= START_DATE) & (sub[d_col] <= eff_end_date)].copy()
        if s2.empty:
            return pd.DataFrame(columns=["d", "sym"])
        s2["sym"] = s2["id"].map(id_to_syms)
        s2 = s2.explode("sym")
        s2 = s2[s2["sym"].notna() & (s2["sym"] != "")].copy()
        if s2.empty:
            return pd.DataFrame(columns=["d", "sym"])
        g = (
            s2.groupby([d_col, "sym"], as_index=False)
            .agg(
                cnt=("qwen_raw", "count"),
                qm=("qwen_raw", "mean"),
                qmin=("qwen_raw", "min"),
                qmax=("qwen_raw", "max"),
                qsum=("qwen_raw", "sum"),
                fbm=("fb_score", "mean"),
                earn=("is_earnings", "max"),
                anal=("is_analyst", "max"),
            )
            .rename(columns={d_col: "d"})
        )
        return g.rename(columns={c: f"{prefix}_{c}" for c in g.columns if c not in ("d", "sym")})

    return _agg(qwen[qwen["pre_d"] != ""], "pre_d", "pre"), _agg(qwen[qwen["morn_d"] != ""], "morn_d", "morn")


def main() -> None:
    CENTURION_CACHE.mkdir(parents=True, exist_ok=True)
    print("Loading wide price/mask matrices...")
    w_open = pd.read_parquet(APEX_CACHE / "wide_open.parquet")
    w_close = pd.read_parquet(APEX_CACHE / "wide_close.parquet")
    w_high = pd.read_parquet(APEX_CACHE / "wide_high.parquet")
    w_low = pd.read_parquet(APEX_CACHE / "wide_low.parquet")
    w_vol = pd.read_parquet(APEX_CACHE / "wide_vol.parquet")
    w_mask = pd.read_parquet(APEX_CACHE / "wide_univ_mask.parquet")

    all_tdates = [d.strftime("%Y%m%d") for d in w_open.index]

    prev_c = w_close.shift(1)
    lret = np.log(w_close / prev_c)
    vol20 = lret.rolling(20, min_periods=10).std().shift(1)
    dv20 = (w_close * w_vol).rolling(20, min_periods=10).mean().shift(1)
    tr = np.maximum(w_high - w_low, np.maximum((w_high - prev_c).abs(), (w_low - prev_c).abs())) / (prev_c + 1e-9)
    atr14 = tr.rolling(14, min_periods=10).mean().shift(1)
    spy_lr = lret["SPY"] if "SPY" in lret.columns else lret.mean(axis=1)
    beta60 = (
        lret.rolling(60, min_periods=20)
        .cov(spy_lr)
        .div(spy_lr.rolling(60, min_periods=20).var() + 1e-9, axis=0)
        .clip(0.2, 3.0)
        .shift(1)
    )

    print("Building causal news buckets...")
    nw_pre, nw_morn = build_news_buckets(all_tdates)
    print(f"  pre_0925 rows={len(nw_pre)}, morning_0955 rows={len(nw_morn)}")

    # Strictly lagged T-1 panel features
    panel = pd.read_parquet(APEX_CACHE / "us_apex_panel.parquet")
    panel["d"] = pd.to_datetime(panel["date"]).dt.strftime("%Y%m%d")
    panel_lag_cols = [c for c in LAGGED_PANEL_COLS if c in panel.columns]
    # Shift panel date forward by 1 trading day so row `d == D` holds features known at `(D-1)` close!
    next_tdate_map = {all_tdates[i]: all_tdates[i + 1] for i in range(len(all_tdates) - 1)}
    p_lag = panel[["d", "symbol"] + panel_lag_cols].copy()
    p_lag["d_next"] = p_lag["d"].map(next_tdate_map)
    p_lag = p_lag.dropna(subset=["d_next"]).drop(columns=["d"]).rename(columns={"d_next": "d", "symbol": "sym"})
    for c in panel_lag_cols:
        p_lag[c] = p_lag[c].astype(np.float32)

    # Market state strictly lagged to D-1
    mkt = pd.read_parquet(APEX_CACHE / "market_state.parquet")
    mkt.index = pd.to_datetime(mkt.index)
    mkt["d"] = mkt.index.strftime("%Y%m%d")
    mkt["d_next"] = mkt["d"].map(next_tdate_map)
    mkt_cols = [c for c in mkt.columns if c not in ("d", "d_next")]
    mkt_lag = mkt.dropna(subset=["d_next"]).set_index("d_next")[mkt_cols]

    # Build symbol -> valid dates lookup for fast 5m scanning (dynamic end date from wide_open if END_DATE unset)
    eff_end_date = END_DATE or pd.Timestamp(w_open.index.max()).strftime("%Y%m%d")
    pit_syms = [s for s in w_mask.columns if w_mask.loc["2016-10-15":, s].sum() > 0]
    date_ts_map = {d.strftime("%Y%m%d"): d for d in w_open.index if START_DATE <= d.strftime("%Y%m%d") <= eff_end_date}

    def _scan_5m_symbol(sym: str) -> list[tuple]:
        p = IB_DIR / f"{sym}_5m_raw.csv"
        if not p.exists():
            p = ALPACA_DIR / f"{sym}_5m.csv"
        if not p.exists():
            return []
        bdf = pd.read_csv(p, usecols=["date", "open", "high", "low", "close", "volume"])
        d_s = bdf["date"].str.slice(0, 8)
        t_s = bdf["date"].str.slice(9, 14)
        m = (d_s >= "20160915") & (d_s <= eff_end_date) & (t_s >= "09:35") & (t_s <= "15:55")
        if not m.any():
            return []
        bdf = bdf[m].copy()
        bdf["d"] = d_s[m]
        bdf["t"] = t_s[m]

        # Lagged 20d avg volume for first 5m bar & first 15m (09:35..09:45)
        b1 = bdf[bdf["t"] == "09:35"][["d", "volume"]].drop_duplicates("d").sort_values("d")
        v5_avg_map = dict(zip(b1["d"], b1["volume"].rolling(20, min_periods=10).mean().shift(1)))

        out: list[tuple] = []
        for dv, grp in bdf[bdf["d"] >= START_DATE].groupby("d", sort=False):
            dts = date_ts_map.get(dv)
            if dts is None or w_mask.at[dts, sym] <= 0:
                continue
            v20 = vol20.at[dts, sym]
            d20 = dv20.at[dts, sym]
            a14 = atr14.at[dts, sym]
            pc = prev_c.at[dts, sym]
            op = w_open.at[dts, sym]
            b60 = beta60.at[dts, sym]
            if not (np.isfinite(v20) and np.isfinite(d20) and np.isfinite(pc) and np.isfinite(op)):
                continue
            if d20 < 3e7 or v20 < 0.004 or pc < 5.0:
                continue
            gap = op / pc - 1.0
            if abs(gap) >= 0.35:
                continue

            ts = grp["t"].values
            if len(ts) < 1 or ts[0] != "09:35":
                continue
            o_a = grp["open"].values
            h_a = grp["high"].values
            l_a = grp["low"].values
            c_a = grp["close"].values
            v_a = grp["volume"].values
            if o_a[0] < 5.0:
                continue

            ent_res = resolve_0935_entry_bar(ts, o_a, c_a)
            if ent_res is None:
                continue
            i_ent, ent_px, ent_status = ent_res

            def _last_idx_le(cutoff_t: str, _ts: np.ndarray = ts) -> int:
                hits_le = np.where(_ts <= cutoff_t)[0]
                return int(hits_le[-1]) if len(hits_le) > 0 else 0

            t_idx = {t_val: idx for idx, t_val in enumerate(ts)}
            i945 = t_idx.get("09:45", _last_idx_le("09:45"))
            i950 = t_idx.get("09:50", _last_idx_le("09:50"))
            i1000 = t_idx.get("10:00", _last_idx_le("10:00"))
            i1005 = t_idx.get("10:05", _last_idx_le("10:05"))

            av5 = v5_avg_map.get(dv, np.nan)
            rvol5 = float(v_a[0] / av5) if (np.isfinite(av5) and av5 > 0) else 1.0
            b1_ret = float(c_a[0] / o_a[0] - 1.0)
            if abs(b1_ret) >= 0.25:
                continue
            cloc5 = float((c_a[0] - l_a[0]) / (h_a[0] - l_a[0] + 1e-9))

            h15 = float(np.max(h_a[: i945 + 1]))
            l15 = float(np.min(l_a[: i945 + 1]))
            b3_ret = float(c_a[i945] / o_a[0] - 1.0)
            cloc15 = float((c_a[i945] - l15) / (h15 - l15 + 1e-9))
            rng15 = float((h15 - l15) / (o_a[0] + 1e-9))

            h30 = float(np.max(h_a[: i1000 + 1]))
            l30 = float(np.min(l_a[: i1000 + 1]))
            b6_ret = float(c_a[i1000] / o_a[0] - 1.0)
            cloc30 = float((c_a[i1000] - l30) / (h30 - l30 + 1e-9))

            stp_15 = max(0.025, 1.5 * float(v20))
            stp_20 = max(0.025, 2.0 * float(v20))
            if ent_status == "unfilled" or i_ent < 0:
                raw_0940 = 0.0
                sh_0940_15 = 0.0
                sh_0940_20 = 0.0
                lg_0940_20 = 0.0
            else:
                raw_0940 = float(c_a[-1] / o_a[i_ent] - 1.0)
                sh_0940_15 = simulate_bar_by_bar_stop(o_a, h_a, l_a, c_a, i_ent, stp_15, "short")
                sh_0940_20 = simulate_bar_by_bar_stop(o_a, h_a, l_a, c_a, i_ent, stp_20, "short")
                lg_0940_20 = simulate_bar_by_bar_stop(o_a, h_a, l_a, c_a, i_ent, stp_20, "long")

            has_0950 = "09:50" in t_idx
            has_1005 = "10:05" in t_idx
            raw_0950 = float(c_a[-1] / o_a[i950] - 1.0) if has_0950 else 0.0
            raw_1005 = float(c_a[-1] / o_a[i1005] - 1.0) if has_1005 else 0.0
            sh_0950_20 = simulate_bar_by_bar_stop(o_a, h_a, l_a, c_a, i950, stp_20, "short") if has_0950 else 0.0
            lg_0950_20 = simulate_bar_by_bar_stop(o_a, h_a, l_a, c_a, i950, stp_20, "long") if has_0950 else 0.0
            sh_1005_20 = simulate_bar_by_bar_stop(o_a, h_a, l_a, c_a, i1005, stp_20, "short") if has_1005 else 0.0
            lg_1005_20 = simulate_bar_by_bar_stop(o_a, h_a, l_a, c_a, i1005, stp_20, "long") if has_1005 else 0.0

            out.append((
                dv, sym, float(op), float(ent_px), ent_status, bool(ent_status == "unfilled"),
                float(pc), float(gap), float(v20), float(a14 if np.isfinite(a14) else v20),
                float(d20), float(b60 if np.isfinite(b60) else 1.0),
                rvol5, cloc5, b1_ret, cloc15, rng15, b3_ret, cloc30, b6_ret,
                raw_0940, raw_0950, raw_1005,
                sh_0940_15, sh_0940_20, lg_0940_20, sh_0950_20, lg_0950_20, sh_1005_20, lg_1005_20,
            ))
        return out

    print(f"Scanning 5m bars across {len(pit_syms)} PIT symbols...")
    with ThreadPoolExecutor(max_workers=8) as ex:
        all_rows = [r for sub in ex.map(_scan_5m_symbol, pit_syms) for r in sub]

    cols = [
        "d", "sym", "open_1d", "open_0940", "entry_status", "is_unfilled",
        "prev_c", "gap", "vol20", "atr14", "dv20", "beta60",
        "rvol5", "cloc5", "b1_ret", "cloc15", "rng15", "b3_ret", "cloc30", "b6_ret",
        "raw_0940", "raw_0950", "raw_1005",
        "sh_0940_15", "sh_0940_20", "lg_0940_20", "sh_0950_20", "lg_0950_20", "sh_1005_20", "lg_1005_20",
    ]
    ev = pd.DataFrame(all_rows, columns=cols)
    print(f"  Raw clean 5m stock-days: {len(ev)}")

    # Compute equal-weight market intraday benchmarks per date (for beta-neutral excess target)
    mkt_intra = (
        ev.groupby("d", as_index=False)
        .agg(
            mkt_0940=("raw_0940", "mean"),
            mkt_0950=("raw_0950", "mean"),
            mkt_1005=("raw_1005", "mean"),
            mkt_b1=("b1_ret", "mean"),
            mkt_b3=("b3_ret", "mean"),
            mkt_b6=("b6_ret", "mean"),
        )
    )
    ev = ev.merge(mkt_intra, on="d", how="left")
    ev = ev.merge(nw_pre, on=["d", "sym"], how="left").merge(nw_morn, on=["d", "sym"], how="left")
    for c in ev.columns:
        if c.startswith("pre_") or c.startswith("morn_"):
            ev[c] = ev[c].fillna(0.0).astype(np.float32)

    ev = ev.merge(p_lag, on=["d", "sym"], how="left")
    # Merge lagged market state (D-1)
    ev = ev.merge(mkt_lag.reset_index().rename(columns={"d_next": "d"}), on="d", how="left")

    ev["gap_z"] = (ev["gap"] / (ev["vol20"] + 1e-6)).astype(np.float32)
    ev["b1_z"] = (ev["b1_ret"] / (ev["vol20"] + 1e-6)).astype(np.float32)
    ev["b3_z"] = (ev["b3_ret"] / (ev["vol20"] + 1e-6)).astype(np.float32)
    ev["b6_z"] = (ev["b6_ret"] / (ev["vol20"] + 1e-6)).astype(np.float32)
    ev["rel_b1"] = (ev["b1_ret"] - ev["beta60"] * ev["mkt_b1"]).astype(np.float32)
    ev["rel_b3"] = (ev["b3_ret"] - ev["beta60"] * ev["mkt_b3"]).astype(np.float32)
    ev["rel_b6"] = (ev["b6_ret"] - ev["beta60"] * ev["mkt_b6"]).astype(np.float32)
    ev["y_ex_0940"] = np.where(
        ev["is_unfilled"],
        0.0,
        ev["raw_0940"] - ev["beta60"] * ev["mkt_0940"],
    ).astype(np.float32)
    ev["y_ex_0950"] = (ev["raw_0950"] - ev["beta60"] * ev["mkt_0950"]).astype(np.float32)
    ev["y_ex_1005"] = (ev["raw_1005"] - ev["beta60"] * ev["mkt_1005"]).astype(np.float32)

    # Filter to active Stocks-in-Play events; mark strictly <=09:40 causal subset separately from morn_cnt (09:55)
    ev["is_event_0940"] = (ev["gap_z"].abs() >= 1.1) | (ev["rvol5"] >= 1.6) | (ev["pre_cnt"] > 0)
    is_event = ev["is_event_0940"] | (ev["morn_cnt"] > 0)
    ev_sub = ev[is_event].sort_values(["d", "sym"]).reset_index(drop=True)
    out_intra = CENTURION_CACHE / "intraday_event_panel.parquet"
    ev_sub.to_parquet(out_intra, index=False)
    print(f"Saved intraday_event_panel.parquet: shape={ev_sub.shape}, dates={ev_sub['d'].min()}->{ev_sub['d'].max()}")

    # Also build compact daily short-horizon panel (H=1, H=5, H=10) from us_apex_panel + preds_exp_a
    exp_a = pd.read_parquet(EXP_DIR / "exp_a/preds_exp_a.parquet")
    keep_panel = [
        "date", "symbol", "open", "close", "fwd_open_1", "fwd_open_5", "fwd_open_10", "fwd_open_40",
        "ret_1d", "mom_5d", "mom_10d", "mom_20d", "mom_60d", "idio_mom_20d", "idio_mom_60d", "idio_mom_120d",
        "vol_20d", "ivol_60d", "log_dv_20d", "beta_spy_60", "tug_5d", "tug_20d",
        "pca5_s_1", "pca5_s_3", "pca5_s_5", "pca5_s_10", "pca5_s_20",
        "fb_sent_5d", "fb_sent_20d", "fb_sent_accel", "earn_pead_score", "anal_fb_60d", "no_news_rev_5d",
        "m5_late_early_diff_5d_fill", "m5_late_early_diff_20d_fill", "m5_amihud_20d_fill",
        "m5_smart_money_5d_fill", "m5_rsj_5d_fill", "m5_close_vwap_5d_fill",
    ]
    keep_panel = [c for c in keep_panel if c in panel.columns]
    dp = panel[keep_panel].merge(
        exp_a[["date", "symbol", "zero_ml_rule", "pred_master_h40_5s", "pred_lgb_mono", "pred_cat_mono", "pred_master_h10_5s", "pred_lgb_h10", "pred_cat_h10"]],
        on=["date", "symbol"],
        how="left",
    )
    dp["y1_cs"] = (dp["fwd_open_1"] - dp.groupby("date")["fwd_open_1"].transform("mean")).astype(np.float32)
    dp["y5_cs"] = (dp["fwd_open_5"] - dp.groupby("date")["fwd_open_5"].transform("mean")).astype(np.float32)
    dp["y10_cs"] = (dp["fwd_open_10"] - dp.groupby("date")["fwd_open_10"].transform("mean")).astype(np.float32)
    out_daily = CENTURION_CACHE / "daily_short_horizon_panel.parquet"
    dp.to_parquet(out_daily, index=False)
    print(f"Saved daily_short_horizon_panel.parquet: shape={dp.shape}")


if __name__ == "__main__":
    main()
