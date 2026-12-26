"""US Apex Step 1: Build dynamic SPX+NDX universe, clean daily/5m data, and prepare PIT news for FinBERT."""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import inspect
import json
import os
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CBQ_ROOT = Path(os.getenv("CBQ_ROOT", str(Path.home() / "code" / "cb-quant"))).expanduser()
_CBQ_SRC = CBQ_ROOT / "src"
if _CBQ_SRC.is_dir() and str(_CBQ_SRC) not in sys.path:
    sys.path.insert(0, str(_CBQ_SRC))

from cb_quant import news_core

CBQ_DATA = Path(os.getenv("CBQ_DATA_DIR", str(CBQ_ROOT / "data"))).expanduser()
CACHE_DIR = Path(os.environ.get("CBQ_US_APEX_CACHE_DIR", "~/.qlib/us_apex_cache")).expanduser()
CACHE_DIR.mkdir(parents=True, exist_ok=True)

ET = news_core.ET
START_DATE = "2014-01-01"
LEVERAGED_ETFS: tuple[str, ...] = ("UGL", "QLD", "SSO", "TQQQ", "UPRO", "TNA")
MACRO_ETFS = ["SPY", "QQQ", "SPMO", "BIL", "TLT", "GLD", "IWM", *LEVERAGED_ETFS]

RENAMES: dict[str, str] = {
    "FB": "META", "ANTM": "ELV", "ABC": "COR", "BLL": "BALL", "FBHS": "FBIN", "FLT": "CPAY", "GPS": "GAP",
    "HFC": "DINO", "NLOK": "GEN", "PEAK": "DOC", "PKI": "RVTY", "RE": "EG", "WLTW": "WTW", "FI": "FISV",
    "DISCA": "WBD", "ERTS": "EA", "HANS": "MNST", "RIMM": "BB", "KFT": "MDLZ", "CTRP": "TCOM",
    "UAUA": "UAL", "MICC": "TIGO", "VIP": "VEON",
}
RENAME_DEPTH = 3


def _symbols_json_path() -> Path | None:
    for p in (CBQ_DATA / "universes" / "symbols.json", CBQ_DATA / "symbols.json"):
        if p.is_file():
            return p
    return None


def _extract_rename_target(info: object) -> str | None:
    if not isinstance(info, dict):
        return None
    if info.get("kind") == "rename" and info.get("to"):
        return str(info["to"]).strip().upper()
    if info.get("rename"):
        return str(info["rename"]).strip().upper()
    return None


def load_rename_map() -> dict[str, str]:
    table = dict(RENAMES)
    sym_path = _symbols_json_path()
    if sym_path is not None:
        try:
            raw = json.loads(sym_path.read_text(encoding="utf-8"))
            for old, info in (raw or {}).items():
                target = _extract_rename_target(info)
                k = str(old).strip().upper()
                if not k or not target or k == "BBBY":
                    continue
                if pick_best_daily_file(target) is not None:
                    table[k] = target
        except Exception:
            pass
    return table


_YAML12_BOOL_RE = re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$")


class _Yaml12SafeLoader(yaml.SafeLoader):
    """YAML SafeLoader using YAML 1.2 boolean rules so tickers like ON/OFF/YES/NO stay strings."""


_Yaml12SafeLoader.yaml_implicit_resolvers = {}
for _first_ch, _resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items():
    _filtered = []
    for _tag, _regexp in _resolvers:
        if _tag == "tag:yaml.org,2002:bool":
            if _first_ch in ("t", "T", "f", "F"):
                _filtered.append((_tag, _YAML12_BOOL_RE))
        else:
            _filtered.append((_tag, _regexp))
    if _filtered:
        _Yaml12SafeLoader.yaml_implicit_resolvers[_first_ch] = _filtered


def safe_load_yaml_tickers(text: str) -> dict:
    """Safely parse universe YAML without YAML 1.1 boolean coercion of ON/OFF/YES/NO tickers."""
    return yaml.load(text, Loader=_Yaml12SafeLoader) or {}


def make_renamer(
    table: dict[str, str | tuple[str, str | pd.Timestamp | None, str | pd.Timestamp | None]] | None = None,
    *,
    date_bounds: dict[str, tuple[str | pd.Timestamp | None, str | pd.Timestamp | None]] | None = None,
) -> Callable[..., str]:
    raw_mp = load_rename_map() if table is None else table
    norm_mp: dict[str, tuple[str, pd.Timestamp | None, pd.Timestamp | None]] = {}
    bounds_in = date_bounds or {}
    reuse_eff = getattr(news_core, "TICKER_REUSE_EFFECTIVE_DATES", {})
    reuse_exp = getattr(news_core, "TICKER_REUSE_EXPIRY_DATES", {})
    for k_raw, v_raw in raw_mp.items():
        k = str(k_raw).strip().upper()
        if isinstance(v_raw, tuple):
            tgt, vf, vt = v_raw
        else:
            tgt = v_raw
            if k in bounds_in:
                vf, vt = bounds_in[k]
            else:
                vf, vt = reuse_eff.get(k), reuse_exp.get(k)
        vf_ts = pd.Timestamp(vf) if vf is not None else None
        vt_ts = pd.Timestamp(vt) if vt is not None else None
        norm_mp[k] = (str(tgt).strip().upper(), vf_ts, vt_ts)

    def rename(sym: str, as_of: str | pd.Timestamp | None = None) -> str:
        s = sym.strip().upper()
        as_of_ts = pd.Timestamp(as_of) if as_of is not None else None
        for _ in range(RENAME_DEPTH):
            entry = norm_mp.get(s)
            if entry is None:
                break
            nxt, vf_ts, vt_ts = entry
            if not nxt or nxt == s:
                break
            if as_of_ts is not None:
                if vf_ts is not None and as_of_ts < vf_ts:
                    break
                if vt_ts is not None and as_of_ts > vt_ts:
                    break
            s = nxt
        return s

    return rename


def _call_renamer(ren: Callable[..., str], sym: str, as_of: pd.Timestamp | None = None) -> str:
    if as_of is not None:
        try:
            sig = inspect.signature(ren)
            if "as_of" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                return ren(sym, as_of=as_of)
        except (TypeError, ValueError):
            pass
    return ren(sym)


def _to_parquet_atomic(df: pd.DataFrame, path: Path, *, index: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    df.to_parquet(tmp, index=index)
    tmp.replace(path)

NOISE_RE = news_core.NOISE_RE
BOT_AUTHORS = news_core.BOT_AUTHORS
ROUNDUP_MAX_SYMBOLS = news_core.ROUNDUP_MAX_SYMBOLS
EARN_RE = news_core.EARN_RE
ANALYST_RE = news_core.ANALYST_RE
resolve_pit_symbol = news_core.resolve_pit_symbol
clean_news_record = news_core.clean_news_record
map_trade_date = news_core.map_trade_date


def _load_extra_news_renames(valid_cols: set[str] | None = None) -> dict[str, str] | None:
    sym_path = _symbols_json_path()
    if sym_path is None:
        return None
    extra: dict[str, str] = {}
    pit_known = set(getattr(news_core, "PIT_RENAMES", ()))
    try:
        raw = json.loads(sym_path.read_text(encoding="utf-8"))
        for old, info in (raw or {}).items():
            target = _extract_rename_target(info)
            k = str(old).strip().upper()
            if not k or not target or k == "BBBY" or k in pit_known:
                continue
            if valid_cols is not None:
                if target not in valid_cols:
                    continue
            elif pick_best_daily_file(target) is None:
                continue
            extra[k] = target
    except Exception:
        return None
    return extra or None


def pick_best_daily_file(sym: str) -> Path | None:
    ib_dir = CBQ_DATA / "ib"
    for suffix in ["_1d_20y.csv", "_1d_10y.csv", "_1d_5y.csv", "_1d_3y.csv", "_1d_1y.csv"]:
        p = ib_dir / f"{sym}{suffix}"
        if p.exists() and p.stat().st_size > 100:
            return p
    alp = CBQ_DATA / "alpaca" / f"{sym}_1d.csv"
    if alp.exists() and alp.stat().st_size > 100:
        return alp
    return None


def load_daily_csv(sym: str, end_date: str | None = None) -> pd.DataFrame | None:
    p = pick_best_daily_file(sym)
    if p is None:
        return None
    df = pd.read_csv(p)
    if df.empty or "date" not in df.columns:
        return None
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d", errors="coerce")
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["date", "open", "high", "low", "close", "volume"]).copy()
    df = df[(df["volume"] > 0) & (df["open"] > 0) & (df["close"] > 0)]
    df = df.drop_duplicates(subset=["date"]).sort_values("date")
    df = df[df["date"] >= START_DATE]
    if end_date:
        df = df[df["date"] <= end_date]
    if len(df) < 10:
        return None
    df["symbol"] = sym
    return df[["date", "symbol", "open", "high", "low", "close", "volume"]]


def load_ndx_snapshots(rename: Callable[[str], str] | None = None) -> tuple[list[tuple[pd.Timestamp, set[str]]], set[str]]:
    ren = rename or make_renamer()
    ndx_dir = CBQ_DATA / "universes" / "NDX"
    snaps: list[tuple[pd.Timestamp, set[str]]] = []
    all_ndx: set[str] = set()
    for yf in sorted(ndx_dir.glob("*.yaml")):
        yr = int(yf.stem)
        if yr < 2014:
            continue
        data = safe_load_yaml_tickers(yf.read_text(encoding="utf-8"))
        jan1_dt = pd.Timestamp(f"{yr}-01-01")
        cur = {_call_renamer(ren, str(t), jan1_dt) for t in (data.get("tickers_on_Jan_1") or []) if str(t).strip()}
        all_ndx |= cur
        snaps.append((jan1_dt, set(cur)))
        changes = data.get("changes") or {}
        for d_str in sorted(changes.keys()):
            ch = changes[d_str] or {}
            ch_dt = pd.Timestamp(d_str)
            diffs = {_call_renamer(ren, str(t), ch_dt) for t in (ch.get("difference") or []) if str(t).strip()}
            unions = {_call_renamer(ren, str(t), ch_dt) for t in (ch.get("union") or []) if str(t).strip()}
            cur = (cur - diffs) | unions
            all_ndx |= cur
            snaps.append((ch_dt, set(cur)))
    snaps.sort(key=lambda x: x[0])
    return snaps, all_ndx


def build_universe_and_daily(
    end_date: str | None = None,
    rename: Callable[[str], str] | None = None,
) -> tuple[pd.DatetimeIndex, set[str]]:
    t0 = time.time()
    ren = rename or make_renamer()
    spx_df = pd.read_csv(CBQ_DATA / "universes" / "SPX_history.csv")
    spx_df["date"] = pd.to_datetime(spx_df["date"])
    spx_df = spx_df.sort_values("date").reset_index(drop=True)
    pre_snaps = spx_df[spx_df["date"] <= START_DATE]
    init_idx = pre_snaps.index[-1] if len(pre_snaps) > 0 else 0
    rel_snaps = spx_df.iloc[init_idx:].copy()

    spx_snaps: list[tuple[pd.Timestamp, set[str]]] = []
    all_spx: set[str] = set()
    for _, row in rel_snaps.iterrows():
        snap_dt = pd.Timestamp(row["date"])
        ts = {_call_renamer(ren, t, snap_dt) for t in str(row["tickers"]).split(",") if t.strip()}
        all_spx |= ts
        spx_snaps.append((snap_dt, ts))

    ndx_snaps, all_ndx = load_ndx_snapshots(ren)
    all_syms = all_spx | all_ndx | set(MACRO_ETFS)
    print(f"[Universe] SPX={len(all_spx)}, NDX={len(all_ndx)}, Union+ETFs={len(all_syms)}")

    spy_df = load_daily_csv("SPY", end_date=end_date)
    assert spy_df is not None and not spy_df.empty
    calendar = pd.DatetimeIndex(spy_df["date"].sort_values().unique())
    eff_end = calendar[-1].strftime("%Y-%m-%d")
    print(f"[Daily] Dynamic calendar end_date={eff_end} ({len(calendar)} trading days)")

    dfs = []
    missing = []
    for sym in sorted(all_syms):
        d = load_daily_csv(sym, end_date=eff_end)
        if d is None:
            missing.append(sym)
        else:
            dfs.append(d)
    raw = pd.concat(dfs, ignore_index=True)
    raw = raw[raw["date"].isin(calendar)].copy()

    # Objective IB corrupt reverse-split filter (e.g. PARA 16M price with <1000 vol)
    corrupt_mask = ((raw["open"] > 50000.0) | (raw["close"] > 50000.0)) & (raw["volume"] < 1000.0)
    if corrupt_mask.any():
        bad_syms = raw.loc[corrupt_mask, "symbol"].value_counts().to_dict()
        print(f"[Hygiene] Dropped {int(corrupt_mask.sum())} corrupt price rows: {bad_syms}")
        raw = raw[~corrupt_mask].copy()

    open_m = raw.pivot(index="date", columns="symbol", values="open").reindex(calendar)
    high_m = raw.pivot(index="date", columns="symbol", values="high").reindex(calendar)
    low_m = raw.pivot(index="date", columns="symbol", values="low").reindex(calendar)
    close_m = raw.pivot(index="date", columns="symbol", values="close").reindex(calendar)
    vol_m = raw.pivot(index="date", columns="symbol", values="volume").reindex(calendar)

    valid_cols = set(close_m.columns)
    spx_mask = pd.DataFrame(False, index=calendar, columns=close_m.columns)
    ndx_mask = pd.DataFrame(False, index=calendar, columns=close_m.columns)

    sp_ptr, sp_cur = 0, set()
    nd_ptr, nd_cur = 0, set()
    for dt in calendar:
        while sp_ptr < len(spx_snaps) and spx_snaps[sp_ptr][0] <= dt:
            sp_cur = spx_snaps[sp_ptr][1] & valid_cols
            sp_ptr += 1
        while nd_ptr < len(ndx_snaps) and ndx_snaps[nd_ptr][0] <= dt:
            nd_cur = ndx_snaps[nd_ptr][1] & valid_cols
            nd_ptr += 1
        if sp_cur:
            spx_mask.loc[dt, list(sp_cur)] = True
        if nd_cur:
            ndx_mask.loc[dt, list(nd_cur)] = True

    for m in MACRO_ETFS:
        if m in spx_mask.columns:
            spx_mask[m] = False
        if m in ndx_mask.columns:
            ndx_mask[m] = False
    univ_mask = (spx_mask | ndx_mask) & close_m.notna()
    for m in MACRO_ETFS:
        if m in univ_mask.columns:
            univ_mask[m] = False

    for yr in range(2015, int(calendar[-1].year) + 1):
        ym = calendar.year == yr
        if ym.any():
            cnt = univ_mask.loc[ym].sum(axis=1).mean()
            print(f"  {yr}: avg active SPX|NDX with daily data = {cnt:.1f}")

    _to_parquet_atomic(open_m, CACHE_DIR / "wide_open.parquet", index=True)
    _to_parquet_atomic(high_m, CACHE_DIR / "wide_high.parquet", index=True)
    _to_parquet_atomic(low_m, CACHE_DIR / "wide_low.parquet", index=True)
    _to_parquet_atomic(close_m, CACHE_DIR / "wide_close.parquet", index=True)
    _to_parquet_atomic(vol_m, CACHE_DIR / "wide_vol.parquet", index=True)
    _to_parquet_atomic(univ_mask, CACHE_DIR / "wide_univ_mask.parquet", index=True)
    _to_parquet_atomic(spx_mask, CACHE_DIR / "wide_spx_mask.parquet", index=True)
    _to_parquet_atomic(ndx_mask, CACHE_DIR / "wide_ndx_mask.parquet", index=True)
    print(f"[Daily] Saved wide matrices ({len(calendar)} days x {len(valid_cols)} syms) in {time.time() - t0:.1f}s")
    return calendar, valid_cols


def _process_one_5m(path_str: str) -> pd.DataFrame | None:
    p = Path(path_str)
    sym = p.name.replace("_5m_raw.csv", "")
    try:
        df = pd.read_csv(p)
    except Exception:
        return None
    if df.empty or "date" not in df.columns:
        return None
    s = df["date"].astype(str)
    df["d"] = s.str.slice(0, 8)
    df["hm"] = s.str.slice(9, 14)
    df = df[(df["hm"] >= "09:35") & (df["hm"] <= "16:00")].copy()
    if df.empty:
        return None
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close", "volume"])
    df = df[(df["open"] > 0) & (df["close"] > 0)]
    if df.empty:
        return None

    df["prev_c"] = df.groupby("d")["close"].shift(1)
    df["r"] = np.where(df["prev_c"].notna(), np.log(df["close"] / df["prev_c"]), np.log(df["close"] / df["open"]))
    df["r2"] = df["r"] ** 2
    df["r2_pos"] = np.where(df["r"] > 0, df["r2"], 0.0)
    df["r2_neg"] = np.where(df["r"] < 0, df["r2"], 0.0)
    df["dv"] = df["close"] * df["volume"]
    df["rv_vol"] = df["r"] * df["volume"]
    df["absr_dv"] = np.abs(df["r"]) / (df["dv"] + 1.0)
    df["is_last30"] = df["hm"] >= "15:35"
    df["is_first30"] = df["hm"] <= "10:00"
    df["vol_last30"] = np.where(df["is_last30"], df["volume"], 0.0)

    g = df.groupby("d", sort=True)
    cnt = g["close"].count()
    valid_days = cnt[cnt >= 10].index
    if len(valid_days) == 0:
        return None

    agg = pd.DataFrame(index=valid_days)
    o_first = g["open"].first().loc[valid_days]
    c_last = g["close"].last().loc[valid_days]
    h_max = g["high"].max().loc[valid_days]
    l_min = g["low"].min().loc[valid_days]
    v_sum = g["volume"].sum().loc[valid_days]
    dv_sum = g["dv"].sum().loc[valid_days]
    rv = g["r2"].sum().loc[valid_days]
    r2_pos = g["r2_pos"].sum().loc[valid_days]
    r2_neg = g["r2_neg"].sum().loc[valid_days]
    r_mean = g["r"].mean().loc[valid_days]

    agg["m5_rv"] = rv
    agg["m5_rsj"] = (r2_pos - r2_neg) / (rv + 1e-12)
    vwap_day = dv_sum / (v_sum + 1e-9)
    agg["m5_close_vwap"] = (c_last - vwap_day) / (h_max - l_min + 1e-9)
    agg["m5_vol_last30_ratio"] = g["vol_last30"].sum().loc[valid_days] / (v_sum + 1e-9)
    agg["m5_smart_money"] = g["rv_vol"].sum().loc[valid_days] / (v_sum + 1e-9) - r_mean
    agg["m5_amihud"] = g["absr_dv"].mean().loc[valid_days] * 1e9

    first30 = df[df["is_first30"]].groupby("d")["close"].last().reindex(valid_days)
    last30_o = df[df["is_last30"]].groupby("d")["open"].first().reindex(valid_days)
    agg["m5_first30_ret"] = (first30 / o_first - 1.0).fillna(0.0)
    agg["m5_last30_ret"] = (c_last / last30_o - 1.0).fillna(0.0)
    agg["m5_late_early_diff"] = agg["m5_last30_ret"] - agg["m5_first30_ret"]

    agg = agg.reset_index().rename(columns={"d": "date"})
    agg["date"] = pd.to_datetime(agg["date"], format="%Y%m%d")
    agg["symbol"] = sym
    return agg


def build_5m_cache(valid_cols: set[str]) -> None:
    t0 = time.time()
    files = sorted(str(p) for p in (CBQ_DATA / "ib").glob("*_5m_raw.csv") if p.name.replace("_5m_raw.csv", "") in valid_cols)
    print(f"[5m] Processing {len(files)} 5m files...")
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_process_one_5m, files, chunksize=16):
            if res is not None:
                rows.append(res)
    m5 = pd.concat(rows, ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)
    g = m5.groupby("symbol", sort=False)
    for col in ["m5_rsj", "m5_close_vwap", "m5_vol_last30_ratio", "m5_smart_money", "m5_late_early_diff", "m5_amihud"]:
        m5[f"{col}_5d"] = g[col].transform(lambda s: s.rolling(5, min_periods=3).mean())
        m5[f"{col}_20d"] = g[col].transform(lambda s: s.rolling(20, min_periods=10).mean())
    _to_parquet_atomic(m5, CACHE_DIR / "micro_5m.parquet", index=False)
    print(f"[5m] Saved micro_5m.parquet ({len(m5):,} rows) in {time.time() - t0:.1f}s")


def build_clean_news(
    calendar: pd.DatetimeIndex,
    valid_cols: set[str],
    rename: Callable[[str], str] | None = None,
    *,
    news_dir: Path | None = None,
    output_path: Path | None = None,
    extra_renames: dict[str, str] | None = None,
    reject_edited_lag_sec: float = 300.0,
) -> pd.DataFrame:
    t0 = time.time()
    del rename  # News PIT ticker resolution is governed by cb_quant.news_core.
    cal_dates = [d.date() for d in calendar]
    cal_set = set(cal_dates)
    eff_extra_renames = _load_extra_news_renames(valid_cols=valid_cols) if extra_renames is None else extra_renames
    src_dir = news_dir if news_dir is not None else (CBQ_DATA / "news")
    out_path = output_path if output_path is not None else (CACHE_DIR / "clean_news_for_finbert.parquet")

    seen: set[int] = set()
    records: list[dict[str, object]] = []
    for f in sorted(src_dir.glob("20*.jsonl.gz")):
        file_ym = f.name[:6] if len(f.name) >= 6 and f.name[:6].isdigit() else None
        with gzip.open(f, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                raw_id = obj.get("id")
                if raw_id is None:
                    continue
                try:
                    nid = int(raw_id)
                except (TypeError, ValueError):
                    continue
                if nid in seen:
                    continue
                rec = news_core.clean_news_record(
                    obj,
                    valid_symbols=valid_cols,
                    file_ym=file_ym,
                    reject_edited_lag_sec=reject_edited_lag_sec,
                    extra_renames=eff_extra_renames,
                )
                if rec is None:
                    continue
                pit_ts = rec["pit_ts_utc"]
                td_date = news_core.map_trade_date(pit_ts, cal_dates, cal_set=cal_set)
                if td_date is None:
                    continue
                rel = list(rec["symbols"])
                seen.add(nid)
                records.append({
                    "id": int(rec["id"]),
                    "trade_date": pd.Timestamp(td_date),
                    "pit_ts_utc": pd.Timestamp(pit_ts),
                    "symbols": "|".join(rel),
                    "symbols_list": rel,
                    "headline": rec["headline"],
                    "author": rec["author"],
                    "is_earnings": bool(rec["is_earnings"]),
                    "is_analyst": bool(rec["is_analyst"]),
                })

    cols = [
        "id", "trade_date", "pit_ts_utc", "symbols", "symbols_list",
        "headline", "author", "is_earnings", "is_analyst",
    ]
    news_df = pd.DataFrame(records, columns=cols)
    _to_parquet_atomic(news_df, out_path)
    print(f"[News] Saved {out_path.name} ({len(news_df):,} unique hard headlines) in {time.time() - t0:.1f}s")
    return news_df


def main() -> None:
    parser = argparse.ArgumentParser(description="US Apex Step 1: Universe, 5m & PIT News Prep")
    parser.add_argument("--end-date", default=None, help="Optional max date YYYY-MM-DD (default: latest SPY bar)")
    args = parser.parse_args()

    t_all = time.time()
    ren = make_renamer()
    cal, valid_cols = build_universe_and_daily(end_date=args.end_date, rename=ren)
    build_5m_cache(valid_cols)
    build_clean_news(cal, valid_cols, rename=ren)
    print(f"[DONE] Phase 1 local prep finished in {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
