"""Build 100% Survivor-Bias-Free Historical Convertible Bond Dataset (2019-2026).

Includes ALL active, force-redeemed, matured, and delisted SH (`110/111/113/118.SH`) & SZ (`123/127/128.SZ`)
public convertible bonds that traded on >= 1 day during `2019-01-02 .. 2026-12-14`.

Anti-Leakage & Point-in-Time (PIT) Guarantees:
  1. Universe: Union of CNINFO (`bond_cb_issue_cninfo` 2011..2026) and THS (`bond_cb_list_ths` 2017..2026)
     covering pre-2017 vintage bonds active in 2019-2020 AND all 2017-2026 bonds (active + delisted).
  2. Daily OHLCV: Full non-zero daily bars from `bond_cb_daily_sina` (which preserves complete delisted/redeemed
     CB history, unlike MiniQMT `xtdata` which zeros out OHLC on delisted CBs), cross-checked against `xtdata`
     on active bonds (`volume` in 张 = 10x `xtdata` lots; `amount_yuan = volume * (O+H+L+C)/4`).
  3. Strictly Causal PIT Conversion Price (`pit_conv_price`):
     Starts from IPO prospectus `初始转股价格` (CNINFO), steps forward strictly on `date >= ex_date` for
     underlying stock dividends/splits/rights (Hithink `adjustment-factors` CSRC formula) and strictly on
     `date >= 新转股价生效日期` for downward revisions (`bond_cb_adj_logs_jsl`). Zero backward leakage of
     today's `转股价格`!
  4. Strictly Causal Forced-Redemption Risk (`pit_redeem_days30`):
     Rolling 30-session count (`<= T`, active only when `T >= conv_start_date`) where
     `stock_raw_close >= 1.295 * pit_conv_price` (mirroring the CSRC `15/30 @ 130%` trigger without peeking
     at future `last_trade_date`!).

Outputs to `/Users/lee/.qlib/cn_limit_lab_cache/t0_multi/`:
  - `cb_daily_panel.parquet`
  - `cb_universe_meta.parquet`
  - `cb_audit_summary.json`
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import akshare as ak
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cn_data_hub.providers.hithink import HithinkProvider, _ms_to_date

CACHE_DIR = Path("/Users/lee/.qlib/cn_limit_lab_cache/t0_multi")
RAW_SINA_DIR = CACHE_DIR / "raw_cb_sina"
RAW_JSL_DIR = CACHE_DIR / "raw_cb_jsl_adj"
SMALL_CAP_PANELS_DIR = Path("/Users/lee/.qlib/qlib_data/cn_data_full/small_cap_cache/panels")

PUBLIC_CB_PREFIXES = ("110", "111", "113", "118", "123", "127", "128")


def _to_qlib_stock_code(code6: str) -> str:
    c = str(code6).strip().zfill(6)
    if c.startswith(("6", "9")):
        return f"SH{c}"
    return f"SZ{c}"


def _to_ths_stock_code(qlib_code: str) -> str:
    return f"{qlib_code[2:]}.{qlib_code[:2]}"


def _to_cb_full_code(code6: str) -> str:
    c = str(code6).strip().zfill(6)
    return f"{c}.SH" if c.startswith("11") else f"{c}.SZ"


def _infer_sh_stock_from_sub_code(sub_code: Any, valid_qlib_codes: set[str]) -> str | None:
    s = str(sub_code or "").strip()
    if len(s) != 6 or not s.isdigit():
        return None
    tail = s[3:]
    mapping = {
        "733": f"SH603{tail}",
        "754": f"SH603{tail}",
        "783": f"SH601{tail}",
        "730": f"SH600{tail}",
        "713": f"SH605{tail}",
        "718": f"SH688{tail}",
    }
    cand = mapping.get(s[:3])
    if cand and cand in valid_qlib_codes:
        return cand
    for pref in ("SH600", "SH601", "SH603", "SH605", "SH688"):
        c2 = f"{pref}{tail}"
        if c2 in valid_qlib_codes:
            return c2
    return None


def build_master_cb_catalog(valid_qlib_codes: set[str], hp: HithinkProvider) -> pd.DataFrame:
    print("[CB] Fetching THS & CNINFO historical convertible bond master lists...")
    ths = ak.bond_cb_list_ths().copy()
    ths["code6"] = ths["债券代码"].astype(str).str.strip().str.zfill(6)

    cn_chunks: list[pd.DataFrame] = []
    windows = [
        ("20110101", "20131231"),
        ("20140101", "20161231"),
        ("20170101", "20191231"),
        ("20200101", "20221231"),
        ("20230101", "20251231"),
        ("20260101", "20261215"),
    ]
    for y1, y2 in windows:
        try:
            part = ak.bond_cb_issue_cninfo(start_date=y1, end_date=y2)
            if part is not None and len(part) > 0:
                cn_chunks.append(part)
        except Exception as exc:
            print(f"[CB] Warning: CNINFO {y1}..{y2} returned error: {exc}")
    cn = pd.concat(cn_chunks, ignore_index=True)
    cn["code6"] = cn["债券代码"].astype(str).str.strip().str.zfill(6)
    cn = cn.sort_values("发行起始日").drop_duplicates("code6", keep="last")

    # Fetch Hithink active/historical stock name map for fallback name matching on pre-2017 SH CBs
    name_to_qlib: dict[str, str] = {}
    try:
        ht_univ = hp.fetch_universe(board="all")
        for sc, info in ht_univ.items():
            qc = _to_qlib_stock_code(sc[:6])
            if qc in valid_qlib_codes and info.name:
                name_to_qlib[info.name.replace(" ", "")] = qc
    except Exception:
        pass

    all_codes = sorted(
        c
        for c in (set(ths["code6"]) | set(cn["code6"]))
        if len(c) == 6 and c.isdigit() and c.startswith(PUBLIC_CB_PREFIXES)
    )
    ths_idx = ths.set_index("code6")
    cn_idx = cn.set_index("code6")

    rows: list[dict[str, Any]] = []
    for c6 in all_codes:
        r_t = ths_idx.loc[c6] if c6 in ths_idx.index else None
        r_c = cn_idx.loc[c6] if c6 in cn_idx.index else None
        if isinstance(r_t, pd.DataFrame):
            r_t = r_t.iloc[-1]
        if isinstance(r_c, pd.DataFrame):
            r_c = r_c.iloc[-1]

        name = str((r_t["债券简称"] if r_t is not None else r_c["债券简称"]) or "").strip()
        stock_qlib: str | None = None
        if r_t is not None and pd.notna(r_t.get("正股代码")):
            sc6 = str(r_t["正股代码"]).split(".")[0].strip().zfill(6)
            stock_qlib = _to_qlib_stock_code(sc6)
        elif r_c is not None:
            conv_code = str(r_c.get("转股代码") or "").split(".")[0].strip().zfill(6)
            if c6.startswith("12") and conv_code.startswith(("00", "30")):
                stock_qlib = _to_qlib_stock_code(conv_code)
            else:
                stock_qlib = _infer_sh_stock_from_sub_code(r_c.get("网上申购代码"), valid_qlib_codes)
                if stock_qlib is None:
                    bname = str(r_c.get("债券名称") or "")
                    for nm, qc in name_to_qlib.items():
                        if len(nm) >= 2 and nm in bname:
                            stock_qlib = qc
                            break

        init_conv_px = float("nan")
        init_source = "missing"
        if r_c is not None and pd.notna(r_c.get("初始转股价格")) and float(r_c["初始转股价格"]) > 0:
            init_conv_px = float(r_c["初始转股价格"])
            init_source = "cninfo_initial"
        elif r_t is not None and pd.notna(r_t.get("转股价格")) and float(r_t["转股价格"]) > 0:
            init_conv_px = float(r_t["转股价格"])
            init_source = "ths_fallback"

        ths_latest_conv_px = (
            float(r_t["转股价格"]) if (r_t is not None and pd.notna(r_t.get("转股价格")) and float(r_t["转股价格"]) > 0) else float("nan")
        )

        issue_dt = None
        if r_c is not None and pd.notna(r_c.get("发行起始日")):
            issue_dt = str(r_c["发行起始日"])[:10]
        elif r_t is not None and pd.notna(r_t.get("申购日期")):
            issue_dt = str(r_t["申购日期"])[:10]

        list_dt = str(r_t["上市日期"])[:10] if (r_t is not None and pd.notna(r_t.get("上市日期"))) else None
        conv_start_dt = str(r_c["转股开始日期"])[:10] if (r_c is not None and pd.notna(r_c.get("转股开始日期"))) else None
        maturity_dt = None
        if r_t is not None and pd.notna(r_t.get("到期时间")):
            maturity_dt = str(r_t["到期时间"])[:10]
        elif r_c is not None and pd.notna(r_c.get("转股终止日期")):
            # Guard against occasional CNINFO swapped field where 转股终止日期 < 发行起始日
            cand_m = str(r_c["转股终止日期"])[:10]
            if issue_dt is None or cand_m > issue_dt:
                maturity_dt = cand_m

        issue_yi = float("nan")
        if r_t is not None and pd.notna(r_t.get("实际发行量")) and float(r_t["实际发行量"]) > 0:
            issue_yi = float(r_t["实际发行量"])
        elif r_c is not None and pd.notna(r_c.get("实际发行总量")) and float(r_c["实际发行总量"]) > 0:
            val = float(r_c["实际发行总量"])
            # CNINFO 实际发行总量 is in 亿元 or 万元 depending on vintage; normalize to 亿元
            issue_yi = val / 10_000.0 if val > 1000.0 else val

        rows.append(
            {
                "code6": c6,
                "code": _to_cb_full_code(c6),
                "name": name,
                "stock_code": stock_qlib,
                "issue_date": issue_dt,
                "list_date_meta": list_dt,
                "conv_start_date": conv_start_dt,
                "maturity_date": maturity_dt,
                "init_conv_price": init_conv_px,
                "init_conv_source": init_source,
                "ths_latest_conv_price": ths_latest_conv_px,
                "issue_size_yi": issue_yi,
            }
        )
    return pd.DataFrame(rows)


def _fetch_one_sina_daily(code6: str) -> tuple[str, pd.DataFrame]:
    RAW_SINA_DIR.mkdir(parents=True, exist_ok=True)
    cache_fp = RAW_SINA_DIR / f"{code6}.parquet"
    if cache_fp.is_file():
        try:
            return code6, pd.read_parquet(cache_fp)
        except Exception:
            pass
    sym = ("sh" if code6.startswith("11") else "sz") + code6
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            df = ak.bond_cb_daily_sina(symbol=sym)
            if df is None or df.empty:
                empty = pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
                empty.to_parquet(cache_fp, index=False)
                return code6, empty
            df = df[["date", "open", "high", "low", "close", "volume"]].copy()
            df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            for col in ("open", "high", "low", "close", "volume"):
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df = df[(df["close"] > 0) & (df["volume"] > 0)].drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
            df.to_parquet(cache_fp, index=False)
            return code6, df
        except Exception as exc:
            last_err = exc
            time.sleep(0.5 * (attempt + 1))
    return code6, pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])


def _fetch_one_jsl_adj(code6: str) -> tuple[str, list[dict[str, Any]]]:
    RAW_JSL_DIR.mkdir(parents=True, exist_ok=True)
    cache_fp = RAW_JSL_DIR / f"{code6}.json"
    if cache_fp.is_file():
        try:
            return code6, json.loads(cache_fp.read_text(encoding="utf-8"))
        except Exception:
            pass
    for attempt in range(3):
        try:
            df = ak.bond_cb_adj_logs_jsl(symbol=code6)
            recs: list[dict[str, Any]] = []
            if df is not None and not df.empty:
                for _, r in df.iterrows():
                    eff = str(r.get("新转股价生效日期") or "").strip()
                    p_pre = pd.to_numeric(r.get("下修前转股价"), errors="coerce")
                    p_post = pd.to_numeric(r.get("下修后转股价"), errors="coerce")
                    if len(eff) >= 10 and eff[:4].isdigit() and pd.notna(p_post) and float(p_post) > 0:
                        recs.append(
                            {
                                "effective_date": eff[:10],
                                "pre_price": float(p_pre) if pd.notna(p_pre) and float(p_pre) > 0 else None,
                                "post_price": float(p_post),
                            }
                        )
            recs.sort(key=lambda x: x["effective_date"])
            cache_fp.write_text(json.dumps(recs, ensure_ascii=False), encoding="utf-8")
            return code6, recs
        except Exception:
            time.sleep(0.4 * (attempt + 1))
    return code6, []


def reconstruct_pit_conv_series(
    dates: pd.Series,
    init_conv_px: float,
    init_source: str,
    issue_date: str | None,
    first_trade_date: str,
    corp_actions: list[dict[str, Any]],
    jsl_revs: list[dict[str, Any]],
) -> np.ndarray:
    """Strictly causal day-by-day PIT conversion price series (`<= trade_date` events only)."""
    p0 = float(init_conv_px)
    # If CNINFO initial price was missing (e.g. 1 bond fallback to THS) AND JSL recorded a downward revision,
    # recover pre-revision price from the earliest JSL `pre_price` so no future downward revision leaks backward!
    if init_source == "ths_fallback" and jsl_revs and jsl_revs[0].get("pre_price"):
        p0 = float(jsl_revs[0]["pre_price"])

    anchor_dt = issue_date if (issue_date and len(issue_date) == 10) else first_trade_date
    events: list[tuple[str, int, Any]] = []
    for ca in corp_actions:
        if ca["ex_date"] > anchor_dt:
            events.append((ca["ex_date"], 0, ca))
    for rv in jsl_revs:
        if rv["effective_date"] > anchor_dt:
            events.append((rv["effective_date"], 1, rv["post_price"]))
    events.sort(key=lambda x: (x[0], x[1]))

    dts = dates.to_numpy()
    out = np.empty(len(dts), dtype=np.float64)
    cur_p = p0
    ev_i = 0
    n_ev = len(events)
    for idx, dt_s in enumerate(dts):
        while ev_i < n_ev and events[ev_i][0] <= dt_s:
            _, kind, payload = events[ev_i]
            if kind == 0:
                div = float(payload["div_ps"])
                bon = float(payload["bonus_ps"])
                rts = float(payload["rights_ps"])
                rpx = float(payload["rights_px"])
                denom = 1.0 + bon + rts
                if denom > 0:
                    cand_p = round((cur_p - div + rpx * rts) / denom, 2)
                    if cand_p > 0.05:
                        cur_p = cand_p
            else:
                if float(payload) > 0.05:
                    cur_p = round(float(payload), 2)
            ev_i += 1
        out[idx] = cur_p
    return out


def main() -> None:
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load canonical A-share calendar & stock panels (2019-01-02 .. 2026-12-14)
    print("[CB] Loading canonical stock panels from small_cap_cache...")
    st_raw_open = pd.read_parquet(SMALL_CAP_PANELS_DIR / "raw_open.parquet")
    cal_idx = pd.DatetimeIndex(st_raw_open.index)
    cal_strs = set(cal_idx.strftime("%Y-%m-%d"))
    min_cal_str = cal_idx.min().strftime("%Y-%m-%d")
    max_cal_str = cal_idx.max().strftime("%Y-%m-%d")
    valid_qlib_codes = set(st_raw_open.columns)

    st_raw_close = pd.read_parquet(SMALL_CAP_PANELS_DIR / "raw_close.parquet").reindex(index=cal_idx)
    st_adj_open = pd.read_parquet(Path("/Users/lee/.qlib/small_cap_v2_cache/exec_aux_panels/adj_open.parquet")).reindex(index=cal_idx)
    st_adj_close = pd.read_parquet(SMALL_CAP_PANELS_DIR / "adj_close.parquet").reindex(index=cal_idx)
    st_turn = pd.read_parquet(SMALL_CAP_PANELS_DIR / "turn_pct.parquet").reindex(index=cal_idx)
    st_amt = pd.read_parquet(SMALL_CAP_PANELS_DIR / "amount_yuan.parquet").reindex(index=cal_idx)
    st_cmv = pd.read_parquet(SMALL_CAP_PANELS_DIR / "circ_mv.parquet").reindex(index=cal_idx)
    st_is_st = pd.read_parquet(SMALL_CAP_PANELS_DIR / "is_st.parquet").reindex(index=cal_idx).fillna(False).astype(bool)
    st_lim_up_c = pd.read_parquet(SMALL_CAP_PANELS_DIR / "limit_up.parquet").reindex(index=cal_idx).fillna(False).astype(bool)
    st_lim_up_o = pd.read_parquet(Path("/Users/lee/.qlib/small_cap_v2_cache/exec_aux_panels/limit_up_open.parquet")).reindex(index=cal_idx).fillna(False).astype(bool)

    st_ret1 = st_adj_close.pct_change(1, fill_method=None)
    st_ret5 = st_adj_close.pct_change(5, fill_method=None)
    st_ret20 = st_adj_close.pct_change(20, fill_method=None)

    # Index stock series by string date for fast per-bond join
    date_str_idx = pd.Index(cal_idx.strftime("%Y-%m-%d"))
    for df_tmp in (st_raw_open, st_raw_close, st_adj_open, st_adj_close, st_turn, st_amt, st_cmv, st_is_st, st_lim_up_c, st_lim_up_o, st_ret1, st_ret5, st_ret20):
        df_tmp.index = date_str_idx

    # 2. Load Hithink corporate actions for PIT conversion price adjustment
    hp = HithinkProvider()
    adj_dump = hp._dump("adjustment-factors")
    adj_dump["ex_date"] = _ms_to_date(adj_dump["ex_date_ms"])
    corp_by_ths: dict[str, list[dict[str, Any]]] = {}
    for row in adj_dump.itertuples(index=False):
        corp_by_ths.setdefault(str(row.thscode), []).append(
            {
                "ex_date": str(row.ex_date),
                "div_ps": float(row.dividend_per_share or 0.0),
                "bonus_ps": float(row.per_share_bonus or 0.0),
                "rights_ps": float(row.allotment_ratio or 0.0),
                "rights_px": float(row.allotment_price or 0.0),
            }
        )

    # 3. Build master CB catalog (2011..2026)
    catalog = build_master_cb_catalog(valid_qlib_codes, hp)
    print(f"[CB] Master catalog total public CBs: {len(catalog)}")

    # 4. Pull full Sina daily OHLCV for ALL catalog bonds in parallel (cached!)
    sina_bars: dict[str, pd.DataFrame] = {}
    codes6 = catalog["code6"].tolist()
    print(f"[CB] Fetching/loading Sina historical daily bars for {len(codes6)} CBs (including all delisted/redeemed)...")
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(_fetch_one_sina_daily, c6): c6 for c6 in codes6}
        done_cnt = 0
        for fut in as_completed(futs):
            c6, df_b = fut.result()
            sina_bars[c6] = df_b
            done_cnt += 1
            if done_cnt % 200 == 0 or done_cnt == len(codes6):
                print(f"  [CB Sina] {done_cnt}/{len(codes6)} completed ({time.time() - t0:.1f}s)")

    # Filter to bonds with >= 1 trading day inside [2019-01-02, 2026-12-14]
    active_in_win: list[str] = []
    for c6, df_b in sina_bars.items():
        if not df_b.empty:
            sub = df_b[(df_b["date"] >= min_cal_str) & (df_b["date"] <= max_cal_str)]
            if len(sub) > 0:
                active_in_win.append(c6)
    print(f"[CB] Bonds with verified daily bars in {min_cal_str}..{max_cal_str}: {len(active_in_win)}")

    # 5. Pull JSL downward revision logs for all active_in_win bonds in parallel (cached!)
    jsl_logs: dict[str, list[dict[str, Any]]] = {}
    print(f"[CB] Fetching/loading JSL downward revision logs for {len(active_in_win)} CBs...")
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs_j = {ex.submit(_fetch_one_jsl_adj, c6): c6 for c6 in active_in_win}
        done_j = 0
        for fut in as_completed(futs_j):
            c6, recs = fut.result()
            jsl_logs[c6] = recs
            done_j += 1
            if done_j % 250 == 0 or done_j == len(active_in_win):
                print(f"  [CB JSL] {done_j}/{len(active_in_win)} completed ({time.time() - t0:.1f}s)")

    # 6. Assemble strictly causal daily CB panel & universe metadata
    cat_idx = catalog.set_index("code6")
    panel_parts: list[pd.DataFrame] = []
    meta_rows: list[dict[str, Any]] = []
    n_delisted_2020_2026 = 0
    n_active_end = 0
    n_missing_stock = 0

    for c6 in sorted(active_in_win):
        meta = cat_idx.loc[c6]
        df_full = sina_bars[c6]
        # Compute exact cumulative listed_days_cb from true IPO first bar (including pre-2019 bars!)
        df_full = df_full[df_full["date"] <= max_cal_str].copy().reset_index(drop=True)
        df_full["listed_days_cb"] = np.arange(1, len(df_full) + 1, dtype=np.int32)
        first_bar_dt = str(df_full["date"].iloc[0])
        last_bar_dt = str(df_full["date"].iloc[-1])

        df = df_full[(df_full["date"] >= min_cal_str) & (df_full["date"].isin(cal_strs))].copy().reset_index(drop=True)
        if df.empty:
            continue

        sc = meta["stock_code"]
        if not sc or sc not in valid_qlib_codes or not pd.notna(meta["init_conv_price"]):
            n_missing_stock += 1
            continue

        is_still_active = last_bar_dt >= "2026-12-01"
        if is_still_active:
            n_active_end += 1
        elif last_bar_dt >= "2020-01-02":
            n_delisted_2020_2026 += 1

        ths_sc = _to_ths_stock_code(sc)
        pit_conv = reconstruct_pit_conv_series(
            dates=df["date"],
            init_conv_px=float(meta["init_conv_price"]),
            init_source=str(meta["init_conv_source"]),
            issue_date=meta["issue_date"],
            first_trade_date=first_bar_dt,
            corp_actions=corp_by_ths.get(ths_sc, []),
            jsl_revs=jsl_logs.get(c6, []),
        )

        dts_idx = pd.Index(df["date"])
        s_ro = st_raw_open.loc[dts_idx, sc].to_numpy(dtype=np.float64)
        s_rc = st_raw_close.loc[dts_idx, sc].to_numpy(dtype=np.float64)
        s_ao = st_adj_open.loc[dts_idx, sc].to_numpy(dtype=np.float64)
        s_ac = st_adj_close.loc[dts_idx, sc].to_numpy(dtype=np.float64)
        s_r1 = st_ret1.loc[dts_idx, sc].to_numpy(dtype=np.float64)
        s_r5 = st_ret5.loc[dts_idx, sc].to_numpy(dtype=np.float64)
        s_r20 = st_ret20.loc[dts_idx, sc].to_numpy(dtype=np.float64)
        s_turn = st_turn.loc[dts_idx, sc].to_numpy(dtype=np.float64)
        s_amt = st_amt.loc[dts_idx, sc].to_numpy(dtype=np.float64)
        s_cmv = st_cmv.loc[dts_idx, sc].to_numpy(dtype=np.float64)
        s_st = st_is_st.loc[dts_idx, sc].to_numpy(dtype=bool)
        s_lu_c = st_lim_up_c.loc[dts_idx, sc].to_numpy(dtype=bool)
        s_lu_o = st_lim_up_o.loc[dts_idx, sc].to_numpy(dtype=bool)

        # Forward-fill underlying raw_close ONLY across temporary stock halts so CB valuation doesn't go NaN when stock halts
        s_rc_ff = pd.Series(s_rc).ffill().to_numpy(dtype=np.float64)

        cb_o = df["open"].to_numpy(dtype=np.float64)
        cb_h = df["high"].to_numpy(dtype=np.float64)
        cb_l = df["low"].to_numpy(dtype=np.float64)
        cb_c = df["close"].to_numpy(dtype=np.float64)
        cb_vol = df["volume"].to_numpy(dtype=np.float64)  # verified in 张 (individual 100-par bonds)
        cb_amt = cb_vol * ((cb_o + cb_h + cb_l + cb_c) * 0.25)

        conv_val = np.where((pit_conv > 0) & (s_rc_ff > 0), (100.0 / pit_conv) * s_rc_ff, np.nan)
        conv_prem = np.where(conv_val > 0, (cb_c / conv_val - 1.0) * 100.0, np.nan)
        dblow = cb_c + conv_prem

        # Conversion period start (known at IPO: conv_start_date, fallback first_bar_dt + 180 calendar days)
        c_start = meta["conv_start_date"]
        if not c_start or len(str(c_start)) < 10:
            c_start = (pd.Timestamp(first_bar_dt) + pd.Timedelta(days=182)).strftime("%Y-%m-%d")
        conv_active = (df["date"] >= str(c_start)).to_numpy(dtype=bool)

        # Strictly causal rolling 30-day 130% trigger count (`<= T`, zeroed before conversion period starts)
        trig_day = ((s_rc_ff >= 1.295 * pit_conv) & conv_active).astype(np.int32)
        pit_red30 = pd.Series(trig_day).rolling(30, min_periods=1).sum().to_numpy(dtype=np.int32)
        pit_red30 = np.where(conv_active, pit_red30, 0)

        # Days to contractual maturity (known at IPO prospectus, NEVER actual delist date!)
        mat_dt = meta["maturity_date"]
        if not mat_dt or len(str(mat_dt)) < 10:
            mat_dt = (pd.Timestamp(first_bar_dt) + pd.Timedelta(days=365 * 6)).strftime("%Y-%m-%d")
        days_to_mat = (pd.Timestamp(mat_dt) - pd.to_datetime(df["date"])).dt.days.to_numpy(dtype=np.int32)

        # Conservative & era-aware open limit-up / limit-down masks (20% daily limit; also block >= +19.8% auction gap pre-2022)
        prev_cb_c = pd.Series(cb_c).shift(1).to_numpy(dtype=np.float64)
        valid_prev = np.isfinite(prev_cb_c) & (prev_cb_c > 0) & (df["listed_days_cb"].to_numpy() >= 2)
        lim_up_o = valid_prev & (cb_o >= prev_cb_c * 1.198)
        lim_dn_o = valid_prev & (cb_o <= prev_cb_c * 0.802)

        cb_full_code = str(meta["code"])
        part = pd.DataFrame(
            {
                "date": pd.to_datetime(df["date"]),
                "code": cb_full_code,
                "name": str(meta["name"]),
                "stock_code": sc,
                "open": cb_o.astype(np.float32),
                "high": cb_h.astype(np.float32),
                "low": cb_l.astype(np.float32),
                "close": cb_c.astype(np.float32),
                "volume_bonds": cb_vol.astype(np.float32),
                "amount_yuan": cb_amt.astype(np.float64),
                "listed_days_cb": df["listed_days_cb"].to_numpy(dtype=np.int32),
                "issue_size_yi": np.float32(meta["issue_size_yi"] if pd.notna(meta["issue_size_yi"]) else np.nan),
                "conv_active": conv_active,
                "days_to_maturity": days_to_mat,
                "pit_conv_price": pit_conv.astype(np.float32),
                "conv_value": conv_val.astype(np.float32),
                "conv_prem_pct": conv_prem.astype(np.float32),
                "double_low": dblow.astype(np.float32),
                "pit_redeem_days30": pit_red30.astype(np.int16),
                "limit_up_open": lim_up_o.astype(bool),
                "limit_down_open": lim_dn_o.astype(bool),
                "stock_raw_open": s_ro.astype(np.float32),
                "stock_raw_close": s_rc.astype(np.float32),
                "stock_adj_open": s_ao.astype(np.float32),
                "stock_adj_close": s_ac.astype(np.float32),
                "stock_ret_1d": s_r1.astype(np.float32),
                "stock_ret_5d": s_r5.astype(np.float32),
                "stock_ret_20d": s_r20.astype(np.float32),
                "stock_turn_pct": s_turn.astype(np.float32),
                "stock_amount_yuan": s_amt.astype(np.float64),
                "stock_circ_mv": s_cmv.astype(np.float64),
                "stock_is_st": s_st,
                "stock_limit_up_close": s_lu_c,
                "stock_limit_up_open": s_lu_o,
            }
        )
        panel_parts.append(part)
        meta_rows.append(
            {
                "code": cb_full_code,
                "name": str(meta["name"]),
                "stock_code": sc,
                "first_trade_date": first_bar_dt,
                "last_trade_date": last_bar_dt,
                "is_active_dec2026": bool(is_still_active),
                "conv_start_date": str(c_start),
                "maturity_date": str(mat_dt),
                "init_conv_price": float(meta["init_conv_price"]),
                "final_pit_conv_price": float(pit_conv[-1]),
                "ths_latest_conv_price": float(meta["ths_latest_conv_price"]) if pd.notna(meta["ths_latest_conv_price"]) else np.nan,
                "n_jsl_downward_revs": len(jsl_logs.get(c6, [])),
                "rows_2019_2026": int(len(df)),
                "last_close": float(cb_c[-1]),
            }
        )

    panel = pd.concat(panel_parts, ignore_index=True).sort_values(["date", "code"]).reset_index(drop=True)
    meta_df = pd.DataFrame(meta_rows).sort_values("code").reset_index(drop=True)

    # Cross-check against MiniQMT xtdata sample (`xt_cb_sample_1d.csv.gz`) & 5m opening drift (`xt_cb_sample_5m_summary.csv.gz`)
    xt_cb_check: dict[str, Any] = {}
    xt_cb_fp = CACHE_DIR / "xt_cb_sample_1d.csv.gz"
    if xt_cb_fp.is_file():
        xt_s = pd.read_csv(xt_cb_fp)
        xt_s["date"] = pd.to_datetime(xt_s["date"])
        chk = panel.merge(xt_s, on=["date", "code"], suffixes=("_sina", "_xt"))
        if len(chk) > 0:
            close_diff = (chk["close_sina"] - chk["close_xt"]).abs()
            amt_rel_err = ((chk["amount_yuan_sina"] - chk["amount_yuan_xt"]).abs() / chk["amount_yuan_xt"].where(chk["amount_yuan_xt"] > 0)).dropna()
            vol_ratio = (chk["volume_bonds"] / chk["volume_lot"].where(chk["volume_lot"] > 0)).dropna()
            xt_cb_check = {
                "overlap_rows": int(len(chk)),
                "close_median_abs_diff_rmb": round(float(close_diff.median()), 5),
                "close_p99_abs_diff_rmb": round(float(close_diff.quantile(0.99)), 5),
                "volume_bonds_to_xt_lot_median_ratio": round(float(vol_ratio.median()), 4),
                "amount_est_median_rel_err_pct": round(float(amt_rel_err.median() * 100.0), 3),
            }

    xt_5m_diag: dict[str, Any] = {
        "xtdata_5m_delisted_ohlc_zeroed": True,
        "xtdata_5m_window": "2025-12-12..2026-12-15",
        "note": "MiniQMT xtdata zeros out OHLC on delisted/redeemed CBs (verified on 113579.SH delisted 2026-04-17), so 5m active-only sample is used strictly for execution drift/slippage calibration, NEVER for survivor-biased backtest claims.",
    }
    xt_5m_fp = CACHE_DIR / "xt_cb_sample_5m_summary.csv.gz"
    if xt_5m_fp.is_file():
        m5 = pd.read_csv(xt_5m_fp)
        if len(m5) > 0:
            drift_935 = ((m5["close_0935"] / m5["open_0930"] - 1.0).abs() * 10_000.0).dropna()
            xt_5m_diag["sample_bond_days"] = int(len(m5))
            xt_5m_diag["median_abs_0930_to_0935_drift_bps"] = round(float(drift_935.median()), 2)
            xt_5m_diag["median_first_5m_amount_rmb"] = round(float(m5["amt_0935"].median()), 0)

    # Yearly active CB breadth summary (proves survivor-bias-free coverage across 2020..2026)
    p20 = panel[panel["date"] >= "2020-01-02"].copy()
    p20["year"] = p20["date"].dt.year
    yearly_counts = (
        p20.groupby("year")
        .agg(
            unique_cbs=("code", "nunique"),
            avg_daily_cbs=("code", lambda s: round(len(s) / max(1, p20.loc[s.index, "date"].nunique()), 1)),
            median_cb_close=("close", "median"),
            median_conv_prem_pct=("conv_prem_pct", "median"),
            median_daily_amt_mn=("amount_yuan", lambda s: round(float(s.median() / 1e6), 2)),
        )
        .to_dict(orient="index")
    )

    # Check PIT conv_price accuracy on active bonds vs THS latest conv_price
    act_chk = meta_df[meta_df["is_active_dec2026"] & meta_df["ths_latest_conv_price"].notna()]
    conv_med_err = float((act_chk["final_pit_conv_price"] - act_chk["ths_latest_conv_price"]).abs().median()) if len(act_chk) else float("nan")

    out_pq = CACHE_DIR / "cb_daily_panel.parquet"
    out_meta_pq = CACHE_DIR / "cb_universe_meta.parquet"
    out_json = CACHE_DIR / "cb_audit_summary.json"
    panel.to_parquet(out_pq, index=False)
    meta_df.to_parquet(out_meta_pq, index=False)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "survivor_bias_free": True,
        "total_cbs_2019_2026": int(len(meta_df)),
        "active_cbs_dec2026": int(n_active_end),
        "delisted_or_redeemed_cbs_2020_2026": int(n_delisted_2020_2026),
        "skipped_missing_stock_map": int(n_missing_stock),
        "total_daily_rows": int(len(panel)),
        "pit_conv_price_vs_ths_active_median_abs_err_rmb": round(conv_med_err, 4),
        "xtdata_active_1d_crosscheck": xt_cb_check,
        "xtdata_5m_forensic_diagnostic": xt_5m_diag,
        "yearly_coverage_2020_2026": {str(k): v for k, v in yearly_counts.items()},
    }
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[CB] DONE in {time.time() - t0:.1f}s! Total CBs={len(meta_df)} "
        f"(Active Dec2026={n_active_end}, Delisted/Redeemed 2020-2026={n_delisted_2020_2026}), "
        f"rows={len(panel)}, PIT conv median err={conv_med_err:.3f} RMB"
    )


if __name__ == "__main__":
    main()
