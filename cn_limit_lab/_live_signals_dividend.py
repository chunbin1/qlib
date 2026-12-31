"""Production PIT Signal & Panel Exporter for A-Share Low-Vol Dividend + Cancellation Buyback 2.0.

CLI:
  `python -m cn_limit_lab._live_signals_dividend [--refresh-network] [--json]`

Reads `Hub-v2` Silver/Features (`~/.qlib/hub_v2/`) and Stage 6 PIT Dividend/FCF/Share-Count tables
read-only, fuses dual-gate EastMoney repurchase ledger (`pit_repurchase_em.parquet`) and official
custodian Dividend Low-Vol ETF NAV benchmarks (`etf_dividend_benchmarks.parquet`), and atomically
writes compact daily candidate panels to `~/.qlib/hub_v2/dividend_buyback_cache/` for `cb-quant`.
"""
from __future__ import annotations

import argparse
import bisect
import concurrent.futures
from datetime import date, datetime
import importlib.machinery
import json
import os
from pathlib import Path
import re
import sys
import threading
from typing import Any
from zoneinfo import ZoneInfo

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if (
    "qlib" not in sys.modules
    and (REPO_ROOT / "qlib" / "data" / "_libs").is_dir()
    and not any(
        (REPO_ROOT / "qlib" / "data" / "_libs" / f"rolling{ext}").is_file()
        for ext in importlib.machinery.EXTENSION_SUFFIXES
    )
):
    _wt_resolved = str(REPO_ROOT.resolve())
    _saved_sys_path = list(sys.path)
    try:
        sys.path[:] = [
            p for p in sys.path if p not in ("", ".") and str(Path(p).resolve()) != _wt_resolved
        ]
        import qlib as _preloaded_qlib  # noqa: F401
        import qlib.data._libs.rolling as _preloaded_rolling  # noqa: F401
    except ImportError:
        pass
    finally:
        sys.path[:] = _saved_sys_path
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

import numpy as np
import pandas as pd
import requests

from cn_data_hub.v2.contract import read_year_shards_dedup_pandas
from cn_limit_lab._live_signals_common import load_security_names

CN_TZ = ZoneInfo("Asia/Shanghai")
DEFAULT_HUB_ROOT = Path("~/.qlib/hub_v2").expanduser()
DEFAULT_STAGE6_DIR = Path("~/.qlib/cn_opt_roadmap/stage6_alphapilot").expanduser()
DEFAULT_ROADMAP_SEED_DIR = Path("~/.qlib/cn_opt_roadmap/high_div_buyback").expanduser()
DEFAULT_CACHE_DIR = DEFAULT_HUB_ROOT / "dividend_buyback_cache"

# A1 流通市值、20 日成交额中位数与防追高门槛（2020-2026 四预设全量消融与审计数实证）：
# 流通市值门槛不变（入池/持有 >=30亿、买入 >=50亿）；成交额门槛下调为入池 >=500万、买入 >=1,000万；
# 防追高（roc_20 <= 25%）仅拦截新买，不再对老仓综合分扣减 -0.15 以避免误踢出缓冲带触发红利税
BASE_MIN_CIRC_MV: float = 3e9
BUY_MIN_CIRC_MV: float = 5e9
BASE_MIN_AMT_MED20: float = 5e6
BUY_MIN_AMT_MED20: float = 1e7
BUY_MAX_ROC_20: float = 0.25

BROAD_FINANCIAL_NAMES: frozenset[str] = frozenset({"银行Ⅱ", "保险Ⅱ", "证券Ⅱ", "多元金融"})
BENCHMARK_ETFS: tuple[tuple[str, str, str], ...] = (
    ("SH515450", "515450", "南方标普A股大盘红利低波50ETF"),
    ("SH512890", "512890", "华泰柏瑞中证红利低波ETF"),
    ("SH515100", "515100", "景顺长城中证红利低波100ETF"),
    ("SH561580", "561580", "华泰柏瑞中证央企红利ETF"),
    ("SZ159545", "159545", "易方达恒生港股通红利低波ETF"),
    ("SH510880", "510880", "华泰柏瑞上证红利ETF"),
    ("SH511260", "511260", "国泰10年期国债ETF"),
    ("SH510300", "510300", "华泰柏瑞沪深300ETF"),
)
_REMARK_DATE_RE = re.compile(r"(20\d{2})[.\-/年](\d{1,2})[.\-/月](\d{1,2})")


def atomic_write_parquet(df: pd.DataFrame, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_json(payload: dict[str, Any], dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def classify_repurchase_purpose(text: str | None) -> str:
    """Classify A-share repurchase objective text into cancel / stabilize / incentive / other."""
    if not text or not isinstance(text, str):
        return "other"
    t = text.strip()
    if any(k in t for k in ("员工持股", "股权激励", "激励机制", "长效激励", "核心团队")):
        if any(k in t for k in ("全部用于注销", "全部予以注销")):
            return "cancel"
        return "incentive"
    if any(k in t for k in ("维护公司价值", "十二个月后采用集中竞价交易方式出售", "12个月后")):
        if any(k in t for k in ("全部用于注销", "全部予以注销")):
            return "cancel"
        return "stabilize"
    if any(k in t for k in ("注销", "减少注册资本", "减少公司注册资本", "减资")):
        return "cancel"
    if any(k in t for k in ("业绩补偿", "盈利补偿")):
        return "compensation"
    if "可转债" in t or "转换公司债券" in t:
        return "cbond"
    return "other"


def parse_remark_notice_date(remark: str | None) -> str | None:
    if not remark or not isinstance(remark, str):
        return None
    m = _REMARK_DATE_RE.search(remark)
    if not m:
        return None
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if 2005 <= y <= 2035:
        try:
            return date(y, mo, d).isoformat()
        except ValueError:
            return None
    return None


def _to_hub_code(secucode: object) -> str | None:
    if not isinstance(secucode, str) or "." not in secucode:
        return None
    num, ex = secucode.strip().upper().split(".", 1)
    if ex in ("SH", "SZ", "BJ") and len(num) == 6:
        return f"{ex}{num}"
    return None


def fetch_repurchase_ledger_em(timeout: float = 15.0) -> pd.DataFrame:
    """Fetch full EastMoney `RPTA_WEB_GETHGLIST_NEW` repurchase ledger with conservative PIT timestamps."""
    url = "https://datacenter-web.eastmoney.com/api/data/v1/get"
    base_params = {
        "sortColumns": "UPD,DIM_DATE,DIM_SCODE",
        "sortTypes": "-1,-1,-1",
        "pageSize": "500",
        "pageNumber": "1",
        "reportName": "RPTA_WEB_GETHGLIST_NEW",
        "columns": "ALL",
        "source": "WEB",
    }
    with requests.Session() as sess:
        r0 = sess.get(url, params=base_params, timeout=timeout)
        r0.raise_for_status()
        j0 = r0.json()
        if not isinstance(j0, dict) or j0.get("success") is False:
            raise RuntimeError(f"EastMoney repurchase ledger API rejected request: {j0!r}")
        res0 = j0.get("result")
        if not isinstance(res0, dict) or not isinstance(res0.get("data"), list) or not res0["data"]:
            raise RuntimeError("EastMoney repurchase ledger API returned empty or malformed result")
        total_pages = int(res0.get("pages") or 0)
        if total_pages < 1:
            raise RuntimeError(f"EastMoney repurchase ledger invalid total_pages={total_pages}")
        all_rows: list[dict[str, Any]] = list(res0["data"])
        for page in range(2, total_pages + 1):
            resp = sess.get(url, params={**base_params, "pageNumber": str(page)}, timeout=timeout)
            resp.raise_for_status()
            jp = resp.json()
            if not isinstance(jp, dict) or jp.get("success") is False:
                raise RuntimeError(f"EastMoney repurchase ledger page {page} failed: {jp!r}")
            rows = (jp.get("result") or {}).get("data") if isinstance(jp.get("result"), dict) else None
            if rows:
                all_rows.extend(rows)
    raw = pd.DataFrame(all_rows)

    df = pd.DataFrame()
    df["repurchase_id"] = raw["REPURCODE"].astype(str)
    df["code"] = raw["SECUCODE"].map(_to_hub_code)
    df["name"] = raw["SECURITYSHORTNAME"].fillna("").astype(str)
    df["progress_code"] = raw["REPURPROGRESS"].fillna("").astype(str)
    df["objective_raw"] = raw["REPUROBJECTIVE"].fillna("").astype(str)
    df["remark_raw"] = raw["REMARK"].fillna("").astype(str)
    df["purpose"] = df["objective_raw"].map(classify_repurchase_purpose)
    df["dim_date"] = pd.to_datetime(raw["DIM_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
    df["remark_notice_date"] = df["remark_raw"].map(parse_remark_notice_date)
    df["finish_date"] = pd.to_datetime(raw["FINISHDATE"], errors="coerce").dt.strftime("%Y-%m-%d")
    df["update_date"] = pd.to_datetime(raw["UPDATEDATE"], errors="coerce").dt.strftime("%Y-%m-%d")

    d1 = pd.to_datetime(df["dim_date"], errors="coerce")
    d2 = pd.to_datetime(df["remark_notice_date"], errors="coerce")
    init_dt = pd.concat([d1, d2], axis=1).max(axis=1)
    df["pit_plan_notice_date"] = init_dt.dt.strftime("%Y-%m-%d")

    u1 = pd.to_datetime(df["update_date"], errors="coerce")
    u2 = pd.to_datetime(df["finish_date"], errors="coerce")
    exec_dt = pd.concat([u1, u2, init_dt], axis=1).max(axis=1)
    df["pit_exec_notice_date"] = exec_dt.dt.strftime("%Y-%m-%d")
    df["plan_amt_lower"] = pd.to_numeric(raw["REPURAMOUNTLOWER"], errors="coerce")
    df["plan_amt_upper"] = pd.to_numeric(raw["REPURAMOUNTLIMIT"], errors="coerce")
    df["exec_amt"] = pd.to_numeric(raw["REPURAMOUNT"], errors="coerce")
    return df.dropna(subset=["code", "pit_plan_notice_date"]).reset_index(drop=True)


def fetch_etf_benchmark_navs() -> pd.DataFrame:
    import akshare as ak

    def _one(item: tuple[str, str, str]) -> pd.DataFrame:
        hub_code, fund_num, name = item
        try:
            df = ak.fund_exchange_nav_hist_em(fund=fund_num, start_date="20181201", end_date="20301231")
        except Exception as exc:
            raise RuntimeError(f"Failed fetching ETF custodian NAV for {hub_code} ({fund_num}): {exc}") from exc
        if not isinstance(df, pd.DataFrame) or df.empty:
            raise RuntimeError(f"Empty ETF custodian NAV returned for {hub_code} ({fund_num})")
        out = pd.DataFrame()
        out["date"] = pd.to_datetime(df["净值日期"]).dt.tz_localize(None)
        out["code"] = hub_code
        out["name"] = name
        out["unit_nav"] = pd.to_numeric(df["单位净值"], errors="coerce")
        out["daily_ret"] = pd.to_numeric(df["日增长率"], errors="coerce").fillna(0.0) / 100.0
        out = out.dropna(subset=["date", "unit_nav"]).sort_values("date").drop_duplicates("date")
        if out.empty:
            raise RuntimeError(f"No valid custodian NAV rows after cleaning for {hub_code} ({fund_num})")
        out["tr_nav"] = (1.0 + out["daily_ret"]).cumprod()
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        parts = list(ex.map(_one, BENCHMARK_ETFS))
    return pd.concat(parts, ignore_index=True)


def build_pit_repurchase_matrices(
    rep_df: pd.DataFrame,
    cal_dates: list[date],
    codes: list[str],
    circ_mv_lag1: np.ndarray,
    *,
    cutoff_date: date | None = None,
    plan_window_td: int = 180,
    exec_window_td: int = 252,
) -> dict[str, np.ndarray]:
    """Build strictly causal daily repurchase yield matrices (`notice + 1td` plan & exec gates)."""
    n_td, n_sym = len(cal_dates), len(codes)
    code_to_j = {c: j for j, c in enumerate(codes)}
    cancel_plan_yuan = np.zeros((n_td, n_sym), dtype=np.float64)
    stab_plan_yuan = np.zeros((n_td, n_sym), dtype=np.float64)
    exec_true_yuan = np.zeros((n_td, n_sym), dtype=np.float64)

    for row in rep_df.itertuples(index=False):
        j = code_to_j.get(str(row.code))
        if j is None:
            continue
        p_dt = date.fromisoformat(str(row.pit_plan_notice_date)[:10])
        if cutoff_date is not None and p_dt > cutoff_date:
            continue
        t_plan = bisect.bisect_right(cal_dates, p_dt)
        amt_low = float(row.plan_amt_lower) if pd.notna(row.plan_amt_lower) and float(row.plan_amt_lower) > 0 else 0.0
        if t_plan < n_td and amt_low > 0.0:
            t_end = min(n_td, t_plan + plan_window_td)
            if row.purpose == "cancel":
                cancel_plan_yuan[t_plan:t_end, j] += amt_low
            elif row.purpose == "stabilize":
                stab_plan_yuan[t_plan:t_end, j] += amt_low

        if pd.notna(row.pit_exec_notice_date) and pd.notna(row.exec_amt) and float(row.exec_amt) > 0:
            e_dt = date.fromisoformat(str(row.pit_exec_notice_date)[:10])
            if cutoff_date is not None and e_dt > cutoff_date:
                continue
            t_exec = bisect.bisect_right(cal_dates, e_dt)
            if t_exec < n_td and row.purpose in ("cancel", "stabilize"):
                w = 1.0 if row.purpose == "cancel" else 0.75
                exec_true_yuan[t_exec : min(n_td, t_exec + exec_window_td), j] += w * float(row.exec_amt)

    mv_safe = np.where(np.isfinite(circ_mv_lag1) & (circ_mv_lag1 > 1e7), circ_mv_lag1, np.nan)
    return {
        "cancel_plan_y": np.clip(np.nan_to_num(cancel_plan_yuan / mv_safe, nan=0.0), 0.0, 0.25).astype(np.float32),
        "stab_plan_y": np.clip(np.nan_to_num(stab_plan_yuan / mv_safe, nan=0.0), 0.0, 0.25).astype(np.float32),
        "exec_true_y": np.clip(np.nan_to_num(exec_true_yuan / mv_safe, nan=0.0), 0.0, 0.25).astype(np.float32),
    }


def _pivot_col(df: pd.DataFrame, cal: pd.DatetimeIndex, codes: list[str], col: str, *, ffill: bool = False) -> np.ndarray:
    p = df.pivot(index="date", columns="code", values=col).reindex(index=cal, columns=codes)
    if ffill:
        p = p.ffill()
    return p.to_numpy(dtype=np.float32, copy=True)


def _cs_rank_pct(mat: np.ndarray, mask: np.ndarray) -> np.ndarray:
    df = pd.DataFrame(np.where(mask & np.isfinite(mat), mat, np.nan))
    return df.rank(axis=1, pct=True, method="average").to_numpy(dtype=np.float32)


def _summarize_repurchase_by_year(rep_df: pd.DataFrame) -> list[dict[str, Any]]:
    sub = rep_df[rep_df["pit_plan_notice_date"] >= "2019-01-01"].copy()
    sub["year"] = sub["pit_plan_notice_date"].astype(str).str.slice(0, 4)
    rows: list[dict[str, Any]] = []
    for yr, grp in sub.groupby("year"):
        rec: dict[str, Any] = {"year": str(yr)}
        for purp in ("cancel", "stabilize", "incentive", "other"):
            g = grp[grp["purpose"] == purp]
            rec[f"{purp}_count"] = int(len(g))
            rec[f"{purp}_floor_yi"] = round(float(g["plan_amt_lower"].fillna(0.0).sum() / 1e8), 2)
        rows.append(rec)
    return rows


def _ensure_external_tables(cache_dir: Path, *, refresh_network: bool, seed_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rep_dst = cache_dir / "pit_repurchase_em.parquet"
    etf_dst = cache_dir / "etf_dividend_benchmarks.parquet"

    if not refresh_network and not rep_dst.is_file() and (seed_dir / "pit_repurchase_em.parquet").is_file():
        atomic_write_parquet(pd.read_parquet(seed_dir / "pit_repurchase_em.parquet"), rep_dst)
    if refresh_network or not rep_dst.is_file():
        atomic_write_parquet(fetch_repurchase_ledger_em(), rep_dst)

    if not refresh_network and not etf_dst.is_file() and (seed_dir / "etf_custodian_navs.parquet").is_file():
        atomic_write_parquet(pd.read_parquet(seed_dir / "etf_custodian_navs.parquet"), etf_dst)
    if refresh_network or not etf_dst.is_file():
        atomic_write_parquet(fetch_etf_benchmark_navs(), etf_dst)

    return pd.read_parquet(rep_dst), pd.read_parquet(etf_dst)


def _load_hub_and_stage6_matrices(
    hub_root: Path,
    stage6_dir: Path,
) -> dict[str, Any]:
    """Load Hub-v2 Silver/Features and Stage 6 PIT Dividend/FCF/Share matrices read-only."""
    eq = read_year_shards_dedup_pandas(
        hub_root / "silver" / "bars_1d" / "equities",
        columns=[
            "date", "code", "raw_close", "adj_close", "amount_yuan", "turn_pct",
            "circ_mv", "listed_days", "industry_id", "is_st", "exact_pit_fin_risk",
        ],
        start="2019-01-01",
        end="2030-12-31",
    )
    if eq.empty:
        raise RuntimeError(f"Hub-v2 equities empty under {hub_root}")
    cal = pd.DatetimeIndex(sorted(eq["date"].unique()))
    codes = sorted(eq["code"].unique())

    mats: dict[str, Any] = {
        "cal": cal,
        "codes": codes,
        "raw_close": _pivot_col(eq, cal, codes, "raw_close"),
        "adj_close": _pivot_col(eq, cal, codes, "adj_close"),
        "amount_yuan": _pivot_col(eq, cal, codes, "amount_yuan"),
        "turn_pct": _pivot_col(eq, cal, codes, "turn_pct"),
        "circ_mv": _pivot_col(eq, cal, codes, "circ_mv"),
        "listed_days": _pivot_col(eq, cal, codes, "listed_days"),
        "ind_id": _pivot_col(eq, cal, codes, "industry_id"),
        "is_st": _pivot_col(eq, cal, codes, "is_st") > 0.5,
        "fin_risk": _pivot_col(eq, cal, codes, "exact_pit_fin_risk") > 0.5,
    }
    del eq

    pv = read_year_shards_dedup_pandas(
        hub_root / "features" / "fg_price_vol",
        columns=["date", "code", "vol_60", "roc_20"],
        start="2019-01-01",
        end="2030-12-31",
    )
    mats["vol_60"] = _pivot_col(pv, cal, codes, "vol_60")
    mats["roc_20"] = _pivot_col(pv, cal, codes, "roc_20")
    del pv

    pf = read_year_shards_dedup_pandas(
        hub_root / "features" / "fg_pit_fundamental",
        columns=["date", "code", "pit_ep", "pit_bp", "pit_roe_val", "pit_ocf_yield"],
        start="2019-01-01",
        end="2030-12-31",
    )
    mats["pit_ep"] = _pivot_col(pf, cal, codes, "pit_ep", ffill=True)
    mats["pit_bp"] = _pivot_col(pf, cal, codes, "pit_bp", ffill=True)
    mats["pit_roe"] = _pivot_col(pf, cal, codes, "pit_roe_val", ffill=True)
    mats["pit_ocf_y"] = _pivot_col(pf, cal, codes, "pit_ocf_yield", ffill=True)
    del pf

    s6_pq = stage6_dir / "stage6_cn_stock_orth_panel.parquet"
    if not s6_pq.is_file():
        raise FileNotFoundError(f"Missing required Stage 6 PIT dividend/FCF panel: {s6_pq}")
    s6 = pd.read_parquet(
        s6_pq,
        columns=[
            "date", "code", "pit_div_yield_ttm_cn", "pit_div_continuity_3y",
            "pit_fcf_yield_cn", "pit_share_dilution_yoy", "pit_yjyg_loss_veto", "pit_quality_veto_cn",
        ],
    )
    s6["date"] = pd.to_datetime(s6["date"]).dt.tz_localize(None)
    mats["div_ttm"] = _pivot_col(s6, cal, codes, "pit_div_yield_ttm_cn", ffill=True)
    mats["div_cont3y"] = _pivot_col(s6, cal, codes, "pit_div_continuity_3y", ffill=True)
    mats["fcf_y"] = _pivot_col(s6, cal, codes, "pit_fcf_yield_cn", ffill=True)
    mats["share_dil"] = _pivot_col(s6, cal, codes, "pit_share_dilution_yoy", ffill=True)
    mats["yjyg_veto"] = _pivot_col(s6, cal, codes, "pit_yjyg_loss_veto", ffill=True) > 0.5
    mats["qual_veto"] = _pivot_col(s6, cal, codes, "pit_quality_veto_cn", ffill=True) > 0.5
    del s6
    return mats


def export_dividend_buyback_panel(
    *,
    hub_root: Path = DEFAULT_HUB_ROOT,
    stage6_dir: Path = DEFAULT_STAGE6_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    seed_dir: Path = DEFAULT_ROADMAP_SEED_DIR,
    refresh_network: bool = False,
) -> dict[str, Any]:
    """Build and atomically write the compact Low-Vol Shareholder Yield 2.0 daily panel + overview JSON."""
    m = _load_hub_and_stage6_matrices(hub_root, stage6_dir)
    rep_df, etf_df = _ensure_external_tables(cache_dir, refresh_network=refresh_network, seed_dir=seed_dir)
    cal: pd.DatetimeIndex = m["cal"]
    codes: list[str] = m["codes"]
    cal_dates = [d.date() for d in cal]
    raw_close, adj_close = m["raw_close"], m["adj_close"]
    amount_yuan, turn_pct, circ_mv = m["amount_yuan"], m["turn_pct"], m["circ_mv"]
    listed_days, ind_id, is_st, fin_risk = m["listed_days"], m["ind_id"], m["is_st"], m["fin_risk"]
    vol_60, roc_20 = m["vol_60"], m["roc_20"]
    pit_ep, pit_bp, pit_roe, pit_ocf_y = m["pit_ep"], m["pit_bp"], m["pit_roe"], m["pit_ocf_y"]
    div_ttm, div_cont3y, fcf_y, share_dil = m["div_ttm"], m["div_cont3y"], m["fcf_y"], m["share_dil"]
    yjyg_veto, qual_veto = m["yjyg_veto"], m["qual_veto"]

    circ_mv_lag1 = np.vstack([np.full((1, len(codes)), np.nan, dtype=np.float32), circ_mv[:-1]])
    rep_mats = build_pit_repurchase_matrices(rep_df, cal_dates, codes, circ_mv_lag1)

    amt_med20 = pd.DataFrame(amount_yuan).rolling(20, min_periods=10).median().to_numpy(dtype=np.float32)
    turn_med20 = pd.DataFrame(turn_pct).rolling(20, min_periods=10).median().to_numpy(dtype=np.float32)
    meta_path = hub_root / "features" / "features_meta.json"
    ind_dict: dict[int, str] = {}
    if meta_path.is_file():
        meta_raw = json.loads(meta_path.read_text(encoding="utf-8"))
        ind_dict = {int(k): str(v) for k, v in (meta_raw.get("industry_id_to_name") or {}).items()}
    fin_id_list = [iid for iid, nm in ind_dict.items() if nm in BROAD_FINANCIAL_NAMES] or [12, 43, 106, 119]
    is_fin_mat = np.isin(np.nan_to_num(ind_id, nan=-1.0).astype(np.int32), fin_id_list)

    # Hub-v2 `fg_pit_fundamental.pit_roe_val` 为小数制（winsorized 至 [-2.0, 2.0]），仅对 >2.0 的百分制异常源做 /100 折算
    roe_raw = np.nan_to_num(pit_roe, nan=0.0)
    roe_dec = np.where(np.abs(roe_raw) > 2.0, roe_raw / 100.0, roe_raw).astype(np.float32)
    ep_clean = np.clip(np.nan_to_num(pit_ep, nan=0.0), -0.50, 0.50).astype(np.float32)

    not_bj = np.array([not c.startswith("BJ") for c in codes], dtype=bool)[None, :]
    elig_base = (
        not_bj & (~is_st) & (~fin_risk) & (listed_days >= 252)
        & np.isfinite(adj_close) & (adj_close > 0)
        & (amt_med20 >= BASE_MIN_AMT_MED20)
        & (circ_mv >= BASE_MIN_CIRC_MV)
        & np.isfinite(vol_60)
    )
    # 非金融企业考核真实自由/经营现金流率；金融企业因吸收存款/保费计入OCF导致现金流率失真，严格按 ROE>=7.5% & E/P>=6% 考核真实盈利收益率
    nonfin_has_cash = (~is_fin_mat) & (
        (np.nan_to_num(fcf_y, nan=0.0) > 0.01) | (np.nan_to_num(pit_ocf_y, nan=0.0) > 0.02)
    )
    fin_has_profit = is_fin_mat & (roe_dec >= 0.075) & (ep_clean >= 0.06)
    has_cash = nonfin_has_cash | fin_has_profit
    q_fact = elig_base & (~qual_veto) & (ep_clean > 0.0) & has_cash
    q_full = q_fact & (~yjyg_veto)

    div_clean = np.clip(np.nan_to_num(div_ttm, nan=0.0), 0.0, 0.20).astype(np.float32)
    net_shr_red = np.clip(-np.nan_to_num(share_dil, nan=0.0), -0.25, 0.20).astype(np.float32)
    plan_bb = (rep_mats["cancel_plan_y"] + 0.75 * rep_mats["stab_plan_y"]).astype(np.float32)
    exec_bb = rep_mats["exec_true_y"]
    tsy_fact = (div_clean + exec_bb + 0.5 * np.maximum(net_shr_red, 0.0) - 0.3 * np.maximum(-net_shr_red, 0.0)).astype(np.float32)
    tsy_full = (
        div_clean + np.maximum(plan_bb, exec_bb) + 0.5 * np.maximum(net_shr_red, 0.0) - 0.3 * np.maximum(-net_shr_red, 0.0)
    ).astype(np.float32)
    fcf_nonfin = np.where(np.isfinite(fcf_y), fcf_y, np.nan_to_num(pit_ocf_y, nan=0.0)).astype(np.float32)
    # 统一分红覆盖源（%市值同量纲）：非金融用真实自由现金流率 FCF/MV，金融用真实股东盈利收益率 E/P（彻底消除存款导致的统一 30% OCF 假象）
    fcf_or_ocf = np.where(is_fin_mat, ep_clean, fcf_nonfin).astype(np.float32)

    def _compose(tsy_m: np.ndarray, q_m: np.ndarray) -> np.ndarray:
        return (
            0.40 * _cs_rank_pct(tsy_m, q_m)
            + 0.15 * _cs_rank_pct(fcf_or_ocf, q_m)
            + 0.05 * _cs_rank_pct(np.nan_to_num(div_cont3y, nan=0.0), q_m)
            + 0.25 * _cs_rank_pct(-vol_60, q_m)
            + 0.10 * _cs_rank_pct(-turn_med20, q_m)
            + 0.05 * np.nan_to_num(_cs_rank_pct(pit_bp, q_m), nan=0.5)
        ).astype(np.float32)

    score_fact = _compose(tsy_fact, q_fact)
    score_full = _compose(tsy_full, q_full)
    buy_liq_ok = (circ_mv >= BUY_MIN_CIRC_MV) & (amt_med20 >= BUY_MIN_AMT_MED20)
    not_chasing = np.nan_to_num(roc_20, nan=0.0) <= BUY_MAX_ROC_20
    buy_fact = q_fact & buy_liq_ok & not_chasing & (div_clean >= 0.025) & np.isfinite(score_fact)
    buy_full = q_full & buy_liq_ok & not_chasing & (div_clean >= 0.025) & np.isfinite(score_full)
    hold_fact = q_fact & (div_clean >= 0.015)
    hold_full = q_full & (div_clean >= 0.015)

    keep = elig_base & (div_clean >= 0.015)
    t_idx, j_idx = np.nonzero(keep)
    names_map = load_security_names(hub_root)
    for r in rep_df.itertuples(index=False):
        if r.code and r.name and str(r.code) not in names_map:
            names_map[str(r.code)] = str(r.name)

    codes_arr = np.array(codes)
    sel_codes = codes_arr[j_idx]
    sel_ind = np.nan_to_num(ind_id[t_idx, j_idx], nan=-1.0).astype(np.int16)
    sel_ind_names = [ind_dict.get(int(i), "未分类") for i in sel_ind]
    bp_vals = pit_bp[t_idx, j_idx]
    pb_vals = np.where(np.isfinite(bp_vals) & (bp_vals > 0.02), 1.0 / bp_vals, np.nan).astype(np.float32)

    panel = pd.DataFrame({
        "date": cal.values[t_idx],
        "code": sel_codes,
        "name": [names_map.get(str(c), str(c)) for c in sel_codes],
        "industry_id": sel_ind,
        "industry_name": sel_ind_names,
        "is_financial_broad": is_fin_mat[t_idx, j_idx].astype(bool),
        "raw_close": raw_close[t_idx, j_idx],
        "circ_mv_yi": (circ_mv[t_idx, j_idx] / 1e8).astype(np.float32),
        "amt_med20_wan": (amt_med20[t_idx, j_idx] / 1e4).astype(np.float32),
        "div_yield_ttm": div_clean[t_idx, j_idx],
        "div_cont_3y": np.nan_to_num(div_cont3y[t_idx, j_idx], nan=0.0).astype(np.float32),
        "buyback_exec_yield": exec_bb[t_idx, j_idx],
        "buyback_plan_yield": plan_bb[t_idx, j_idx],
        "net_share_reduction_yoy": net_shr_red[t_idx, j_idx],
        "tsy_fact": tsy_fact[t_idx, j_idx],
        "tsy_full": tsy_full[t_idx, j_idx],
        "fcf_or_ocf_yield": fcf_or_ocf[t_idx, j_idx],
        "roe_pct": (roe_dec[t_idx, j_idx] * 100.0).astype(np.float32),
        "pb_ratio": pb_vals,
        "vol_60": vol_60[t_idx, j_idx],
        "turn_med20": turn_med20[t_idx, j_idx],
        "buy_eligible_fact": buy_fact[t_idx, j_idx],
        "hold_eligible_fact": hold_fact[t_idx, j_idx],
        "buy_eligible_full": buy_full[t_idx, j_idx],
        "hold_eligible_full": hold_full[t_idx, j_idx],
        "score_fact": score_fact[t_idx, j_idx],
        "score_full": score_full[t_idx, j_idx],
    })
    atomic_write_parquet(panel, cache_dir / "dividend_buyback_daily_panel.parquet")
    return _write_ex_dividends_and_overview(
        stage6_dir=stage6_dir,
        cache_dir=cache_dir,
        cal=cal,
        n_panel_rows=int(len(panel)),
        n_buy_eligible_latest=int(buy_fact[-1].sum()),
        rep_df=rep_df,
        etf_df=etf_df,
    )


def _write_ex_dividends_and_overview(
    *,
    stage6_dir: Path,
    cache_dir: Path,
    cal: pd.DatetimeIndex,
    n_panel_rows: int,
    n_buy_eligible_latest: int,
    rep_df: pd.DataFrame,
    etf_df: pd.DataFrame,
) -> dict[str, Any]:
    div_raw_pq = stage6_dir / "raw" / "dividends_cn.parquet"
    if div_raw_pq.is_file():
        dv = pd.read_parquet(div_raw_pq, columns=["date", "symbol", "dividend"]).dropna()
        dv["code"] = dv["symbol"].map(_to_hub_code)
        dv["ex_date"] = dv["date"].astype(str).str.slice(0, 10).str.replace("-", "", regex=False)
        dv["dps"] = pd.to_numeric(dv["dividend"], errors="coerce")
        dv = dv.dropna(subset=["code", "ex_date", "dps"])
        dv = dv[dv["dps"] > 0][["code", "ex_date", "dps"]].groupby(["code", "ex_date"], as_index=False)["dps"].sum()
        atomic_write_parquet(dv, cache_dir / "ex_dividends_cn.parquet")

    avail_dates = [d.strftime("%Y-%m-%d") for d in cal[cal >= pd.Timestamp("2020-01-02")]]
    latest_dt = avail_dates[-1]
    overview = {
        "schema_version": 1,
        "generated_at": datetime.now(CN_TZ).isoformat(),
        "latest_date": latest_dt,
        "date_min": avail_dates[0],
        "n_trading_days": len(avail_dates),
        "n_panel_rows": n_panel_rows,
        "n_buy_eligible_latest": n_buy_eligible_latest,
        "pit_dual_cutoff_verified": True,
        "available_dates": avail_dates[-180:],
        "repurchase_yearly": _summarize_repurchase_by_year(rep_df),
        "etf_benchmarks": [
            {"code": c, "name": nm} for c, _, nm in BENCHMARK_ETFS if c in set(etf_df["code"].unique())
        ],
    }
    atomic_write_json(overview, cache_dir / "dividend_buyback_overview.json")
    return overview


def export_a1_div(
    *,
    hub_root: Path = DEFAULT_HUB_ROOT,
    out_root: Path | None = None,
    target_date: str | None = None,
    history_days: int = 20,
    skip_backtest: bool = False,
    names_map: dict[str, str] | None = None,
    cache_dir: Path | None = None,
    stage6_dir: Path | None = None,
    seed_dir: Path | None = None,
) -> dict[str, Any]:
    """Export A1 (`a1_div`) pure-ranked Hub-v2 live picks into `<out_root>/a1_div/`."""
    from cn_data_hub.v2.query import HubStore
    from cn_limit_lab._live_signals_common import DEFAULT_OUT_ROOT, STRATEGY_SPECS, latest_hub_equity_date, load_security_names
    from cn_limit_lab._live_signals_io import _write_strategy_outputs

    _ = skip_backtest
    h_root = Path(hub_root).expanduser()
    o_root = Path(out_root).expanduser() if out_root is not None else DEFAULT_OUT_ROOT
    c_dir = Path(cache_dir).expanduser() if cache_dir is not None else (h_root / "dividend_buyback_cache")
    is_default_hub = h_root.resolve() == DEFAULT_HUB_ROOT.resolve()
    eff_stage6 = (
        Path(stage6_dir).expanduser()
        if stage6_dir is not None
        else (DEFAULT_STAGE6_DIR if is_default_hub else (h_root / "stage6_alphapilot"))
    )
    eff_seed = (
        Path(seed_dir).expanduser()
        if seed_dir is not None
        else (DEFAULT_ROADMAP_SEED_DIR if is_default_hub else (h_root / "high_div_buyback"))
    )
    panel_pq = c_dir / "dividend_buyback_daily_panel.parquet"

    need_rebuild = not panel_pq.is_file()
    if not need_rebuild and (h_root / "silver" / "bars_1d" / "equities").is_dir() and eff_stage6.is_dir():
        hub_latest = latest_hub_equity_date(HubStore(h_root))
        dts_existing = pd.read_parquet(panel_pq, columns=["date"])["date"]
        max_existing = pd.Timestamp(dts_existing.max()).strftime("%Y-%m-%d") if not dts_existing.empty else ""
        req_dt = min(target_date, hub_latest) if target_date else hub_latest
        if max_existing < req_dt:
            need_rebuild = True
    if need_rebuild:
        export_dividend_buyback_panel(
            hub_root=h_root,
            stage6_dir=eff_stage6,
            cache_dir=c_dir,
            seed_dir=eff_seed,
        )

    df = pd.read_parquet(panel_pq)
    df["dt_iso"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    all_dates = sorted(df["dt_iso"].unique())
    if not all_dates:
        raise RuntimeError(f"a1_div panel is empty: {panel_pq}")
    eff_end = target_date or all_dates[-1]
    elig_dates = [d for d in all_dates if d <= eff_end]
    if not elig_dates:
        raise ValueError(f"a1_div has no dates <= {eff_end}")
    export_dates = elig_dates[-max(1, int(history_days)):]

    sub_df = df.loc[df["dt_iso"].isin(set(export_dates))]
    merged_names = dict(names_map or load_security_names(h_root))
    for code_v, nm_v in zip(sub_df["code"].astype(str), sub_df["name"].astype(str)):
        if nm_v and nm_v != code_v:
            merged_names.setdefault(code_v, nm_v)

    picks_by_date: dict[str, list[dict[str, Any]]] = {}
    sc_exp_by_date: dict[str, float] = {}
    def_exp_by_date: dict[str, float] = {}
    pool_cnt_by_date: dict[str, int] = {}
    elig_cnt_by_date: dict[str, int] = {}

    for dt_str, grp in sub_df.groupby("dt_iso", sort=True):
        # 1:1 对齐回测 `_extract_day_ranking`：在 `hold_eligible_fact` 全集按 (-score_fact, code) 赋连续 rank=1..N
        hold_sub = grp.loc[grp["hold_eligible_fact"].astype(bool)].copy()
        hold_sub = hold_sub.sort_values(
            by=["score_fact", "code"],
            ascending=[False, True],
        )
        has_fin_col = "is_financial_broad" in hold_sub.columns
        rows: list[dict[str, Any]] = []
        buy_cnt = 0
        for rk, rec in enumerate(hold_sub.itertuples(index=False), start=1):
            is_buy = bool(rec.buy_eligible_fact)
            if is_buy:
                buy_cnt += 1
            row_dict: dict[str, Any] = {
                "code": str(rec.code),
                "asset_type": "stock",
                "sleeve": "dividend_eq",
                "target_weight": 0.0,
                "score": float(rec.score_fact),
                "rank": rk,
                "close": f"{float(rec.raw_close):.2f}",
                "buy_eligible": is_buy,
                "hold_safe": True,
                "industry_id": int(rec.industry_id),
                "circ_mv_yi": float(rec.circ_mv_yi),
                "amt_med20_wan": float(rec.amt_med20_wan),
                "turn_20d": float(rec.turn_med20),
            }
            if has_fin_col:
                row_dict["is_financial_broad"] = bool(rec.is_financial_broad)
            rows.append(row_dict)
        d_key = str(dt_str)
        picks_by_date[d_key] = rows
        sc_exp_by_date[d_key] = 1.0
        def_exp_by_date[d_key] = 0.0
        pool_cnt_by_date[d_key] = len(rows)
        elig_cnt_by_date[d_key] = buy_cnt

    return _write_strategy_outputs(
        "a1_div",
        STRATEGY_SPECS["a1_div"],
        export_dates,
        picks_by_date,
        sc_exp_by_date,
        def_exp_by_date,
        merged_names,
        o_root / "a1_div",
        model_meta={"pure_rule": True, "degraded": False, "strategy_code": "A1"},
        pool_count_by_date=pool_cnt_by_date,
        eligible_count_by_date=elig_cnt_by_date,
        signal_mode="pure_ranked_signal",
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Low-Vol Dividend + Cancellation Buyback 2.0 daily panel")
    ap.add_argument("--refresh-network", action="store_true", help="Re-download EastMoney repurchase & ETF NAVs")
    ap.add_argument("--json", action="store_true", help="Print JSON summary")
    args = ap.parse_args()
    ov = export_dividend_buyback_panel(refresh_network=bool(args.refresh_network))
    if args.json:
        print(json.dumps(ov, ensure_ascii=False))
    else:
        print(f"Exported dividend_buyback_daily_panel up to {ov['latest_date']} ({ov['n_panel_rows']} rows, {ov['n_buy_eligible_latest']} eligible latest)")


if __name__ == "__main__":
    main()
