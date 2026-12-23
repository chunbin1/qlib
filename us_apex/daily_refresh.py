"""US Apex 每日盘后增量更新与前向推理流水线（必要时每半年自动或手动全量重训）。"""
from __future__ import annotations

import argparse
import fcntl
import importlib.util
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import date, datetime, time as dtime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

US_APEX_DIR = Path(__file__).resolve().parent
QLIB_REPO_ROOT = US_APEX_DIR.parent
CACHE_DIR = Path(os.environ.get("CBQ_US_APEX_CACHE_DIR", "~/.qlib/us_apex_cache")).expanduser()
MODELS_DIR = Path(os.environ.get("CBQ_US_APEX_MODELS_DIR", "~/.qlib/us_apex_models")).expanduser()
CBQ_ROOT = Path(os.environ.get("CBQ_ROOT", "/Users/lee/code/cb-quant")).expanduser()
CBQ_PYTHON = CBQ_ROOT / ".venv" / "bin" / "python"
RETRAIN_MAX_DAYS = 180
LOCK_FILE = CACHE_DIR / ".daily_refresh.lock"
LOCK_WAIT_TIMEOUT_SEC = max(30, int(os.environ.get("CBQ_US_APEX_LOCK_WAIT_SEC", "1200")))
PEER_TRANSIENT_FAILURE_COOLDOWN_SEC = max(0, int(os.environ.get("CBQ_US_APEX_PEER_FAIL_COOLDOWN_SEC", "45")))
ET = ZoneInfo("America/New_York")
CORE_MACRO_ETFS: tuple[str, ...] = ("SPY", "QQQ", "SPMO", "BIL", "TLT", "GLD", "IWM")
LEVERAGED_ETFS: tuple[str, ...] = ("UGL", "QLD", "SSO", "TQQQ", "UPRO", "TNA")
MACRO_ETFS: tuple[str, ...] = (*CORE_MACRO_ETFS, *LEVERAGED_ETFS)
CBOE_IV_URLS: dict[str, str] = {
    "VIX": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv",
    "VIX3M": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX3M_History.csv",
    "VIX9D": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX9D_History.csv",
    "VVIX": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VVIX_History.csv",
    "SKEW": "https://cdn.cboe.com/api/global/us_indices/daily_prices/SKEW_History.csv",
}
OPT_IV_MODEL_FILES: tuple[str, ...] = (
    "opt_iv_lgb.txt",
    "opt_iv_cat.cbm",
    "opt_iv_master_gate_5s.pt",
    "opt_iv_meta.json",
)
OPT_IV_PRED_COLS: tuple[str, ...] = (
    "date",
    "symbol",
    "pred_opt_iv_lgb",
    "pred_opt_iv_cat",
    "pred_opt_iv_mg5",
)
OPT_IV_STOCK_COLS: tuple[str, ...] = (
    "opt_beta_dvix_60",
    "opt_beta_vrp_60",
    "opt_beta_term_60",
    "opt_beta_skew_60",
    "opt_beta_dvix_x_vrp",
    "opt_beta_dvix_x_term",
)
OPT_IV_MKT_COLS: tuple[str, ...] = (
    "opt_vix",
    "opt_vix3m",
    "opt_vix_term_ratio",
    "opt_vix_short_slope",
    "opt_vvix",
    "opt_skew",
    "opt_vrp",
    "opt_vrp_z60",
    "opt_vix_z60",
)
OPT_IV_EXCLUDED_ETFS: frozenset[str] = frozenset(MACRO_ETFS)
OPT_IV_STATUS_FILENAME = "opt_iv_refresh_status.json"
OPT_IV_MIN_LATEST_COVERAGE = 0.80


def _has_opt_iv_models(models_dir: Path | None = None) -> bool:
    mdir = Path(models_dir or MODELS_DIR).expanduser()
    return all((mdir / fn).is_file() for fn in OPT_IV_MODEL_FILES)


def _write_opt_iv_status(cache_dir: Path, payload: dict[str, Any]) -> None:
    rec = {
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **payload,
    }
    _atomic_write_bytes(
        (json.dumps(rec, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
        cache_dir / OPT_IV_STATUS_FILENAME,
    )
DAILY_SYNC_CLIENT_ID_DEFAULT = 28
DAILY_SYNC_PAUSE_SEC_DEFAULT = max(0.0, float(os.environ.get("IB_QLIB_US_REFRESH_PAUSE_SEC", "0.03")))
MAX_STALE_ACTIVE_SYMS_DEFAULT = max(0, int(os.environ.get("CBQ_US_APEX_MAX_STALE_SYMS", "10")))
MAX_STALE_ACTIVE_RATIO_DEFAULT = max(0.0, float(os.environ.get("CBQ_US_APEX_MAX_STALE_RATIO", "0.02")))
MAX_SIGNAL_COVERAGE_DROP_RATIO = max(0.0, float(os.environ.get("CBQ_US_APEX_MAX_COVERAGE_DROP_RATIO", "0.03")))
IB_CONNECTIVITY_AND_COLLISION_CODES: frozenset[int] = frozenset({326, 502, 504, 1100, 1101, 1300})


class StaleSignalError(RuntimeError):
    """盘后刷新完成后最新信号日仍滞后于目标已收盘交易日，或因 IB 326/断连导致大面积个股未更新。"""

    def __init__(self, message: str, *, transient_ib: bool = False) -> None:
        super().__init__(message)
        self.transient_ib = transient_ib


def _is_us_trading_day(d: date) -> bool:
    cbq_src = CBQ_ROOT / "src"
    if cbq_src.is_dir() and str(cbq_src) not in sys.path:
        sys.path.insert(0, str(cbq_src))
    try:
        from cb_quant import ib_data  # type: ignore[import-not-found]
        return bool(ib_data.is_trading_day(d.strftime("%Y%m%d")))
    except Exception:
        return d.weekday() < 5


def _expected_closed_trading_day(expected_date: str | None = None, *, now_et: datetime | None = None) -> str:
    """计算 US Apex 盘后刷新应达到的目标已收盘美股交易日（YYYY-MM-DD）。"""
    if expected_date:
        s = expected_date.strip().replace("-", "")
        if len(s) != 8 or not s.isdigit():
            raise ValueError(f"非法日期格式：{expected_date}（应为 YYYY-MM-DD 或 YYYYMMDD）")
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    et_now = datetime.now(ET) if now_et is None else (now_et.astimezone(ET) if now_et.tzinfo is not None else now_et.replace(tzinfo=ET))
    cur_d = et_now.date()
    if et_now.time() < dtime(16, 0) or not _is_us_trading_day(cur_d):
        cur_d = cur_d - timedelta(days=1)
    for _ in range(15):
        if _is_us_trading_day(cur_d):
            break
        cur_d = cur_d - timedelta(days=1)
    return cur_d.strftime("%Y-%m-%d")


def _latest_cache_signal_date(cache_dir: Path | None = None) -> str | None:
    p = (cache_dir or CACHE_DIR) / "pred_monotone_trees.parquet"
    if not p.is_file():
        return None
    dates_s = pd.read_parquet(p, columns=["date"])["date"]
    if dates_s.empty:
        return None
    mx = pd.to_datetime(dates_s).max()
    return None if pd.isna(mx) else mx.strftime("%Y-%m-%d")


def _verify_signal_freshness(
    *,
    cache_dir: Path | None = None,
    models_dir: Path | None = None,
    expected_date: str | None = None,
    now_et: datetime | None = None,
    max_coverage_drop_ratio: float | None = None,
) -> tuple[str, str]:
    """校验刷新后缓存最新信号日不滞后于目标已收盘交易日且截面覆盖率未异常塌陷，异常时抛出 StaleSignalError。"""
    root = cache_dir or CACHE_DIR
    exp_d = _expected_closed_trading_day(expected_date, now_et=now_et)
    latest_d = _latest_cache_signal_date(root)
    if latest_d is None or latest_d < exp_d:
        msg = (
            f"[ERROR] US Apex daily_refresh 信号滞后：latest_signal_date={latest_d or 'NONE'} "
            f"< expected_trading_day={exp_d}（上游 data/ib 日线尚未更新至目标已收盘交易日），拒绝静默成功"
        )
        print(msg, file=sys.stderr, flush=True)
        raise StaleSignalError(msg)

    for aux_name in ("us_apex_panel.parquet", "pred_master_gate.parquet"):
        aux_p = root / aux_name
        if aux_p.is_file():
            aux_dates = pd.read_parquet(aux_p, columns=["date"])["date"]
            aux_mx = None if aux_dates.empty else pd.to_datetime(aux_dates).max()
            aux_str = None if (aux_mx is None or pd.isna(aux_mx)) else aux_mx.strftime("%Y-%m-%d")
            if aux_str is None or aux_str < exp_d:
                msg = (
                    f"[ERROR] US Apex daily_refresh 产物不同步：{aux_name} latest={aux_str or 'NONE'} "
                    f"< expected_trading_day={exp_d}，拒绝静默成功"
                )
                print(msg, file=sys.stderr, flush=True)
                raise StaleSignalError(msg)

    trees_p = root / "pred_monotone_trees.parquet"
    drop_lim = MAX_SIGNAL_COVERAGE_DROP_RATIO if max_coverage_drop_ratio is None else float(max_coverage_drop_ratio)
    if trees_p.is_file() and drop_lim < 1.0:
        try:
            t_df = pd.read_parquet(trees_p, columns=["date", "symbol"])
        except Exception:
            t_df = None
        if t_df is not None and not t_df.empty and "symbol" in t_df.columns:
            d_str = pd.to_datetime(t_df["date"]).dt.strftime("%Y-%m-%d")
            by_day = t_df.assign(_d=d_str).groupby("_d")["symbol"].nunique().sort_index()
            if latest_d in by_day.index:
                latest_cnt = int(by_day.loc[latest_d])
                prior_vals = [int(v) for d, v in by_day.items() if str(d) < latest_d][-5:]
                if prior_vals:
                    ref_cnt = float(statistics.median(prior_vals))
                    min_required = math.ceil(ref_cnt * (1.0 - drop_lim))
                    if ref_cnt >= 20.0 and latest_cnt < min_required:
                        msg = (
                            f"[ERROR] US Apex daily_refresh 截面覆盖率异常塌陷：latest_signal_date={latest_d} "
                            f"仅含 {latest_cnt} 只标的 < 近期基准 {ref_cnt:.0f} 只的 {(1.0 - drop_lim) * 100:.1f}% "
                            f"（至少需 {min_required} 只；疑似 IB 326/断连导致大面积个股日线未更新即带病推理），拒绝静默成功"
                        )
                        print(msg, file=sys.stderr, flush=True)
                        raise StaleSignalError(msg, transient_ib=True)

    # Check optional Opt-IV freshness when opt_iv models are installed (observable status + stderr warning;
    # keeps main apex_ens pipeline non-blocking while preventing silent staleness)
    if _has_opt_iv_models(models_dir):
        oiv_p = root / "pred_opt_iv.parquet"
        oiv_latest: str | None = None
        if oiv_p.is_file():
            try:
                oiv_dates = pd.read_parquet(oiv_p, columns=["date"])["date"]
                if not oiv_dates.empty:
                    oiv_mx = pd.to_datetime(oiv_dates).max()
                    if not pd.isna(oiv_mx):
                        oiv_latest = oiv_mx.strftime("%Y-%m-%d")
            except Exception:
                oiv_latest = None
        if oiv_latest is None or oiv_latest < exp_d:
            warn_msg = (
                f"[WARN] US Apex Opt-IV 产物滞后：pred_opt_iv.parquet latest={oiv_latest or 'NONE'} "
                f"< expected_trading_day={exp_d}（主 apex_ens 正常，preset 8/9 实盘将 fail-closed 拒单）"
            )
            print(warn_msg, file=sys.stderr, flush=True)
            try:
                existing_st: dict[str, Any] = {}
                st_path = root / OPT_IV_STATUS_FILENAME
                if st_path.is_file():
                    loaded = json.loads(st_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        existing_st = loaded
                prev_reason = (
                    str(existing_st.get("reason") or "").strip()
                    if existing_st.get("ok") is False
                    else str(existing_st.get("last_failure_reason") or "").strip()
                )
                merged_st: dict[str, Any] = {
                    **existing_st,
                    "ok": False,
                    "stale": True,
                    "latest_date": oiv_latest,
                    "expected_date": exp_d,
                    "reason": prev_reason or "stale_pred_opt_iv",
                }
                if prev_reason:
                    merged_st["last_failure_reason"] = prev_reason
                _write_opt_iv_status(root, merged_st)
            except Exception as exc:
                print(f"[WARN] 写入 {OPT_IV_STATUS_FILENAME} 失败（不影响主流程）：{exc}", file=sys.stderr, flush=True)
    return latest_d, exp_d


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["OMP_NUM_THREADS"] = "1"
    return env


def _run_py(py: Path, script: Path, args: list[str] = (), *, cwd: Path | None = None) -> None:
    cmd = [str(py), str(script), *args]
    print(f"[Refresh] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=_env(), check=True)


def _sync_recent_news(months_back: int = 2) -> None:
    if not CBQ_PYTHON.is_file():
        print(f"[Refresh] Skip news sync: {CBQ_PYTHON} not found", flush=True)
        return
    now = datetime.utcnow()
    y, m = now.year, now.month
    for _ in range(max(0, months_back - 1)):
        m -= 1
        if m == 0:
            y -= 1
            m = 12
    first_ym = f"{y}{m:02d}"
    code = (
        "from datetime import timedelta; "
        "from cb_quant import news_data; "
        f"print('news_data.ensure:', news_data.ensure(first='{first_ym}', stale=timedelta(0)))"
    )
    print(f"[Refresh] Syncing Benzinga news since {first_ym}...", flush=True)
    subprocess.run([str(CBQ_PYTHON), "-c", code], cwd=str(CBQ_ROOT), env=_env(), check=True)


def _cache_ready_for(
    expected_date: str,
    cache_dir: Path | None = None,
) -> bool:
    """判断 us_apex_cache 主产物是否均已覆盖到 >= expected_date（仅看主产物，避免 CBOE 瞬断时等锁调用方重复重刷整条 IB 管线）。"""
    root = cache_dir or CACHE_DIR
    for fname in ("us_apex_panel.parquet", "pred_monotone_trees.parquet", "pred_master_gate.parquet"):
        p = root / fname
        if not p.is_file():
            return False
        try:
            dates_s = pd.read_parquet(p, columns=["date"])["date"]
            if dates_s.empty:
                return False
            mx = pd.to_datetime(dates_s).max()
            if pd.isna(mx) or mx.strftime("%Y-%m-%d") < expected_date:
                return False
        except Exception:
            return False
    return True


def _collect_active_daily_symbols(cbq_data_dir: Path, lookup_fn=None) -> list[str]:
    """收集当前活跃标的集合：MACRO_ETFS ∪ 最新一期 SPX 与 NDX 成分股（结合 symbols.lookup 处理改名/跳过退市）。"""
    import csv

    raw_syms: set[str] = set(MACRO_ETFS)
    spx_csv = cbq_data_dir / "universes" / "SPX_history.csv"
    if spx_csv.is_file():
        with spx_csv.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        if rows and "tickers" in rows[0]:
            rows.sort(key=lambda r: str(r.get("date") or ""))
            last_tickers = str(rows[-1].get("tickers") or "")
            raw_syms |= {t.strip().upper() for t in last_tickers.split(",") if t.strip()}

    ndx_dir = cbq_data_dir / "universes" / "NDX"
    if ndx_dir.is_dir():
        yaml_files = sorted(ndx_dir.glob("*.yaml"))
        if yaml_files:
            from cb_quant.screener.history import _ndx_year  # type: ignore[import-not-found]

            jan1, changes = _ndx_year(yaml_files[-1].read_text(encoding="utf-8"))
            cur = {str(t).strip().upper() for t in jan1 if str(t).strip()}
            for d_str in sorted(changes.keys()):
                ch = changes[d_str] or {}
                diffs = {str(t).strip().upper() for t in (ch.get("difference") or []) if str(t).strip()}
                unions = {str(t).strip().upper() for t in (ch.get("union") or []) if str(t).strip()}
                cur = (cur - diffs) | unions
            raw_syms |= cur

    resolved: set[str] = set()
    for sym in raw_syms:
        cur_sym = sym
        skip = False
        if lookup_fn is not None:
            for _ in range(3):
                entry = lookup_fn(cur_sym)
                if entry is None:
                    break
                kind = entry.get("kind")
                if kind == "rename" and entry.get("to"):
                    nxt = str(entry["to"]).strip().upper()
                    if not nxt or nxt == cur_sym:
                        break
                    cur_sym = nxt
                    continue
                # delisted / missing 等非活跃标的跳过
                skip = True
                break
        if not skip and cur_sym:
            resolved.add(cur_sym)
    ordered = sorted(resolved - {"SPY"})
    return (["SPY"] if "SPY" in resolved else []) + ordered


def _fast_last_ymd(path: Path, fallback_reader=None) -> str:
    """O(1) 读取日线 CSV 末尾交易日（YYYYMMDD），避免在新鲜度扫描阶段全量解析 500+ 个 20 年 CSV。"""
    if not path.is_file():
        return ""
    try:
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            if size <= 0:
                return ""
            fh.seek(max(0, size - 256), os.SEEK_SET)
            tail_lines = fh.read().decode("utf-8", errors="ignore").splitlines()
        for raw_ln in reversed(tail_lines):
            ln = raw_ln.strip()
            if not ln or ln.startswith("date"):
                continue
            head = ln.split(",", 1)[0].strip()[:8]
            if len(head) == 8 and head.isdigit():
                return head
            break
    except OSError:
        pass
    if fallback_reader is not None:
        try:
            bars = fallback_reader(path)
            return bars[-1].date[:8] if bars else ""
        except Exception:
            return ""
    return ""


def _incremental_ib_duration(last_ymd: str, expected_ymd: str, target_years: int) -> str:
    """按本地最后日期与目标日期的日历缺口自适应选择 IB duration：常规缺口保持 14 D，长缺口按需放大避免触发 20Y 全量重拉。"""
    if not last_ymd or len(last_ymd) != 8 or not last_ymd.isdigit():
        return f"{target_years} Y"
    try:
        d_last = datetime.strptime(last_ymd, "%Y%m%d").date()
        d_exp = datetime.strptime(expected_ymd, "%Y%m%d").date()
    except ValueError:
        return "14 D"
    gap_days = max(1, (d_exp - d_last).days)
    if gap_days <= 12:
        return "14 D"
    if gap_days <= 50:
        return f"{gap_days + 7} D"
    if gap_days <= 330:
        return f"{min(12, max(2, math.ceil((gap_days + 10) / 30)))} M"
    return f"{target_years} Y"


def _classify_ib_abort_error(exc: BaseException) -> tuple[bool, int | None]:
    """识别 IB Gateway 不可达、断线、HMDS 请求超时或 client_id=28 冲突（326）：此类错误代表其余标的请求结果为“未知”，必须立即中止。"""
    raw_code = getattr(exc, "code", None)
    code = int(raw_code) if isinstance(raw_code, int) else None
    msg = str(exc)
    low = msg.lower()
    if code is None and ("326" in msg or "客户号码已被使用" in msg or "client id is already in use" in low):
        code = 326
    if code in IB_CONNECTIVITY_AND_COLLISION_CODES:
        return True, code
    if isinstance(exc, TimeoutError) or (
        "no response received" in low
        or "responsetimeout" in low
        or "timed out" in low
        or "超时" in msg
    ):
        return True, code or 504
    if (
        "客户号码已被使用" in msg
        or "client id is already in use" in low
        or "连不上" in msg
        or "not connected" in low
    ):
        return True, code
    return False, code


def _sync_daily_bars_cbq_impl(
    expected_date: str,
    *,
    cbq_root: Path | None = None,
    history_factory=None,
) -> dict[str, Any]:
    """在 cb-quant 环境中执行：1) 10y->20y 本地零请求缝合；2) 对仍滞后的活跃标的复用单一 IB 长连接增量补齐（SPY 探路先行）。"""
    root = (cbq_root or CBQ_ROOT).expanduser()
    cbq_src = root / "src"
    if cbq_src.is_dir() and str(cbq_src) not in sys.path:
        sys.path.insert(0, str(cbq_src))

    from cb_quant import ib_data, symbols  # type: ignore[import-not-found]

    expected_ymd = expected_date.strip().replace("-", "")
    if len(expected_ymd) != 8 or not expected_ymd.isdigit():
        raise ValueError(f"非法 expected_date：{expected_date}")

    data_dir = Path(os.environ.get("CBQ_DATA_DIR", str(root / "data"))).expanduser()
    ib_dir = data_dir / "ib"
    ib_dir.mkdir(parents=True, exist_ok=True)

    active_syms = _collect_active_daily_symbols(data_dir, lookup_fn=symbols.lookup)

    stitched = 0
    stale_syms: list[str] = []

    def _last_ymd(path: Path) -> str:
        return _fast_last_ymd(path, fallback_reader=ib_data.read_csv)

    def _is_sym_stale(sym: str) -> bool:
        p20 = ib_dir / f"{sym}_1d_20y.csv"
        p10 = ib_dir / f"{sym}_1d_10y.csv"
        if sym == "SPY":
            spy_targets = [p for p in (p20, p10) if p.is_file()]
            return (not spy_targets) or any(_last_ymd(p) < expected_ymd for p in spy_targets)
        target = p20 if p20.is_file() else p10
        return _last_ymd(target) < expected_ymd

    # Step 1: 本地零请求缝合（10y -> 20y，仅当 20y 滞后且 10y 已达标时才全量解析 CSV）
    for sym in active_syms:
        p20 = ib_dir / f"{sym}_1d_20y.csv"
        p10 = ib_dir / f"{sym}_1d_10y.csv"
        if p20.is_file() and p10.is_file():
            y20 = _last_ymd(p20)
            if y20 and y20 < expected_ymd and _last_ymd(p10) >= expected_ymd:
                b20 = ib_data.read_csv(p20)
                b10 = ib_data.read_csv(p10)
                if b20 and b10 and b20[-1].date[:8] < expected_ymd and b10[-1].date[:8] >= expected_ymd:
                    same = next((b for b in b10 if b.date == b20[-1].date), None)
                    if same is not None and abs(same.close - b20[-1].close) <= 1e-6 * max(1.0, b20[-1].close):
                        tail = [b for b in b10 if b.date > b20[-1].date]
                        if tail:
                            ib_data.write_csv(p20, b20 + tail)
                            stitched += 1

        if _is_sym_stale(sym):
            stale_syms.append(sym)

    summary: dict[str, Any] = {
        "expected_ymd": expected_ymd,
        "active_total": len(active_syms),
        "stitched_20y": stitched,
        "stale_before_ib": len(stale_syms),
        "ib_updated": 0,
        "ib_failed": 0,
        "deferred_by_spy": False,
        "ib_abort_code": None,
        "ib_abort_error": None,
        "stale_after_ib": 0,
        "stale_sample": [],
        "stale_macro_etfs": [],
    }
    if not stale_syms:
        return summary

    def _finalize_stale_counts() -> dict[str, Any]:
        rem = [s for s in active_syms if _is_sym_stale(s)]
        summary["stale_after_ib"] = len(rem)
        summary["stale_sample"] = rem[:15]
        summary["stale_macro_etfs"] = [s for s in rem if s in CORE_MACRO_ETFS]
        return summary

    def _merge_or_refetch(hist, sym: str, path: Path, years: int, new_bars, *, fetched_full_years: bool = False) -> None:
        if fetched_full_years:
            ib_data.write_csv(path, list(new_bars))
            return
        cached = ib_data.read_csv(path) if path.is_file() else []
        bars = None
        if cached and new_bars:
            same = next((b for b in new_bars if b.date == cached[-1].date), None)
            if same is not None and abs(same.close - cached[-1].close) <= 1e-6 * max(1.0, cached[-1].close):
                bars = [b for b in cached if b.date < new_bars[0].date] + list(new_bars)
        if bars is None:
            bars = hist._fetch(sym, f"{years} Y")
        ib_data.write_csv(path, bars)

    client_id = int(os.environ.get("IB_QLIB_US_REFRESH_CLIENT_ID", str(DAILY_SYNC_CLIENT_ID_DEFAULT)))
    pause_sec = max(0.0, float(os.environ.get("IB_QLIB_US_REFRESH_PAUSE_SEC", str(DAILY_SYNC_PAUSE_SEC_DEFAULT))))
    hist = (
        history_factory()
        if history_factory is not None
        else ib_data.IBHistory(client_id=client_id, pause=pause_sec)
    )
    try:
        # Step 2: SPY 探路先行；若 SPY 未就绪或连不上 Gateway / 撞 326，立即提前退出不盲刷其余标的
        if "SPY" in stale_syms:
            p20_spy = ib_dir / "SPY_1d_20y.csv"
            p10_spy = ib_dir / "SPY_1d_10y.csv"
            spy_existing = [p for p in (p20_spy, p10_spy) if p.is_file()]
            spy_min_last = min((_last_ymd(p) for p in spy_existing), default="")
            spy_dur = _incremental_ib_duration(spy_min_last, expected_ymd, 20 if p20_spy.is_file() else 10)
            try:
                spy_new = hist._fetch("SPY", spy_dur)
            except Exception as exc:
                is_abort, abort_code = _classify_ib_abort_error(exc)
                summary["ib_failed"] = int(summary["ib_failed"]) + 1
                summary["deferred_by_spy"] = True
                if is_abort:
                    summary["ib_abort_code"] = abort_code
                    summary["ib_abort_error"] = str(exc)
                print(f"[Refresh] SPY IB {spy_dur} fetch failed ({exc}), deferring full daily bar sync", flush=True)
                return _finalize_stale_counts()
            spy_max = max((b.date[:8] for b in spy_new), default="")
            if spy_max < expected_ymd:
                print(
                    f"[Refresh] SPY IB {spy_dur} latest={spy_max or 'NONE'} < expected={expected_ymd}, "
                    "deferring full daily bar sync to retry",
                    flush=True,
                )
                summary["deferred_by_spy"] = True
                return _finalize_stale_counts()
            updated_spy = False
            for path_s, yrs in ((p20_spy, 20), (p10_spy, 10)):
                if path_s.is_file():
                    _merge_or_refetch(
                        hist,
                        "SPY",
                        path_s,
                        yrs,
                        spy_new,
                        fetched_full_years=(spy_dur == f"{yrs} Y"),
                    )
                    updated_spy = True
            if not updated_spy:
                _merge_or_refetch(
                    hist,
                    "SPY",
                    p10_spy,
                    10,
                    spy_new,
                    fetched_full_years=spy_dur.endswith(" Y"),
                )
            summary["ib_updated"] = int(summary["ib_updated"]) + 1
            stale_syms = [s for s in stale_syms if s != "SPY"]

        # Step 3: 串行补齐其余滞后标的（复用单条 IBHistory 连接；遇 326 / 断连立即中止并标记未知错误）
        for sym in stale_syms:
            p20 = ib_dir / f"{sym}_1d_20y.csv"
            p10 = ib_dir / f"{sym}_1d_10y.csv"
            target_path, target_years = (p20, 20) if p20.is_file() else (p10, 10)
            last_y = _last_ymd(target_path)
            dur = _incremental_ib_duration(last_y, expected_ymd, target_years)
            try:
                new_bars = hist._fetch(sym, dur)
                _merge_or_refetch(
                    hist,
                    sym,
                    target_path,
                    target_years,
                    new_bars,
                    fetched_full_years=(dur == f"{target_years} Y"),
                )
                summary["ib_updated"] = int(summary["ib_updated"]) + 1
            except Exception as exc:
                summary["ib_failed"] = int(summary["ib_failed"]) + 1
                msg = str(exc)
                print(f"[Refresh] Daily bar sync skipped {sym}: {msg}", flush=True)
                is_abort, abort_code = _classify_ib_abort_error(exc)
                if is_abort:
                    summary["ib_abort_code"] = abort_code
                    summary["ib_abort_error"] = msg
                    print(
                        f"[Refresh] IB connectivity/client_id collision (code={abort_code}) during daily bar sync, stopping early",
                        flush=True,
                    )
                    break
    finally:
        hist.close()
    return _finalize_stale_counts()


def _validate_daily_bars_sync_summary(
    summary: dict[str, Any],
    *,
    max_stale_syms: int | None = None,
    max_stale_ratio: float | None = None,
) -> None:
    """校验日线同步结果，遵循 lessons.md 铁律「请求失败的结果是未知，绝不当成空或静默继续」。

    - 遇 IB 326 / Gateway 断连（ib_abort_error）或 SPY 未就绪（deferred_by_spy）：零容忍报错退出，绝不覆写缓存；
    - 核心宏观对冲 ETF（SPY/QQQ/SPMO/BIL/TLT/GLD/IWM）任一滞后：零容忍报错；
    - 个股允许极少量停牌/当日并购退市容错（<= min(max_stale_syms, floor(active_total * max_stale_ratio))），超出即阻断。
    """
    exp_ymd = str(summary.get("expected_ymd") or "")
    abort_err = summary.get("ib_abort_error")
    abort_code = summary.get("ib_abort_code")
    stale_after = int(summary.get("stale_after_ib") or 0)
    stale_sample = list(summary.get("stale_sample") or [])

    if abort_err:
        msg = (
            f"[ERROR] IB 日线同步因连接异常或 client_id 冲突中止（code={abort_code}, "
            f"stale_after_ib={stale_after}, sample={stale_sample[:8]}）：{abort_err}；"
            "请求失败按未知处理，拒绝使用残缺截面继续推理"
        )
        print(msg, file=sys.stderr, flush=True)
        raise StaleSignalError(msg, transient_ib=True)

    if bool(summary.get("deferred_by_spy")):
        msg = (
            f"[ERROR] SPY 日线尚未更新至目标交易日 {exp_ymd}（stale_after_ib={stale_after}），"
            "延后等待上游日线定稿后再重试，拒绝静默用旧日线重算"
        )
        print(msg, file=sys.stderr, flush=True)
        raise StaleSignalError(msg, transient_ib=True)

    stale_etfs = list(summary.get("stale_macro_etfs") or [])
    if stale_etfs:
        msg = (
            f"[ERROR] 核心宏观/对冲 ETF 日线仍滞后于 {exp_ymd}：{stale_etfs} "
            f"（stale_after_ib={stale_after}），拒绝带病推理"
        )
        print(msg, file=sys.stderr, flush=True)
        raise StaleSignalError(msg, transient_ib=True)

    active_total = max(1, int(summary.get("active_total") or 0))
    cap_abs = MAX_STALE_ACTIVE_SYMS_DEFAULT if max_stale_syms is None else max(0, int(max_stale_syms))
    cap_ratio = MAX_STALE_ACTIVE_RATIO_DEFAULT if max_stale_ratio is None else max(0.0, float(max_stale_ratio))
    allowed_stale = min(cap_abs, math.floor(active_total * cap_ratio))

    if stale_after > allowed_stale:
        msg = (
            f"[ERROR] IB 日线同步后仍有过多活跃标的滞后于 {exp_ymd}："
            f"stale_after_ib={stale_after}/{active_total} > allowed={allowed_stale} "
            f"（ib_updated={summary.get('ib_updated')}, ib_failed={summary.get('ib_failed')}, "
            f"sample={stale_sample[:10]}），拒绝在大面积缺数截面上带病推理"
        )
        print(msg, file=sys.stderr, flush=True)
        raise StaleSignalError(msg, transient_ib=True)

    if stale_after > 0:
        print(
            f"[WARN] IB daily_bars_sync 存在少量停牌/退市容错标的未达 {exp_ymd} "
            f"({stale_after}/{active_total} <= {allowed_stale}): {stale_sample}",
            flush=True,
        )


def _sync_recent_daily_bars(expected_date: str, *, allow_stale: bool = False) -> dict[str, Any] | None:
    if not CBQ_PYTHON.is_file():
        if not allow_stale:
            msg = f"[ERROR] 缺少 cb-quant Python 解释器 {CBQ_PYTHON}，无法执行日线同步校验"
            print(msg, file=sys.stderr, flush=True)
            raise StaleSignalError(msg)
        print(f"[Refresh] Skip daily bars sync: {CBQ_PYTHON} not found", flush=True)
        return None
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    summary_file = CACHE_DIR / f".daily_bars_sync.{os.getpid()}.json"
    summary_file.unlink(missing_ok=True)
    script_self = str(Path(__file__).resolve())
    code = (
        "import importlib.util, json\n"
        "from pathlib import Path\n"
        f"spec = importlib.util.spec_from_file_location('apex_dr_sync', {script_self!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        f"res = mod._sync_daily_bars_cbq_impl({expected_date!r})\n"
        "print('[Refresh] daily_bars_sync:', json.dumps(res, ensure_ascii=False), flush=True)\n"
        f"Path({str(summary_file)!r}).write_text(json.dumps(res, ensure_ascii=False), encoding='utf-8')\n"
    )
    print(f"[Refresh] Syncing IB daily bars for expected_date={expected_date}...", flush=True)
    t_sync = time.time()
    try:
        proc = subprocess.run([str(CBQ_PYTHON), "-c", code], cwd=str(CBQ_ROOT), env=_env(), check=False)
        summary: dict[str, Any] | None = None
        if summary_file.is_file():
            try:
                loaded = json.loads(summary_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    summary = loaded
            except Exception:
                summary = None
    finally:
        summary_file.unlink(missing_ok=True)

    print(f"[Refresh] daily_bars_sync elapsed {time.time() - t_sync:.1f}s (rc={proc.returncode})", flush=True)
    if proc.returncode != 0 or summary is None:
        msg = (
            f"[ERROR] daily_bars_sync 子进程异常（rc={proc.returncode}, has_summary={summary is not None}），"
            "日线状态未知，拒绝静默继续"
        )
        print(msg, file=sys.stderr, flush=True)
        if not allow_stale:
            raise StaleSignalError(msg, transient_ib=True)
        return summary

    if not allow_stale:
        _validate_daily_bars_sync_summary(summary)
    return summary


def _models_need_retrain(force: bool) -> bool:
    if force:
        return True
    req = (
        MODELS_DIR / "lgb_mono.txt",
        MODELS_DIR / "cat_mono.cbm",
        MODELS_DIR / "lgb_nofb.txt",
        MODELS_DIR / "lgb_no5m.txt",
        MODELS_DIR / "trees_meta.json",
        MODELS_DIR / "master_gate.pt",
        CACHE_DIR / "pred_monotone_trees.parquet",
        CACHE_DIR / "pred_master_gate.parquet",
    )
    if not all(p.is_file() for p in req):
        return True
    try:
        meta = json.loads((MODELS_DIR / "trees_meta.json").read_text(encoding="utf-8"))
        raw_ts = str(meta["trained_at"]).strip()
        if raw_ts.endswith("Z"):
            raw_ts = raw_ts[:-1] + "+00:00"
        trained_at = datetime.fromisoformat(raw_ts)
        if trained_at.tzinfo is not None:
            now_dt = datetime.now(timezone.utc)
            trained_at = trained_at.astimezone(timezone.utc)
        else:
            now_dt = datetime.now()
        return (now_dt - trained_at) > timedelta(days=RETRAIN_MAX_DAYS)
    except Exception:
        return True


def _merge_predictions(
    old_df: pd.DataFrame,
    new_df: pd.DataFrame,
    *,
    keep_cols: list[str],
    preserve_nonnull_cols: tuple[str, ...] = (),
) -> pd.DataFrame:
    old = old_df.copy()
    new = new_df.copy()
    old["date"] = pd.to_datetime(old["date"])
    new["date"] = pd.to_datetime(new["date"])
    if preserve_nonnull_cols:
        old_idx = old.drop_duplicates(subset=["date", "symbol"], keep="last").set_index(["date", "symbol"])
        new_idx = new.set_index(["date", "symbol"])
        for col in preserve_nonnull_cols:
            if col in new_idx.columns and col in old_idx.columns:
                missing = new_idx[col].isna()
                if missing.any():
                    new_idx.loc[missing, col] = old_idx[col].reindex(new_idx.index[missing])
        new = new_idx.reset_index()
    min_new_date = new["date"].min()
    head = old[old["date"] < min_new_date]
    merged = pd.concat([head, new], ignore_index=True)
    merged = merged.sort_values(["date", "symbol"]).drop_duplicates(subset=["date", "symbol"], keep="last")
    for c in keep_cols:
        if c not in merged.columns:
            merged[c] = float("nan")
    return merged[keep_cols].reset_index(drop=True)


def _atomic_to_parquet(df: pd.DataFrame, path: Path, *, index: bool = False) -> None:
    target = path.resolve() if path.is_symlink() else path
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    df.to_parquet(tmp, index=index)
    tmp.replace(target)


def _candidate_etf_csv_paths(sym: str, cbq_data_dir: Path) -> list[Path]:
    ib_dir = cbq_data_dir / "ib"
    out: list[Path] = []
    for suffix in ("_1d_20y.csv", "_1d_15y.csv", "_1d_10y.csv", "_1d_5y.csv", "_1d_3y.csv", "_1d_1y.csv"):
        p = ib_dir / f"{sym}{suffix}"
        if p.is_file() and p.stat().st_size > 60:
            out.append(p)
    alp = cbq_data_dir / "alpaca" / f"{sym}_1d.csv"
    if alp.is_file() and alp.stat().st_size > 60:
        out.append(alp)
    return out


def _load_clean_etf_daily_df(path: Path) -> pd.DataFrame | None:
    try:
        df = pd.read_csv(path)
    except Exception:
        return None
    if df.empty or "date" not in df.columns:
        return None
    df["date"] = pd.to_datetime(df["date"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
    for col in ("open", "high", "low", "close", "volume"):
        if col not in df.columns:
            return None
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["date", "open", "high", "low", "close", "volume"]).copy()
    df = df[(df["volume"] > 0) & (df["open"] > 0) & (df["close"] > 0)]
    corrupt = ((df["open"] > 50000.0) | (df["close"] > 50000.0)) & (df["volume"] < 1000.0)
    if corrupt.any():
        df = df[~corrupt].copy()
    if df.empty:
        return None
    return df.drop_duplicates(subset=["date"], keep="last").sort_values("date").reset_index(drop=True)


def _best_etf_daily_df(sym: str, cbq_data_dir: Path) -> tuple[pd.DataFrame | None, str]:
    best_df: pd.DataFrame | None = None
    best_key: tuple[str, int] = ("", -1)
    for cand in _candidate_etf_csv_paths(sym, cbq_data_dir):
        df = _load_clean_etf_daily_df(cand)
        if df is None or df.empty:
            continue
        max_ymd = df["date"].max().strftime("%Y%m%d")
        key = (max_ymd, len(df))
        if key > best_key:
            best_key = key
            best_df = df
    return best_df, best_key[0]


def _refresh_etf_daily_csv(sym: str, target_ymd: str, cbq_data_dir: Path) -> None:
    """Pull latest daily bars for `sym` up to `target_ymd` via IBHistory (20Y) with Alpaca SIP fallback."""
    if not CBQ_PYTHON.is_file():
        return
    code = r"""
import os, sys
from pathlib import Path

sym = sys.argv[1]
target_ymd = sys.argv[2]
data_dir = Path(sys.argv[3]).expanduser()
ib_dir = data_dir / "ib"
alp_dir = data_dir / "alpaca"
ib_dir.mkdir(parents=True, exist_ok=True)
alp_dir.mkdir(parents=True, exist_ok=True)

from cb_quant import alpaca_data, ib_data
from cb_quant.bars import Bar
from cb_quant.data import read_csv, write_csv

done = False
client_id = int(os.environ.get("IB_QLIB_US_ETF_SYNC_CLIENT_ID", "29"))
hist = ib_data.IBHistory(client_id=client_id, pause=0.2)
try:
    p20 = ib_dir / f"{sym}_1d_20y.csv"
    bars = None
    if p20.is_file():
        cached = read_csv(p20)
        if cached:
            new_bars = hist._fetch(sym, "60 D")
            same = next((b for b in new_bars if b.date[:8] == cached[-1].date[:8]), None)
            if same is not None and abs(same.close - cached[-1].close) <= 1e-5 * max(1.0, cached[-1].close):
                bars = [b for b in cached if b.date[:8] < new_bars[0].date[:8]] + list(new_bars)
    if bars is None:
        bars = hist._fetch(sym, "20 Y")
    if bars:
        write_csv(p20, bars)
        if bars[-1].date[:8] >= target_ymd:
            done = True
except Exception as exc:
    print(f"[ETF-Backfill] IB fetch for {sym} failed ({exc}); trying Alpaca fallback...", flush=True)
finally:
    hist.close()

if not done and alpaca_data.enabled():
    raw = alpaca_data._bars(sym, "1Day", "20160101", target_ymd)
    bars_a = alpaca_data._after_gap(
        sorted(
            {
                b.date: b
                for b in (
                    Bar(
                        alpaca_data._et(x["t"]).strftime("%Y%m%d"),
                        float(x["o"]),
                        float(x["h"]),
                        float(x["l"]),
                        float(x["c"]),
                        float(x["v"]) * alpaca_data.VOLUME_FACTOR,
                    )
                    for x in raw
                )
            }.values(),
            key=lambda b: b.date,
        )
    )
    if bars_a:
        write_csv(alp_dir / f"{sym}_1d.csv", bars_a)
"""
    env = _env()
    env["CBQ_DATA_DIR"] = str(cbq_data_dir)
    proc = subprocess.run(
        [str(CBQ_PYTHON), "-c", code, sym, target_ymd, str(cbq_data_dir)],
        cwd=str(CBQ_ROOT),
        env=env,
        check=False,
        timeout=180,
    )
    if proc.returncode != 0:
        print(f"[ETF-Backfill] Subprocess for {sym} exited with rc={proc.returncode}", file=sys.stderr, flush=True)


def backfill_wide_etf_columns(
    cache_dir: Path,
    cbq_data_dir: Path,
    symbols: Sequence[str] = LEVERAGED_ETFS,
) -> dict[str, str]:
    """Ensure `symbols` exist in `wide_{open,high,low,close,vol}.parquet` aligned to `wide_close` latest date,
    while keeping `wide_{spx,ndx,univ}_mask[sym] == False` across all dates so ETFs never leak into stock selection.
    """
    cdir = Path(cache_dir).expanduser()
    ddir = Path(cbq_data_dir).expanduser()
    wc_path = cdir / "wide_close.parquet"
    if not wc_path.is_file():
        raise FileNotFoundError(f"Missing wide_close.parquet in {cdir}")

    w_close = pd.read_parquet(wc_path)
    calendar = pd.DatetimeIndex(pd.to_datetime(w_close.index))
    target_ymd = calendar[-1].strftime("%Y%m%d")

    field_to_wide_name = {
        "open": "wide_open.parquet",
        "high": "wide_high.parquet",
        "low": "wide_low.parquet",
        "close": "wide_close.parquet",
        "volume": "wide_vol.parquet",
    }
    wide_mats: dict[str, pd.DataFrame] = {}
    for csv_col, fname in field_to_wide_name.items():
        fp = cdir / fname
        if fp.is_file():
            df_m = pd.read_parquet(fp)
            df_m.index = pd.DatetimeIndex(pd.to_datetime(df_m.index))
            wide_mats[csv_col] = df_m.reindex(calendar)

    status: dict[str, str] = {}
    for raw_sym in symbols:
        sym = str(raw_sym).strip().upper()
        if not sym:
            continue
        df_etf, max_ymd = _best_etf_daily_df(sym, ddir)
        # Also fetch 20Y if existing local CSV starts after 2016 while wide_close starts in 2014 or lags target_ymd
        needs_refresh = df_etf is None or max_ymd < target_ymd
        if needs_refresh:
            _refresh_etf_daily_csv(sym, target_ymd, ddir)
            df_etf, max_ymd = _best_etf_daily_df(sym, ddir)

        if df_etf is None or df_etf.empty:
            for df_m in wide_mats.values():
                if sym not in df_m.columns:
                    df_m[sym] = float("nan")
            status[sym] = "missing"
            continue

        indexed = df_etf.set_index("date").reindex(calendar)
        for csv_col, df_m in wide_mats.items():
            df_m[sym] = indexed[csv_col].astype("float64")

        valid_idx = wide_mats["close"][sym].dropna().index
        status[sym] = valid_idx[-1].strftime("%Y-%m-%d") if len(valid_idx) > 0 else "missing"

    for csv_col, df_m in wide_mats.items():
        _atomic_to_parquet(df_m, cdir / field_to_wide_name[csv_col], index=True)

    all_cols = list(wide_mats["close"].columns)
    for mask_fname in ("wide_spx_mask.parquet", "wide_ndx_mask.parquet", "wide_univ_mask.parquet"):
        mfp = cdir / mask_fname
        if mfp.is_file():
            mdf = pd.read_parquet(mfp)
            mdf.index = pd.DatetimeIndex(pd.to_datetime(mdf.index))
            mdf = mdf.reindex(calendar)
        else:
            mdf = pd.DataFrame(False, index=calendar, columns=all_cols)
        for col in all_cols:
            if col not in mdf.columns:
                mdf[col] = False
        for etf_sym in set(MACRO_ETFS) | {str(s).strip().upper() for s in symbols if str(s).strip()}:
            if etf_sym in mdf.columns:
                mdf[etf_sym] = False
        mdf = mdf.fillna(False).astype(bool)
        _atomic_to_parquet(mdf, mfp, index=True)

    return status


def _atomic_write_bytes(data: bytes, path: Path) -> None:
    target = path.resolve() if path.is_symlink() else path
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _refresh_cboe_csvs(
    raw_dir: Path,
    *,
    timeout_sec: float = 15.0,
    fetch_remote: bool = True,
    seed_dir: Path | None = None,
) -> dict[str, str]:
    """Incrementally refresh the 5 official CBOE historical IV CSVs with fault isolation.

    Network failures only emit a warning and preserve existing local CSVs so daily refresh is never blocked.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    fallback_seed = seed_dir or Path("~/.qlib/us_opt_roadmap/stage3/raw_cboe").expanduser()
    status: dict[str, str] = {}
    for name, url in CBOE_IV_URLS.items():
        dst = raw_dir / f"{name}_History.csv"
        if not dst.is_file() and fallback_seed.is_dir():
            cand = fallback_seed / f"{name}_History.csv"
            if cand.is_file() and cand.stat().st_size > 100:
                _atomic_write_bytes(cand.read_bytes(), dst)

        if not fetch_remote:
            status[name] = "local" if dst.is_file() else "missing"
            continue

        try:
            req = Request(url, headers={"User-Agent": "cb-quant/us-apex-daily-refresh"})
            with urlopen(req, timeout=timeout_sec) as resp:  # noqa: S310
                body = resp.read()
            lines = body.decode("utf-8", errors="ignore").splitlines()
            if len(lines) < 50 or "DATE" not in lines[0].upper():
                raise ValueError(f"unexpected CSV payload ({len(lines)} lines)")
            _atomic_write_bytes(body, dst)
            status[name] = "fetched"
        except Exception as exc:
            print(f"[WARN] CBOE {name} refresh failed ({exc}); keeping local cache", file=sys.stderr, flush=True)
            status[name] = "cached" if dst.is_file() else "missing"
    return status


def _load_cboe_series(csv_path: Path, name: str) -> pd.Series:
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip().upper() for c in df.columns]
    dt = pd.to_datetime(df["DATE"], format="mixed")
    val_col = "CLOSE" if "CLOSE" in df.columns else df.columns[-1]
    ser = pd.Series(pd.to_numeric(df[val_col], errors="coerce").to_numpy(), index=dt, name=name.lower())
    ser = ser[~ser.index.duplicated(keep="last")].sort_index()
    return ser.where(ser > 0.0, np.nan)


def _build_opt_iv_features_for_refresh(
    wide_close: pd.DataFrame,
    cboe_dir: Path,
    *,
    min_stock_date: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, str | None]]:
    """Build strictly D-1 lagged CBOE macro IV table, orthogonal stock IV betas, and raw per-series last dates.

    Matches `stage3/scripts/03_build_opt_iv.py` and `us_data_hub.v1.pit_orthogonal.rolling_bivariate_beta_x2`
    identically (`max_diff == 0.0`) with zero lookahead.
    """
    if str(QLIB_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(QLIB_REPO_ROOT))
    from us_data_hub.v1.pit_orthogonal import rolling_bivariate_beta_x2

    wc = wide_close.copy()
    wc.index = pd.DatetimeIndex(pd.to_datetime(wc.index))
    wc = wc.sort_index()
    cal = wc.index

    raw_series: dict[str, pd.Series] = {}
    raw_last_dates: dict[str, str | None] = {}
    for name in ("VIX", "VIX3M", "VVIX", "SKEW", "VIX9D"):
        csv_p = cboe_dir / f"{name}_History.csv"
        if not csv_p.is_file():
            raise FileNotFoundError(f"Missing CBOE CSV: {csv_p}")
        ser = _load_cboe_series(csv_p, name)
        valid_ser = ser.dropna()
        raw_last_dates[name] = valid_ser.index.max().strftime("%Y-%m-%d") if not valid_ser.empty else None
        raw_series[name.lower()] = ser.reindex(cal).ffill(limit=5)

    spy_ret = wc["SPY"].pct_change(fill_method=None)
    spy_rv20 = spy_ret.rolling(20, min_periods=15).std() * np.sqrt(252.0) * 100.0

    vix = raw_series["vix"]
    vix3m = raw_series["vix3m"]
    vix9d = raw_series["vix9d"]
    vvix = raw_series["vvix"]
    skew = raw_series["skew"]

    raw_mkt = pd.DataFrame(index=cal)
    raw_mkt["vix"] = vix
    raw_mkt["vix3m"] = vix3m
    raw_mkt["vix9d"] = vix9d
    raw_mkt["vvix"] = vvix
    raw_mkt["skew"] = skew
    raw_mkt["vix_term_ratio"] = vix / vix3m
    raw_mkt["vix_short_slope"] = vix9d / vix
    raw_mkt["spy_rv20"] = spy_rv20
    raw_mkt["vrp"] = vix - spy_rv20
    raw_mkt["vrp_log_ratio"] = np.log(vix / np.maximum(spy_rv20, 1.0))

    raw_mkt["dvix"] = vix.diff(1)
    raw_mkt["dvix_log"] = np.log(vix / vix.shift(1))
    raw_mkt["dvrp"] = raw_mkt["vrp"].diff(1)
    raw_mkt["dterm"] = raw_mkt["vix_term_ratio"].diff(1)
    raw_mkt["dskew"] = skew.diff(1)

    for col in ("vix", "vix_term_ratio", "vvix", "skew", "vrp"):
        mu60 = raw_mkt[col].rolling(60, min_periods=30).mean()
        sd60 = raw_mkt[col].rolling(60, min_periods=30).std()
        raw_mkt[f"{col}_z60"] = (raw_mkt[col] - mu60) / (sd60 + 1e-6)

    # STRICT D-1 LAG on ALL CBOE macro IV columns (CBOE settles 16:15 ET > equity 16:00 ET close)
    mkt_d1 = raw_mkt.shift(1).add_prefix("opt_")

    # Compute stock-level 60d FWL orthogonal betas over the minimal trailing slice needed
    if min_stock_date is not None:
        pos0 = int(cal.searchsorted(pd.Timestamp(min_stock_date)))
        start_pos = max(0, pos0 - 100)
    else:
        start_pos = 0
    cal_sl = cal[start_pos:]
    stock_cols = [c for c in wc.columns if c not in OPT_IV_EXCLUDED_ETFS]
    ret_s = wc.iloc[start_pos:][stock_cols].pct_change(fill_method=None)
    spy_sl = spy_ret.iloc[start_pos:]
    rm_sl = raw_mkt.iloc[start_pos:]
    mkt_sl = mkt_d1.iloc[start_pos:]

    beta_dvix_raw = rolling_bivariate_beta_x2(ret_s, spy_sl, rm_sl["dvix_log"], win=60, min_periods=40)
    beta_vrp_raw = rolling_bivariate_beta_x2(ret_s, spy_sl, rm_sl["dvrp"] / 100.0, win=60, min_periods=40)
    beta_term_raw = rolling_bivariate_beta_x2(ret_s, spy_sl, rm_sl["dterm"], win=60, min_periods=40)
    beta_skew_raw = rolling_bivariate_beta_x2(ret_s, spy_sl, rm_sl["dskew"] / 100.0, win=60, min_periods=40)

    # STRICT D-1 SHIFT on all stock-level IV features
    opt_beta_dvix_60 = beta_dvix_raw.shift(1).clip(-2.0, 2.0).astype(np.float32)
    opt_beta_vrp_60 = beta_vrp_raw.shift(1).clip(-5.0, 5.0).astype(np.float32)
    opt_beta_term_60 = beta_term_raw.shift(1).clip(-2.0, 2.0).astype(np.float32)
    opt_beta_skew_60 = beta_skew_raw.shift(1).clip(-5.0, 5.0).astype(np.float32)

    stock_rv20_raw = ret_s.rolling(20, min_periods=15).std() * np.sqrt(252.0) * 100.0
    rv_to_vix_raw = np.log(
        np.maximum(stock_rv20_raw, 1.0) / np.maximum(rm_sl["vix"].to_numpy()[:, None], 1.0)
    )
    opt_rv20_to_vix = (
        pd.DataFrame(rv_to_vix_raw, index=cal_sl, columns=stock_cols)
        .shift(1)
        .clip(-3.0, 3.0)
        .astype(np.float32)
    )

    vrp_z60_d1 = mkt_sl["opt_vrp_z60"].to_numpy()[:, None]
    term_inv_d1 = (mkt_sl["opt_vix_term_ratio"] - 1.0).to_numpy()[:, None]
    opt_beta_dvix_x_vrp = (opt_beta_dvix_60 * vrp_z60_d1).clip(-5.0, 5.0).astype(np.float32)
    opt_beta_dvix_x_term = (opt_beta_dvix_60 * term_inv_d1).clip(-2.0, 2.0).astype(np.float32)

    wide_feats: dict[str, pd.DataFrame] = {
        "opt_beta_dvix_60": opt_beta_dvix_60.reindex(cal_sl),
        "opt_beta_vrp_60": opt_beta_vrp_60.reindex(cal_sl),
        "opt_beta_term_60": opt_beta_term_60.reindex(cal_sl),
        "opt_beta_skew_60": opt_beta_skew_60.reindex(cal_sl),
        "opt_rv20_to_vix": opt_rv20_to_vix.reindex(cal_sl),
        "opt_beta_dvix_x_vrp": opt_beta_dvix_x_vrp.reindex(cal_sl),
        "opt_beta_dvix_x_term": opt_beta_dvix_x_term.reindex(cal_sl),
    }
    return mkt_d1, wide_feats, raw_last_dates


def _incremental_infer_opt_iv(
    *,
    cache_dir: Path | None = None,
    models_dir: Path | None = None,
    panel: pd.DataFrame | None = None,
    mkt_raw: pd.DataFrame | None = None,
    fetch_remote_cboe: bool = True,
    cboe_timeout_sec: float = 15.0,
    min_latest_coverage: float = OPT_IV_MIN_LATEST_COVERAGE,
) -> dict[str, Any] | None:
    """Optional, fault-isolated incremental forward inference for Stage-3 `3_G3_Opt_IV`.

    Updates `market_opt_iv_d1.parquet` and `pred_opt_iv.parquet` atomically through `us_apex_panel.parquet`'s
    latest signal date whenever `opt_iv_*` checkpoints are installed in `models_dir`.
    Fails closed (never writes degraded predictions) on missing features, stale CBOE series (< D-1),
    or low latest-day Opt-IV coverage, while recording `opt_iv_refresh_status.json` for observability.
    """
    cdir = Path(cache_dir or CACHE_DIR).expanduser()
    mdir = Path(models_dir or MODELS_DIR).expanduser()
    if not _has_opt_iv_models(mdir):
        return None

    import lightgbm as lgb
    import torch
    import torch.nn as nn
    from catboost import CatBoostRegressor

    t0 = time.time()

    def _fail(reason: str, **extra: Any) -> dict[str, Any]:
        payload: dict[str, Any] = {"ok": False, "reason": reason, **extra}
        print(f"[WARN] Opt-IV incremental inference aborted ({reason}): {extra}", file=sys.stderr, flush=True)
        _write_opt_iv_status(cdir, payload)
        return payload

    cboe_dir = cdir / "raw_cboe"
    cboe_status = _refresh_cboe_csvs(
        cboe_dir,
        timeout_sec=cboe_timeout_sec,
        fetch_remote=fetch_remote_cboe,
    )
    if any(v == "missing" for v in cboe_status.values()):
        missing = [k for k, v in cboe_status.items() if v == "missing"]
        return _fail(f"missing_cboe:{','.join(missing)}", cboe_status=cboe_status)

    meta = json.loads((mdir / "opt_iv_meta.json").read_text(encoding="utf-8"))
    mg_ckpt = torch.load(mdir / "opt_iv_master_gate_5s.pt", map_location="cpu", weights_only=False)

    tree_spec: list[tuple[str, int]] = [(str(f), int(s)) for f, s in meta["tree_spec"]]
    mg_spec: list[tuple[str, int]] = [(str(f), int(s)) for f, s in mg_ckpt["mono_spec"]]
    mkt_cols: list[str] = [str(c) for c in mg_ckpt["mkt_cols"]]
    train_start_date = str(mg_ckpt.get("train_start_date") or "2015-06-01")
    tree_fold_start = pd.Timestamp(str(meta["fold_start"]))
    mg_fold_start = pd.Timestamp(str(mg_ckpt.get("fold_start") or meta["fold_start"]))
    min_date = min(tree_fold_start, mg_fold_start)

    panel_df = panel if panel is not None else pd.read_parquet(cdir / "us_apex_panel.parquet")
    if not pd.api.types.is_datetime64_any_dtype(panel_df["date"]):
        panel_df = panel_df.copy()
        panel_df["date"] = pd.to_datetime(panel_df["date"])

    sub = panel_df.loc[panel_df["date"] >= min_date].sort_values(["date", "symbol"]).reset_index(drop=True)
    if sub.empty:
        return _fail("empty_sub_panel", min_date=str(min_date.date()), cboe_status=cboe_status)

    # Fail-closed check: all required non-opt_ panel features MUST exist (never silently fill 0!)
    tree_feats = [f for f, _ in tree_spec]
    mg_feats = [f for f, _ in mg_spec]
    all_feats = sorted(set(tree_feats) | set(mg_feats))
    opt_stock_set = set(OPT_IV_STOCK_COLS)
    missing_panel_feats = [c for c in all_feats if c not in opt_stock_set and c not in sub.columns]
    if missing_panel_feats:
        return _fail(
            f"missing_panel_features:{','.join(missing_panel_feats)}",
            missing_features=missing_panel_feats,
            cboe_status=cboe_status,
        )

    wc = pd.read_parquet(cdir / "wide_close.parquet")
    mkt_d1, wide_feats, raw_last_dates = _build_opt_iv_features_for_refresh(wc, cboe_dir, min_stock_date=min_date)
    cal = mkt_d1.index
    if len(cal) < 2:
        return _fail("wide_close_too_short", cboe_status=cboe_status)

    # Strict D-1 freshness check for EVERY ONE of the 5 CBOE series (no silent 1-5d ffill masking staleness!)
    latest_panel_ts = pd.Timestamp(sub["date"].max())
    prev_cal_dates = cal[cal < latest_panel_ts]
    if len(prev_cal_dates) == 0:
        return _fail("no_prior_calendar_day", latest_panel_date=str(latest_panel_ts.date()), cboe_status=cboe_status)
    required_d1_str = prev_cal_dates[-1].strftime("%Y-%m-%d")
    stale_series = [
        name
        for name, last_d in raw_last_dates.items()
        if last_d is None or last_d < required_d1_str
    ]
    if stale_series:
        return _fail(
            f"stale_cboe_series:{','.join(stale_series)}",
            required_d1=required_d1_str,
            cboe_last_dates=raw_last_dates,
            cboe_status=cboe_status,
        )

    # Verify latest-day D-1 macro IV columns are all finite (no NaN)
    if latest_panel_ts not in mkt_d1.index:
        return _fail(
            "wide_close_lags_panel",
            wide_close_latest=cal[-1].strftime("%Y-%m-%d"),
            panel_latest=latest_panel_ts.strftime("%Y-%m-%d"),
            cboe_status=cboe_status,
        )
    latest_iv_row = mkt_d1.loc[latest_panel_ts, list(OPT_IV_MKT_COLS)]
    bad_iv_cols = [c for c in OPT_IV_MKT_COLS if pd.isna(latest_iv_row[c]) or not np.isfinite(float(latest_iv_row[c]))]
    if bad_iv_cols:
        return _fail(
            f"nonfinite_latest_opt_iv_mkt:{','.join(bad_iv_cols)}",
            cboe_last_dates=raw_last_dates,
            cboe_status=cboe_status,
        )

    mkt_base = mkt_raw.copy() if mkt_raw is not None else pd.read_parquet(cdir / "market_state.parquet")
    mkt_base.index = pd.DatetimeIndex(pd.to_datetime(mkt_base.index))

    # Vectorized attachment of the 6 strictly D-1 orthogonal stock Opt-IV features
    ref_w = wide_feats[OPT_IV_STOCK_COLS[0]]
    w_d_idx = {d: i for i, d in enumerate(ref_w.index)}
    w_s_idx = {s: j for j, s in enumerate(ref_w.columns)}
    r_di = np.array([w_d_idx.get(d, -1) for d in sub["date"]], dtype=np.int32)
    r_si = np.array([w_s_idx.get(s, -1) for s in sub["symbol"]], dtype=np.int32)
    valid_lookup = (r_di >= 0) & (r_si >= 0)
    for col in OPT_IV_STOCK_COLS:
        mat = wide_feats[col].to_numpy(dtype=np.float32)
        vals = np.full(len(sub), np.nan, dtype=np.float32)
        vals[valid_lookup] = mat[r_di[valid_lookup], r_si[valid_lookup]]
        sub[col] = vals

    # Fail-closed check: latest-day stock Opt-IV feature coverage MUST meet threshold
    latest_sub = sub[sub["date"] == latest_panel_ts]
    cov_by_col = {col: float(latest_sub[col].notna().mean()) for col in OPT_IV_STOCK_COLS}
    min_cov = min(cov_by_col.values()) if cov_by_col else 0.0
    if min_cov < float(min_latest_coverage):
        return _fail(
            "low_latest_opt_iv_coverage",
            min_coverage=round(min_cov, 4),
            threshold=float(min_latest_coverage),
            coverage_by_col={k: round(v, 4) for k, v in cov_by_col.items()},
            cboe_status=cboe_status,
        )

    # Cross-sectional per-date rank normalization matching stage3_train_ablation_colab.py identically
    rk_df = pd.DataFrame(index=sub.index)
    for col in all_feats:
        rk = sub.groupby("date")[col].rank(pct=True)
        rk_df[col] = (rk * 2.0 - 1.0).fillna(0.0).astype(np.float32)

    X_tree = rk_df[tree_feats].to_numpy(dtype=np.float32)
    booster = lgb.Booster(model_file=str(mdir / "opt_iv_lgb.txt"))
    pred_lgb = np.asarray(booster.predict(X_tree), dtype=np.float32)

    cat_model = CatBoostRegressor()
    cat_model.load_model(str(mdir / "opt_iv_cat.cbm"))
    pred_cat = np.asarray(cat_model.predict(X_tree), dtype=np.float32)

    # 5-seed MASTER-FactorGate inference with full-history causal expanding(20) market Z-score
    class _OptIvMasterGateNet(nn.Module):
        def __init__(self, d_feat: int, d_mkt: int, d_model: int = 32, nhead: int = 4, dropout: float = 0.2) -> None:
            super().__init__()
            self.mkt_gate = nn.Sequential(
                nn.Linear(d_mkt, 32),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(32, d_feat),
            )
            self.in_proj = nn.Linear(d_feat, d_model)
            self.inter_attn = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.res_head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, 1),
            )

        def forward(self, x_b: torch.Tensor, mkt_b: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
            w = torch.softmax(self.mkt_gate(mkt_b), dim=-1)
            base_score = (x_b * w.unsqueeze(1)).sum(dim=-1)
            h = self.in_proj(x_b)
            h_cross = self.inter_attn(h, src_key_padding_mask=pad_mask)
            res = 0.25 * torch.tanh(self.res_head(h_cross).squeeze(-1))
            return base_score + res

    all_panel_dates = pd.DatetimeIndex(
        np.sort(panel_df.loc[panel_df["date"] >= pd.Timestamp(train_start_date), "date"].unique())
    )
    mkt_join = mkt_base.reindex(all_panel_dates).ffill().fillna(0.0)
    # No unbounded ffill on iv_aligned: mkt_d1 is already calendar-aligned with strict D-1 freshness verified above
    iv_aligned = mkt_d1.reindex(all_panel_dates)
    for col in OPT_IV_MKT_COLS:
        if col in iv_aligned.columns:
            mkt_join[col] = iv_aligned[col]
    missing_mkt_cols = [c for c in mkt_cols if c not in mkt_join.columns]
    if missing_mkt_cols:
        return _fail(f"missing_mkt_cols:{','.join(missing_mkt_cols)}", cboe_status=cboe_status)
    m_df = mkt_join[mkt_cols]
    mkt_z_full = (
        (m_df - m_df.expanding(20).mean())
        / (m_df.expanding(20).std().replace(0, 1.0) + 1e-6)
    ).clip(-3.0, 3.0).fillna(0.0)

    sub_dates = pd.DatetimeIndex(np.sort(sub["date"].unique()))
    sub_syms = sorted(sub["symbol"].unique())
    T_sub, N_sub = len(sub_dates), len(sub_syms)
    d_map = {d: i for i, d in enumerate(sub_dates)}
    s_map = {s: j for j, s in enumerate(sub_syms)}
    ti = np.array([d_map[d] for d in sub["date"]], dtype=np.int32)
    si = np.array([s_map[s] for s in sub["symbol"]], dtype=np.int32)

    X_mg_grid = np.zeros((T_sub, N_sub, len(mg_spec)), dtype=np.float32)
    Active_grid = np.zeros((T_sub, N_sub), dtype=bool)
    X_mg_mat = np.column_stack([rk_df[f].to_numpy(dtype=np.float32) * float(sgn) for f, sgn in mg_spec])
    X_mg_grid[ti, si, :] = X_mg_mat
    Active_grid[ti, si] = True

    M_sub = mkt_z_full.reindex(sub_dates).fillna(0.0).to_numpy(dtype=np.float32)
    X_t = torch.from_numpy(X_mg_grid)
    M_t = torch.from_numpy(M_sub)
    Pad_t = torch.from_numpy(~Active_grid)

    state_dicts = list(mg_ckpt["state_dicts"])
    p_mg_grid = np.zeros((T_sub, N_sub), dtype=np.float64)
    model = _OptIvMasterGateNet(d_feat=len(mg_spec), d_mkt=len(mkt_cols))
    for sd in state_dicts:
        model.load_state_dict(sd)
        model.eval()
        with torch.inference_mode():
            p_mg_grid += model(X_t, M_t, Pad_t).numpy() / len(state_dicts)
    pred_mg5 = p_mg_grid[ti, si].astype(np.float32)

    if not (np.isfinite(pred_lgb).all() and np.isfinite(pred_cat).all() and np.isfinite(pred_mg5).all()):
        return _fail("nonfinite_opt_iv_predictions", cboe_status=cboe_status)

    new_df = pd.DataFrame(
        {
            "date": sub["date"],
            "symbol": sub["symbol"].astype(str),
            "pred_opt_iv_lgb": pred_lgb,
            "pred_opt_iv_cat": pred_cat,
            "pred_opt_iv_mg5": pred_mg5,
        }
    )

    out_path = cdir / "pred_opt_iv.parquet"
    if out_path.is_file():
        old_df = pd.read_parquet(out_path)
        merged = _merge_predictions(old_df, new_df, keep_cols=list(OPT_IV_PRED_COLS))
    else:
        merged = new_df[list(OPT_IV_PRED_COLS)].sort_values(["date", "symbol"]).reset_index(drop=True)

    # Atomic publish ONLY after all computations & checks pass (keeps market_opt_iv_d1 & pred_opt_iv synchronized)
    _atomic_to_parquet(mkt_d1, cdir / "market_opt_iv_d1.parquet", index=True)
    _atomic_to_parquet(merged, out_path, index=False)

    latest_str = pd.to_datetime(merged["date"]).max().strftime("%Y-%m-%d")
    summary = {
        "ok": True,
        "stale": False,
        "latest_date": latest_str,
        "rows_updated": int(len(new_df)),
        "total_rows": int(len(merged)),
        "cboe_status": cboe_status,
        "cboe_last_dates": raw_last_dates,
        "min_latest_coverage": round(min_cov, 4),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    _write_opt_iv_status(cdir, summary)
    return summary


def _run_opt_iv_infer_safe(
    *,
    panel: pd.DataFrame | None = None,
    mkt_raw: pd.DataFrame | None = None,
    cache_dir: Path | None = None,
    models_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Fault-isolated wrapper for `_incremental_infer_opt_iv` used by both incremental and retrain paths."""
    cdir = Path(cache_dir or CACHE_DIR).expanduser()
    try:
        opt_res = _incremental_infer_opt_iv(
            panel=panel,
            mkt_raw=mkt_raw,
            cache_dir=cache_dir,
            models_dir=models_dir,
        )
        if opt_res and opt_res.get("ok"):
            print(
                f"[Refresh] Opt-IV incremental inference updated pred_opt_iv.parquet through "
                f"{opt_res['latest_date']} ({opt_res['rows_updated']} rows in {opt_res['elapsed_sec']}s, "
                f"cboe={opt_res.get('cboe_status')})",
                flush=True,
            )
        return opt_res
    except Exception as exc:
        print(f"[WARN] Opt-IV incremental inference failed (non-blocking): {exc}", file=sys.stderr, flush=True)
        try:
            _write_opt_iv_status(cdir, {"ok": False, "reason": f"exception:{str(exc)[:200]}"})
        except OSError as status_exc:
            print(f"[WARN] Failed to write opt-iv status file: {status_exc}", file=sys.stderr, flush=True)
        return {"ok": False, "reason": f"exception:{exc}"}


def _incremental_infer() -> None:
    import torch

    t0 = time.time()
    m04 = _load_module("apex_04", US_APEX_DIR / "04_train_monotone_qlib.py")
    m05 = _load_module("apex_05", US_APEX_DIR / "05_train_master_gate_gpu.py")

    meta = json.loads((MODELS_DIR / "trees_meta.json").read_text(encoding="utf-8"))
    fold_start = str(meta["fold_start"])

    panel = pd.read_parquet(CACHE_DIR / "us_apex_panel.parquet")
    panel["date"] = pd.to_datetime(panel["date"])
    sub_panel = panel[panel["date"] >= pd.Timestamp(fold_start)].copy()
    if "raw_vol_20d" not in sub_panel.columns:
        sub_panel["raw_vol_20d"] = sub_panel["vol_20d"]
    if "raw_log_dv_20d" not in sub_panel.columns:
        sub_panel["raw_log_dv_20d"] = sub_panel["log_dv_20d"]

    new_trees = m04.predict_trees_from_models(sub_panel, models_dir=MODELS_DIR)
    old_trees = pd.read_parquet(CACHE_DIR / "pred_monotone_trees.parquet")
    merged_trees = _merge_predictions(
        old_trees,
        new_trees,
        keep_cols=[
            "date", "symbol", "fwd_open_40", "fwd_open_1",
            "raw_vol_20d", "raw_log_dv_20d",
            "pred_lgb_mono", "pred_cat_mono", "pred_nofb_mono", "pred_no5m_mono",
        ],
        preserve_nonnull_cols=("pred_nofb_mono", "pred_no5m_mono"),
    )
    _atomic_to_parquet(merged_trees, CACHE_DIR / "pred_monotone_trees.parquet")

    mg_ckpt = torch.load(MODELS_DIR / "master_gate.pt", map_location="cpu", weights_only=False)
    mg_fold_start = str(mg_ckpt.get("fold_start") or fold_start)
    mkt_raw = pd.read_parquet(CACHE_DIR / "market_state.parquet")
    new_mg = m05.predict_master_from_model(panel, mkt_raw, models_dir=MODELS_DIR, min_date=mg_fold_start)
    old_mg = pd.read_parquet(CACHE_DIR / "pred_master_gate.parquet")
    merged_mg = _merge_predictions(
        old_mg,
        new_mg,
        keep_cols=["date", "symbol", "fwd_open_40", "pred_master_gate"],
    )
    _atomic_to_parquet(merged_mg, CACHE_DIR / "pred_master_gate.parquet")
    mx = pd.to_datetime(merged_trees["date"]).max().strftime("%Y-%m-%d")
    print(f"[Refresh] Incremental inference updated cache through {mx} in {time.time() - t0:.1f}s", flush=True)

    _run_opt_iv_infer_safe(panel=panel, mkt_raw=mkt_raw)


def _acquire_lock_with_wait(lock_fh, *, timeout_sec: int = LOCK_WAIT_TIMEOUT_SEC) -> bool:
    """尝试获取排他文件锁；遇锁竞争时轮询等待最多 timeout_sec 秒。返回是否经历过等待。"""
    waited = False
    deadline = time.monotonic() + max(0, int(timeout_sec))
    while True:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return waited
        except BlockingIOError:
            if time.monotonic() >= deadline:
                raise SystemExit(
                    f"[Refresh] Another daily_refresh process holds lock >{timeout_sec}s: {LOCK_FILE}"
                )
            if not waited:
                print(
                    f"[Refresh] Lock busy ({LOCK_FILE}), waiting up to {timeout_sec}s for peer refresh...",
                    flush=True,
                )
            waited = True
            time.sleep(1.0)


def _read_lock_meta(lock_fh) -> dict[str, Any] | None:
    try:
        lock_fh.seek(0)
        raw = lock_fh.read().strip()
        if not raw or not raw.startswith("{"):
            return None
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _write_lock_meta(lock_fh, payload: dict[str, Any]) -> None:
    try:
        lock_fh.seek(0)
        lock_fh.truncate()
        lock_fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
        lock_fh.flush()
    except OSError:
        pass


def _should_defer_after_peer_failure(
    prev_meta: dict[str, Any] | None,
    *,
    expected_date: str,
    now_ts: float | None = None,
    cooldown_sec: int = PEER_TRANSIENT_FAILURE_COOLDOWN_SEC,
) -> tuple[bool, str]:
    """若刚释放锁的上游同目标刷新因 IB 瞬态故障（326/断连/SPY未定稿）在极短时间内失败，下游不立即抢跑重刷，交给定时退避机制重试。"""
    if not prev_meta or cooldown_sec <= 0:
        return False, ""
    if prev_meta.get("state") != "error" or not prev_meta.get("transient_ib_error"):
        return False, ""
    if str(prev_meta.get("expected_date") or "") != expected_date:
        return False, ""
    try:
        fail_ts = float(prev_meta.get("ts") or 0.0)
    except (TypeError, ValueError):
        return False, ""
    cur_ts = time.time() if now_ts is None else float(now_ts)
    age = cur_ts - fail_ts
    if 0.0 <= age <= float(cooldown_sec):
        reason = str(prev_meta.get("reason") or "transient IB error")
        return True, f"peer pid={prev_meta.get('pid')} failed {age:.1f}s ago ({reason})"
    return False, ""


def main() -> None:
    parser = argparse.ArgumentParser(description="US Apex Daily Incremental Refresh & Inference")
    parser.add_argument("--retrain", action="store_true", help="Force full 18-fold walk-forward retrain")
    parser.add_argument("--skip-news-fetch", action="store_true", help="Skip Alpaca Benzinga news fetch")
    parser.add_argument("--skip-daily-fetch", action="store_true", help="Skip IB daily bar stitching and 14D sync")
    parser.add_argument("--news-months", type=int, default=2, help="How many recent months to sync news")
    parser.add_argument("--expected-date", default=None, help="期望达到的最新信号日 YYYY-MM-DD（默认美东最近已收盘交易日）")
    parser.add_argument("--allow-stale", action="store_true", help="允许信号日滞后于目标交易日仍返回退出码 0（仅离线调试用）")
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    lock_fd = os.open(str(LOCK_FILE), os.O_CREAT | os.O_RDWR, 0o644)
    lock_fh = os.fdopen(lock_fd, "r+", encoding="utf-8")
    try:
        waited_for_lock = _acquire_lock_with_wait(lock_fh)
        prev_meta = _read_lock_meta(lock_fh) if waited_for_lock else None

        t_all = time.time()
        exp_target = _expected_closed_trading_day(args.expected_date)
        peer_errored = isinstance(prev_meta, dict) and prev_meta.get("state") == "error"
        if waited_for_lock and not args.retrain and not peer_errored and _cache_ready_for(exp_target):
            reusable = True
            if not args.allow_stale:
                try:
                    _verify_signal_freshness(expected_date=exp_target)
                except StaleSignalError:
                    reusable = False
            if reusable:
                cur_latest = _latest_cache_signal_date()
                print(
                    f"[DONE] US Apex daily_refresh reused fresh cache after waiting for lock "
                    f"(latest_signal_date={cur_latest}, expected={exp_target})",
                    flush=True,
                )
                return

        if waited_for_lock and not args.retrain and not args.allow_stale:
            should_defer, defer_why = _should_defer_after_peer_failure(
                prev_meta, expected_date=exp_target
            )
            if should_defer:
                print(
                    f"[ERROR] US Apex daily_refresh 检测到上游锁持有者刚发生 IB 瞬态失败（{defer_why}），"
                    "拒绝下游立即接盘盲刷，交由调度器退避重试",
                    file=sys.stderr,
                    flush=True,
                )
                raise SystemExit(2)

        _write_lock_meta(
            lock_fh,
            {
                "pid": os.getpid(),
                "state": "running",
                "expected_date": exp_target,
                "ts": time.time(),
            },
        )

        py = Path(sys.executable)

        try:
            if not args.skip_news_fetch:
                _sync_recent_news(args.news_months)

            if not args.skip_daily_fetch:
                _sync_recent_daily_bars(exp_target, allow_stale=bool(args.allow_stale))

            need_retrain = _models_need_retrain(args.retrain)
            _run_py(py, US_APEX_DIR / "01_build_universe_and_news_input.py")
            _run_py(py, US_APEX_DIR / "02_run_finbert_gpu.py", ["--incremental"])
            step03_args = [] if need_retrain else ["--skip-audit"]
            _run_py(py, US_APEX_DIR / "03_build_features_and_dump_qlib.py", step03_args)

            if need_retrain:
                print("[Refresh] Running full model training and saving weights...", flush=True)
                _run_py(py, US_APEX_DIR / "04_train_monotone_qlib.py")
                _run_py(py, US_APEX_DIR / "05_train_master_gate_gpu.py")
                _run_opt_iv_infer_safe()
            else:
                print("[Refresh] Using saved model weights for fast incremental inference...", flush=True)
                _incremental_infer()

            _run_py(
                py,
                US_APEX_DIR / "us_apex_recommend.py",
                ["--json-out", str(CACHE_DIR / "latest_recommendation.json")],
            )
            if not args.allow_stale:
                latest_d, exp_d = _verify_signal_freshness(expected_date=args.expected_date)
                _write_lock_meta(
                    lock_fh,
                    {
                        "pid": os.getpid(),
                        "state": "ok",
                        "expected_date": exp_target,
                        "latest_signal_date": latest_d,
                        "ts": time.time(),
                    },
                )
                print(
                    f"[DONE] US Apex daily_refresh finished in {time.time() - t_all:.1f}s "
                    f"(latest_signal_date={latest_d}, expected={exp_d})",
                    flush=True,
                )
            else:
                _write_lock_meta(
                    lock_fh,
                    {
                        "pid": os.getpid(),
                        "state": "ok",
                        "expected_date": exp_target,
                        "allow_stale": True,
                        "ts": time.time(),
                    },
                )
                print(f"[DONE] US Apex daily_refresh finished in {time.time() - t_all:.1f}s", flush=True)
            health_refresh_ok = True
        except StaleSignalError as exc:
            health_refresh_ok = False
            _write_lock_meta(
                lock_fh,
                {
                    "pid": os.getpid(),
                    "state": "error",
                    "transient_ib_error": bool(getattr(exc, "transient_ib", False)),
                    "expected_date": exp_target,
                    "reason": str(exc)[:300],
                    "ts": time.time(),
                },
            )
            raise SystemExit(2)
    finally:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        finally:
            lock_fh.close()
    if locals().get("health_refresh_ok") and os.environ.get("QLIB_SKIP_SIGNAL_HEALTH") != "1":
        try:
            from signal_health.runner import build_signal_health_report

            build_signal_health_report()
        except Exception as exc:
            print(f"[WARN] Signal health report refresh failed (non-blocking): {exc}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
