"""US Apex 每日盘后增量更新与前向推理流水线（必要时每半年自动或手动全量重训）。"""
from __future__ import annotations

import argparse
import fcntl
import importlib.util
import json
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import date, datetime, time as dtime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

US_APEX_DIR = Path(__file__).resolve().parent
CACHE_DIR = Path(os.environ.get("CBQ_US_APEX_CACHE_DIR", "~/.qlib/us_apex_cache")).expanduser()
MODELS_DIR = Path(os.environ.get("CBQ_US_APEX_MODELS_DIR", "~/.qlib/us_apex_models")).expanduser()
CBQ_ROOT = Path(os.environ.get("CBQ_ROOT", "/Users/lee/code/cb-quant")).expanduser()
CBQ_PYTHON = CBQ_ROOT / ".venv" / "bin" / "python"
RETRAIN_MAX_DAYS = 180
LOCK_FILE = CACHE_DIR / ".daily_refresh.lock"
LOCK_WAIT_TIMEOUT_SEC = 300
ET = ZoneInfo("America/New_York")
LEVERAGED_ETFS: tuple[str, ...] = ("UGL", "QLD", "SSO", "TQQQ", "UPRO", "TNA")
MACRO_ETFS: tuple[str, ...] = ("SPY", "QQQ", "SPMO", "BIL", "TLT", "GLD", "IWM", *LEVERAGED_ETFS)
DAILY_SYNC_CLIENT_ID_DEFAULT = 28


class StaleSignalError(RuntimeError):
    """盘后刷新完成后最新信号日仍滞后于目标已收盘交易日。"""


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
    expected_date: str | None = None,
    now_et: datetime | None = None,
) -> tuple[str, str]:
    """校验刷新后缓存最新信号日不滞后于目标已收盘交易日，滞后时抛出 StaleSignalError。"""
    exp_d = _expected_closed_trading_day(expected_date, now_et=now_et)
    latest_d = _latest_cache_signal_date(cache_dir)
    if latest_d is None or latest_d < exp_d:
        msg = (
            f"[ERROR] US Apex daily_refresh 信号滞后：latest_signal_date={latest_d or 'NONE'} "
            f"< expected_trading_day={exp_d}（上游 data/ib 日线尚未更新至目标已收盘交易日），拒绝静默成功"
        )
        print(msg, file=sys.stderr, flush=True)
        raise StaleSignalError(msg)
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


def _cache_ready_for(expected_date: str, cache_dir: Path | None = None) -> bool:
    """判断 us_apex_cache 核心产物是否均已覆盖到 >= expected_date。"""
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


def _sync_daily_bars_cbq_impl(
    expected_date: str,
    *,
    cbq_root: Path | None = None,
    history_factory=None,
) -> dict[str, int | str | bool]:
    """在 cb-quant 环境中执行：1) 10y->20y 本地零请求缝合；2) 对仍滞后的活跃标的用 IB 14D 增量补齐（SPY 探路先行）。"""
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
        if not path.is_file():
            return ""
        bars = ib_data.read_csv(path)
        return bars[-1].date[:8] if bars else ""

    # Step 1: 本地零请求缝合（10y -> 20y）
    for sym in active_syms:
        p20 = ib_dir / f"{sym}_1d_20y.csv"
        p10 = ib_dir / f"{sym}_1d_10y.csv"
        if p20.is_file() and p10.is_file():
            b20 = ib_data.read_csv(p20)
            if b20 and b20[-1].date[:8] < expected_ymd:
                b10 = ib_data.read_csv(p10)
                if b10 and b10[-1].date[:8] >= expected_ymd:
                    same = next((b for b in b10 if b.date == b20[-1].date), None)
                    if same is not None and abs(same.close - b20[-1].close) <= 1e-6 * max(1.0, b20[-1].close):
                        tail = [b for b in b10 if b.date > b20[-1].date]
                        if tail:
                            ib_data.write_csv(p20, b20 + tail)
                            stitched += 1

        if sym == "SPY":
            spy_targets = [p for p in (p20, p10) if p.is_file()]
            if not spy_targets or any(_last_ymd(p) < expected_ymd for p in spy_targets):
                stale_syms.append(sym)
        else:
            target = p20 if p20.is_file() else p10
            if _last_ymd(target) < expected_ymd:
                stale_syms.append(sym)

    summary: dict[str, int | str | bool] = {
        "expected_ymd": expected_ymd,
        "active_total": len(active_syms),
        "stitched_20y": stitched,
        "stale_before_ib": len(stale_syms),
        "ib_updated": 0,
        "ib_failed": 0,
        "deferred_by_spy": False,
    }
    if not stale_syms:
        return summary

    def _merge_or_refetch(hist, sym: str, path: Path, years: int, new_14d) -> None:
        cached = ib_data.read_csv(path) if path.is_file() else []
        bars = None
        if cached and new_14d:
            same = next((b for b in new_14d if b.date == cached[-1].date), None)
            if same is not None and abs(same.close - cached[-1].close) <= 1e-6 * max(1.0, cached[-1].close):
                bars = [b for b in cached if b.date < new_14d[0].date] + list(new_14d)
        if bars is None:
            bars = hist._fetch(sym, f"{years} Y")
        ib_data.write_csv(path, bars)

    client_id = int(os.environ.get("IB_QLIB_US_REFRESH_CLIENT_ID", str(DAILY_SYNC_CLIENT_ID_DEFAULT)))
    hist = history_factory() if history_factory is not None else ib_data.IBHistory(client_id=client_id, pause=0.15)
    try:
        # Step 2: SPY 探路先行；若 SPY 未就绪或连不上 Gateway，立即提前退出不盲刷其余标的
        if "SPY" in stale_syms:
            try:
                spy_new = hist._fetch("SPY", "14 D")
            except Exception as exc:
                print(f"[Refresh] SPY IB 14D fetch failed ({exc}), deferring full daily bar sync", flush=True)
                summary["deferred_by_spy"] = True
                return summary
            spy_max = max((b.date[:8] for b in spy_new), default="")
            if spy_max < expected_ymd:
                print(
                    f"[Refresh] SPY IB 14D latest={spy_max or 'NONE'} < expected={expected_ymd}, "
                    "deferring full daily bar sync to retry",
                    flush=True,
                )
                summary["deferred_by_spy"] = True
                return summary
            p20_spy = ib_dir / "SPY_1d_20y.csv"
            p10_spy = ib_dir / "SPY_1d_10y.csv"
            updated_spy = False
            for path_s, yrs in ((p20_spy, 20), (p10_spy, 10)):
                if path_s.is_file():
                    _merge_or_refetch(hist, "SPY", path_s, yrs, spy_new)
                    updated_spy = True
            if not updated_spy:
                _merge_or_refetch(hist, "SPY", p10_spy, 10, spy_new)
            summary["ib_updated"] = int(summary["ib_updated"]) + 1
            stale_syms = [s for s in stale_syms if s != "SPY"]

        # Step 3: 补齐其余滞后标的
        for sym in stale_syms:
            p20 = ib_dir / f"{sym}_1d_20y.csv"
            p10 = ib_dir / f"{sym}_1d_10y.csv"
            target_path, target_years = (p20, 20) if p20.is_file() else (p10, 10)
            try:
                new_14d = hist._fetch(sym, "14 D")
                _merge_or_refetch(hist, sym, target_path, target_years, new_14d)
                summary["ib_updated"] = int(summary["ib_updated"]) + 1
            except Exception as exc:
                summary["ib_failed"] = int(summary["ib_failed"]) + 1
                msg = str(exc)
                print(f"[Refresh] Daily bar sync skipped {sym}: {msg}", flush=True)
                if "连不上" in msg or getattr(exc, "code", None) in (502, 504, 1100):
                    print("[Refresh] IB Gateway unreachable during daily bar sync, stopping early", flush=True)
                    break
    finally:
        hist.close()
    return summary


def _sync_recent_daily_bars(expected_date: str) -> None:
    if not CBQ_PYTHON.is_file():
        print(f"[Refresh] Skip daily bars sync: {CBQ_PYTHON} not found", flush=True)
        return
    script_self = str(Path(__file__).resolve())
    code = (
        "import importlib.util, json; "
        f"spec = importlib.util.spec_from_file_location('apex_dr_sync', {script_self!r}); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        f"res = mod._sync_daily_bars_cbq_impl({expected_date!r}); "
        "print('[Refresh] daily_bars_sync:', json.dumps(res, ensure_ascii=False))"
    )
    print(f"[Refresh] Syncing IB daily bars for expected_date={expected_date}...", flush=True)
    proc = subprocess.run([str(CBQ_PYTHON), "-c", code], cwd=str(CBQ_ROOT), env=_env(), check=False)
    if proc.returncode != 0:
        print(
            f"[Refresh] Daily bars sync exited with code {proc.returncode}; continuing to freshness verification",
            file=sys.stderr,
            flush=True,
        )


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
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    df.to_parquet(tmp, index=index)
    tmp.replace(path)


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
    lock_fh = LOCK_FILE.open("a+", encoding="utf-8")
    try:
        waited_for_lock = _acquire_lock_with_wait(lock_fh)
        lock_fh.seek(0)
        lock_fh.truncate()
        lock_fh.write(f"{os.getpid()}\n")
        lock_fh.flush()

        t_all = time.time()
        exp_target = _expected_closed_trading_day(args.expected_date)
        if waited_for_lock and not args.retrain and _cache_ready_for(exp_target):
            cur_latest = _latest_cache_signal_date()
            print(
                f"[DONE] US Apex daily_refresh reused fresh cache after waiting for lock "
                f"(latest_signal_date={cur_latest}, expected={exp_target})",
                flush=True,
            )
            return

        py = Path(sys.executable)

        if not args.skip_news_fetch:
            _sync_recent_news(args.news_months)

        if not args.skip_daily_fetch:
            _sync_recent_daily_bars(exp_target)

        _run_py(py, US_APEX_DIR / "01_build_universe_and_news_input.py")
        _run_py(py, US_APEX_DIR / "02_run_finbert_gpu.py", ["--incremental"])
        _run_py(py, US_APEX_DIR / "03_build_features_and_dump_qlib.py")

        if _models_need_retrain(args.retrain):
            print("[Refresh] Running full model training and saving weights...", flush=True)
            _run_py(py, US_APEX_DIR / "04_train_monotone_qlib.py")
            _run_py(py, US_APEX_DIR / "05_train_master_gate_gpu.py")
        else:
            print("[Refresh] Using saved model weights for fast incremental inference...", flush=True)
            _incremental_infer()

        _run_py(
            py,
            US_APEX_DIR / "us_apex_recommend.py",
            ["--json-out", str(CACHE_DIR / "latest_recommendation.json")],
        )
        if not args.allow_stale:
            try:
                latest_d, exp_d = _verify_signal_freshness(expected_date=args.expected_date)
            except StaleSignalError:
                raise SystemExit(2)
            print(
                f"[DONE] US Apex daily_refresh finished in {time.time() - t_all:.1f}s "
                f"(latest_signal_date={latest_d}, expected={exp_d})",
                flush=True,
            )
        else:
            print(f"[DONE] US Apex daily_refresh finished in {time.time() - t_all:.1f}s", flush=True)
    finally:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        finally:
            lock_fh.close()


if __name__ == "__main__":
    main()
