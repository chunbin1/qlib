"""轻量全截面实时打分追加落盘工具。

用途：
    让每日盘后推理的横截面 ML 策略（如 M1、C3 或未来任意新模型）在写出 Top-K 选股单的同时，
    顺手把当天全截面打分（约几百行、几 KB）原子追加到 `~/.qlib/health_scores/<strategy_id>.parquet`，
    供信号健康引擎无缝衔接历史 OOS 预测，持续计算实盘期全截面滚动 Rank IC。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import pandas as pd

DEFAULT_LIVE_SCORES_DIR = Path(
    os.environ.get("QLIB_HEALTH_SCORES_DIR", str(Path.home() / ".qlib" / "health_scores"))
)


def live_scores_path(strategy_id: str, score_dir: Path = DEFAULT_LIVE_SCORES_DIR) -> Path:
    safe_id = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in strategy_id)
    return Path(score_dir) / f"{safe_id}.parquet"


def append_live_scores(
    strategy_id: str,
    trade_date: str | pd.Timestamp,
    scores_df: pd.DataFrame,
    *,
    symbol_col: str = "symbol",
    score_col: str = "score",
    sub_cols: Iterable[str] | None = None,
    score_dir: Path = DEFAULT_LIVE_SCORES_DIR,
    allow_overwrite: bool = False,
) -> Path | None:
    """将单日全截面打分追加至 `~/.qlib/health_scores/<strategy_id>.parquet`。

    默认遵循 Append-Only（`allow_overwrite=False`，`keep="first"`），绝不覆写已有 `(date, symbol)` 历史记录；
    仅当显式传入 `allow_overwrite=True` 时，才按日替换已有同日记录（`keep="last"`）。
    """
    if scores_df is None or len(scores_df) == 0:
        return None
    if symbol_col not in scores_df.columns or score_col not in scores_df.columns:
        return None

    dt = pd.Timestamp(trade_date).normalize()
    keep_subs = [c for c in (sub_cols or []) if c in scores_df.columns and c not in (symbol_col, score_col)]

    part = pd.DataFrame(
        {
            "date": dt,
            "symbol": scores_df[symbol_col].astype(str).str.strip().str.upper(),
            "score": pd.to_numeric(scores_df[score_col], errors="coerce").astype("float32"),
        }
    )
    for col in keep_subs:
        part[col] = pd.to_numeric(scores_df[col], errors="coerce").astype("float32")
    part = part.dropna(subset=["symbol", "score"])
    part = part[part["symbol"] != ""].drop_duplicates(subset=["date", "symbol"], keep="last")
    if part.empty:
        return None

    from cn_data_hub import io as hub_io

    out_dir = Path(score_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = live_scores_path(strategy_id, out_dir)

    with hub_io.StoreLock(out_dir, name=f".{strategy_id}_live_scores.lock", timeout_sec=60.0):
        if out_path.exists():
            # Fail-Closed on corrupt/unreadable existing history (NEVER silently overwrite & wipe!)
            old = pd.read_parquet(out_path)
            if "date" in old.columns:
                old["date"] = pd.to_datetime(old["date"]).dt.normalize()
            if "symbol" in old.columns:
                old["symbol"] = old["symbol"].astype(str).str.strip().str.upper()
            if allow_overwrite:
                if "date" in old.columns:
                    old = old[old["date"] != dt]
                combined = pd.concat([old, part], ignore_index=True) if not old.empty else part
                combined = combined.sort_values(["date", "symbol"]).drop_duplicates(
                    subset=["date", "symbol"], keep="last"
                ).reset_index(drop=True)
            else:
                if not old.empty and {"date", "symbol"}.issubset(old.columns):
                    existing_syms = set(old.loc[old["date"] == dt, "symbol"].tolist())
                    new_part = part[~part["symbol"].isin(existing_syms)]
                    if new_part.empty:
                        return out_path
                    combined = pd.concat([old, new_part], ignore_index=True)
                else:
                    combined = pd.concat([old, part], ignore_index=True) if not old.empty else part
                combined = combined.sort_values(["date", "symbol"]).drop_duplicates(
                    subset=["date", "symbol"], keep="first"
                ).reset_index(drop=True)
        else:
            combined = part.sort_values(["date", "symbol"]).reset_index(drop=True)

        hub_io.write_parquet_atomic(combined, out_path, index=False)
    return out_path


def load_live_scores(
    strategy_id: str,
    score_dir: Path = DEFAULT_LIVE_SCORES_DIR,
) -> pd.DataFrame:
    """读取已落盘的实盘全截面打分；不存在时返回空 DataFrame。"""
    path = live_scores_path(strategy_id, score_dir)
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df
