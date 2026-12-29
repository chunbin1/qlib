"""Regression tests for CSI300 multi-day missing picks backfill planner."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from daily_picker.csi300_recommend import _plan_backfill_dates


def test_plan_backfill_dates_detects_missing_and_un_enriched_v3(tmp_path: Path) -> None:
    cal = ["2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18", "2026-12-21"]
    # 12-16 已有完整 V3 列；12-17 只有 V1 无 V3 列；12-18 完全缺失
    pd.DataFrame(
        {"code": ["SH600519"], "v3_v1_open50_rank": [1], "v3_v1_open50_score": [1.5]}
    ).to_csv(tmp_path / "picks_2026-12-16.csv", index=False)
    pd.DataFrame({"code": ["SH600519"], "zscore70_rank": [1]}).to_csv(
        tmp_path / "picks_2026-12-17.csv", index=False
    )

    # 非 V3 模式：只补完全缺失的 12-18（排除 eval_date 12-21）
    miss_v1 = _plan_backfill_dates(
        cal,
        eval_date="2026-12-21",
        out_dir=tmp_path,
        backfill_from="2026-12-16",
        require_v3=False,
    )
    assert miss_v1 == ["2026-12-18"]

    # V3 模式：12-17 缺 V3 列、12-18 缺文件，均被纳入补跑
    miss_v3 = _plan_backfill_dates(
        cal,
        eval_date="2026-12-21",
        out_dir=tmp_path,
        backfill_from="2026-12-16",
        require_v3=True,
    )
    assert miss_v3 == ["2026-12-17", "2026-12-18"]

    # backfill_missing_days=3 -> 候选 [12-17, 12-18, 12-21]，排除 eval_date 后补 12-17 & 12-18
    miss_n = _plan_backfill_dates(
        cal,
        eval_date="2026-12-21",
        out_dir=tmp_path,
        backfill_missing_days=3,
        require_v3=True,
    )
    assert miss_n == ["2026-12-17", "2026-12-18"]
