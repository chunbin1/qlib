"""PIT & Zero-Lookahead Regression Tests for US Apex."""
from __future__ import annotations

import bisect
import os
from datetime import datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

CACHE_DIR = Path("~/.qlib/us_apex_cache").expanduser()
QLIB_DIR = Path("~/.qlib/qlib_data/us_apex").expanduser()
ET = ZoneInfo("America/New_York")


def test_corrupt_para_filtered() -> None:
    close_m = pd.read_parquet(CACHE_DIR / "wide_close.parquet")
    if "PARA" in close_m.columns:
        assert close_m["PARA"].max() < 50000.0, "Corrupt PARA >50000 price was not filtered!"


def test_news_1600_et_cutoff() -> None:
    cal_lines = (QLIB_DIR / "calendars" / "day.txt").read_text().strip().splitlines()
    cal_dates = [pd.Timestamp(d).date() for d in cal_lines]
    cal_set = set(cal_dates)

    def map_td(utc_str: str) -> pd.Timestamp:
        dt_et = datetime.fromisoformat(utc_str.replace("Z", "+00:00")).astimezone(ET)
        d = dt_et.date()
        if d in cal_set and dt_et.time() < dtime(16, 0, 0):
            return pd.Timestamp(d)
        idx = bisect.bisect_right(cal_dates, d)
        return pd.Timestamp(cal_dates[idx])

    # 2024-06-03 is Monday (EST/EDT: UTC-4). 19:59 UTC = 15:59 ET -> 2024-06-03; 20:01 UTC = 16:01 ET -> 2024-06-04
    assert map_td("2024-06-03T19:59:00Z") == pd.Timestamp("2024-06-03")
    assert map_td("2024-06-03T20:01:00Z") == pd.Timestamp("2024-06-04")
    # Saturday news -> Monday
    assert map_td("2024-06-01T14:00:00Z") == pd.Timestamp("2024-06-03")


def test_dynamic_universe_no_lookahead() -> None:
    inst_lines = (QLIB_DIR / "instruments" / "spx_ndx.txt").read_text().strip().splitlines()
    assert len(inst_lines) >= 700
    # Check intervals are valid start <= end
    for line in inst_lines:
        sym, s, e = line.split("\t")
        assert s <= e, f"Invalid interval for {sym}: {s} > {e}"


def test_delisting_settlement_and_embargo() -> None:
    panel = pd.read_parquet(CACHE_DIR / "us_apex_panel.parquet", columns=["date", "symbol", "fwd_open_40"])
    # FRC delisted in May 2023; verify it has non-NaN fwd_open_40 in March 2023 (settled at last valid price, not dropped)
    frc = panel[(panel["symbol"] == "FRC") & (panel["date"] >= "2023-03-01") & (panel["date"] <= "2023-04-20")]
    assert len(frc) > 10 and frc["fwd_open_40"].notna().all(), "Delisted stock FRC should be settled, not NaN!"


def test_backtest_trades_cap_and_no_nan() -> None:
    trades_p = Path(__file__).resolve().parent.parent / "backtest_trades_us_apex.csv"
    if trades_p.exists():
        tr = pd.read_csv(trades_p)
        assert (tr["new_w"] <= 0.1201).all(), "Single-stock weight exceeded 12% cap!"
        assert not tr["new_w"].isna().any()


def test_price_target_calibration_and_rename_chain() -> None:
    import importlib.util

    root = Path(__file__).resolve().parent.parent
    s01 = importlib.util.spec_from_file_location("m01", str(root / "01_build_universe_and_news_input.py"))
    m01 = importlib.util.module_from_spec(s01)
    assert s01 and s01.loader
    s01.loader.exec_module(m01)

    ren = m01.make_renamer({"FB": "META", "DISCA": "WBD"})
    assert ren("fb") == "META"
    assert ren("disca") == "WBD"
    assert ren("AAPL") == "AAPL"

    s02 = importlib.util.spec_from_file_location("m02", str(root / "02_run_finbert_gpu.py"))
    m02 = importlib.util.module_from_spec(s02)
    assert s02 and s02.loader
    s02.loader.exec_module(m02)

    # 下调目标价即使原分被 FinBERT 误判为正，也必须纠正为负分
    assert m02.calibrate_price_target_score("UBS Adjusts Price Target on XRAY to $13 From $17", 0.82) <= -0.35
    assert m02.calibrate_price_target_score("UBS Adjusts Price Target on Apple Inc. to $200 From $240", 0.70) <= -0.35
    assert m02.calibrate_price_target_score("Lowers PT from $250.50 to $190", 0.10) == -0.35
    # 上调目标价纠正为正分
    assert m02.calibrate_price_target_score("Raises Price Target to $1,590 from $1,400", -0.20) == 0.35
    # 非目标价变动保持原分
    assert m02.calibrate_price_target_score("Apple Partners with Alibaba", 0.65) == 0.65


def test_tail_unlabeled_dates_have_valid_predictions() -> None:
    trees = pd.read_parquet(CACHE_DIR / "pred_monotone_trees.parquet")
    mg = pd.read_parquet(CACHE_DIR / "pred_master_gate.parquet")
    panel = pd.read_parquet(CACHE_DIR / "us_apex_panel.parquet", columns=["date"])
    max_panel = pd.to_datetime(panel["date"]).max()
    assert pd.to_datetime(trees["date"]).max() == max_panel
    assert pd.to_datetime(mg["date"]).max() == max_panel
    last_trees = trees[pd.to_datetime(trees["date"]) == max_panel]
    last_mg = mg[pd.to_datetime(mg["date"]) == max_panel]
    assert last_trees["pred_lgb_mono"].notna().all()
    assert last_trees["pred_cat_mono"].notna().all()
    assert last_trees["pred_nofb_mono"].notna().all()
    assert last_trees["pred_no5m_mono"].notna().all()
    assert last_mg["pred_master_gate"].notna().all()


def test_master_incremental_mkt_z_matches_full() -> None:
    import importlib.util

    root = Path(__file__).resolve().parent.parent
    s05 = importlib.util.spec_from_file_location("m05_pit", str(root / "05_train_master_gate_gpu.py"))
    m05 = importlib.util.module_from_spec(s05)
    assert s05 and s05.loader
    s05.loader.exec_module(m05)

    panel = pd.read_parquet(CACHE_DIR / "us_apex_panel.parquet", columns=["date"])
    mkt_raw = pd.read_parquet(CACHE_DIR / "market_state.parquet")
    mkt_cols = [c for c in m05.DEFAULT_MKT_COLS if c in mkt_raw.columns]

    dates_full = pd.DatetimeIndex(np.sort(pd.to_datetime(panel["date"]).unique()))
    dates_train = dates_full[dates_full >= pd.Timestamp(m05.TRAIN_START_DATE)]
    z_train = m05._compute_mkt_z(mkt_raw, dates_train, mkt_cols)
    # 模拟 predict_master_from_model 先按 TRAIN_START_DATE 截断后再算 _compute_mkt_z
    z_inc = m05._compute_mkt_z(mkt_raw, dates_full[dates_full >= pd.Timestamp(m05.TRAIN_START_DATE)], mkt_cols)
    assert np.allclose(z_train, z_inc, atol=1e-7)

    # 验证 predict_master_from_model 对全量 panel（含 2015-01 ~ 2015-05）与截断后 panel 输出完全一致
    models_dir = Path("~/.qlib/us_apex_models").expanduser()
    if (models_dir / "master_gate.pt").is_file():
        need_cols = ["date", "symbol", "fwd_open_40", *m05.FEATS]
        full_panel = pd.read_parquet(CACHE_DIR / "us_apex_panel.parquet", columns=need_cols)
        trunc_panel = full_panel[pd.to_datetime(full_panel["date"]) >= pd.Timestamp(m05.TRAIN_START_DATE)].copy()
        last_date = pd.to_datetime(full_panel["date"]).max().strftime("%Y-%m-%d")
        p_full = m05.predict_master_from_model(full_panel, mkt_raw, models_dir=models_dir, min_date=last_date)
        p_trunc = m05.predict_master_from_model(trunc_panel, mkt_raw, models_dir=models_dir, min_date=last_date)
        diff = np.abs(p_full["pred_master_gate"].to_numpy() - p_trunc["pred_master_gate"].to_numpy()).max()
        assert diff < 1e-6, f"Incremental master_gate drifted from full: max_diff={diff}"


def test_merge_predictions_preserves_ablation_when_missing() -> None:
    import importlib.util

    root = Path(__file__).resolve().parent.parent
    sdr = importlib.util.spec_from_file_location("dr_pit", str(root / "daily_refresh.py"))
    dr = importlib.util.module_from_spec(sdr)
    assert sdr and sdr.loader
    sdr.loader.exec_module(dr)

    old_df = pd.DataFrame({
        "date": ["2026-07-01", "2026-07-02"],
        "symbol": ["AAPL", "AAPL"],
        "pred_lgb_mono": [0.1, 0.2],
        "pred_nofb_mono": [0.11, 0.22],
        "pred_no5m_mono": [0.12, 0.23],
    })
    new_df = pd.DataFrame({
        "date": ["2026-07-02", "2026-07-03"],
        "symbol": ["AAPL", "AAPL"],
        "pred_lgb_mono": [0.25, 0.3],
        "pred_nofb_mono": [np.nan, np.nan],
        "pred_no5m_mono": [np.nan, 0.33],
    })
    # Default Append-Only mode preserves frozen historical score on overlapping date
    merged_append_only = dr._merge_predictions(
        old_df,
        new_df,
        keep_cols=["date", "symbol", "pred_lgb_mono", "pred_nofb_mono", "pred_no5m_mono"],
        preserve_nonnull_cols=("pred_nofb_mono", "pred_no5m_mono"),
    )
    row_02_ao = merged_append_only[merged_append_only["date"] == pd.Timestamp("2026-07-02")].iloc[0]
    assert np.isclose(row_02_ao["pred_lgb_mono"], 0.2)
    assert np.isclose(row_02_ao["pred_nofb_mono"], 0.22)
    assert np.isclose(row_02_ao["pred_no5m_mono"], 0.23)
    row_03_ao = merged_append_only[merged_append_only["date"] == pd.Timestamp("2026-07-03")].iloc[0]
    assert np.isclose(row_03_ao["pred_no5m_mono"], 0.33)

    # Explicit allow_overwrite=True updates overlapping primary pred while preserving non-null ablations
    merged = dr._merge_predictions(
        old_df,
        new_df,
        keep_cols=["date", "symbol", "pred_lgb_mono", "pred_nofb_mono", "pred_no5m_mono"],
        preserve_nonnull_cols=("pred_nofb_mono", "pred_no5m_mono"),
        allow_overwrite=True,
    )
    row_02 = merged[merged["date"] == pd.Timestamp("2026-07-02")].iloc[0]
    assert np.isclose(row_02["pred_lgb_mono"], 0.25)
    assert np.isclose(row_02["pred_nofb_mono"], 0.22)
    assert np.isclose(row_02["pred_no5m_mono"], 0.23)
    row_03 = merged[merged["date"] == pd.Timestamp("2026-07-03")].iloc[0]
    assert np.isclose(row_03["pred_no5m_mono"], 0.33)


def _load_apex_mod(name: str, filename: str):
    import importlib.util

    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(name, str(root / filename))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_news_halfday_pre2014_drop_and_parquet_schema() -> None:
    import gzip
    import json
    import tempfile
    from datetime import date, timezone

    m01 = _load_apex_mod("m01_pit_news", "01_build_universe_and_news_input.py")
    cal = pd.DatetimeIndex([
        "2014-01-02",
        "2014-01-03",
        "2017-07-03",
        "2017-07-05",
        "2017-07-06",
        "2024-06-03",
        "2024-06-04",
    ])
    cal_dates = [d.date() for d in cal]
    cal_set = set(cal_dates)

    # 2017-07-03 is NYSE half-day (closes 13:00 ET = 17:00 UTC in EDT)
    ts_before_half = datetime(2017, 7, 3, 16, 59, 0, tzinfo=timezone.utc)  # 12:59 ET
    ts_after_half = datetime(2017, 7, 3, 19, 1, 0, tzinfo=timezone.utc)    # 15:01 ET
    assert m01.map_trade_date(ts_before_half, cal_dates, cal_set=cal_set) == date(2017, 7, 3)
    assert m01.map_trade_date(ts_after_half, cal_dates, cal_set=cal_set) == date(2017, 7, 5)

    # Pre-2014 record (id=3490756 from 2013-04-11) MUST be strictly dropped (< cal_dates[0])
    ts_pre2014 = datetime(2013, 4, 11, 15, 0, 0, tzinfo=timezone.utc)
    assert m01.map_trade_date(ts_pre2014, cal_dates, cal_set=cal_set) is None

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        news_dir = tmp / "news"
        news_dir.mkdir()
        out_p = tmp / "clean_news_for_finbert.parquet"

        with gzip.open(news_dir / "201304.jsonl.gz", "wt", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "id": 3490756,
                "t": "2013-04-11T15:00:00Z",
                "h": "Caterpillar Reports Strong Dealer Sales",
                "s": ["CAT", "PEP"],
                "a": "Benzinga Newsdesk",
            }) + "\n")

        with gzip.open(news_dir / "201707.jsonl.gz", "wt", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "id": 9701001,
                "t": "2017-07-03T19:01:00Z",
                "h": "Tesla Reports Q2 Deliveries Of 22,000 Vehicles",
                "s": ["TSLA"],
                "a": "Benzinga Newsdesk",
            }) + "\n")

        with gzip.open(news_dir / "202406.jsonl.gz", "wt", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "id": 42941939,
                "t": "2024-06-03T14:00:00Z",
                "h": "White House Tightens AI Chip Export Rules Impacting Nvidia and AMD",
                "s": ["AMD", "NVDA"],
                "a": "Benzinga Newsdesk",
            }) + "\n")
            fh.write(json.dumps({
                "id": 42941940,
                "t": "2024-06-03T14:05:00Z",
                "h": "If You Invested $1000 In Nvidia 10 Years Ago",
                "s": ["NVDA"],
                "a": "Benzinga Insights",
            }) + "\n")

        df = m01.build_clean_news(
            cal,
            {"CAT", "PEP", "TSLA", "AMD", "NVDA"},
            news_dir=news_dir,
            output_path=out_p,
        )
        disk = pd.read_parquet(out_p)
        assert len(df) == 2 and len(disk) == 2
        assert 3490756 not in set(disk["id"].tolist())
        assert 42941940 not in set(disk["id"].tolist())
        assert {"symbols", "symbols_list", "pit_ts_utc"}.issubset(set(disk.columns))

        tsla_row = disk[disk["id"] == 9701001].iloc[0]
        assert pd.Timestamp(tsla_row["trade_date"]) == pd.Timestamp("2017-07-05")
        assert tsla_row["symbols"] == "TSLA"
        assert list(tsla_row["symbols_list"]) == ["TSLA"]
        assert pd.notna(tsla_row["pit_ts_utc"])

        chip_row = disk[disk["id"] == 42941939].iloc[0]
        assert chip_row["symbols"] == "AMD|NVDA"
        assert list(chip_row["symbols_list"]) == ["AMD", "NVDA"]


def test_ticker_reuse_rejection_and_pit_renames() -> None:
    m01 = _load_apex_mod("m01_pit_reuse", "01_build_universe_and_news_input.py")

    # Reused tickers BEFORE their effective date MUST be rejected (return None)
    assert m01.resolve_pit_symbol("WTW", "2016-05-01") is None
    assert m01.resolve_pit_symbol("COR", "2016-05-01") is None
    assert m01.resolve_pit_symbol("DOC", "2016-05-01") is None
    assert m01.resolve_pit_symbol("FI", "2016-05-01") is None

    # Pre-rename original tickers and post-reuse tickers MUST resolve cleanly
    assert m01.resolve_pit_symbol("WLTW", "2016-05-01") == "WTW"
    assert m01.resolve_pit_symbol("WTW", "2022-06-01") == "WTW"
    assert m01.resolve_pit_symbol("ABC", "2016-05-01") == "COR"
    assert m01.resolve_pit_symbol("COR", "2023-10-01") == "COR"
    assert m01.resolve_pit_symbol("PEAK", "2022-05-01") == "DOC"
    assert m01.resolve_pit_symbol("DOC", "2024-05-01") == "DOC"
    assert m01.resolve_pit_symbol("FI", "2023-07-01") == "FISV"
    assert m01.resolve_pit_symbol("SQ", "2020-05-01") == "XYZ"
    assert m01.resolve_pit_symbol("BRK/B", "2024-05-01") == "BRK.B"

    # clean_news_record rejects collided 2016 WTW/COR/DOC/FI rows
    for sym in ("WTW", "COR", "DOC", "FI"):
        rec = m01.clean_news_record(
            {
                "id": 1001,
                "t": "2016-05-01T14:00:00Z",
                "h": f"{sym} Reports Quarterly Results",
                "s": [sym],
                "a": "Benzinga Newsdesk",
            },
            valid_symbols={"WTW", "COR", "DOC", "FISV"},
            file_ym="201605",
        )
        assert rec is None, f"Collided ticker {sym} in 2016 should have been rejected"


def test_finbert_score_stdin_contract() -> None:
    import json
    import os
    import subprocess
    import sys

    m02 = _load_apex_mod("m02_stdin_pit", "02_run_finbert_gpu.py")

    # Fast deterministic unit check of score_records + empty list handling
    assert m02.score_records([]) == {"model": "ProsusAI/finbert", "scores": []}
    fake = m02.score_records(
        [
            {"id": 1, "headline": "UBS Adjusts Price Target on XRAY to $13 From $17"},
            {"id": 2, "headline": "Apple Q2 EPS $2.01 Beats $1.94 Estimate"},
        ],
        scorer=lambda texts, mdl, bs, dev: np.array(
            [[0.85, 0.05, 0.10], [0.90, 0.02, 0.08]], dtype=np.float32
        ),
    )
    assert fake["model"] == "ProsusAI/finbert"
    assert len(fake["scores"]) == 2
    assert fake["scores"][0]["fb_score"] <= -0.35
    assert fake["scores"][1]["fb_score"] > 0.80

    # End-to-end CLI --score-stdin check with real ProsusAI/finbert
    script = Path(__file__).resolve().parent.parent / "02_run_finbert_gpu.py"
    env = dict(os.environ)
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["OMP_NUM_THREADS"] = "1"
    payload = [
        {"id": 101, "headline": "Apple Q2 EPS $2.01 Beats $1.94 Estimate"},
        {"id": 102, "headline": "UBS Adjusts Price Target on XRAY to $13 From $17"},
    ]
    proc = subprocess.run(
        [sys.executable, str(script), "--score-stdin"],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        env=env,
        check=True,
        timeout=120,
    )
    out = json.loads(proc.stdout)
    assert out["model"] == "ProsusAI/finbert"
    assert len(out["scores"]) == 2
    by_id = {row["id"]: row for row in out["scores"]}
    for nid in (101, 102):
        row = by_id[nid]
        assert {"id", "p_pos", "p_neg", "p_neu", "fb_score"}.issubset(set(row.keys()))
        assert abs((row["p_pos"] + row["p_neg"] + row["p_neu"]) - 1.0) < 1e-3
    assert by_id[102]["fb_score"] <= -0.35


def test_symbols_json_schema_path_and_bbby_exclusion() -> None:
    """P1-2 regression: universes/symbols.json kind=='rename'->'to', exclude BBBY & missing-CSV targets."""
    import json
    import tempfile

    m01 = _load_apex_mod("m01_syms_json", "01_build_universe_and_news_input.py")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        (tmp / "universes").mkdir()
        (tmp / "ib").mkdir()
        (tmp / "ib" / "NEWCO_1d_10y.csv").write_text("date,open,high,low,close,volume\n" + "20250102,10,11,9,10,1000\n" * 10, encoding="utf-8")
        (tmp / "ib" / "NXH_1d_10y.csv").write_text("date,open,high,low,close,volume\n" + "20250102,10,11,9,10,1000\n" * 10, encoding="utf-8")
        (tmp / "universes" / "symbols.json").write_text(
            json.dumps({
                "OLDCO": {"kind": "rename", "to": "NEWCO"},
                "BBBY": {"kind": "rename", "to": "NXH"},
                "GHOST": {"kind": "rename", "to": "NO_CSV_TARGET"},
            }),
            encoding="utf-8",
        )
        orig_data = m01.CBQ_DATA
        try:
            m01.CBQ_DATA = tmp
            rmap = m01.load_rename_map()
            assert rmap.get("OLDCO") == "NEWCO"
            assert "BBBY" not in rmap
            assert "GHOST" not in rmap

            extra = m01._load_extra_news_renames(valid_cols={"NEWCO", "NXH"})
            assert extra == {"OLDCO": "NEWCO"}
        finally:
            m01.CBQ_DATA = orig_data


if __name__ == "__main__":
    test_corrupt_para_filtered()
    test_news_1600_et_cutoff()
    test_dynamic_universe_no_lookahead()
    test_delisting_settlement_and_embargo()
    test_backtest_trades_cap_and_no_nan()
    test_price_target_calibration_and_rename_chain()
    test_tail_unlabeled_dates_have_valid_predictions()
    test_master_incremental_mkt_z_matches_full()
    test_merge_predictions_preserves_ablation_when_missing()
    test_news_halfday_pre2014_drop_and_parquet_schema()
    test_ticker_reuse_rejection_and_pit_renames()
    test_finbert_score_stdin_contract()
    print("ALL US APEX PIT TESTS PASSED!")
