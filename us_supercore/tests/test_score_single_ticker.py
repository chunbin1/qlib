"""Unit tests for `us_supercore.score_single_ticker`."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from us_supercore.score_single_ticker import (
    SingleTickerScoreError,
    normalize_us_symbol,
    score_single_ticker,
)


def test_normalize_us_symbol_validation() -> None:
    assert normalize_us_symbol(" baba ") == "BABA"
    assert normalize_us_symbol("brk.b") == "BRK.B"
    assert normalize_us_symbol("BRK-B") == "BRK-B"
    for bad in ("", "../ETC", "AAPL;rm", "TOO_LONG_TICKER_123"):
        with pytest.raises(ValueError):
            normalize_us_symbol(bad)


@pytest.mark.skipif(
    not Path("~/.qlib/us_supercore_cache/supercore_overnight_signals.parquet").expanduser().is_file(),
    reason="Local SuperCore cache not installed",
)
def test_live_score_out_of_pool_baba_readonly_and_causal() -> None:
    ov_p = Path("~/.qlib/us_supercore_cache/supercore_overnight_signals.parquet").expanduser()
    before_mtime = ov_p.stat().st_mtime_ns

    res = score_single_ticker("BABA", history_days=15, allow_network=False)
    after_mtime = ov_p.stat().st_mtime_ns
    assert before_mtime == after_mtime, "Production supercore_overnight_signals.parquet must never be mutated"

    assert res["symbol"] == "BABA"
    assert res["ready"] is True
    assert res["found_in_pool"] is False
    assert res["universe_size"] >= 500
    assert 1 <= res["supercore"]["rank"] <= res["universe_size"]
    assert res["supercore"]["score_supercore"] is not None
    assert res["apex"]["apex_ens"] is not None
    assert len(res["history"]["dates"]) == 15
    assert res["history"]["dates"][-1] == res["as_of"]

    # 同时验证当 cb-quant 传入 us_hub_v1/views/* 视图目录（不含 internal/）时能自动回退至底层主缓存
    hub_sc_view = Path("~/.qlib/us_hub_v1/views/us_supercore_cache").expanduser()
    hub_ap_view = Path("~/.qlib/us_hub_v1/views/us_apex_cache").expanduser()
    if hub_sc_view.is_dir() and hub_ap_view.is_dir():
        res_view = score_single_ticker(
            "BABA",
            history_days=5,
            cache_dir=hub_sc_view,
            apex_cache_dir=hub_ap_view,
            allow_network=False,
        )
        assert res_view["ready"] is True
        assert res_view["supercore"]["rank"] == res["supercore"]["rank"]


@pytest.mark.skipif(
    not Path("~/.qlib/us_supercore_cache/supercore_overnight_signals.parquet").expanduser().is_file(),
    reason="Local SuperCore cache not installed",
)
def test_live_score_stage3_veto_finbert_and_etf_iv_parity() -> None:
    import pyarrow.parquet as pq

    ov_p = Path("~/.qlib/us_supercore_cache/supercore_overnight_signals.parquet").expanduser()
    df = pq.read_table(ov_p, columns=["date", "symbol", "is_quality_vetoed", "score_supercore"]).to_pandas()
    last_d = str(df["date"].max())[:10]
    sub_last = df[df["date"].astype(str).str.slice(0, 10) == last_d]

    # 1. NVDA：命中 Stage-3 表 + FinBERT 新闻表，不崩溃且提取出非零 FinBERT 情绪
    res_nvda = score_single_ticker("NVDA", as_of=last_d, history_days=5, allow_network=False)
    assert res_nvda["ready"] is True
    assert res_nvda["veto_coverage"] == "pit_sec_10q_verified"
    assert res_nvda["supercore"]["is_quality_vetoed"] is False
    assert res_nvda["apex"]["fb_sent_20d"] != 0.0

    # 2. 最新信号日（eff_ts > max_s3_date）排雷否决股在 history_days=1 下仍严格触发 -9.0 否决
    vetoed_syms = sub_last[sub_last["is_quality_vetoed"] == True]["symbol"].tolist()  # noqa: E712
    assert vetoed_syms, "Expected at least one vetoed symbol on latest SuperCore date"
    v_sym = str(vetoed_syms[0])
    res_veto = score_single_ticker(v_sym, as_of=last_d, history_days=1, allow_network=False)
    assert res_veto["veto_coverage"] == "pit_sec_10q_verified"
    assert res_veto["supercore"]["is_quality_vetoed"] is True
    assert res_veto["supercore"]["score_supercore"] == -9.0

    # 3. 宏观基准 ETF（如 QQQ）位于 OPT_IV_EXCLUDED_ETFS 中，通过别名列仍能正常算出 opt_beta_skew_60
    res_qqq = score_single_ticker("QQQ", as_of=last_d, history_days=5, allow_network=False)
    assert res_qqq["ready"] is True
    assert res_qqq["supercore"]["opt_beta_skew_60"] is not None


@pytest.mark.skipif(
    not Path("~/.qlib/us_supercore_cache/supercore_overnight_signals.parquet").expanduser().is_file(),
    reason="Local SuperCore cache not installed",
)
def test_live_score_unknown_ticker_fails_closed() -> None:
    def _empty_http(sym: str, mn: pd.Timestamp, mx: pd.Timestamp):
        return pd.DataFrame(), "none"

    with pytest.raises(SingleTickerScoreError):
        score_single_ticker("ZZNOTREAL", history_days=5, allow_network=True, http_fetch_fn=_empty_http)
