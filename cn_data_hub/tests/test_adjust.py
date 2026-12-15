import math

import numpy as np
import pandas as pd
import pytest

from cn_data_hub import adjust as A
from cn_data_hub.providers.fake import make_raw_bars


# ------------------------------------------------------------------------------ rounding / ex-rights
def test_round_half_up():
    assert A.round_half_up(0.125, 2) == 0.13  # banker's rounding would give 0.12
    assert A.round_half_up(2.675, 2) == 2.68
    assert A.round_half_up(67.7586, 2) == 67.76
    assert A.round_half_up(1.5, 0) == 2.0
    assert A.round_half_up(-0.125, 2) == -0.13


def test_ex_rights_bonus_and_cash_688617():
    # 10转4.5股, 10派17.5元
    assert A.ex_rights_preclose(100.0, div_ps=1.75, bonus_ps=0.45) == 67.76
    assert A.ex_rights_preclose(300.0, div_ps=1.75, bonus_ps=0.45) == A.round_half_up((300 - 1.75) / 1.45, 2)


def test_ex_rights_cash_only_688036():
    assert A.ex_rights_preclose(56.77, div_ps=0.8) == 55.97


def test_ex_rights_rights_issue():
    # 10配3, rights price 5.0 -> (10 + 0.3*5) / 1.3
    assert A.ex_rights_preclose(10.0, rights_ps=0.3, rights_px=5.0) == A.round_half_up(11.5 / 1.3, 2) == 8.85


def test_ex_rights_invalid_inputs():
    assert A.ex_rights_preclose(0.0, 1.0) is None
    assert A.ex_rights_preclose(float("nan"), 1.0) is None
    assert A.ex_rights_preclose(1.0, div_ps=5.0) is None  # negative reference
    assert A.ex_rights_preclose(10.0) == 10.0


# ------------------------------------------------------------------------------ derive_preclose
def _plain(dates, closes, **kw):
    df = make_raw_bars(dates, closes, **kw)
    df["preclose"] = np.nan
    df["preclose_source"] = ""
    return df


def test_derive_preclose_prev_close_ipo_and_seed():
    df = _plain(["2026-12-10", "2026-12-11"], [10.0, 10.5])
    out = A.derive_preclose(df, None)
    assert math.isnan(out.loc[0, "preclose"]) and out.loc[0, "preclose_source"] == "ipo"
    assert out.loc[1, "preclose"] == 10.0 and out.loc[1, "preclose_source"] == "prev_close"
    out2 = A.derive_preclose(df, None, prev_close_seed=9.8)
    assert out2.loc[0, "preclose"] == 9.8 and out2.loc[0, "preclose_source"] == "prev_close"


def test_derive_preclose_applies_corp_action_on_ex_date_and_sums_same_day_events():
    df = _plain(["2026-06-18", "2026-06-19", "2026-06-20"], [300.0, 210.0, 211.0])
    actions = [
        {"ex_date": "2026-06-19", "div_ps": 1.0, "bonus_ps": 0.0},
        {"ex_date": "2026-06-19", "div_ps": 0.75, "per_share_bonus": 0.45},
    ]
    out = A.derive_preclose(df, actions)
    assert out.loc[1, "preclose_source"] == "corp_action"
    assert out.loc[1, "preclose"] == A.round_half_up((300 - 1.75) / 1.45, 2)
    assert out.loc[2, "preclose_source"] == "prev_close" and out.loc[2, "preclose"] == 210.0


def test_derive_preclose_accepts_dataframe_actions_and_hithink_names():
    df = _plain(["2026-08-28", "2026-08-31"], [57.0, 56.2])
    acts = pd.DataFrame(
        [{"ex_date": "2026-08-31", "dividend_per_share": 0.8, "per_share_bonus": 0.0, "allotment_ratio": 0.0, "allotment_price": 0.0}]
    )
    out = A.derive_preclose(df, acts)
    assert out.loc[1, "preclose"] == 56.2 or out.loc[1, "preclose"] == A.round_half_up(57.0 - 0.8, 2)
    assert out.loc[1, "preclose"] == 56.2


def test_derive_preclose_ex_date_on_suspended_day_applies_to_resume_row():
    df = _plain(["2026-06-18", "2026-06-22"], [100.0, 95.0])  # 19th is a non-bar day
    out = A.derive_preclose(df, [{"ex_date": "2026-06-19", "div_ps": 2.0}])
    assert out.loc[1, "preclose"] == 98.0 and out.loc[1, "preclose_source"] == "corp_action"


def test_derive_preclose_keeps_vendor_preclose_and_ignores_unrelated_actions():
    df = make_raw_bars(["2026-12-10", "2026-12-11"], [10.0, 10.5], preclose=[9.0, 9.9], preclose_source="exchange")
    out = A.derive_preclose(df, [{"ex_date": "2026-12-11", "div_ps": 1.0}, {"ex_date": "2030-01-01", "div_ps": 1.0}])
    assert out["preclose"].tolist() == [9.0, 9.9]
    assert out["preclose_source"].tolist() == ["exchange", "exchange"]


def test_derive_preclose_unresolvable_action_raises():
    df = _plain(["2026-06-18", "2026-06-19"], [1.0, 0.5])
    with pytest.raises(ValueError):
        A.derive_preclose(df, [{"ex_date": "2026-06-19", "div_ps": 5.0}])  # dividend larger than price


# ------------------------------------------------------------------------------ legacy parity
def _full_raw(rows):
    return pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "preclose", "volume", "amount", "pctChg"])


def test_full_normalized_chain_matches_legacy_math_with_split():
    anchor = {"date": "2026-12-10", "raw_close": 10.0, "factor": 0.1, "adj_scale": 10.0}
    raw = _full_raw(
        [
            ["2026-12-10", 9.9, 10.1, 9.8, 10.0, 9.9, 90000, 9.0e5, 1.0],  # <= anchor: ignored
            ["2026-12-11", 10.0, 10.6, 9.9, 10.5, 10.0, 100000, 1.0e6, 5.0],
            ["2026-12-14", 5.2, 5.4, 5.1, 5.3, 5.25, 200000, 1.05e6, 1.0],
        ]
    )
    out = A.compute_full_normalized_bars(raw, anchor)
    assert sorted(out) == ["2026-12-11", "2026-12-14"]
    d1, d2 = out["2026-12-11"], out["2026-12-14"]
    assert d1["factor"] == pytest.approx(0.1)  # preclose == prev raw close -> carried
    assert d1["close"] == pytest.approx(1.05) and d1["open"] == pytest.approx(1.0)
    assert d1["volume"] == pytest.approx(100000 / 100 / 0.1)
    assert d1["amount"] == pytest.approx(1000.0)
    assert d1["vwap"] == pytest.approx(10.0 * 0.1)
    assert d1["adjclose"] == pytest.approx(10.5) and d1["change"] == pytest.approx(0.05)
    assert d2["factor"] == pytest.approx(0.1 * 10.5 / 5.25)  # split: factor chain
    assert d2["close"] == pytest.approx(5.3 * 0.2)
    assert d2["change"] == pytest.approx(5.3 / 10.5 - 1.0)  # raw change, legacy quirk kept
    assert d2["adjclose"] == pytest.approx(5.3 * 0.2 * 10.0)


def test_full_normalized_new_stock_and_edge_cases():
    raw = _full_raw(
        [
            ["2026-12-11", 20.0, 22.0, 19.0, 20.0, np.nan, 100000, 2.0e6, 15.0],
            ["2026-12-14", 21.0, 24.0, 20.0, 24.0, 20.0, 100000, 0.0, np.nan],  # amount missing -> close*vol
            ["2026-12-15", 1.0, 1.0, 1.0, 0.0, 24.0, 100000, 1.0, 0.0],  # close 0 -> skipped
        ]
    )
    out = A.compute_full_normalized_bars(raw, None)
    assert sorted(out) == ["2026-12-11", "2026-12-14"]
    assert out["2026-12-11"]["factor"] == pytest.approx(0.05)
    assert out["2026-12-11"]["close"] == pytest.approx(1.0)
    assert out["2026-12-11"]["change"] == pytest.approx(0.15)  # from pctChg on day 0
    assert out["2026-12-14"]["amount"] == pytest.approx(24.0 * 100000 / 1000)
    assert A.compute_full_normalized_bars(raw.iloc[0:0], None) == {}
    anchor = {"date": "2026-12-20", "raw_close": 1.0, "factor": 1.0, "adj_scale": 1.0}
    assert A.compute_full_normalized_bars(raw, anchor) == {}


# ------------------------------------------------------------------------------ hfq chain
def _hfq_raw(rows):
    return pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "preclose", "volume", "amount"])


def test_hfq_chain_exact_with_ex_dividend_and_raw_vwap():
    anchor = {"date": "2026-12-10", "close": 100.0}
    raw = _hfq_raw(
        [
            ["2026-12-10", 9.0, 10.0, 9.0, 10.0, 9.5, 1000, 9500.0],
            ["2026-12-11", 10.0, 10.8, 9.9, 10.5, 10.0, 2000, 21000.0],
            ["2026-12-14", 10.4, 10.6, 10.2, 10.3, 10.2, 3000, 31000.0],  # ex-div: preclose 10.2 < prev 10.5
        ]
    )
    out = A.extend_hfq_rows(raw, anchor, is_index=False)
    assert list(out.columns) == list(A.HFQ_COLUMNS)
    assert out["date"].tolist() == ["2026-12-11", "2026-12-14"]
    h1 = 100.0 * 10.5 / 10.0
    h2 = h1 * 10.3 / 10.2
    assert out["close"].tolist() == pytest.approx([h1, h2])
    s1, s2 = h1 / 10.5, h2 / 10.3
    assert out["open"].tolist() == pytest.approx([10.0 * s1, 10.4 * s2])
    assert out["high"].tolist() == pytest.approx([10.8 * s1, 10.6 * s2])
    assert out["low"].tolist() == pytest.approx([9.9 * s1, 10.2 * s2])
    assert out["volume"].tolist() == [2000.0, 3000.0]  # raw shares
    assert out["vwap"].tolist() == pytest.approx([21000 / 2000, 31000 / 3000])  # RAW vwap, not hfq-scaled
    assert (out["vwap"] < out["close"]).all()
    assert out["factor"].tolist() == [1.0, 1.0]


def test_hfq_seed_new_constituent_and_no_anchor_overlap():
    raw = _hfq_raw(
        [
            ["2026-12-10", 9.0, 10.0, 9.0, 10.0, np.nan, 1000, 9500.0],
            ["2026-12-11", 10.0, 10.8, 9.9, 10.5, 10.0, 2000, 21000.0],
        ]
    )
    out = A.extend_hfq_rows(raw, None, is_index=False)
    assert out["close"].tolist() == pytest.approx([10.0, 10.5])  # hfq[first] = close[first]
    assert out["open"].tolist() == pytest.approx([9.0, 10.0])


def test_hfq_index_rows_are_raw():
    raw = _hfq_raw(
        [["2026-12-11", 3990.0, 4010.0, 3980.0, 4000.0, 3995.0, 1.8e10, 4.0e11]]
    )
    out = A.extend_hfq_rows(raw, {"date": "2026-12-10", "close": 3995.0}, is_index=True)
    assert out.loc[0, "close"] == 4000.0 and out.loc[0, "open"] == 3990.0
    assert out.loc[0, "vwap"] == pytest.approx(4.0e11 / 1.8e10)
    assert out.loc[0, "volume"] == 1.8e10


def test_hfq_missing_preclose_uses_anchor_raw_close_else_raises():
    raw = _hfq_raw([["2026-12-11", 10.0, 10.8, 9.9, 10.5, np.nan, 2000, 21000.0]])
    out = A.extend_hfq_rows(raw, {"date": "2026-12-10", "close": 100.0, "raw_close": 10.0}, is_index=False)
    assert out.loc[0, "close"] == pytest.approx(105.0)
    with pytest.raises(ValueError):
        A.extend_hfq_rows(raw, {"date": "2026-12-10", "close": 100.0}, is_index=False)


def test_hfq_empty_inputs():
    raw = _hfq_raw([["2026-12-10", 1, 1, 1, 1, 1, 1, 1]])
    assert A.extend_hfq_rows(raw, {"date": "2026-12-10", "close": 1.0}, is_index=False).empty
    assert A.extend_hfq_rows(raw.iloc[0:0], None, is_index=False).empty


# ------------------------------------------------------------------------------ split guard
def test_detect_unannotated_split():
    df = make_raw_bars(["2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11"], [10.0, 10.2, 4.9, 5.0], prev_close=9.9)
    assert A.detect_unannotated_split(df, "SH600519") == ["2026-12-10"]
    annotated = make_raw_bars(
        ["2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11"],
        [10.0, 10.2, 4.9, 5.0],
        prev_close=9.9,
        preclose=[9.9, 10.0, 5.0, 4.9],
        preclose_source="corp_action",
    )
    assert A.detect_unannotated_split(annotated, "SH600519") == []


def test_detect_split_skips_ipo_window_indexes_and_limit_moves():
    ipo = make_raw_bars([f"2026-12-0{i}" for i in range(1, 8)], [10, 15, 22, 30, 12, 13, 5.0])
    assert A.detect_unannotated_split(ipo, "SH688001") == ["2026-12-07"]  # first 5 bars skipped
    idx = make_raw_bars(["2026-12-08", "2026-12-09"], [4000.0, 2000.0], prev_close=3990.0)
    assert A.detect_unannotated_split(idx, "SH000300") == []
    ok = make_raw_bars(["2026-12-08", "2026-12-09"], [10.0, 12.0], prev_close=9.9)  # +20% on STAR is legal
    assert A.detect_unannotated_split(ok, "SH688001") == []
    assert A.detect_unannotated_split(ok, "SH600519") == ["2026-12-09"]  # but not on the main board
