from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from cn_data_hub.chain import ProviderChain
from cn_data_hub.providers import build_default_providers
from cn_data_hub.providers.base import Capability, ProviderAuthError, ProviderError, ProviderNotReady
from cn_data_hub.providers.fake import FakeProvider, make_raw_bars
from cn_data_hub.schema import Constituents, Snapshot

NOW = datetime(2026, 12, 15, 17, 0, tzinfo=ZoneInfo("Asia/Shanghai"))
D = ["2026-12-10", "2026-12-11", "2026-12-14"]
START, END = "2026-12-01", "2026-12-15"


def now_fn():
    return NOW


def idx_bars(dates=D):
    return make_raw_bars(dates, [4000.0 + i for i in range(len(dates))], prev_close=3990.0, volume=1e10)


def stock(dates=D, base=10.0, **kw):
    return make_raw_bars(dates, [base + i * 0.1 for i in range(len(dates))], prev_close=base - 0.1, **kw)


def fake(name, extra=None, dates=D, **kw):
    bars = {"SH000300": idx_bars(dates)}
    bars.update(extra or {})
    return FakeProvider(name, bars=bars, **kw)


def chain(*providers, **kw):
    return ProviderChain(list(providers), now_fn=now_fn, **kw)


# ----------------------------------------------------------------------------------------------- basics
def test_single_provider_serves_all_and_reports_sources():
    a = fake("a", {"SH688001": stock()})
    res = chain(a).daily_bars(["SH688001", "SH000300"], START, END)
    assert set(res.bars) == {"SH688001", "SH000300"} and res.failed == {}
    assert res.source_by_code == {"SH688001": "a", "SH000300": "a"}
    assert res.bars["SH688001"]["date"].tolist() == D


def test_duplicate_codes_and_empty_input():
    a = fake("a", {"SH688001": stock()})
    ch = chain(a)
    assert ch.daily_bars([], START, END).bars == {}
    res = ch.daily_bars(["SH688001", "SH688001"], START, END)
    assert list(res.bars) == ["SH688001"]


def test_describe_lists_only_available_providers_in_order():
    ch = chain(FakeProvider("hithink", is_available=False), FakeProvider("tencent"), FakeProvider("csindex"))
    assert ch.describe() == ["tencent", "csindex"]


def test_no_bars_provider_marks_everything_failed():
    res = chain(FakeProvider("x", capabilities=[Capability.SNAPSHOT])).daily_bars(["SH688001"], START, END)
    assert res.bars == {} and "no bars provider" in res.failed["SH688001"]


def test_non_final_rows_are_never_returned():
    df = stock(is_final=[True, True, False])
    res = chain(fake("a", {"SH688001": df})).daily_bars(["SH688001"], START, END)
    assert res.bars["SH688001"]["date"].tolist() == D[:2]


# ----------------------------------------------------------------------------------------------- failover
def test_failover_on_provider_exception_marks_unhealthy_once():
    a = FakeProvider("a", raise_on={"fetch_bars": RuntimeError("boom https://x.example/secret?sig=abc")})
    b = fake("b", {"SH688001": stock()})
    ch = chain(a, b)
    res = ch.daily_bars(["SH688001"], START, END)
    assert res.source_by_code["SH688001"] == "b" and res.failed == {}
    assert any(w.startswith("provider_unhealthy:a") for w in ch.warnings)
    assert all("secret" not in w and "sig=abc" not in w for w in ch.warnings)  # URLs scrubbed
    n_calls = len(a.calls_to("fetch_bars"))
    ch.daily_bars(["SH688001"], START, END)
    assert len(a.calls_to("fetch_bars")) == n_calls  # unhealthy provider skipped for the rest of the run


def test_auth_error_fails_over_with_auth_warning():
    a = FakeProvider("a", raise_on={"fetch_bars": ProviderAuthError("code=2003")})
    b = fake("b", {"SH688001": stock()})
    ch = chain(a, b)
    assert ch.daily_bars(["SH688001"], START, END).source_by_code["SH688001"] == "b"
    assert any(w.startswith("provider_auth_error:a") for w in ch.warnings)


def test_not_ready_provider_falls_over_without_being_marked_unhealthy():
    a = FakeProvider("a", raise_on={"fetch_bars": ProviderNotReady("3002")})
    b = fake("b", {"SH688001": stock()})
    ch = chain(a, b)
    res = ch.daily_bars(["SH688001"], START, END)
    assert res.source_by_code["SH688001"] == "b"
    assert not any(w.startswith("provider_unhealthy") for w in ch.warnings)
    assert "a" not in ch._unhealthy


def test_per_code_partial_failure_only_refetches_failed_codes():
    a = fake("a", {"SH688001": stock(), "SH688002": stock(base=20.0)}, fail_codes={"SH688002": "a-err"})
    b = fake("b", {"SH688001": stock(), "SH688002": stock(base=20.0)})
    res = chain(a, b, cross_check_sample=0).daily_bars(["SH688001", "SH688002"], START, END)
    assert res.source_by_code["SH688001"] == "a" and res.source_by_code["SH688002"] == "b"
    assert b.calls_to("fetch_bars")[0][0] == ("SH688002",)


def test_code_failed_everywhere_is_reported_with_all_errors_but_empty_is_not_failed():
    a = fake("a", {"SH688002": stock()}, fail_codes={"SH688001": "a-err"})
    b = fake("b", {"SH688002": stock()}, fail_codes={"SH688001": "b-err"})
    res = chain(a, b).daily_bars(["SH688001", "SH688002", "SH688003"], START, END)
    assert "a-err" in res.failed["SH688001"] and "b-err" in res.failed["SH688001"]
    assert "SH688001" not in res.bars
    assert res.bars["SH688003"].empty and "SH688003" not in res.failed  # unknown everywhere == suspended / unlisted


def test_empty_from_primary_is_retried_on_secondary():
    a = fake("a")
    b = fake("b", {"SH688001": stock()})
    res = chain(a, b, cross_check_sample=0).daily_bars(["SH688001"], START, END)
    assert res.source_by_code["SH688001"] == "b"


# ----------------------------------------------------------------------------------------------- cross-check
def test_cross_check_agreement_samples_secondary_and_keeps_primary():
    a = fake("a", {"SH688001": stock()})
    b = fake("b", {"SH688001": stock()})
    ch = chain(a, b)
    res = ch.daily_bars(["SH688001"], START, END)
    assert res.source_by_code["SH688001"] == "a" and ch.warnings == []
    assert b.calls_to("fetch_bars"), "secondary must be consulted for the cross-check"


def test_cross_check_disagreement_refetches_whole_batch_from_secondary():
    good = {"SH688001": stock(), "SH688002": stock(base=20.0)}
    bad = {k: v.assign(close=v["close"] * 1.01) for k, v in good.items()}  # 1% != 1e-4 tolerance
    a = FakeProvider("a", bars={"SH000300": idx_bars(), **bad})
    b = fake("b", good)
    ch = chain(a, b)
    res = ch.daily_bars(["SH688001", "SH688002"], START, END)
    assert set(res.source_by_code.values()) == {"b"}
    assert res.bars["SH688001"]["close"].tolist() == good["SH688001"]["close"].tolist()
    assert any(w.startswith("provider_disagreement:a vs b") for w in ch.warnings)
    assert "a" in ch._unhealthy


def test_cross_check_volume_disagreement_also_counts():
    good = {"SH688001": stock()}
    bad = {"SH688001": good["SH688001"].assign(volume=good["SH688001"]["volume"] * 100)}
    a = FakeProvider("a", bars={"SH000300": idx_bars(), **bad})
    b = fake("b", good)
    ch = chain(a, b)
    ch.daily_bars(["SH688001"], START, END)
    assert any("provider_disagreement" in w for w in ch.warnings)


def test_cross_check_minority_disagreement_below_threshold_is_tolerated():
    dates = [f"2026-12-{d:02d}" for d in range(1, 15) if d not in (5, 6, 12, 13)]  # 10 sessions
    base = stock(dates)
    wrong = base.copy()
    wrong.loc[3, "close"] *= 1.05  # 1 of 20 cells (5%) off
    a = FakeProvider("a", bars={"SH000300": idx_bars(dates), "SH688001": wrong})
    b = fake("b", {"SH688001": base}, dates=dates)
    ch = chain(a, b)
    res = ch.daily_bars(["SH688001"], START, END)
    assert res.source_by_code["SH688001"] == "a"
    assert not any("provider_disagreement" in w for w in ch.warnings)


def test_cross_check_secondary_down_is_a_warning_not_an_error():
    a = fake("a", {"SH688001": stock()})
    b = FakeProvider("b", raise_on={"fetch_bars": RuntimeError("down")})
    ch = chain(a, b)
    res = ch.daily_bars(["SH688001"], START, END)
    assert res.source_by_code["SH688001"] == "a" and res.failed == {}


def test_pick_sample_is_deterministic_and_prioritises_index_and_corp_actions():
    codes = [f"SH6880{i:02d}" for i in range(40)] + ["SH000300"]
    frames = {c: stock() for c in codes}
    frames["SH688030"] = make_raw_bars(D, [10, 11, 12], prev_close=9.0, preclose_source=["prev_close", "corp_action", "prev_close"])
    ch = chain(FakeProvider("a"), cross_check_sample=5)
    s1 = ch._pick_sample(frames, codes, START)
    s2 = ch._pick_sample(frames, list(reversed(codes)), START)
    assert s1 == s2 and len(s1) == 5 and len(set(s1)) == 5
    assert s1[0] == "SH000300" and "SH688030" in s1
    assert ch._pick_sample(frames, codes[:3], START) == sorted(codes[:3])
    assert chain(FakeProvider("a"), cross_check_sample=0)._pick_sample(frames, codes, START) == []


# ----------------------------------------------------------------------------------------------- tail fill
def test_tail_fill_appends_missing_final_day_from_secondary_and_rederives_seam():
    a_dates = D[:2]  # primary dump lacks 12-14
    a = FakeProvider("a", bars={"SH000300": idx_bars(D), "SH688001": stock(a_dates)})
    tail = make_raw_bars(D, [10.0, 10.1, 10.4], prev_close=9.9, source="b_kline")
    b = FakeProvider("b", bars={"SH000300": idx_bars(D), "SH688001": tail})
    ch = chain(a, b, cross_check_sample=0)
    res = ch.daily_bars(["SH688001"], START, END)
    df = res.bars["SH688001"]
    assert df["date"].tolist() == D
    assert res.source_by_code["SH688001"] == "a+b_kline"
    last = df.iloc[-1]
    assert last["source"] == "b_kline" and last["close"] == 10.4
    assert last["preclose"] == pytest.approx(10.1)  # a's last close at the seam
    assert not any(w.startswith("tail_unverified") for w in ch.warnings)


def test_tail_fill_confirmed_suspension_is_silent_and_unverified_warns():
    a = FakeProvider("a", bars={"SH000300": idx_bars(D), "SH688001": stock(D[:2])})
    b_ok = FakeProvider("b", bars={"SH000300": idx_bars(D), "SH688001": stock(D[:2])})  # also stops at 12-11
    ch = chain(a, b_ok, cross_check_sample=0)
    res = ch.daily_bars(["SH688001"], START, END)
    assert res.bars["SH688001"]["date"].tolist() == D[:2] and not ch.warnings
    # secondary cannot answer the stock -> primary data kept, warning raised
    b_bad = FakeProvider("b", bars={"SH000300": idx_bars(D)}, fail_codes={"SH688001": "nope"})
    ch2 = chain(a, b_bad, cross_check_sample=0)
    res2 = ch2.daily_bars(["SH688001"], START, END)
    assert res2.bars["SH688001"]["date"].tolist() == D[:2] and "SH688001" not in res2.failed
    assert any(w.startswith("tail_unverified") for w in ch2.warnings)


def test_tail_fill_skipped_with_warning_when_calendar_unknown():
    a = FakeProvider("a", bars={"SH688001": stock()})  # no SH000300 anywhere
    ch = chain(a)
    res = ch.daily_bars(["SH688001"], START, END)
    assert res.bars["SH688001"]["date"].tolist() == D
    assert any("tail_fill_skipped" in w for w in ch.warnings)


# ----------------------------------------------------------------------------------------------- trading days
def test_trading_days_union_of_final_index_bars():
    a = FakeProvider("a", bars={"SH000300": idx_bars(D[:2])})
    b = FakeProvider("b", bars={"SH000300": idx_bars(D)})
    assert chain(a, b).trading_days(START, END) == D


def test_trading_days_fall_back_to_schedule_excluding_today():
    sched = D + ["2026-12-15"]  # today is scheduled but not final at 17:00 per the schedule-only path
    a = FakeProvider("a", capabilities=[Capability.CALENDAR], trading_days=sched)
    assert chain(a).trading_days(START, END) == D


def test_trading_days_unavailable_returns_empty_with_warning():
    a = FakeProvider("a", raise_on={"fetch_bars": RuntimeError("x"), "fetch_trading_days": RuntimeError("y")})
    ch = chain(a)
    assert ch.trading_days(START, END) == []


def test_schedule_days_includes_today():
    a = FakeProvider("a", trading_days=D + ["2026-12-15"])
    assert chain(a).schedule_days("2026-12-14", END) == ["2026-12-14", "2026-12-15"]
    assert chain(FakeProvider("b", capabilities=[Capability.BARS])).schedule_days("2026-12-14", END) == []


# ----------------------------------------------------------------------------------------------- split guard
def _split_frames():
    dates = ["2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11"]
    unannotated = make_raw_bars(dates, [10.0, 10.1, 5.0, 5.1], prev_close=9.9)
    annotated = make_raw_bars(
        dates, [10.0, 10.1, 5.0, 5.1], prev_close=9.9, preclose=[9.9, 10.0, 10.1 / 2, 5.0],
        preclose_source=["prev_close", "prev_close", "corp_action", "prev_close"],
    )
    return dates, unannotated, annotated


def test_unannotated_split_is_resolved_via_secondary_or_fails_code():
    dates, unannotated, annotated = _split_frames()
    a = FakeProvider("a", bars={"SH000300": idx_bars(dates), "SH600519": unannotated})
    b = FakeProvider("b", bars={"SH000300": idx_bars(dates), "SH600519": annotated})
    res = chain(a, b, cross_check_sample=0).daily_bars(["SH600519"], START, END)
    df = res.bars["SH600519"]
    assert df.loc[df["date"] == "2026-12-10", "preclose"].iloc[0] == pytest.approx(5.05)
    assert df.loc[df["date"] == "2026-12-10", "preclose_source"].iloc[0] == "corp_action"
    assert res.failed == {}
    # without a corroborating secondary the code fails (never write a guessed factor)
    only_a = chain(FakeProvider("a", bars={"SH000300": idx_bars(dates), "SH600519": unannotated}))
    res2 = only_a.daily_bars(["SH600519"], START, END)
    assert "SH600519" in res2.failed and "unannotated_split" in res2.failed["SH600519"]
    assert "SH600519" not in res2.bars and "SH600519" not in res2.source_by_code


def test_qfq_fallback_rows_raise_a_warning():
    df = make_raw_bars(D, [10, 10.1, 10.2], prev_close=9.9, preclose_source=["prev_close", "qfq_fallback", "prev_close"])
    ch = chain(fake("a", {"SH688001": df}))
    ch.daily_bars(["SH688001"], START, END)
    assert any(w.startswith("qfq_fallback_used") for w in ch.warnings)


# ----------------------------------------------------------------------------------------------- snapshots / universe
def _snap(code, close=10.0):
    return Snapshot(code, "n", "2026-12-14", "20261214150003", 1, 1, 1, close, 1, 1, 1, 0, True)


def test_snapshots_prefer_tencent_and_merge_partial_results():
    hit = FakeProvider("hithink", snapshots={"SH688001": _snap("SH688001", 1.0), "SH688002": _snap("SH688002", 2.0)})
    tx = FakeProvider("tencent", snapshots={"SH688001": _snap("SH688001", 99.0)})
    out = chain(hit, tx).snapshots(["SH688001", "SH688002", "SH688003"])
    assert out["SH688001"].close == 99.0 and out["SH688002"].close == 2.0 and "SH688003" not in out


def test_snapshots_failover_on_error():
    bad = FakeProvider("tencent", raise_on={"fetch_snapshots": ProviderError("x")})
    ok = FakeProvider("hithink", snapshots={"SH688001": _snap("SH688001")})
    ch = chain(bad, ok)
    assert "SH688001" in ch.snapshots(["SH688001"])
    assert "tencent" in ch._unhealthy


def test_constituents_prefers_csindex_and_requires_something():
    good = Constituents(("SH600519",), {}, "2026-12-14", "csindex", False)
    other = Constituents(("SH000001",), {}, None, "other", False)
    ch = chain(FakeProvider("other", constituents=other), FakeProvider("csindex", constituents=good))
    assert ch.csi300_constituents() is good
    ch2 = chain(FakeProvider("csindex", raise_on={"fetch_constituents": ProviderError("x")}))
    with pytest.raises(ProviderError):
        ch2.csi300_constituents()
    cons = chain(FakeProvider("csindex", raise_on={"fetch_constituents": ProviderError("x")})).csi300_constituents(["sh600519"])
    assert cons.stale and cons.codes == ("SH600519",) and cons.source == "local"


def test_constituents_empty_primary_result_falls_through():
    empty = Constituents((), {}, None, "csindex", False)
    ch = chain(FakeProvider("csindex", constituents=empty))
    assert ch.csi300_constituents(["SH600519"]).stale is True


def test_universe_prefers_non_csindex_providers():
    from cn_data_hub.schema import InstrumentInfo

    i1 = {"SH688001": InstrumentInfo("SH688001", "hit", "2019-07-22", False, "star")}
    i2 = {"SH688001": InstrumentInfo("SH688001", "ak", None, False, "star")}
    ch = chain(FakeProvider("csindex", universe=i2), FakeProvider("hithink", universe=i1))
    assert ch.star_universe()["SH688001"].name == "hit"


# ----------------------------------------------------------------------------------------------- construction
def test_build_default_providers_default_and_env_override():
    names = [p.name for p in build_default_providers({})]
    assert names == ["hithink", "tencent", "csindex"]
    names = [p.name for p in build_default_providers({"CN_DATA_HUB_PROVIDERS": "tencent, hithink ,tushare"})]
    assert names == ["tencent", "hithink", "tushare", "csindex"]
    assert [p.name for p in build_default_providers({"CN_DATA_HUB_PROVIDERS": "tencent,tencent"})] == ["tencent", "csindex"]
    with pytest.raises(ValueError):
        build_default_providers({"CN_DATA_HUB_PROVIDERS": "baostock"})


def test_default_chain_without_keys_only_tencent_and_csindex(monkeypatch, tmp_path):
    monkeypatch.delenv("HITHINK_FINANCE_API_KEY", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))  # no ~/.config credentials
    ch = ProviderChain.default({"CN_DATA_HUB_PROVIDERS": "hithink,tencent"})
    assert "hithink" not in ch.describe() and "tencent" in ch.describe()
    assert [p.name for p in ch.providers][:2] == ["hithink", "tencent"]


# ----------------------------------------------------------------------------------------------- head guard (verifier #24)
H = ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"]


def test_head_truncated_by_primary_is_filled_from_secondary_with_seam_preclose():
    a = FakeProvider("a", bars={"SH000300": idx_bars(H), "SH688001": stock(H[1:])})  # a dropped 12-01
    full = make_raw_bars(H, [10.0, 10.1, 10.2, 10.3], prev_close=9.9, source="b_kline")
    b = FakeProvider("b", bars={"SH000300": idx_bars(H), "SH688001": full})
    ch = chain(a, b, cross_check_sample=0)
    res = ch.daily_bars(["SH688001"], "2026-12-01", "2026-12-04")
    df = res.bars["SH688001"]
    assert df["date"].tolist() == H
    assert df.loc[df["date"] == "2026-12-02", "preclose"].iloc[0] == pytest.approx(10.0)  # b's 12-01 close
    assert df.loc[df["date"] == "2026-12-02", "preclose_source"].iloc[0] == "prev_close"
    assert df["date"].is_monotonic_increasing and df["date"].is_unique
    assert res.source_by_code["SH688001"] == "b_kline+a"
    assert any(w.startswith("head_filled:b") for w in ch.warnings)
    assert not any(w.startswith("head_unverified") for w in ch.warnings)


def test_head_gap_legit_short_frames_are_confirmed_silently_by_a_clean_secondary():
    a = FakeProvider("a", bars={"SH000300": idx_bars(H), "SH688001": stock(H[2:])})  # IPO / halted at window head
    b = FakeProvider("b", bars={"SH000300": idx_bars(H), "SH688001": stock(H[2:])})
    ch = chain(a, b, cross_check_sample=0)
    res = ch.daily_bars(["SH688001"], "2026-12-01", "2026-12-04")
    assert res.bars["SH688001"]["date"].tolist() == H[2:]
    assert ch.warnings == []


def test_head_gap_unverifiable_raises_warning_but_keeps_data():
    a = FakeProvider("a", bars={"SH000300": idx_bars(H), "SH688001": stock(H[1:])})
    b = FakeProvider("b", bars={"SH000300": idx_bars(H)}, fail_codes={"SH688001": "down"})
    ch = chain(a, b, cross_check_sample=0)
    res = ch.daily_bars(["SH688001"], "2026-12-01", "2026-12-04")
    assert res.bars["SH688001"]["date"].tolist() == H[1:] and res.failed == {}
    assert any(w.startswith("head_unverified") for w in ch.warnings)


def test_head_guard_also_covers_the_index_itself():
    a = FakeProvider("a", bars={"SH000300": idx_bars(H[1:])})
    b = FakeProvider("b", bars={"SH000300": idx_bars(H)})
    res = chain(a, b, cross_check_sample=0).daily_bars(["SH000300"], "2026-12-01", "2026-12-04")
    assert res.bars["SH000300"]["date"].tolist() == H
