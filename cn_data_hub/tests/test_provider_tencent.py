import json
import math

import pandas as pd
import pytest

from cn_data_hub.providers.base import Capability, NotSupported, ProviderError
from cn_data_hub.providers.tencent import TencentProvider, parse_corp_action, parse_quote_text
from cn_data_hub.tests.conftest import FIXTURES, kline_text, quote_line

AFTER_CLOSE = "2026-12-15 16:00"
INTRADAY = "2026-12-15 11:00"


class FakeHttp:
    """Route Tencent requests to canned texts; records calls."""

    def __init__(self, klines=None, quotes=None):
        self.klines = klines or {}  # (tx_code, mode) -> text | Exception
        self.quotes = quotes  # callable(url) -> text | str
        self.calls = []

    def __call__(self, url, params=None, timeout=12.0, encoding="utf-8"):
        self.calls.append((url, params))
        if "newfqkline" in url:
            tx, _, rest = params["param"].partition(",day,")
            mode = rest.split(",")[-1]
            v = self.klines.get((tx, mode))
            if v is None:
                v = self.klines.get((tx, ""))
            if isinstance(v, Exception):
                raise v
            return v
        assert url.startswith("https://qt.gtimg.cn/q=")
        out = self.quotes(url) if callable(self.quotes) else self.quotes
        if isinstance(out, Exception):
            raise out
        return out


def provider(http):
    return TencentProvider(http_get=http, sleep=lambda s: None, max_workers=2)


def fx(name):
    return (FIXTURES / name).read_text(encoding="utf-8")


# ----------------------------------------------------------------------------------- corp action parsing
@pytest.mark.parametrize(
    "meta,expected",
    [
        ({"FHcontent": "10转4.5股, 10派17.5元", "fh_sh": "17.5"}, {"div_ps": 1.75, "bonus_ps": 0.45, "rights_ps": 0.0, "rights_px": 0.0}),
        ({"FHcontent": "10派8元", "fh_sh": "8"}, {"div_ps": 0.8, "bonus_ps": 0.0, "rights_ps": 0.0, "rights_px": 0.0}),
        ({"FHcontent": "10派1.3元"}, {"div_ps": 0.13, "bonus_ps": 0.0, "rights_ps": 0.0, "rights_px": 0.0}),
        ({"FHcontent": "10送3股转2股派1元"}, {"div_ps": 0.1, "bonus_ps": 0.5, "rights_ps": 0.0, "rights_px": 0.0}),
        ({"FHcontent": "10配3股,配股价5.2元"}, {"div_ps": 0.0, "bonus_ps": 0.0, "rights_ps": 0.3, "rights_px": 5.2}),
        ({"FHcontent": "", "fh_sh": "2.5"}, {"div_ps": 0.25, "bonus_ps": 0.0, "rights_ps": 0.0, "rights_px": 0.0}),
    ],
)
def test_parse_corp_action(meta, expected):
    got = parse_corp_action(meta)
    assert got == pytest.approx(expected)


@pytest.mark.parametrize("meta", [None, {}, "x", {"FHcontent": ""}, {"FHcontent": "不分配不转增"}, {"FHcontent": "10配3股"}])
def test_parse_corp_action_unusable(meta):
    assert parse_corp_action(meta) is None


# ----------------------------------------------------------------------------------- kline: STAR shares
def test_star_shares_intraday_row_dropped_and_sources(cn_dt):
    http = FakeHttp({("sh688617", ""): fx("tencent_kline_star.txt")})
    res = provider(http).fetch_bars(["SH688617"], "2026-12-10", "2026-12-15", now=cn_dt(INTRADAY))
    df = res.bars["SH688617"]
    assert res.failed == {} and res.source_by_code == {"SH688617": "tencent_kline"}
    assert df["date"].tolist() == ["2026-12-10", "2026-12-11", "2026-12-14"]  # 12-15 intraday dropped
    assert (df["source"] == "tencent_kline").all() and df["is_final"].all()
    assert df["volume"].tolist() == [1419054.0, 1076474.0, 1210466.0]  # STAR already shares
    assert df["amount"].iloc[0] == pytest.approx(435_877_700.0)
    # preclose = previous close; first requested row seeded from lookback row (12-09 close 300)
    assert df["preclose"].tolist() == [300.0, 307.87, 304.83]
    assert (df["preclose_source"] == "prev_close").all()
    # request used raw mode with lookback before `start`
    p = http.calls[0][1]["param"]
    assert p.startswith("sh688617,day,2026-11-20,2026-12-15,320,") and p.endswith(",")


def test_star_final_after_1535_includes_today_only_when_flag_set(cn_dt):
    http = FakeHttp({("sh688617", ""): fx("tencent_kline_star.txt")})
    df = provider(http).fetch_bars(["SH688617"], "2026-12-10", "2026-12-15", now=cn_dt("2026-12-15 15:36")).bars["SH688617"]
    # row[9] == '' => provider says not complete => still dropped even after 15:35
    assert df["date"].iloc[-1] == "2026-12-14"
    rows = json.loads(fx("tencent_kline_star.txt").split("=", 1)[1])["data"]["sh688617"]["day"]
    rows[-1][9] = "0.00"
    http2 = FakeHttp({("sh688617", ""): kline_text("sh688617", rows)})
    df2 = provider(http2).fetch_bars(["SH688617"], "2026-12-10", "2026-12-15", now=cn_dt("2026-12-15 15:36")).bars["SH688617"]
    assert df2["date"].iloc[-1] == "2026-12-15"
    df3 = provider(http2).fetch_bars(["SH688617"], "2026-12-10", "2026-12-15", now=cn_dt("2026-12-15 15:34")).bars["SH688617"]
    assert df3["date"].iloc[-1] == "2026-12-14"


# ----------------------------------------------------------------------------------- kline: main board lots + corp action
def test_main_board_lots_and_row6_corp_action_derives_exact_preclose(cn_dt):
    http = FakeHttp({("sh601328", ""): fx("tencent_kline_main.txt")})
    df = provider(http).fetch_bars(["SH601328"], "2026-12-10", "2026-12-14", now=cn_dt(AFTER_CLOSE)).bars["SH601328"]
    assert df["volume"].tolist() == [178_880_300.0, 179_832_800.0, 179_614_500.0]  # lots * 100
    assert df["date"].tolist() == ["2026-12-10", "2026-12-11", "2026-12-14"]
    row = df[df["date"] == "2026-12-11"].iloc[0]
    assert row["preclose_source"] == "corp_action"
    assert row["preclose"] == pytest.approx(8.57)  # 8.74 - 0.17 (10派1.7元)
    assert df[df["date"] == "2026-12-14"]["preclose"].iloc[0] == pytest.approx(8.64)
    assert df[df["date"] == "2026-12-10"]["preclose_source"].iloc[0] == "prev_close"


def test_index_volume_lots_to_shares_and_no_corp_logic(cn_dt):
    rows = [
        ["2026-12-10", "3995.0", "4016.95", "4020.0", "3990.0", "179053800.00", {}, "", "4357422.00", "0.00"],
        ["2026-12-11", "4017.0", "3989.75", "4030.0", "3980.0", "227797500.00", {}, "", "4699116.00", "0.00"],
    ]
    http = FakeHttp({("sh000300", ""): kline_text("sh000300", rows)})
    df = provider(http).fetch_bars(["SH000300"], "2026-12-11", "2026-12-11", now=cn_dt(AFTER_CLOSE)).bars["SH000300"]
    assert df["volume"].iloc[0] == pytest.approx(2.277975e10)
    assert df["preclose"].iloc[0] == 4016.95


def test_suspended_and_invalid_rows_are_dropped(cn_dt):
    rows = [
        ["2026-12-09", "10", "10", "10", "10", "0.00", {}, "0", "0.00", "0.00"],  # suspended
        ["2026-12-10", "10", "10.5", "10.6", "9.9", "1000000.00", {}, "1", "1050.00", "0.00"],
        ["2026-12-11", "x", "oops", "1", "1", "1", {}, "", "", ""],
    ]
    http = FakeHttp({("sh688001", ""): kline_text("sh688001", rows)})
    df = provider(http).fetch_bars(["SH688001"], "2026-12-01", "2026-12-14", now=cn_dt(AFTER_CLOSE)).bars["SH688001"]
    assert df["date"].tolist() == ["2026-12-10"]
    assert math.isnan(df["preclose"].iloc[0]) and df["preclose_source"].iloc[0] == "ipo"


def test_empty_series_and_unknown_code(cn_dt):
    http = FakeHttp({("sh688999", ""): fx("tencent_kline_none.txt")})
    res = provider(http).fetch_bars(["SH688999"], "2026-12-01", "2026-12-14", now=cn_dt(AFTER_CLOSE))
    assert res.bars["SH688999"].empty and res.failed == {} and res.source_by_code == {}


def test_unit_ambiguity_fails_only_that_code(cn_dt):
    bad = [["2026-12-10", "300", "300", "310", "290", "1000000.00", {}, "1", "50.00", "0.00"]]  # vwap = 5 yuan
    good = json.loads(fx("tencent_kline_star.txt").split("=", 1)[1])["data"]["sh688617"]["day"]
    http = FakeHttp({("sh688001", ""): kline_text("sh688001", bad), ("sh688617", ""): kline_text("sh688617", good)})
    res = provider(http).fetch_bars(["SH688001", "SH688617"], "2026-12-10", "2026-12-14", now=cn_dt(AFTER_CLOSE))
    assert "ambiguous volume unit" in res.failed["SH688001"]
    assert "SH688617" in res.bars and "SH688001" not in res.bars


# ----------------------------------------------------------------------------------- qfq fallback
def _star_rows(unparsed_meta=None, close_on_event=150.0):
    return [
        ["2026-12-09", "300", "300.00", "302", "297", "1000000.00", {}, "1", "30000.00", "0.00"],
        ["2026-12-10", "150", f"{close_on_event:.2f}", "152", "148", "2000000.00", unparsed_meta or {}, "1", "30000.00", "0.00"],
    ]


def test_unparsed_corp_meta_uses_qfq_ratio_and_flags_source(cn_dt):
    meta = {"cqr": "2026-12-10", "FHcontent": "10转10股", "fh_sh": ""}  # 转 present -> parsed, no fallback
    http = FakeHttp({("sh688001", ""): kline_text("sh688001", _star_rows(meta))})
    df = provider(http).fetch_bars(["SH688001"], "2026-12-09", "2026-12-10", now=cn_dt(AFTER_CLOSE)).bars["SH688001"]
    assert df["preclose_source"].iloc[1] == "corp_action" and df["preclose"].iloc[1] == 150.0

    weird = {"cqr": "2026-12-10", "FHcontent": "实施资本公积转增(详见公告)", "fh_sh": ""}  # not parseable
    qfq_rows = [
        ["2026-12-09", "150", "150.00", "151", "148", "1", {}, "", "", ""],  # adjusted by 1/2
        ["2026-12-10", "150", "150.00", "152", "148", "1", {}, "", "", ""],
    ]
    http = FakeHttp({("sh688001", ""): kline_text("sh688001", _star_rows(weird)), ("sh688001", "qfq"): kline_text("sh688001", qfq_rows, "qfqday")})
    df = provider(http).fetch_bars(["SH688001"], "2026-12-09", "2026-12-10", now=cn_dt(AFTER_CLOSE)).bars["SH688001"]
    assert df["preclose_source"].iloc[1] == "qfq_fallback"
    assert df["preclose"].iloc[1] == pytest.approx(150.0)  # qprev(150) * raw(150) / qcur(150)


def test_unannotated_split_triggers_qfq_and_missing_qfq_fails_code(cn_dt):
    pre_days = ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07", "2026-12-08", "2026-12-09"]
    rows = [[d, "300", "300.00", "302", "297", "1000000.00", {}, "1", "30000.00", "0.00"] for d in pre_days]
    rows.append(["2026-12-10", "150", "150.00", "152", "148", "2000000.00", {}, "1", "30000.00", "0.00"])
    qfq_rows = [[d, "150", "150.00", "151", "148", "1", {}, "", "", ""] for d in pre_days + ["2026-12-10"]]
    # 300 -> 150 on STAR is -50%: beyond the 20% limit => unannotated split
    http = FakeHttp({("sh688001", ""): kline_text("sh688001", rows), ("sh688001", "qfq"): kline_text("sh688001", qfq_rows, "qfqday")})
    df = provider(http).fetch_bars(["SH688001"], "2026-12-09", "2026-12-10", now=cn_dt(AFTER_CLOSE)).bars["SH688001"]
    assert df["preclose_source"].iloc[1] == "qfq_fallback" and df["preclose"].iloc[1] == pytest.approx(150.0)
    http_bad = FakeHttp({("sh688001", ""): kline_text("sh688001", rows), ("sh688001", "qfq"): kline_text("sh688001", [], "qfqday")})
    res = provider(http_bad).fetch_bars(["SH688001"], "2026-12-09", "2026-12-10", now=cn_dt(AFTER_CLOSE))
    assert "SH688001" not in res.bars and "unresolved" in res.failed["SH688001"]


# ----------------------------------------------------------------------------------- errors / retries / chunking
def test_http_errors_retry_then_fail_code_without_leaking_urls(cn_dt):
    calls = []
    sleeps = []

    def http(url, params=None, timeout=12.0, encoding="utf-8"):
        calls.append(url)
        raise RuntimeError("connect failed https://proxy.finance.qq.com/secret?token=zzz")

    p = TencentProvider(http_get=http, sleep=sleeps.append, max_attempts=3)
    res = p.fetch_bars(["SH688001"], "2026-12-01", "2026-12-14", now=cn_dt(AFTER_CLOSE))
    assert len(calls) == 3 and sleeps == [0.35, 0.7]
    err = res.failed["SH688001"]
    assert "token=zzz" not in err and "<url>" in err and "failed" in err


def test_retry_succeeds_on_second_attempt(cn_dt):
    state = {"n": 0}
    text = fx("tencent_kline_star.txt")

    def http(url, params=None, timeout=12.0, encoding="utf-8"):
        state["n"] += 1
        if state["n"] == 1:
            raise TimeoutError("slow")
        return text

    res = TencentProvider(http_get=http, sleep=lambda s: None).fetch_bars(["SH688617"], "2026-12-10", "2026-12-14", now=cn_dt(AFTER_CLOSE))
    assert res.failed == {} and len(res.bars["SH688617"]) == 3


def test_malformed_payload_fails_code(cn_dt):
    http = FakeHttp({("sh688001", ""): "garbage without json"})
    res = provider(http).fetch_bars(["SH688001"], "2026-12-01", "2026-12-14", now=cn_dt(AFTER_CLOSE))
    assert "missing JSON" in res.failed["SH688001"]


def test_long_windows_are_chunked_and_merged(cn_dt):
    seen = []

    def http(url, params=None, timeout=12.0, encoding="utf-8"):
        tx, _, rest = params["param"].partition(",day,")
        s, e = rest.split(",")[:2]
        seen.append((s, e))
        return kline_text(tx, [[e, "10", "10.5", "10.6", "9.9", "1000000.00", {}, "1", "1050.00", "0.00"]])

    res = provider(http).fetch_bars(["SH688001"], "2024-01-02", "2026-12-14", now=cn_dt(AFTER_CLOSE))
    assert len(seen) >= 3 and seen[0][1] == "2026-12-14"
    assert all(s <= e for s, e in seen)
    assert len(res.bars["SH688001"]) == len(seen)  # one row per chunk, de-duplicated by date


# ----------------------------------------------------------------------------------- snapshots
def test_parse_quote_text_fixture_and_unlisted_lines():
    q = parse_quote_text(fx("tencent_quote_mixed.txt"))
    assert set(q) == {"SH688617", "SH601328", "SH000300"}
    assert q["SH688617"]["name"] == "泽璟制药-U" and q["SH688617"]["pre_close"] == 304.83
    assert parse_quote_text('v_pv_none_match="1";') == {}
    assert parse_quote_text("") == {}
    assert parse_quote_text('v_sh688617="1~short~688617";') == {}


def test_snapshots_units_post_close_and_legacy_quote():
    http = FakeHttp(quotes=fx("tencent_quote_mixed.txt"))
    snaps = provider(http).fetch_snapshots(["SH688617", "SH601328", "SH000300"])
    s = snaps["SH688617"]
    assert s.volume == 1_210_466 and s.is_post_close and s.date == "2026-12-14" and s.timestamp == "20261214150003"
    assert s.preclose == 304.83 and s.amount == pytest.approx(371_670_700.0)
    assert snaps["SH601328"].volume == 179_614_500  # lots -> shares
    assert snaps["SH000300"].volume == pytest.approx(1.873911e10)  # index lots -> shares
    legacy = s.to_legacy_quote()
    assert legacy["pre_close"] == 304.83 and legacy["name"] == "泽璟制药-U"


def test_snapshot_intraday_is_not_post_close_and_bad_rows_skipped():
    text = "\n".join(
        [
            quote_line("sh688617", "泽璟制药-U", 303.0, 304.83, 1000.0, 30.0, ts="20261215111500", high=305.0, low=301.0),
            quote_line("sh688001", "华兴源创", 20.0, 20.0, 0.0, 0.0, ts="20261215111500"),  # suspended: vol 0
            quote_line("sh688002", "睿创微纳", 50.0, 50.0, 1000.0, 99999.0, ts="20261215111500", high=51.0, low=49.0),  # unit-ambiguous
        ]
    )
    snaps = provider(FakeHttp(quotes=text)).fetch_snapshots(["SH688617", "SH688001", "SH688002", "SH688003"])
    assert set(snaps) == {"SH688617"} and snaps["SH688617"].is_post_close is False
    assert provider(FakeHttp(quotes="")).fetch_snapshots([]) == {}


def test_snapshots_batching_and_total_failure():
    urls = []

    def quotes(url):
        urls.append(url)
        return ""

    codes = [f"SH688{i:03d}" for i in range(1, 131)]
    provider(FakeHttp(quotes=quotes)).fetch_snapshots(codes)
    assert len(urls) == 3  # 60 + 60 + 10
    with pytest.raises(ProviderError):
        provider(FakeHttp(quotes=RuntimeError("down"))).fetch_snapshots(["SH688001"])


# ----------------------------------------------------------------------------------- universe / calendar
def test_star_universe_range_scan():
    def quotes(url):
        codes = url.split("q=")[1].split(",")
        lines = []
        if "sh688001" in codes:
            lines.append(quote_line("sh688001", "华兴源创", 20.0, 19.5, 1000, 20.0))
        if "sh688002" in codes:
            lines.append(quote_line("sh688002", "*ST睿创", 0.0, 10.0, 0, 0.0))  # named, preclose>0 -> included
        if "sh689009" in codes:
            lines.append(quote_line("sh689009", "九号公司-WD", 30.0, 29.0, 1000, 30.0))
        return "\n".join(lines) if lines else 'v_pv_none_match="1";'

    uni = provider(FakeHttp(quotes=quotes)).fetch_universe("star")
    assert list(uni) == ["SH688001", "SH688002", "SH689009"]
    assert uni["SH688002"].is_st and not uni["SH688001"].is_st and uni["SH689009"].board == "star"
    assert uni["SH688001"].list_date is None
    with pytest.raises(NotSupported):
        provider(FakeHttp(quotes=quotes)).fetch_universe("chinext")


def test_star_universe_incomplete_scan_raises():
    state = {"n": 0}

    def quotes(url):
        state["n"] += 1
        if state["n"] == 5:
            return RuntimeError("one batch down")
        return ""

    with pytest.raises(ProviderError):
        TencentProvider(http_get=FakeHttp(quotes=quotes), sleep=lambda s: None, max_attempts=1).fetch_universe("star")


def test_trading_days_from_index_kline_plus_post_close_snapshot(cn_dt, monkeypatch):
    import cn_data_hub.providers.tencent as T

    rows = [
        ["2026-12-10", "3995", "4016.95", "4020", "3990", "179053800.00", {}, "", "4357422.00", "0.00"],
        ["2026-12-11", "4017", "3989.75", "4030", "3980", "227797500.00", {}, "", "4699116.00", "0.00"],
        ["2026-12-14", "3990", "3998.25", "4005", "3985", "187391100.00", {}, "", "4046446.00", "0.00"],
    ]
    http = FakeHttp({("sh000300", ""): kline_text("sh000300", rows)}, quotes=fx("tencent_quote_mixed.txt"))
    monkeypatch.setattr(T, "cn_now", lambda: cn_dt("2026-12-14 17:00"))
    days = provider(http).fetch_trading_days("2026-12-01", "2026-12-14")
    assert days == ["2026-12-10", "2026-12-11", "2026-12-14"]


def test_capabilities_and_available():
    p = TencentProvider()
    assert p.available() and p.name == "tencent"
    assert p.capabilities == frozenset({Capability.BARS, Capability.SNAPSHOT, Capability.CALENDAR, Capability.UNIVERSE})
    with pytest.raises(NotSupported):
        p.fetch_constituents()


def test_returned_frames_satisfy_schema(cn_dt):
    from cn_data_hub.schema import RAW_BAR_COLUMNS, validate_raw_bars

    http = FakeHttp({("sh601328", ""): fx("tencent_kline_main.txt")})
    df = provider(http).fetch_bars(["SH601328"], "2026-12-10", "2026-12-14", now=cn_dt(AFTER_CLOSE)).bars["SH601328"]
    assert tuple(df.columns) == RAW_BAR_COLUMNS
    pd.testing.assert_frame_equal(df, validate_raw_bars(df))


@pytest.mark.live
def test_live_smoke_tencent_read_only():
    from cn_data_hub.calendar import cn_now

    p = TencentProvider()
    res = p.fetch_bars(["SH688617", "SH000300"], "2026-12-01", cn_now().strftime("%Y-%m-%d"))
    assert res.failed == {} and not res.bars["SH688617"].empty
    snaps = p.fetch_snapshots(["SH688617"])
    assert snaps["SH688617"].volume > 0
