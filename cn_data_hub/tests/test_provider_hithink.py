import logging
import math
import pandas as pd
import pytest

from cn_data_hub.providers.base import Capability, NotSupported, ProviderAuthError, ProviderError, ProviderNotReady
from cn_data_hub.providers.hithink import BASE_URL, HithinkProvider, load_api_key
from cn_data_hub.tests.conftest import hithink_adj_parquet, hithink_daily_parquet, ms_of

KEY = "sk-test-SECRET-key-0123456789"
URL_DAILY = "https://s3.example.invalid/daily-k-10d.parquet?X-Amz-Signature=SIGSECRET"
URL_ADJ = "https://s3.example.invalid/adj.parquet?X-Amz-Signature=SIGSECRET2"
AFTER_CLOSE = "2026-12-15 16:00"
INTRADAY = "2026-12-15 11:00"


def ok(data):
    return {"code": 0, "message": "success", "request_id": "r", "data": data}


def err(code, message="m"):
    return {"code": code, "message": message, "request_id": "r", "data": None}


class Server:
    """Scriptable fake of the Hithink REST + presigned download."""

    def __init__(self):
        self.routes = {}  # path -> body | callable(params) | list (consumed in order)
        self.blobs = {}
        self.requests = []  # (path, params, headers)
        self.downloads = []
        self.sleeps = []

    def http_get(self, url, params, headers, timeout):
        assert url.startswith(BASE_URL)
        path = url[len(BASE_URL) :]
        self.requests.append((path, dict(params or {}), dict(headers)))
        r = self.routes[path]
        if isinstance(r, list):
            r = r.pop(0)
        if callable(r):
            r = r(params)
        if isinstance(r, Exception):
            raise r
        return r

    def download(self, url, timeout):
        self.downloads.append(url)
        return self.blobs[url]

    def paths(self):
        return [p for p, _, _ in self.requests]

    def provider(self, **kw):
        return HithinkProvider(api_key=KEY, http_get=self.http_get, download=self.download, sleep=self.sleeps.append, **kw)


def dump_server(daily_rows, adj_rows=()):
    s = Server()
    s.routes["/api/dump/market-dumps/daily-k-10d/download-url"] = ok({"presigned_url": URL_DAILY, "presigned_url_expires_at": "x"})
    s.routes["/api/dump/market-dumps/adjustment-factors/download-url"] = ok({"presigned_url": URL_ADJ})
    s.blobs[URL_DAILY] = hithink_daily_parquet(daily_rows)
    s.blobs[URL_ADJ] = hithink_adj_parquet(list(adj_rows))
    return s


def row(code, date, close, vol, amount, op=None, hi=None, lo=None):
    return (code, date, op or close, hi or close * 1.01, lo or close * 0.99, close, vol, amount)


DAILY = [
    row("688617.SH", "2026-12-09", 300.0, 1_000_000, 300_000_000.0),
    row("688617.SH", "2026-12-10", 307.87, 1_419_054, 435_877_676.23),
    row("688617.SH", "2026-12-11", 304.83, 1_076_474, 330_351_975.86),
    row("688617.SH", "2026-12-14", 303.52, 1_210_466, 371_670_744.69),
    row("601328.SH", "2026-12-09", 8.71, 170_000_000, 1_480_000_000.0),
    row("601328.SH", "2026-12-10", 8.74, 178_880_251, 1_558_908_073.22),
    row("601328.SH", "2026-12-11", 8.64, 179_832_808, 1_552_105_261.70),
    row("601328.SH", "2026-12-14", 8.51, 179_614_549, 1_526_841_639.49),
]
ADJ = [("601328.SH", "2026-12-11", 0.17, 0.0, 0.0, 0.0), ("688617.SH", "2025-06-19", 1.75, 0.45, 0.0, 0.0)]


# --------------------------------------------------------------------------------------- credentials
def test_load_api_key_env_wins_over_file(tmp_path):
    f = tmp_path / "credentials.env"
    f.write_text("HITHINK_FINANCE_API_KEY=from-file\n")
    assert load_api_key({"HITHINK_FINANCE_API_KEY": " from-env "}, f) == "from-env"
    assert load_api_key({}, f) == "from-file"


@pytest.mark.parametrize(
    "content,expected",
    [
        ('# c\nOTHER=1\nHITHINK_FINANCE_API_KEY="quoted-key"\n', "quoted-key"),
        ("export HITHINK_FINANCE_API_KEY='single'\n", "single"),
        ("HITHINK_FINANCE_API_KEY=plain=with=equals\n", "plain=with=equals"),
        ("  HITHINK_FINANCE_API_KEY =  spaced  \n", "spaced"),
        ("HITHINK_FINANCE_API_KEY=\n", None),
        ("TUSHARE_TOKEN=abc\n", None),
        ("", None),
    ],
)
def test_credentials_file_parsing(tmp_path, content, expected):
    f = tmp_path / "credentials.env"
    f.write_text(content)
    assert load_api_key({}, f) == expected


def test_missing_credentials_file_and_unavailable_provider(tmp_path):
    assert load_api_key({}, tmp_path / "nope.env") is None
    p = HithinkProvider(env={}, credentials_path=tmp_path / "nope.env")
    assert not p.available()
    with pytest.raises(ProviderAuthError):
        p.fetch_bars(["SH688617"], "2026-12-01", "2026-12-14")


def test_repr_and_str_never_contain_the_key():
    p = HithinkProvider(api_key=KEY)
    assert KEY not in repr(p) and KEY not in str(p) and "<set>" in repr(p)
    assert "<unset>" in repr(HithinkProvider(env={}, credentials_path="/nonexistent/x.env"))


def test_capabilities():
    p = HithinkProvider(api_key=KEY)
    assert p.capabilities == frozenset({Capability.BARS, Capability.CALENDAR, Capability.UNIVERSE})
    with pytest.raises(NotSupported):
        p.fetch_snapshots(["SH688617"])
    with pytest.raises(NotSupported):
        p.fetch_constituents()


# --------------------------------------------------------------------------------------- envelope handling
def test_envelope_ok_sends_api_key_header():
    s = Server()
    s.routes["/x"] = ok({"v": 1})
    assert s.provider()._api("/x", {"a": 1}) == {"v": 1}
    assert s.requests[0][2] == {"X-api-key": KEY} and s.requests[0][1] == {"a": 1}


def test_4001_exponential_backoff_then_success():
    s = Server()
    s.routes["/x"] = [err(4001), err(4001), ok({"v": 2})]
    assert s.provider()._api("/x") == {"v": 2}
    assert s.sleeps == [1.0, 2.0]


def test_4001_exhausted_after_three_retries():
    s = Server()
    s.routes["/x"] = [err(4001)] * 4
    with pytest.raises(ProviderError, match="rate limited"):
        s.provider()._api("/x")
    assert s.sleeps == [1.0, 2.0, 4.0] and len(s.requests) == 4


@pytest.mark.parametrize("code", [3002, 4040])
def test_not_ready_codes(code):
    s = Server()
    s.routes["/x"] = err(code)
    with pytest.raises(ProviderNotReady):
        s.provider()._api("/x")


@pytest.mark.parametrize("code", [2001, 2002, 2003, 2004])
def test_auth_codes(code):
    s = Server()
    s.routes["/x"] = err(code, f"denied {KEY}")
    with pytest.raises(ProviderAuthError) as ei:
        s.provider()._api("/x")
    assert KEY not in str(ei.value)


def test_unknown_code_is_provider_error_with_scrubbed_message():
    s = Server()
    s.routes["/x"] = err(5001, "upstream https://internal.example/path?sig=abc failed")
    with pytest.raises(ProviderError) as ei:
        s.provider()._api("/x")
    assert "sig=abc" not in str(ei.value) and "<url>" in str(ei.value) and "5001" in str(ei.value)


def test_non_dict_response_rejected():
    s = Server()
    s.routes["/x"] = lambda p: ["list"]
    with pytest.raises(ProviderError):
        s.provider()._api("/x")


# --------------------------------------------------------------------------------------- bars via dump
def test_dump_path_maps_units_preclose_and_drops_intraday(cn_dt):
    s = dump_server(DAILY + [row("688617.SH", "2026-12-15", 305.0, 500_000, 1.5e8)], ADJ)
    res = s.provider().fetch_bars(["SH688617", "SH601328"], "2026-12-10", "2026-12-15", now=cn_dt(INTRADAY))
    assert res.failed == {}
    a, b = res.bars["SH688617"], res.bars["SH601328"]
    assert a["date"].tolist() == ["2026-12-10", "2026-12-11", "2026-12-14"]  # intraday 12-15 dropped, seed row trimmed
    assert a["volume"].tolist() == [1_419_054.0, 1_076_474.0, 1_210_466.0]  # shares, no lot conversion
    assert a["amount"].iloc[0] == pytest.approx(435_877_676.23)
    assert a["preclose"].tolist() == [300.0, 307.87, 304.83]
    assert (a["source"] == "hithink").all() and res.source_by_code == {"SH688617": "hithink", "SH601328": "hithink"}
    # 601328 ex-div 0.17 on 12-11 -> exchange rule preclose 8.57
    r = b[b["date"] == "2026-12-11"].iloc[0]
    assert r["preclose"] == pytest.approx(8.57) and r["preclose_source"] == "corp_action"
    assert b[b["date"] == "2026-12-14"]["preclose"].iloc[0] == pytest.approx(8.64)
    # old (2025) event for 688617 is irrelevant to the window
    assert (a["preclose_source"] == "prev_close").all()


def test_dump_includes_today_when_final(cn_dt):
    s = dump_server(DAILY + [row("688617.SH", "2026-12-15", 305.0, 500_000, 1.5e8)], ADJ)
    df = s.provider().fetch_bars(["SH688617"], "2026-12-10", "2026-12-15", now=cn_dt(AFTER_CLOSE)).bars["SH688617"]
    assert df["date"].iloc[-1] == "2026-12-15"


def batch_rows_body(rows_by_code):
    """historical-batch responder serving ``{thscode: [(date, close, volume), ...]}``."""

    def body(params):
        groups = []
        for t in params["thscodes"].split(","):
            items = [
                {"date_ms": ms_of(d), "open_price": c, "high_price": c * 1.01, "low_price": c * 0.99, "close_price": c, "volume": v, "turnover": c * v}
                for (d, c, v) in rows_by_code.get(t, [])
            ]
            groups.append({"thscode": t, "timestamp": 1, "item": items})
        return ok({"interval": "1d", "adjust": "none", "item": groups})

    return body


def test_dump_not_covering_start_never_truncates_the_head(cn_dt):
    # regression (verifier #24): dump_min=12-09 > start=12-04 must NOT return a window that silently starts later
    s = dump_server(DAILY, ADJ)
    rows = [("2026-12-01", 295.0, 900_000), ("2026-12-02", 296.0, 900_000), ("2026-12-03", 298.0, 900_000), ("2026-12-04", 299.0, 900_000), ("2026-12-09", 300.0, 1_000_000)]
    s.routes["/api/a-share/prices/historical-batch"] = batch_rows_body({"688617.SH": rows})
    df = s.provider().fetch_bars(["SH688617"], "2026-12-02", "2026-12-14", now=cn_dt(AFTER_CLOSE)).bars["SH688617"]
    assert df["date"].tolist() == ["2026-12-02", "2026-12-03", "2026-12-04", "2026-12-09"]
    assert df["preclose"].tolist() == [295.0, 296.0, 298.0, 299.0]  # seeded by the pre-start lookback row
    assert "/api/a-share/prices/historical-batch" in s.paths()


def test_start_equal_to_dump_min_has_no_seed_so_uses_deep_path(cn_dt):
    s = dump_server(DAILY, ADJ)
    s.routes["/api/a-share/prices/historical-batch"] = batch_rows_body({"688617.SH": [("2026-12-08", 299.0, 1), ("2026-12-09", 300.0, 1_000_000)]})
    df = s.provider().fetch_bars(["SH688617"], "2026-12-09", "2026-12-09", now=cn_dt(AFTER_CLOSE)).bars["SH688617"]
    assert df["date"].tolist() == ["2026-12-09"] and df["preclose"].iloc[0] == 299.0


def test_codes_without_seed_row_in_dump_are_resolved_via_deep_path_only_for_those(cn_dt):
    # 688999 first appears in the dump on 12-11 (IPO or resumed after a long halt) -> no preclose seed in dump
    daily = DAILY + [row("688999.SH", "2026-12-11", 50.0, 1_000_000, 50_000_000.0), row("688999.SH", "2026-12-14", 51.0, 1_000_000, 51_000_000.0)]
    s = dump_server(daily, ADJ)
    s.routes["/api/a-share/prices/historical-batch"] = batch_rows_body(
        {"688999.SH": [("2026-12-11", 50.0, 1_000_000), ("2026-12-14", 51.0, 1_000_000)]}
    )
    res = s.provider().fetch_bars(["SH688617", "SH688999"], "2026-12-10", "2026-12-14", now=cn_dt(AFTER_CLOSE))
    batch = [q for p, q, _ in s.requests if p.endswith("historical-batch")]
    assert len(batch) == 1 and batch[0]["thscodes"] == "688999.SH"  # only the seedless code
    assert res.bars["SH688617"]["preclose"].iloc[0] == 300.0  # served from the dump
    new = res.bars["SH688999"]
    assert math.isnan(new["preclose"].iloc[0]) and new["preclose_source"].iloc[0] == "ipo"  # genuinely first bar
    assert new["preclose"].iloc[1] == 50.0


def test_code_absent_from_dump_is_clean_empty_without_extra_requests(cn_dt):
    s = dump_server(DAILY, ADJ)
    res = s.provider().fetch_bars(["SH688617", "SH688555"], "2026-12-10", "2026-12-14", now=cn_dt(AFTER_CLOSE))
    assert res.bars["SH688555"].empty and res.failed == {}
    assert "/api/a-share/prices/historical-batch" not in s.paths()


def test_dump_is_downloaded_once_and_cached(cn_dt):
    s = dump_server(DAILY, ADJ)
    p = s.provider()
    p.fetch_bars(["SH688617"], "2026-12-10", "2026-12-14", now=cn_dt(AFTER_CLOSE))
    p.fetch_bars(["SH601328"], "2026-12-10", "2026-12-14", now=cn_dt(AFTER_CLOSE))
    assert s.downloads.count(URL_DAILY) == 1 and s.downloads.count(URL_ADJ) == 1


def test_codes_missing_from_dump_are_empty_not_failed(cn_dt):
    s = dump_server(DAILY, ADJ)
    res = s.provider().fetch_bars(["SH688999"], "2026-12-10", "2026-12-14", now=cn_dt(AFTER_CLOSE))
    assert res.bars["SH688999"].empty and res.failed == {}


def test_unresolvable_corp_action_fails_only_that_code(cn_dt):
    adj = ADJ + [("688617.SH", "2026-12-11", 999.0, 0.0, 0.0, 0.0)]  # dividend > price
    s = dump_server(DAILY, adj)
    res = s.provider().fetch_bars(["SH688617", "SH601328"], "2026-12-10", "2026-12-14", now=cn_dt(AFTER_CLOSE))
    assert "SH688617" in res.failed and "unresolved corporate action" in res.failed["SH688617"]
    assert "SH601328" in res.bars


def test_dump_never_logs_or_raises_secrets(cn_dt, caplog):
    caplog.set_level(logging.DEBUG)
    s = dump_server(DAILY, ADJ)
    s.provider().fetch_bars(["SH688617"], "2026-12-10", "2026-12-14", now=cn_dt(AFTER_CLOSE))
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "dump:daily-k-10d rows=8" in text and "dump:adjustment-factors rows=2" in text
    for secret in (KEY, "SIGSECRET", "s3.example", "X-Amz", "presigned"):
        assert secret not in text


def test_download_failure_does_not_leak_presigned_url(cn_dt):
    s = dump_server(DAILY, ADJ)

    def bad_download(url, timeout):
        raise RuntimeError(f"403 for {url}")

    p = HithinkProvider(api_key=KEY, http_get=s.http_get, download=bad_download, sleep=lambda x: None)
    with pytest.raises(Exception) as ei:
        p.fetch_bars(["SH688617"], "2026-12-10", "2026-12-14", now=cn_dt(AFTER_CLOSE))
    assert "SIGSECRET" not in str(ei.value) and "s3.example" not in str(ei.value)


def test_corrupt_parquet_is_provider_error_without_url(cn_dt):
    s = dump_server(DAILY, ADJ)
    s.blobs[URL_DAILY] = b"not parquet"
    with pytest.raises(ProviderError) as ei:
        s.provider().fetch_bars(["SH688617"], "2026-12-10", "2026-12-14", now=cn_dt(AFTER_CLOSE))
    assert "SIGSECRET" not in str(ei.value)


def test_missing_presigned_url_is_provider_error(cn_dt):
    s = dump_server(DAILY, ADJ)
    s.routes["/api/dump/market-dumps/daily-k-10d/download-url"] = ok({})
    with pytest.raises(ProviderError, match="no download url"):
        s.provider().fetch_bars(["SH688617"], "2026-12-10", "2026-12-14", now=cn_dt(AFTER_CLOSE))


# --------------------------------------------------------------------------------------- historical-batch path
def batch_body(params):
    groups = []
    for t in params["thscodes"].split(","):
        items = [
            {"date_ms": ms_of(d), "open_price": c, "high_price": c * 1.01, "low_price": c * 0.99, "close_price": c, "volume": v, "turnover": c * v}
            for (code, d, c, v) in [("688617.SH", "2026-12-01", 290.0, 900_000), ("688617.SH", "2026-12-10", 307.87, 1_419_054), ("688617.SH", "2026-12-11", 304.83, 1_076_474)]
            if code == t
        ]
        if t != "999999.SH":
            groups.append({"thscode": t, "timestamp": 1, "item": items})
    return ok({"interval": "1d", "adjust": "none", "item": groups})


def test_gap_beyond_dump_uses_historical_batch_in_chunks_of_ten(cn_dt):
    s = dump_server(DAILY, ADJ)  # dump starts 12-09; request starts 2026-10-01 -> beyond tolerance
    s.routes["/api/a-share/prices/historical-batch"] = batch_body
    codes = ["SH688617"] + [f"SH6880{i:02d}" for i in range(1, 12)] + ["SH999999"]  # 13 codes
    res = s.provider().fetch_bars(codes, "2026-10-01", "2026-12-14", now=cn_dt(AFTER_CLOSE))
    batch_reqs = [(p, q) for p, q, _ in s.requests if p.endswith("historical-batch")]
    assert len(batch_reqs) == 2
    assert all(len(q["thscodes"].split(",")) <= 10 and q["adjust"] == "none" and q["interval"] == "1d" for _, q in batch_reqs)
    df = res.bars["SH688617"]
    assert df["date"].tolist() == ["2026-12-01", "2026-12-10", "2026-12-11"]
    assert df["preclose"].tolist()[1:] == [290.0, 307.87]
    assert res.bars["SH999999"].empty and res.failed == {}
    assert "/api/dump/market-dumps/daily-k/download-url" not in s.paths()


def test_batch_chunk_error_fails_only_that_chunk_auth_error_propagates(cn_dt):
    s = dump_server(DAILY, ADJ)
    calls = {"n": 0}

    def body(params):
        calls["n"] += 1
        return err(5001, "boom") if "SH688020".replace("SH", "") + ".SH" in params["thscodes"] else batch_body(params)

    s.routes["/api/a-share/prices/historical-batch"] = body
    codes = [f"SH6880{i:02d}" for i in range(1, 21)]  # 2 chunks; second contains 688020
    res = s.provider().fetch_bars(codes, "2026-10-01", "2026-12-14", now=cn_dt(AFTER_CLOSE))
    assert set(res.failed) == {f"SH6880{i:02d}" for i in range(11, 21)}
    assert all("5001" in v for v in res.failed.values())
    assert {f"SH6880{i:02d}" for i in range(1, 11)} <= set(res.bars)

    s.routes["/api/a-share/prices/historical-batch"] = err(2003)
    with pytest.raises(ProviderAuthError):
        s.provider().fetch_bars(codes, "2026-10-01", "2026-12-14", now=cn_dt(AFTER_CLOSE))


def test_dump_not_ready_falls_back_to_batch(cn_dt):
    s = dump_server(DAILY, ADJ)
    s.routes["/api/dump/market-dumps/daily-k-10d/download-url"] = err(3002)
    s.routes["/api/a-share/prices/historical-batch"] = batch_body
    res = s.provider().fetch_bars(["SH688617"], "2026-12-01", "2026-12-14", now=cn_dt(AFTER_CLOSE))
    assert res.bars["SH688617"]["date"].tolist() == ["2026-12-01", "2026-12-10", "2026-12-11"]


def test_batch_not_ready_yields_empty_not_failure(cn_dt):
    s = dump_server(DAILY, ADJ)
    s.routes["/api/a-share/prices/historical-batch"] = err(3002)
    res = s.provider().fetch_bars(["SH688617"], "2026-10-01", "2026-12-14", now=cn_dt(AFTER_CLOSE))
    assert res.bars["SH688617"].empty and res.failed == {}


def test_huge_requests_use_full_history_dump_with_code_filter(cn_dt, monkeypatch):
    s = dump_server(DAILY, ADJ)
    s.routes["/api/dump/market-dumps/daily-k/download-url"] = ok({"presigned_url": URL_ADJ + "full"})
    s.blobs[URL_ADJ + "full"] = hithink_daily_parquet(DAILY)
    codes = ["SH688617", "SH601328"] + [f"SZ00{i:04d}" for i in range(1, 1600)]
    res = s.provider().fetch_bars(codes, "2026-10-01", "2026-12-14", now=cn_dt(AFTER_CLOSE))
    assert "/api/dump/market-dumps/daily-k/download-url" in s.paths()
    assert "/api/a-share/prices/historical-batch" not in s.paths()
    assert res.bars["SH688617"]["date"].iloc[-1] == "2026-12-14"


# --------------------------------------------------------------------------------------- index / calendar / universe
def test_index_uses_index_endpoint_and_drops_intraday(cn_dt):
    s = Server()
    items = [
        {"date_ms": ms_of("2026-12-11"), "open_price": 4017.0, "high_price": 4030.0, "low_price": 3980.0, "close_price": 3989.75, "volume": 2.277975e10, "turnover": 4.699e11},
        {"date_ms": ms_of("2026-12-14"), "open_price": 3990.0, "high_price": 4005.0, "low_price": 3985.0, "close_price": 3998.25, "volume": 1.873911e10, "turnover": 4.046e11},
        {"date_ms": ms_of("2026-12-15"), "open_price": 3995.0, "high_price": 4000.0, "low_price": 3990.0, "close_price": 3993.29, "volume": 5.0e9, "turnover": 1.0e11},
    ]
    s.routes["/api/a-share-index/prices/historical"] = ok({"timestamp": 1, "adjust": None, "item": items})
    res = s.provider().fetch_bars(["SH000300"], "2026-12-14", "2026-12-15", now=cn_dt(INTRADAY))
    df = res.bars["SH000300"]
    assert df["date"].tolist() == ["2026-12-14"] and df["preclose"].iloc[0] == 3989.75
    assert df["volume"].iloc[0] == pytest.approx(1.873911e10)  # shares, as published
    assert s.requests[0][1]["thscode"] == "000300.SH"
    assert "/api/dump/market-dumps/daily-k-10d/download-url" not in s.paths()  # index never touches stock dumps


def test_index_empty_and_errors(cn_dt):
    s = Server()
    s.routes["/api/a-share-index/prices/historical"] = ok({"item": []})
    p = s.provider()
    assert p.fetch_bars(["SH000300"], "2026-12-14", "2026-12-14", now=cn_dt(AFTER_CLOSE)).bars["SH000300"].empty
    s.routes["/api/a-share-index/prices/historical"] = err(5001, "x")
    res = p.fetch_bars(["SH000300"], "2026-12-14", "2026-12-14", now=cn_dt(AFTER_CLOSE))
    assert "SH000300" in res.failed and "SH000300" not in res.bars
    s.routes["/api/a-share-index/prices/historical"] = err(2004)
    with pytest.raises(ProviderAuthError):
        p.fetch_bars(["SH000300"], "2026-12-14", "2026-12-14", now=cn_dt(AFTER_CLOSE))


def test_trading_days_schedule_parsing():
    s = Server()
    s.routes["/api/a-share/calendar/trading-days"] = ok(
        {"timestamp": 1, "item": [{"date_ms": 1, "date": d} for d in ("20261209", "20261210", "20261215", "bad")]}
    )
    assert s.provider().fetch_trading_days("2026-12-10", "2026-12-15") == ["2026-12-10", "2026-12-15"]


def _tickers(n_pad):
    items = [{"thscode": f"{600000 + i}.SH", "ticker": str(600000 + i), "name": f"主板{i}", "exchange": "SH", "asset_type": "a-share", "list_date": "2001-01-01", "end_date": None} for i in range(n_pad)]
    items += [
        {"thscode": "688001.SH", "ticker": "688001", "name": "华兴源创", "list_date": "2019-07-22", "end_date": None},
        {"thscode": "688002.SH", "ticker": "688002", "name": "*ST睿创", "list_date": "2019-07-22", "end_date": None},
        {"thscode": "688003.SH", "ticker": "688003", "name": "已退市", "list_date": "2019-07-22", "end_date": "2025-01-01"},
        {"thscode": "689009.SH", "ticker": "689009", "name": "九号公司-WD", "list_date": None, "end_date": None},
        {"thscode": "garbage", "name": "x"},
    ]
    return items


def test_star_universe_pagination_filter_and_st():
    s = Server()
    items = _tickers(1000)  # 1005 total -> 2 pages of 1000
    s.routes["/api/meta/tickers/list"] = lambda p: ok({"item": items[int(p["offset"]) : int(p["offset"]) + int(p["limit"])]})
    uni = s.provider().fetch_universe("star")
    assert list(uni) == ["SH688001", "SH688002", "SH689009"]  # delisted + junk + other boards excluded
    assert uni["SH688001"].list_date == "2019-07-22" and uni["SH689009"].list_date is None
    assert uni["SH688002"].is_st and not uni["SH688001"].is_st and uni["SH688001"].board == "star"
    assert [q["offset"] for p, q, _ in s.requests if p == "/api/meta/tickers/list"] == [0, 1000]
    assert all(q["asset_type"] == "a-share" for p, q, _ in s.requests)
    assert len(s.provider().fetch_universe("all")) == 1003  # all boards, delisted/junk still excluded


def test_universe_empty_is_error():
    s = Server()
    s.routes["/api/meta/tickers/list"] = ok({"item": []})
    with pytest.raises(ProviderError):
        s.provider().fetch_universe("star")


# --------------------------------------------------------------------------------------- live smoke (opt-in)
@pytest.mark.live
def test_live_smoke_calendar_and_index_read_only():
    p = HithinkProvider()
    if not p.available():
        pytest.skip("no Hithink key configured")
    days = p.fetch_trading_days("2026-01-01", "2026-12-31")
    assert days and days == sorted(days)
    res = p.fetch_bars(["SH000300"], "2026-12-01", "2026-12-14")
    assert not res.bars["SH000300"].empty
