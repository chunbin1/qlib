import pandas as pd
import pytest

from cn_data_hub.providers.base import Capability, NotSupported, Provider, ProviderAuthError, ProviderError
from cn_data_hub.providers.fake import FakeProvider, make_raw_bars
from cn_data_hub.schema import RAW_BAR_COLUMNS, Constituents, InstrumentInfo, Snapshot, validate_raw_bars

DATES = ["2026-12-09", "2026-12-10", "2026-12-11"]


def test_make_raw_bars_schema_and_defaults():
    df = make_raw_bars(DATES, [10.0, 10.5, 10.4], prev_close=9.9)
    assert tuple(df.columns) == RAW_BAR_COLUMNS
    assert df["preclose"].tolist() == [9.9, 10.0, 10.5]
    assert (df["preclose_source"] == "prev_close").all() and df["is_final"].all()
    assert ((df["amount"] / df["volume"]) >= df["low"]).all() and ((df["amount"] / df["volume"]) <= df["high"]).all()
    first_ipo = make_raw_bars(DATES, [10.0, 10.5, 10.4])
    assert pd.isna(first_ipo.loc[0, "preclose"]) and first_ipo.loc[0, "preclose_source"] == "ipo"


def test_fake_is_a_provider_and_serves_filtered_bars():
    fp = FakeProvider("fake", bars={"SH688001": make_raw_bars(DATES, [10, 11, 12], prev_close=9.0)})
    assert isinstance(fp, Provider) and fp.available()
    res = fp.fetch_bars(["SH688001", "SH600000"], "2026-12-10", "2026-12-11")
    assert res.bars["SH688001"]["date"].tolist() == ["2026-12-10", "2026-12-11"]
    assert res.bars["SH600000"].empty  # unknown code -> empty, not failed
    assert res.failed == {} and res.source_by_code == {"SH688001": "fake"}
    assert fp.calls_to("fetch_bars") == [(("SH688001", "SH600000"), "2026-12-10", "2026-12-11")]


def test_fake_excludes_non_final_rows():
    df = make_raw_bars(DATES, [10, 11, 12], prev_close=9.0, is_final=[True, True, False])
    res = FakeProvider(bars={"SH688001": df}).fetch_bars(["SH688001"], "2026-12-01", "2026-12-31")
    assert res.bars["SH688001"]["date"].tolist() == DATES[:2]


def test_fake_failure_injection():
    fp = FakeProvider(
        bars={"SH688001": make_raw_bars(DATES, [10, 11, 12], prev_close=9.0)},
        fail_codes={"SH688002": "boom"},
        raise_on={"fetch_snapshots": ProviderAuthError("bad key")},
    )
    res = fp.fetch_bars(["SH688001", "SH688002"], "2026-12-01", "2026-12-31")
    assert res.failed == {"SH688002": "boom"} and "SH688001" in res.bars
    with pytest.raises(ProviderAuthError):
        fp.fetch_snapshots(["SH688001"])


def test_fake_capabilities_gate_methods():
    fp = FakeProvider(capabilities=[Capability.BARS])
    with pytest.raises(NotSupported):
        fp.fetch_universe()
    with pytest.raises(NotSupported):
        fp.fetch_constituents()
    with pytest.raises(NotSupported):
        fp.fetch_snapshots(["SH688001"])
    with pytest.raises(NotSupported):
        fp.fetch_trading_days("2026-12-01", "2026-12-31")


def test_fake_trading_days_explicit_or_from_index():
    assert FakeProvider(trading_days=DATES).fetch_trading_days("2026-12-10", "2026-12-31") == DATES[1:]
    idx = make_raw_bars(DATES, [1.0, 2.0, 3.0], prev_close=1.0)
    assert FakeProvider(bars={"SH000300": idx}).fetch_trading_days("2026-12-01", "2026-12-10") == DATES[:2]
    with pytest.raises(ProviderError):
        FakeProvider().fetch_trading_days("2026-12-01", "2026-12-10")


def test_fake_universe_constituents_snapshots():
    info = InstrumentInfo("SH688001", "x", None, False, "star")
    cons = Constituents(("SH600519",), {}, "2026-12-14", "fake", False)
    snap = Snapshot("SH688001", "x", "2026-12-14", "20261214150003", 1, 1, 1, 1, 1, 1, 1, 0.0, True)
    fp = FakeProvider(universe={"SH688001": info}, constituents=cons, snapshots={"SH688001": snap}, is_available=False)
    assert not fp.available()
    assert fp.fetch_universe("star") == {"SH688001": info} and fp.fetch_universe("chinext") == {}
    assert fp.fetch_constituents() is cons
    assert fp.fetch_snapshots(["SH688001", "SH688002"]) == {"SH688001": snap}
    with pytest.raises(ProviderError):
        FakeProvider().fetch_constituents()


# ------------------------------------------------------------------------------------------ schema
def test_validate_raw_bars_sorts_dedups_and_fills():
    df = pd.DataFrame(
        {
            "date": ["2026-12-11", "2026-12-10", "2026-12-10"],
            "open": [1, 1, 2],
            "high": [2, 2, 3],
            "low": [1, 1, 1],
            "close": [1.5, 1.5, 2.0],
            "volume": [10, 10, 20],
            "preclose": [1.0, 1.0, 1.5],
        }
    )
    out = validate_raw_bars(df)
    assert out["date"].tolist() == ["2026-12-10", "2026-12-11"]
    assert out.loc[0, "close"] == 2.0  # last duplicate wins
    assert tuple(out.columns) == RAW_BAR_COLUMNS
    assert out.loc[1, "pctChg"] == pytest.approx(50.0)
    assert out["is_final"].dtype == bool


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.drop(columns=["close"]),
        lambda d: d.assign(date="20261210"),
        lambda d: d.assign(close=0.0),
        lambda d: d.assign(volume=0.0),
        lambda d: d.assign(open=float("nan")),
    ],
)
def test_validate_raw_bars_rejects_bad_frames(mutate):
    base = pd.DataFrame({"date": ["2026-12-10"], "open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "volume": [1.0]})
    with pytest.raises(ValueError):
        validate_raw_bars(mutate(base))
    with pytest.raises(ValueError):
        validate_raw_bars(None)


def test_snapshot_legacy_quote_keys():
    snap = Snapshot("SH688001", "x", "2026-12-14", "20261214150003", 1.0, 2.0, 0.5, 1.5, 1.2, 100.0, 150.0, 25.0, True)
    q = snap.to_legacy_quote()
    assert set(q) == {"name", "date", "open", "high", "low", "close", "pre_close", "volume", "amount", "pct_chg", "timestamp"}
    assert q["pre_close"] == 1.2 and q["volume"] == 100.0
