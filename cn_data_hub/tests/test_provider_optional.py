import pandas as pd
import pytest

from cn_data_hub.providers.base import Capability, NotSupported, ProviderAuthError, ProviderError
from cn_data_hub.providers.csindex import CsindexConstituentsProvider
from cn_data_hub.providers.tushare import TushareProvider
from cn_data_hub.schema import RAW_BAR_COLUMNS


# ------------------------------------------------------------------------------------------ csindex
def cons_frame(n=300, asof="2026-12-14"):
    rows = []
    for i in range(n):
        if i % 2 == 0:
            rows.append((asof, "000300", "沪深300", "CSI 300", f"{600000 + i}", f"沪{i}", "x", "上海证券交易所", "SSE"))
        else:
            rows.append((asof, "000300", "沪深300", "CSI 300", f"{i:06d}", f"深{i}", "x", "深圳证券交易所", "SZSE"))
    return pd.DataFrame(rows, columns=["日期", "指数代码", "指数名称", "指数英文名称", "成分券代码", "成分券名称", "成分券英文名称", "交易所", "交易所英文名称"])


def test_csindex_constituents_mapping():
    calls = []
    p = CsindexConstituentsProvider(cons_fetcher=lambda sym: calls.append(sym) or cons_frame())
    assert p.available() and p.capabilities == frozenset({Capability.CONSTITUENTS, Capability.UNIVERSE})
    cons = p.fetch_constituents("csi300")
    assert calls == ["000300"]
    assert len(cons.codes) == 300 and cons.asof == "2026-12-14" and cons.source == "csindex" and not cons.stale
    assert "SH600000" in cons.codes and "SZ000001" in cons.codes and list(cons.codes) == sorted(cons.codes)
    assert cons.names["SH600000"] == "沪0"


def test_csindex_asof_compact_date_and_dedup():
    df = cons_frame(300, "20261214")
    df = pd.concat([df, df.iloc[:3]], ignore_index=True)
    cons = CsindexConstituentsProvider(cons_fetcher=lambda s: df).fetch_constituents()
    assert cons.asof == "2026-12-14" and len(cons.codes) == 300


@pytest.mark.parametrize(
    "frame",
    [pd.DataFrame(), cons_frame(100), cons_frame(300).drop(columns=["交易所"])],
)
def test_csindex_rejects_empty_short_or_malformed(frame):
    with pytest.raises(ProviderError):
        CsindexConstituentsProvider(cons_fetcher=lambda s: frame).fetch_constituents()


def test_csindex_fetch_error_and_unknown_index():
    def boom(sym):
        raise ConnectionError("net down https://x.example/y")

    with pytest.raises(ProviderError) as ei:
        CsindexConstituentsProvider(cons_fetcher=boom).fetch_constituents()
    assert "ConnectionError" in str(ei.value)
    with pytest.raises(NotSupported):
        CsindexConstituentsProvider(cons_fetcher=lambda s: cons_frame()).fetch_constituents("hsi")


def test_csindex_star_universe_fallback():
    df = pd.DataFrame({"code": ["688001", "600519", "689009", "300750"], "name": ["华兴源创", "贵州茅台", "*ST九号", "宁德时代"]})
    uni = CsindexConstituentsProvider(cons_fetcher=lambda s: cons_frame(), names_fetcher=lambda: df).fetch_universe("star")
    assert list(uni) == ["SH688001", "SH689009"] and uni["SH689009"].is_st
    with pytest.raises(NotSupported):
        CsindexConstituentsProvider(names_fetcher=lambda: df).fetch_universe("main_sh")


# ------------------------------------------------------------------------------------------ tushare
class FakePro:
    def __init__(self):
        self.calls = []

    def daily(self, ts_code, start_date, end_date):
        self.calls.append(("daily", ts_code, start_date, end_date))
        if ts_code == "688001.SH":
            raise RuntimeError("quota")
        # vol in lots, amount in thousand yuan
        return pd.DataFrame(
            {
                "ts_code": ts_code,
                "trade_date": ["20261211", "20261214"],
                "open": [8.6, 8.64],
                "high": [8.68, 8.65],
                "low": [8.58, 8.50],
                "close": [8.64, 8.51],
                "pre_close": [8.57, 8.64],
                "vol": [1798328.0, 1796145.0],
                "amount": [1552105.26, 1526842.0],
            }
        )

    def index_daily(self, ts_code, start_date, end_date):
        self.calls.append(("index_daily", ts_code, start_date, end_date))
        return pd.DataFrame(
            {
                "ts_code": ts_code,
                "trade_date": ["20261214"],
                "open": [3990.0],
                "high": [4005.0],
                "low": [3985.0],
                "close": [3998.25],
                "pre_close": [3989.75],
                "vol": [187391100.0],
                "amount": [404644600.0],
            }
        )

    def trade_cal(self, exchange, start_date, end_date, is_open):
        return pd.DataFrame({"cal_date": ["20261211", "20261214"]})


def test_tushare_unavailable_without_token_or_package(monkeypatch):
    assert not TushareProvider(env={}).available()
    assert "<unset>" in repr(TushareProvider(env={}))
    with pytest.raises(ProviderAuthError):
        TushareProvider(env={}).fetch_bars(["SH600000"], "2026-12-01", "2026-12-14")


def test_tushare_token_never_in_repr():
    p = TushareProvider(token="tok-SECRET")
    assert "tok-SECRET" not in repr(p)


def test_tushare_bars_lots_to_shares_exchange_preclose_and_per_code_failure(cn_dt):
    p = TushareProvider(pro=FakePro())
    assert p.available()
    res = p.fetch_bars(["SH601328", "SH000300", "SH688001"], "2026-12-01", "2026-12-14", now=cn_dt("2026-12-15 16:00"))
    df = res.bars["SH601328"]
    assert tuple(df.columns) == RAW_BAR_COLUMNS and df["source"].eq("tushare").all()
    assert df["volume"].tolist() == [179_832_800.0, 179_614_500.0]
    assert df["amount"].iloc[1] == pytest.approx(1_526_842_000.0)
    assert df["preclose"].tolist() == [8.57, 8.64] and df["preclose_source"].eq("exchange").all()
    assert res.bars["SH000300"]["volume"].iloc[0] == pytest.approx(1.873911e10)
    assert "quota" in res.failed["SH688001"] and "SH688001" not in res.bars
    assert ("index_daily", "000300.SH", "20261201", "20261214") in p._pro.calls


def test_tushare_drops_today_before_final_and_trading_days(cn_dt):
    p = TushareProvider(pro=FakePro())
    res = p.fetch_bars(["SH601328"], "2026-12-01", "2026-12-14", now=cn_dt("2026-12-14 11:00"))
    assert res.bars["SH601328"]["date"].tolist() == ["2026-12-11"]
    assert p.fetch_trading_days("2026-12-01", "2026-12-14") == ["2026-12-11", "2026-12-14"]
    with pytest.raises(NotSupported):
        p.fetch_snapshots(["SH601328"])
