import pytest

from cn_data_hub import universe as U
from cn_data_hub.chain import ProviderChain
from cn_data_hub.providers.base import ProviderError
from cn_data_hub.providers.fake import FakeProvider
from cn_data_hub.schema import Constituents, InstrumentInfo


@pytest.mark.parametrize(
    "name,expected",
    [("*ST某某", True), ("ST华微", True), ("st lower", True), ("N泽璟", False), ("某某退", True), ("贵州茅台", False), ("", False), (None, False)],
)
def test_is_st_name(name, expected):
    assert U.is_st_name(name) is expected


def test_star_scan_codes_cover_both_blocks():
    codes = U.star_scan_codes()
    assert len(codes) == 1998
    assert codes[0] == "SH688001" and codes[998] == "SH688999"
    assert codes[999] == "SH689001" and codes[-1] == "SH689999"
    assert len(set(codes)) == len(codes)


def _info(code, name, lst=None):
    return InstrumentInfo(code, name, lst, False, "star")


def test_discover_star_universe_recomputes_st_and_board():
    uni = {"SH688001": _info("SH688001", "ST华兴", "2019-07-22"), "SH688002": _info("SH688002", "睿创微纳", "2019-07-22")}
    chain = ProviderChain([FakeProvider("fake", universe=uni)])
    got = U.discover_star_universe(chain)
    assert got["SH688001"].is_st is True and got["SH688002"].is_st is False
    assert got["SH688002"].board == "star" and got["SH688001"].list_date == "2019-07-22"


def test_discover_star_universe_empty_when_all_providers_fail():
    chain = ProviderChain([FakeProvider("fake", raise_on={"fetch_universe": ProviderError("x")})])
    assert U.discover_star_universe(chain) == {}
    assert any("universe_unavailable" in w for w in chain.warnings)


def test_new_ipo_candidates_sorted_by_list_date():
    uni = {
        "SH688001": _info("SH688001", "a", "2019-07-22"),
        "SH688900": _info("SH688900", "new2", "2026-12-10"),
        "SH688901": _info("SH688901", "new1", "2026-12-01"),
        "SH688902": _info("SH688902", "nodate", None),
    }
    cands = U.new_ipo_candidates(uni, ["sh688001"])
    assert [c.code for c in cands] == ["SH688901", "SH688900", "SH688902"]


def test_merge_names():
    uni = {"SH688001": _info("SH688001", "新名"), "SH688002": _info("SH688002", "")}
    assert U.merge_names({"SH688001": "旧名", "SH688003": "保留"}, uni) == {"SH688001": "新名", "SH688003": "保留"}


def test_fetch_csi300_constituents_fallback_local_is_stale():
    chain = ProviderChain([FakeProvider("csindex", raise_on={"fetch_constituents": ProviderError("down")})])
    cons = U.fetch_csi300_constituents(chain, ["sh600519", "SZ000001"])
    assert cons.stale is True and cons.source == "local" and cons.codes == ("SH600519", "SZ000001")


def test_fetch_csi300_constituents_primary():
    good = Constituents(("SH600519",), {"SH600519": "贵州茅台"}, "2026-12-14", "csindex", False)
    chain = ProviderChain([FakeProvider("csindex", constituents=good)])
    assert U.fetch_csi300_constituents(chain) is good
