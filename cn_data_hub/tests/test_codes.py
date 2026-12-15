import pytest

from cn_data_hub import codes as C


def test_roundtrip_conversions():
    assert C.to_tencent("SH688617") == "sh688617"
    assert C.to_ths("SH688617") == "688617.SH"
    assert C.from_ths("688617.SH") == "SH688617"
    assert C.from_ths("000001.sz") == "SZ000001"
    for c in ("SH688617", "SZ000001", "BJ430047", "SH000300"):
        assert C.from_ths(C.to_ths(c)) == c
        assert C.normalize_code(C.to_tencent(c)) == c


def test_normalize_rejects_garbage():
    for bad in ("688617", "XX688617", "SH68861", "SHABCDEF", ""):
        with pytest.raises(ValueError):
            C.normalize_code(bad)
    with pytest.raises(ValueError):
        C.from_ths("688617")


def test_from_csindex():
    assert C.from_csindex("000001", "深圳证券交易所") == "SZ000001"
    assert C.from_csindex("600519", "上海证券交易所") == "SH600519"
    assert C.from_csindex("1", "深圳证券交易所") == "SZ000001"
    with pytest.raises(ValueError):
        C.from_csindex("600519", "火星交易所")


def test_board_and_star():
    assert C.board("SH688617") == "star" and C.is_star("SH689009")
    assert not C.is_star("SH600519") and not C.is_star("SZ688001")
    assert C.board("SZ300750") == "chinext" and C.board("SZ301001") == "chinext"
    assert C.board("SH600519") == "main_sh" and C.board("SZ000001") == "main_sz"
    assert C.board("SZ002594") == "main_sz"
    assert C.board("BJ430047") == "bj"
    assert C.board("SH000300") == "index" and C.board("SZ399006") == "index"
    # SZ000001 is a stock, SH000001 an index
    assert not C.is_index("SZ000001") and C.is_index("SH000001")


def test_limit_pct():
    assert C.limit_pct("SH688617") == 20.0
    assert C.limit_pct("SZ300750") == 20.0
    assert C.limit_pct("SH600519") == 10.0
    assert C.limit_pct("SH600519", is_st=True) == 5.0
    assert C.limit_pct("BJ430047") == 30.0
    assert C.limit_pct("SH000300") == 0.0


# -------------------------------------------------------------------------------- volume guard
def test_guard_star_shares():
    # STAR reports shares: vwap = amount / vol within [low, high]
    shares, m = C.normalize_volume_to_shares("SH688617", 1_210_466, 303.52, 371_670_744.69, 301.0, 309.0)
    assert m == 1.0 and shares == 1_210_466


def test_guard_main_board_lots():
    shares, m = C.normalize_volume_to_shares("SH601328", 1_788_803, 8.74, 1_558_908_073.22, 8.65, 8.80)
    assert m == 100.0 and shares == 178_880_300


def test_guard_detects_vendor_unit_flip_on_any_board():
    # a main board vendor suddenly sending shares -> m=1
    shares, m = C.normalize_volume_to_shares("SH601328", 178_880_251, 8.74, 1_558_908_073.22, 8.65, 8.80)
    assert m == 1.0 and shares == 178_880_251
    # a STAR vendor sending lots -> m=100
    shares, m = C.normalize_volume_to_shares("SH688617", 12_104.66, 303.52, 371_670_744.69, 301.0, 309.0)
    assert m == 100.0 and shares == pytest.approx(1_210_466)


def test_guard_index_lots_and_custom_multiplier():
    assert C.normalize_volume_to_shares("SH000300", 187_391_100, 3998.25, 4.0e11) == (18_739_110_000.0, 100.0)
    assert C.normalize_volume_to_shares("SH000300", 5.0, 1.0, None, index_multiplier=1.0) == (5.0, 1.0)


def test_guard_fallback_band_without_high_low():
    shares, m = C.normalize_volume_to_shares("SH601328", 1_788_803, 8.74, 1_558_908_073.22)
    assert m == 100.0


def test_guard_ambiguous_rejects():
    # vwap 100x away from close in both interpretations
    with pytest.raises(ValueError):
        C.normalize_volume_to_shares("SH688617", 1_000_000, 300.0, 5.0e6, 290.0, 310.0)
    with pytest.raises(ValueError):
        C.normalize_volume_to_shares("SH600519", 100, 10.0, 1.0e9, 9.0, 11.0)


def test_guard_missing_amount_defaults():
    assert C.normalize_volume_to_shares("SH688617", 1000, 300.0, None) == (1000.0, 1.0)
    assert C.normalize_volume_to_shares("SH600519", 1000, 10.0, float("nan")) == (100_000.0, 100.0)
    assert C.normalize_volume_to_shares("SH600519", 1000, 10.0, 0.0) == (100_000.0, 100.0)


def test_guard_invalid_volume():
    for bad in (0, -1, float("nan"), "x"):
        with pytest.raises(ValueError):
            C.normalize_volume_to_shares("SH688617", bad, 1.0, 1.0)
