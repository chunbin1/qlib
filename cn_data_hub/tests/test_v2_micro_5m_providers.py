"""Unit tests for multi-source A-share 5m K-line provider chain (tencent, sina, xtdata)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cn_data_hub.v2.micro_5m import (
    CANON_5M_MINS,
    sync_micro_5m,
    sync_micro_5m_from_xtdata,
)
from cn_data_hub.v2.micro_5m_providers import (
    DEFAULT_MICRO_5M_PROVIDERS,
    SINA_MAX_5M_BARS,
    TENCENT_MAX_5M_BARS,
    calibrate_tencent_amounts_to_daily,
    fetch_micro_5m_chain,
    fetch_sina_5m_bars,
    fetch_tencent_5m_bars,
    parse_sina_5m_payload,
    parse_tencent_5m_payload,
    resolve_micro_5m_providers,
)


def _make_48_tencent_rows(date_str: str, base_price: float = 10.0) -> list[list[Any]]:
    d_compact = date_str.replace("-", "")
    rows = []
    for idx, mins in enumerate(CANON_5M_MINS):
        hh, mm = divmod(int(mins), 60)
        px = base_price + idx * 0.01
        rows.append([
            f"{d_compact}{hh:02d}{mm:02d}",
            f"{px:.2f}",
            f"{px + 0.02:.2f}",
            f"{px + 0.03:.2f}",
            f"{px - 0.01:.2f}",
            "100.00",  # 100 lots = 10,000 shares
            {},
            "0.12",
        ])
    return rows


def _make_48_sina_items(date_str: str, base_price: float = 10.0) -> list[dict[str, str]]:
    items = []
    for idx, mins in enumerate(CANON_5M_MINS):
        hh, mm = divmod(int(mins), 60)
        px = base_price + idx * 0.01
        items.append({
            "day": f"{date_str} {hh:02d}:{mm:02d}:00",
            "open": f"{px:.3f}",
            "high": f"{px + 0.03:.3f}",
            "low": f"{px - 0.01:.3f}",
            "close": f"{px + 0.02:.3f}",
            "volume": "10000",  # shares
            "amount": f"{(px + 0.01) * 10000.0:.2f}",
        })
    return items


def _make_bars_df(symbol: str, date_str: str, base_price: float = 10.0, amount_mult: float = 1.0) -> pd.DataFrame:
    rows = []
    for idx, mins in enumerate(CANON_5M_MINS):
        hh, mm = divmod(int(mins), 60)
        dt = pd.Timestamp(f"{date_str} {hh:02d}:{mm:02d}:00", tz="Asia/Shanghai")
        ts_ms = int(dt.value // 10**6)
        px = base_price + idx * 0.01
        vol = 10_000.0
        amt = ((px + (px + 0.03) + (px - 0.01) + (px + 0.02)) * 0.25) * vol * amount_mult
        rows.append((ts_ms, symbol, px, px + 0.03, px - 0.01, px + 0.02, vol, amt))
    return pd.DataFrame(rows, columns=["ts", "symbol", "open", "high", "low", "close", "volume", "amount"])


def _write_fake_daily_equities(hub_root: Path, rows: list[dict[str, Any]], year: int = 2026) -> None:
    eq_dir = hub_root / "silver" / "bars_1d" / "equities"
    eq_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), eq_dir / f"year={year}_ytd.parquet")


def test_resolve_micro_5m_providers_defaults_env_and_validation() -> None:
    assert resolve_micro_5m_providers(env={}) == DEFAULT_MICRO_5M_PROVIDERS == ("tencent", "sina")
    assert resolve_micro_5m_providers(env={"HUB_V2_MICRO_5M_PROVIDERS": "xtdata, tencent, sina, tencent"}) == (
        "xtdata",
        "tencent",
        "sina",
    )
    assert resolve_micro_5m_providers("sina,xtdata", env={"HUB_V2_MICRO_5M_PROVIDERS": "tencent"}) == (
        "sina",
        "xtdata",
    )
    assert resolve_micro_5m_providers(["xtdata"]) == ("xtdata",)
    with pytest.raises(ValueError, match="Unknown micro-5m provider"):
        resolve_micro_5m_providers("tencent,unknown_src")
    with pytest.raises(ValueError, match="empty"):
        resolve_micro_5m_providers(" , ")


def test_parse_tencent_5m_payload_and_daily_amount_calibration() -> None:
    payload = {"code": 0, "data": {"sh600519": {"m5": _make_48_tencent_rows("2026-12-21", 100.0)}}}
    df = parse_tencent_5m_payload("SH600519", payload, start_date="2026-12-21", end_date="2026-12-21")
    assert len(df) == 48
    assert df["symbol"].unique().tolist() == ["600519.XSHG"]
    # 100 lots * 100 = 10,000 shares
    assert np.allclose(df["volume"].to_numpy(), 10_000.0)
    # First bar 09:35 CST == 01:35 UTC
    expected_ts0 = int(pd.Timestamp("2026-12-21 09:35:00", tz="Asia/Shanghai").value // 10**6)
    assert int(df["ts"].iloc[0]) == expected_ts0

    # Calibrate to exact daily amount_yuan (1.05x approximate sum)
    raw_sum = float(df["amount"].sum())
    target_daily = raw_sum * 1.05
    cal_df, n_cal = calibrate_tencent_amounts_to_daily(df, {("2026-12-21", "600519.XSHG"): target_daily})
    assert n_cal == 48
    assert np.isclose(float(cal_df["amount"].sum()), target_daily, rtol=1e-9)
    # Relative weights preserved identically
    np.testing.assert_allclose(
        (cal_df["amount"] / cal_df["amount"].sum()).to_numpy(),
        (df["amount"] / df["amount"].sum()).to_numpy(),
        rtol=1e-12,
    )


def test_parse_sina_5m_payload() -> None:
    items = _make_48_sina_items("2026-12-21", 20.0)
    raw_text = f"/*<script>location.href='//sina.com';</script>*/\nvar _x=({json.dumps(items)});"
    df = parse_sina_5m_payload("SZ000001", raw_text, start_date="2026-12-21", end_date="2026-12-21")
    assert len(df) == 48
    assert df["symbol"].unique().tolist() == ["000001.XSHE"]
    assert np.allclose(df["volume"].to_numpy(), 10_000.0)
    assert float(df["amount"].iloc[0]) == pytest.approx(20.01 * 10_000.0)


def test_tencent_bar_count_clamped_to_640_and_sina_to_1023() -> None:
    seen_tx_urls: list[str] = []
    seen_sn_urls: list[str] = []

    def fake_tx_get(url: str, timeout: float) -> str:
        seen_tx_urls.append(url)
        return json.dumps({"code": 0, "data": {"sh600519": {"m5": _make_48_tencent_rows("2026-12-21")}}})

    def fake_sn_get(url: str, timeout: float) -> str:
        seen_sn_urls.append(url)
        return f"var _x=({json.dumps(_make_48_sina_items('2026-12-21'))});"

    fetch_tencent_5m_bars(
        ["SH600519"],
        start_date="2026-11-01",
        end_date="2026-12-21",
        http_get=fake_tx_get,
        max_workers=1,
    )
    assert seen_tx_urls and seen_tx_urls[0].endswith(f",{TENCENT_MAX_5M_BARS}")

    fetch_sina_5m_bars(
        ["SH600519"],
        start_date="2026-10-01",
        end_date="2026-12-21",
        http_get=fake_sn_get,
        max_workers=1,
    )
    assert seen_sn_urls and f"datalen={SINA_MAX_5M_BARS}" in seen_sn_urls[0]


def test_fetch_micro_5m_chain_per_stock_fallback_and_xtdata_preserved(tmp_path: Path) -> None:
    hub_root = tmp_path / "hub_v2"
    _write_fake_daily_equities(
        hub_root,
        [
            {"date": "2026-12-21", "code": "SH600519", "amount_yuan": 5_500_000.0},
            {"date": "2026-12-21", "code": "SZ000001", "amount_yuan": 6_000_000.0},
            {"date": "2026-12-21", "code": "SH688981", "amount_yuan": 7_000_000.0},
            # BJ stocks must be excluded from SH/SZ 5m fetch
            {"date": "2026-12-21", "code": "BJ830799", "amount_yuan": 1_000_000.0},
        ],
    )
    calls: dict[str, list[str]] = {"tencent": [], "sina": [], "xtdata": []}

    def fake_tx(codes, start_date, end_date, **_kw):
        calls["tencent"].extend(codes)
        # Only returns SH600519; misses SZ000001 and SH688981
        return _make_bars_df("600519.XSHG", "2026-12-21", base_price=10.0)

    def fake_sn(codes, start_date, end_date, **_kw):
        calls["sina"].extend(codes)
        # Only returns SZ000001 with distinct amount; misses SH688981
        return _make_bars_df("000001.XSHE", "2026-12-21", base_price=12.0, amount_mult=1.0)

    def fake_xt(codes_qmt, start_date, end_date, **_kw):
        calls["xtdata"].extend(codes_qmt)
        return _make_bars_df("688981.XSHG", "2026-12-21", base_price=50.0)

    df, meta = fetch_micro_5m_chain(
        [],
        "2026-12-21",
        "2026-12-21",
        providers=("tencent", "sina", "xtdata"),
        hub_root=hub_root,
        tencent_fetcher=fake_tx,
        sina_fetcher=fake_sn,
        xtdata_fetcher=fake_xt,
    )
    # BJ830799 excluded; each fallback only requests still-missing stocks
    assert set(calls["tencent"]) == {"SH600519", "SZ000001", "SH688981"}
    assert set(calls["sina"]) == {"SZ000001", "SH688981"}
    assert calls["xtdata"] == ["688981.SH"]

    assert sorted(df["symbol"].unique().tolist()) == ["000001.XSHE", "600519.XSHG", "688981.XSHG"]
    assert meta["provider_chain"] == ["tencent", "sina", "xtdata"]
    assert meta["provider_stock_days"] == {"tencent": 1, "sina": 1, "xtdata": 1}

    # Only Tencent row calibrated to daily amount_yuan (5,500,000); Sina row keeps exact amount
    tx_amt = float(df.loc[df["symbol"] == "600519.XSHG", "amount"].sum())
    sn_amt = float(df.loc[df["symbol"] == "000001.XSHE", "amount"].sum())
    assert tx_amt == pytest.approx(5_500_000.0, rel=1e-6)
    assert sn_amt != pytest.approx(6_000_000.0, rel=1e-3)


def test_sync_micro_5m_uses_chain_and_preserves_legacy_xtdata_entry(tmp_path: Path) -> None:
    hub_root = tmp_path / "hub_v2"
    bronze_dir = tmp_path / "bronze"
    _write_fake_daily_equities(
        hub_root,
        [
            {"date": "2026-12-21", "code": "SH600519", "amount_yuan": 5_000_000.0},
            {"date": "2026-12-21", "code": "SZ000001", "amount_yuan": 4_000_000.0},
        ],
    )

    def fake_tx(codes, start_date, end_date, **_kw):
        return pd.concat(
            [
                _make_bars_df("600519.XSHG", "2026-12-21", 100.0),
                _make_bars_df("000001.XSHE", "2026-12-21", 12.0),
            ],
            ignore_index=True,
        )

    res = sync_micro_5m(
        hub_root=hub_root,
        bronze_dir=bronze_dir,
        start_date="2026-12-21",
        end_date="2026-12-21",
        providers=("tencent", "sina"),
        min_daily_stocks=2,
        tencent_fetcher=fake_tx,
        sina_fetcher=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("sina should not run when tencent complete")),
    )
    assert res["ok"] is True
    assert res["silver_rows"] == 2
    assert res["provider_meta"]["provider_chain"] == ["tencent", "sina"]
    assert res["provider_meta"]["provider_stock_days"]["tencent"] == 2

    # Legacy sync_micro_5m_from_xtdata still works and delegates cleanly with fetch_bars_fn
    res_legacy = sync_micro_5m_from_xtdata(
        hub_root=hub_root,
        bronze_dir=bronze_dir,
        start_date="2026-12-21",
        end_date="2026-12-21",
        min_daily_stocks=2,
        fetch_bars_fn=lambda codes, s, e, **kw: fake_tx(codes, s, e),
    )
    assert res_legacy["ok"] is True
    assert res_legacy["silver_rows"] == 2


def test_cli_micro_5m_sync_and_sync_daily_providers_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from cn_data_hub.v2 import cli as v2_cli
    from cn_data_hub.v2 import micro_5m as micro_5m_mod

    seen: list[dict[str, Any]] = []

    def fake_sync_micro_5m(**kwargs: Any) -> dict[str, Any]:
        seen.append(kwargs)
        return {"ok": True, "status": "ok", "silver_rows": 2, "provider_meta": {"provider_chain": ["tencent", "sina"]}}

    monkeypatch.setattr(micro_5m_mod, "sync_micro_5m", fake_sync_micro_5m)
    rc = v2_cli.main([
        "--hub-root",
        str(tmp_path),
        "micro-5m",
        "sync",
        "--providers",
        "xtdata,tencent,sina",
        "--start-date",
        "2026-12-21",
        "--end-date",
        "2026-12-21",
        "--json",
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert seen[-1]["providers"] == "xtdata,tencent,sina"
    assert seen[-1]["start_date"] == "2026-12-21"
    assert seen[-1]["end_date"] == "2026-12-21"


def test_cr_partial_640_boundary_day_excluded_and_backfilled_by_sina(tmp_path: Path) -> None:
    """CR P1-1 & P2-2: Tencent 16-bar partial boundary day is dropped pre-calibration and backfilled by Sina."""
    hub_root = tmp_path / "hub_v2"
    _write_fake_daily_equities(
        hub_root,
        [
            {"date": "2026-12-01", "code": "SH600519", "amount_yuan": 4_800_000.0},
            {"date": "2026-12-21", "code": "SH600519", "amount_yuan": 5_000_000.0},
        ],
    )
    full_21 = _make_bars_df("600519.XSHG", "2026-12-21", base_price=10.0)
    partial_01 = _make_bars_df("600519.XSHG", "2026-12-01", base_price=9.5).iloc[-16:].copy()
    full_01_sina = _make_bars_df("600519.XSHG", "2026-12-01", base_price=9.5, amount_mult=1.0)

    sn_calls: list[list[str]] = []

    def fake_tx(codes, s, e, **_kw):
        return pd.concat([partial_01, full_21], ignore_index=True)

    def fake_sn(codes, s, e, **_kw):
        sn_calls.append(list(codes))
        return pd.concat([full_01_sina, full_21], ignore_index=True)

    df, meta = fetch_micro_5m_chain(
        [],
        "2026-12-01",
        "2026-12-21",
        providers=("tencent", "sina"),
        hub_root=hub_root,
        tencent_fetcher=fake_tx,
        sina_fetcher=fake_sn,
    )
    # Tencent partial 16-bar day dropped -> calibrated only 48 rows of 2026-12-21, never 16-bar 2026-12-01
    assert meta["provider_stock_days"] == {"tencent": 1, "sina": 1}
    assert meta["calibrated_tencent_rows"] == 48
    assert sn_calls == [["SH600519"]]
    assert len(df) == 96

    # Verify 2026-12-01 came untouched from Sina (exact 48 bars, no 3x inflation)
    d_col = pd.to_datetime(df["ts"] + 8 * 3600 * 1000, unit="ms").dt.strftime("%Y-%m-%d")
    df_01 = df.loc[d_col == "2026-12-01"]
    df_21 = df.loc[d_col == "2026-12-21"]
    assert len(df_01) == 48 and len(df_21) == 48
    assert float(df_21["amount"].sum()) == pytest.approx(5_000_000.0, rel=1e-6)
    assert float(df_01["amount"].sum()) == pytest.approx(float(full_01_sina["amount"].sum()), rel=1e-6)


def test_cr_explicit_non_sh_sz_never_falls_through_and_multiday_no_silver_backfills() -> None:
    """CR P1-1: explicit BJ-only never triggers xtdata full-market; hub_root=None >13d falls through to Sina."""
    xt_called = False

    def fail_xt(*_a, **_kw):
        nonlocal xt_called
        xt_called = True
        raise AssertionError("explicit BJ-only must not trigger xtdata full-market fetch")

    df_bj, meta_bj = fetch_micro_5m_chain(
        ["BJ830799"],
        "2026-12-21",
        "2026-12-21",
        providers=("tencent", "sina", "xtdata"),
        hub_root=None,
        xtdata_fetcher=fail_xt,
    )
    assert df_bj.empty and not xt_called and meta_bj["target_codes"] == 0

    # hub_root=None with >13 trading days: Tencent only covers 2026-12-21 -> Sina still runs for 2026-11-25
    full_21 = _make_bars_df("600519.XSHG", "2026-12-21", base_price=10.0)
    full_1125 = _make_bars_df("600519.XSHG", "2026-11-25", base_price=9.0)
    sn_seen: list[list[str]] = []
    df_multi, meta_multi = fetch_micro_5m_chain(
        ["SH600519"],
        "2026-11-25",
        "2026-12-21",
        providers=("tencent", "sina"),
        hub_root=None,
        tencent_fetcher=lambda codes, s, e, **_kw: full_21,
        sina_fetcher=lambda codes, s, e, **_kw: (sn_seen.append(list(codes)), full_1125)[1],
    )
    assert sn_seen == [["SH600519"]]
    assert meta_multi["provider_stock_days"] == {"tencent": 1, "sina": 1}
    assert len(df_multi) == 96


def test_cr_parse_tencent_malformed_json_session_close_and_zero_qlib_import() -> None:
    """CR P1-2 & P2-2: malformed JSON safe, _ThreadLocalHttpGetter closes sessions, zero import qlib AST."""
    import ast
    from cn_data_hub.v2 import micro_5m_providers as mod

    assert parse_tencent_5m_payload("SH600519", "{not-json", start_date="2026-12-21", end_date="2026-12-21").empty
    assert parse_tencent_5m_payload("SH600519", b"<html>502</html>", start_date="2026-12-21", end_date="2026-12-21").empty

    # Verify _ThreadLocalHttpGetter tracks & closes opened sessions on exit
    closed: list[bool] = []

    class _FakeSess:
        def close(self) -> None:
            closed.append(True)

    getter = mod._ThreadLocalHttpGetter({"User-Agent": "test"})
    getter._sessions.append(_FakeSess())
    getter.close()
    assert closed == [True] and getter._sessions == []

    # AST guard: zero `import qlib` in micro_5m_providers.py
    src_path = Path(mod.__file__)
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] != "qlib"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] != "qlib"


