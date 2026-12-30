"""Unified Production Signal & Backtest Export Engine for Hub-v2 Flagship Strategies (`cn_limit_lab.live_signals`).

CLI:
  `python -m cn_limit_lab.live_signals --strategy <key|all> [--date YYYY-MM-DD] [--history-days 20] [--skip-backtest] [--json]`

Supported Flagship Strategies (reading 100% of market/ETF/regime/PIT inputs from `~/.qlib/hub_v2` via `HubStore`):
  1. `micro_m1_focal_k6_etf`:
     Colab Focal `Full106` Two-Stage Left-Tail MineSweep 45% + `Bot400 20M` Pure `-circ_mv` `K=6` (`PerBuf K6 B18 R5 Harv20`)
     + Two-Stage PanicBrake / V-Bottom Re-entry (`C4`) + `SH518880 / SH513100 / SH511260` Crisis-Alpha ETF sleeve.
     Uses 14-fold OOF `pred_focal_full105_oof.parquet` for `<= 2026-12-14` history and live production fold weights
     in `~/.qlib/hub_v2/models/micro_m1_focal_live/` (`train <= 2026-11-20`, `16-td` strict purge gap) for `>= 2026-12-15`!
  2. `micro_r1_rule_k6_etf`:
     100% Zero-ML Kong Low-Attention Clean Zone (`Bot400 10M` + `HubStore` bitemporal PIT `rk_pit >= 0.20`)
     + Pure `-circ_mv` `Casc K6 D1 H5 Buf18` + `C3_PanicBrake_VBottom` + `SH518880 / SH513100 / SH511260` ETF sleeve.
  3. `macro_core5_t0_etf`:
     100% Zero-ML `CoreMacro_5__K2_S40_E20_SW30_Cash` global cross-asset T+0 ETF rotation across
     `SH518880` (Gold), `SH513100` (Nasdaq 100), `SH513500` (S&P 500), `SH513180` (Hang Seng Tech), `SH511260` (10Y CGB).
  4. `star_c3_k6_catalyst_etf`:
     STAR Market `SH688*` `K=6` (`200+1sh`, `Buf15 R5 Harv25 MaxInd2`) combining `rolling_star_v2` OOF (`<= 2026-11-26`)
     + live `~/.qlib/models/star_picker/` boosters (`>= 2026-11-27` projected from `HubStore` via `project_star_picker_view`)
     + `HubStore` bitemporal PIT Earnings/Cash-Flow Catalyst + `SH518880 / SH513100 / SH511010` Sentiment Thermometer sleeve.

Exports per strategy to `~/.qlib/hub_v2/live_picks/<strategy_key>/`:
  - `picks_YYYY-MM-DD.csv` (`code,name,asset_type,sleeve,target_weight,score,rank,close,lot_size,regime,stock_exposure,def_exposure`)
  - `picks_YYYY-MM-DD.meta.json`
  - `latest.json`
  - `backtest_summary.json` (`2020-2026` & `2023-2026` windows, `1x` & `2x` slippage stress, yearly breakdown, daily NAV series)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import importlib.machinery

REPO_ROOT = Path(__file__).resolve().parents[1]
if (
    "qlib" not in sys.modules
    and (REPO_ROOT / "qlib" / "data" / "_libs").is_dir()
    and not any(
        (REPO_ROOT / "qlib" / "data" / "_libs" / f"rolling{ext}").is_file()
        for ext in importlib.machinery.EXTENSION_SUFFIXES
    )
):
    _wt_resolved = str(REPO_ROOT.resolve())
    _orig_sys_path = list(sys.path)
    sys.path[:] = [
        p for p in sys.path if p not in ("", ".") and str(Path(p).resolve()) != _wt_resolved
    ]
    try:
        import qlib as _preloaded_qlib  # noqa: F401
        import qlib.data._libs.rolling as _preloaded_rolling  # noqa: F401
    except ImportError:
        pass
    finally:
        sys.path[:] = _orig_sys_path
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from cn_data_hub.v2.query import HubStore
from cn_limit_lab._live_signals_common import (
    ALL_STRATEGY_KEYS,
    CATALYST_DIR,
    DEFAULT_HUB_ROOT,
    DEFAULT_M1_MODEL_DIR,
    DEFAULT_M1_OOF_PQ,
    DEFAULT_OUT_ROOT,
    DEFAULT_STAGE6_AP_DIR,
    DEFAULT_STAGE6_EXP_DIR,
    DEFAULT_STAR_MODELS_DIR,
    DEFAULT_STAR_OOF_DIR,
    ETF_CN_NAMES,
    MICRO_DIR,
    PICKS_CSV_COLUMNS,
    STRATEGY_SPECS,
    T0_DIR,
    _compute_raw_bar_returns_np,
    _opt_finite_round,
    classify_regime_code,
    infer_cn_board_label,
    latest_hub_equity_date,
    load_security_names,
    lot_size_for_code,
    resolve_first_valid_live_score_date,
    resolve_summary_window,
    to_qlib_code,
    to_qmt_code,
)
from cn_limit_lab._live_signals_dividend import export_a1_div
from cn_limit_lab._live_signals_io import (
    _build_daily_series_payload,
    _format_dual_metrics,
    _resolve_trades_payload_for_write,
    _write_strategy_outputs,
    build_trades_from_daily_targets,
)
from cn_limit_lab._live_signals_macro_star import (
    DEFAULT_C4_DUAL20_CFG,
    STAR_CUSTOM_FEATURES,
    _fill_star_oof_missing_dates,
    _persist_live_star_c3_preds,
    _score_live_star_boosters_from_hub,
    build_pure_ranked_daily_signals_dual20_c4,
    build_pure_ranked_daily_signals_star,
    export_dual20_c4_k12_supercat_etf,
    export_macro_core5_t0_etf,
    export_star_c3_k6_catalyst_etf,
)
from cn_limit_lab._live_signals_micro import (
    _persist_live_focal_preds,
    blend_m2_microsoft_signal,
    build_m2_zero_ml_5m_composite,
    build_pure_ranked_daily_signals_micro,
    export_micro_m1_or_r1,
    score_live_m1_dates_from_hub,
    simulate_stateful_daily_targets_micro,
)

__all__ = [
    "ALL_STRATEGY_KEYS",
    "CATALYST_DIR",
    "DEFAULT_HUB_ROOT",
    "DEFAULT_M1_MODEL_DIR",
    "DEFAULT_M1_OOF_PQ",
    "DEFAULT_OUT_ROOT",
    "DEFAULT_STAGE6_AP_DIR",
    "DEFAULT_STAGE6_EXP_DIR",
    "DEFAULT_STAR_MODELS_DIR",
    "DEFAULT_STAR_OOF_DIR",
    "DEFAULT_C4_DUAL20_CFG",
    "ETF_CN_NAMES",
    "MICRO_DIR",
    "PICKS_CSV_COLUMNS",
    "REPO_ROOT",
    "STAR_CUSTOM_FEATURES",
    "STRATEGY_SPECS",
    "T0_DIR",
    "_build_daily_series_payload",
    "_compute_raw_bar_returns_np",
    "_fill_star_oof_missing_dates",
    "_format_dual_metrics",
    "_opt_finite_round",
    "_persist_live_focal_preds",
    "_persist_live_star_c3_preds",
    "_resolve_trades_payload_for_write",
    "_score_live_star_boosters_from_hub",
    "resolve_first_valid_live_score_date",
    "resolve_summary_window",
    "_write_strategy_outputs",
    "blend_m2_microsoft_signal",
    "build_m2_zero_ml_5m_composite",
    "build_pure_ranked_daily_signals_dual20_c4",
    "build_pure_ranked_daily_signals_micro",
    "build_pure_ranked_daily_signals_star",
    "build_trades_from_daily_targets",
    "classify_regime_code",
    "export_a1_div",
    "export_dual20_c4_k12_supercat_etf",
    "export_macro_core5_t0_etf",
    "export_micro_m1_or_r1",
    "export_star_c3_k6_catalyst_etf",
    "export_strategy_signals",
    "infer_cn_board_label",
    "load_security_names",
    "lot_size_for_code",
    "main",
    "score_live_m1_dates_from_hub",
    "simulate_stateful_daily_targets_micro",
    "to_qlib_code",
    "to_qmt_code",
]


def export_strategy_signals(
    strategy: str = "all",
    *,
    target_date: str | None = None,
    hub_root: Path | str = DEFAULT_HUB_ROOT,
    out_root: Path | str = DEFAULT_OUT_ROOT,
    history_days: int = 20,
    skip_backtest: bool = False,
) -> dict[str, Any]:
    """Unified Python entrypoint to export picks CSVs, `latest.json`, and `backtest_summary.json`."""
    t0 = time.time()
    h_root = Path(hub_root).expanduser()
    o_root = Path(out_root).expanduser()
    o_root.mkdir(parents=True, exist_ok=True)

    key_req = strategy.strip().lower()
    if key_req == "all":
        keys = list(ALL_STRATEGY_KEYS)
    elif key_req in STRATEGY_SPECS:
        keys = [key_req]
    else:
        raise ValueError(f"Unknown strategy {strategy!r}; expected 'all' or one of {ALL_STRATEGY_KEYS}")

    names_map = load_security_names(h_root)
    shared_micro_store = None
    _micro_shared_keys = ("micro_m1_focal_k6_etf", "micro_m2_microsoft_k6_etf", "micro_r1_rule_k6_etf")
    if sum(1 for k in keys if k in _micro_shared_keys) >= 2:
        from cn_limit_lab.micro_limit.hub_v2_loader import load_fast_market_store_from_hub

        hs = HubStore(h_root)
        max_dt = latest_hub_equity_date(hs)
        eff_end = target_date or max_dt
        shared_micro_store = load_fast_market_store_from_hub(
            truncate_end_date=eff_end, hub_root=h_root, legacy_end_date=eff_end
        )

    results: dict[str, Any] = {}
    for k in keys:
        tk0 = time.time()
        if k in _micro_shared_keys:
            res = export_micro_m1_or_r1(
                k, hub_root=h_root, out_root=o_root, target_date=target_date,
                history_days=history_days, skip_backtest=skip_backtest,
                shared_store=shared_micro_store, names_map=names_map,
            )
        elif k == "macro_core5_t0_etf":
            res = export_macro_core5_t0_etf(
                hub_root=h_root, out_root=o_root, target_date=target_date,
                history_days=history_days, skip_backtest=skip_backtest, names_map=names_map,
            )
        elif k == "star_c3_k6_catalyst_etf":
            res = export_star_c3_k6_catalyst_etf(
                hub_root=h_root, out_root=o_root, target_date=target_date,
                history_days=history_days, skip_backtest=skip_backtest, names_map=names_map,
            )
        elif k == "dual20_c4_k12_supercat_etf":
            res = export_dual20_c4_k12_supercat_etf(
                hub_root=h_root, out_root=o_root, target_date=target_date,
                history_days=history_days, skip_backtest=skip_backtest, names_map=names_map,
            )
        elif k == "a1_div":
            res = export_a1_div(
                hub_root=h_root, out_root=o_root, target_date=target_date,
                history_days=history_days, skip_backtest=skip_backtest, names_map=names_map,
            )
        else:
            raise ValueError(k)
        results[k] = {
            "latest_date": res["latest_date"],
            "pool_count": res.get("pool_count"),
            "eligible_count": res.get("eligible_count"),
            "regime": res["regime"]["code"],
            "stock_exposure": res["regime"]["stock_exposure"],
            "def_exposure": res["regime"]["def_exposure"],
            "n_target_holdings": res["n_target_holdings"],
            "sum_target_weight": res["sum_target_weight"],
            "trade_count": res.get("trade_count", 0),
            "picks_csv_path": res["picks_csv_path"],
            "trades_path": res.get("trades_path"),
            "backtest_summary_path": res["backtest_summary_path"],
            "elapsed_sec": round(time.time() - tk0, 2),
        }

    return {
        "ok": True,
        "hub_root": str(h_root),
        "out_root": str(o_root),
        "strategies": results,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export Hub-v2 flagship live picks & backtest summaries.")
    ap.add_argument("--strategy", default="all", help=f"'all' or one of {list(ALL_STRATEGY_KEYS)}")
    ap.add_argument("--date", default=None, help="Optional target date YYYY-MM-DD (defaults to latest HubStore date)")
    ap.add_argument("--hub-root", default=str(DEFAULT_HUB_ROOT))
    ap.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    ap.add_argument("--history-days", type=int, default=20)
    ap.add_argument("--skip-backtest", action="store_true", help="Skip regenerating backtest_summary.json if present")
    ap.add_argument("--skip-health", action="store_true", help="Skip refreshing ~/.qlib/signal_health.json")
    ap.add_argument("--json", action="store_true", help="Print structured JSON output")
    args = ap.parse_args(argv)

    summary = export_strategy_signals(
        strategy=args.strategy,
        target_date=args.date,
        hub_root=args.hub_root,
        out_root=args.out_root,
        history_days=args.history_days,
        skip_backtest=args.skip_backtest,
    )
    if (
        not args.skip_health
        and args.strategy == "all"
        and os.environ.get("CBQ_ENV", "").lower() != "test"
        and Path(args.hub_root).resolve() == DEFAULT_HUB_ROOT.resolve()
        and Path(args.out_root).resolve() == DEFAULT_OUT_ROOT.resolve()
    ):
        try:
            from signal_health.runner import build_signal_health_report

            build_signal_health_report()
        except Exception as exc:
            print(f"[WARN] Signal health report refresh failed (non-blocking): {exc}", file=sys.stderr, flush=True)
    if args.json:
        print(json.dumps(summary, ensure_ascii=False))
    else:
        print(f"[live_signals] Exported {len(summary['strategies'])} strategies in {summary['elapsed_sec']:.2f}s:")
        for k, v in summary["strategies"].items():
            print(
                f"  - {k}: date={v['latest_date']}, regime={v['regime']} "
                f"(stock={v['stock_exposure']:.2f}, def={v['def_exposure']:.2f}), "
                f"n_holdings={v['n_target_holdings']}, sum_w={v['sum_target_weight']:.4f} ({v['elapsed_sec']:.2f}s)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
