"""Stage 1A 正式可复现终审脚本：US Apex A1_5seed (rf=10, b=15) + Qwen 局部手术。

严格遵守防窥探与实盘隔离规范：
1. 所有阈值与权重仅在 2018-01-02 ~ 2022-12-30 (IS) 选定并冻结，绝不看 OOS 选参：
   - `qw_earn_pead` 注入：`zero_ml_rule + 0.25 * rk_qw_earn_pead`（保留 FinBERT 正向催化不动，IS Calmar 最优）
   - `Hard Veto` 硬排雷：入选前硬排雷（Entry-Only），近 5 日财报新闻 `qwen_raw < -0.80` 禁止新入选 Top-K（IS 5bp/10bp CAGR、Sharpe、Calmar 全优；全新闻排雷已在 IS 证伪，因频繁误杀高新闻热度龙头）
2. 零 GPU 复用 `~/.qlib/us_apex_exp/exp_a/preds_exp_a.parquet` 与 `~/.qlib/us_apex_exp/exp_b/qwen_scored_full.parquet`（使用真 Qwen 分 `qwen_raw`，而非 `fb_score`）。
3. 严禁修改生产缓存；所有产物写入 `~/.qlib/us_opt_roadmap/stage1/`。
4. 使用 `cb-quant` 官方整股 IB 引擎（`lot_mode=1`, `$100,000`, `tiered` 佣金, `5bp` & `10bp` 滑点）输出四窗口完整对比表。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

CBQ_SRC = Path("/Users/lee/.gemini/antigravity/worktrees/cb-quant/us_stock_strategy_optimization/src")
if str(CBQ_SRC) not in sys.path:
    sys.path.insert(0, str(CBQ_SRC))

import numpy as np
import pandas as pd

from cb_quant.strategies.qlib_us_apex import US_APEX_SPEC_BY_KEY, QlibUsApexStrategy
from cb_quant.us_apex_data import load_us_apex_bundle

CACHE_DIR = Path("~/.qlib/us_apex_cache").expanduser()
EXP_A_PATH = Path("~/.qlib/us_apex_exp/exp_a/preds_exp_a.parquet").expanduser()
QWEN_PATH = Path("~/.qlib/us_apex_exp/exp_b/qwen_scored_full.parquet").expanduser()
OUT_DIR = Path("~/.qlib/us_opt_roadmap/stage1").expanduser()

# Frozen IS-calibrated hyperparameters (selected strictly on 2018-01-02 ~ 2022-12-30)
FROZEN_PEAD_RANK_WEIGHT = 0.25
FROZEN_VETO_EARN_WINDOW = 5
FROZEN_VETO_QWEN_THRESH = -0.80


def _cs_z_mat(mat: np.ndarray) -> np.ndarray:
    m = np.nanmean(mat, axis=1, keepdims=True)
    s = np.nanstd(mat, axis=1, keepdims=True)
    s = np.where((s == 0) | ~np.isfinite(s), np.nan, s)
    out = (mat - m) / (s + 1e-9)
    return np.where(np.isfinite(out), out, np.nan)


def _cs_rank_pct_mat(mat: np.ndarray) -> np.ndarray:
    return pd.DataFrame(mat).rank(axis=1, pct=True).fillna(0.5).to_numpy(dtype=np.float64)


def build_causal_qwen_features(
    qwen_df: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    syms: list[str],
    eps_spy_arr: np.ndarray,
) -> dict[str, np.ndarray]:
    """Strictly causal daily Qwen features using `qwen_raw` (strictly <16:00 ET trade_date)."""
    d2i = {d: i for i, d in enumerate(calendar)}
    s2i = {s: i for i, s in enumerate(syms)}
    T, N = len(calendar), len(syms)

    e_sum = np.zeros((T, N), dtype=np.float64)
    e_cnt = np.zeros((T, N), dtype=np.float64)
    e_min = np.full((T, N), np.nan, dtype=np.float64)

    df = qwen_df[["trade_date", "symbols", "is_earnings", "qwen_raw"]].copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    for td, syms_str, is_e, qr in zip(df["trade_date"], df["symbols"], df["is_earnings"], df["qwen_raw"]):
        if not is_e:
            continue
        ti = d2i.get(td)
        if ti is None:
            continue
        sc = float(qr)
        for s in str(syms_str).split("|"):
            si = s2i.get(s)
            if si is None:
                continue
            e_sum[ti, si] += sc
            e_cnt[ti, si] += 1.0
            if np.isnan(e_min[ti, si]) or sc < e_min[ti, si]:
                e_min[ti, si] = sc

    # PEAD composite with 20d half-life decay up to 60 trading days (exact match to 03_build_features)
    qw_earn_pead = np.zeros((T, N), dtype=np.float64)
    last_t = np.full(N, -999, dtype=np.int32)
    last_sc = np.zeros(N, dtype=np.float64)
    last_gap = np.zeros(N, dtype=np.float64)
    for ti in range(T):
        hit = e_cnt[ti] > 0
        if hit.any():
            last_t[hit] = ti
            last_sc[hit] = e_sum[ti, hit] / e_cnt[ti, hit]
            last_gap[hit] = eps_spy_arr[ti, hit]
        age = ti - last_t
        active = (age >= 0) & (age <= 60)
        decay = np.where(active, np.exp(-age / 20.0), 0.0)
        qw_earn_pead[ti] = (last_sc * np.sign(last_gap) + last_gap * 5.0) * decay

    e_min_df = pd.DataFrame(e_min, index=calendar, columns=syms)
    qw_earn_min_5d = e_min_df.rolling(FROZEN_VETO_EARN_WINDOW, min_periods=1).min().to_numpy(dtype=np.float64)
    return {
        "qw_earn_pead": qw_earn_pead,
        "qw_earn_min_5d": qw_earn_min_5d,
    }


def apply_entry_only_veto(
    sig: np.ndarray,
    veto: np.ndarray,
    *,
    k_long: int = 15,
    buffer: int = 15,
    rebal_freq: int = 10,
    start_offset: int = 0,
) -> np.ndarray:
    """Strictly causal Top-K entry-only hard veto aligned to rebalance schedule.

    Note: Because `execute_on_bundle` slices `S[sl]` and resets `step = 0` at each window start,
    we pass the window-sliced `sig` and `veto` when evaluating a standalone window, so `step % rf == 0`
    matches `UsApexDailyStrategy` 1:1.
    """
    T, N = sig.shape
    out = sig.copy()
    held: set[int] = set()
    for t in range(T):
        if (t - start_offset) % rebal_freq == 0:
            row = out[t].copy()
            for j in range(N):
                if veto[t, j] and (j not in held) and np.isfinite(row[j]):
                    row[j] = -1e6
            out[t] = row
            valid = np.where(~np.isnan(row))[0]
            if len(valid) >= max(min(len(valid), 40), k_long + buffer + 5) or (
                len(valid) >= k_long and len(held) == 0
            ):
                desc = valid[np.argsort(-row[valid])]
                rk = {int(i): r for r, i in enumerate(desc)}
                nl = [i for i in held if i in rk and rk[i] < (k_long + buffer)]
                for i in desc:
                    if len(nl) >= k_long:
                        break
                    if int(i) not in nl:
                        nl.append(int(i))
                held = set(nl[:k_long])
    return out


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bundle = load_us_apex_bundle()
    end_idx = bundle.dates.index("20261211") + 1
    dates_oos = pd.to_datetime(bundle.dates[:end_idx], format="%Y%m%d")
    syms = bundle.symbols
    T_full = len(bundle.dates)

    # Full calendar for causal PEAD warmup
    wo = pd.read_parquet(CACHE_DIR / "wide_open.parquet")
    wc = pd.read_parquet(CACHE_DIR / "wide_close.parquet")
    wo.index = pd.to_datetime(wo.index)
    wc.index = pd.to_datetime(wc.index)
    full_cal = pd.DatetimeIndex(wc.index[(wc.index >= "2016-01-01") & (wc.index <= "2026-12-11")])
    gap_m = wo.reindex(index=full_cal, columns=syms) / wc.reindex(index=full_cal, columns=syms).shift(1) - 1.0
    spy_gap = (wo["SPY"].reindex(full_cal) / wc["SPY"].reindex(full_cal).shift(1) - 1.0).to_numpy(dtype=np.float64)[:, None]
    eps_spy_arr = np.nan_to_num(gap_m.to_numpy(dtype=np.float64) - spy_gap, nan=0.0)

    qwen_df = pd.read_parquet(QWEN_PATH)
    qw_full = build_causal_qwen_features(qwen_df, full_cal, syms, eps_spy_arr)
    cal_idx = full_cal.get_indexer(dates_oos)
    assert (cal_idx >= 0).all()
    qw_earn_pead = qw_full["qw_earn_pead"][cal_idx]
    qw_earn_min_5d = qw_full["qw_earn_min_5d"][cal_idx]

    pa = pd.read_parquet(EXP_A_PATH)
    pa["date"] = pd.to_datetime(pa["date"])

    def _piv(df: pd.DataFrame, col: str) -> np.ndarray:
        return df.pivot(index="date", columns="symbol", values=col).reindex(index=dates_oos, columns=syms).to_numpy(dtype=np.float64)

    raw_zml = _piv(pa, "zero_ml_rule")
    z_rule = _cs_z_mat(raw_zml)
    z_lgb = _cs_z_mat(_piv(pa, "pred_lgb_mono"))
    z_cat = _cs_z_mat(_piv(pa, "pred_cat_mono"))
    z_mg1 = _cs_z_mat(_piv(pa, "pred_master_gate"))
    z_mg5 = _cs_z_mat(_piv(pa, "pred_master_h40_5s"))
    trees_h40 = 0.5 * (z_lgb + z_cat)

    sig_base = 0.50 * z_rule + 0.25 * z_mg1 + 0.25 * trees_h40
    sig_a1 = 0.50 * z_rule + 0.25 * z_mg5 + 0.25 * trees_h40
    valid_mask = np.isfinite(sig_a1)

    rk_qw_pead = np.where(valid_mask, _cs_rank_pct_mat(np.where(valid_mask, qw_earn_pead, np.nan)), np.nan)
    sig_a1_qpead = (
        0.50 * _cs_z_mat(raw_zml + FROZEN_PEAD_RANK_WEIGHT * rk_qw_pead)
        + 0.25 * z_mg5
        + 0.25 * trees_h40
    )
    veto_mask = (qw_earn_min_5d < FROZEN_VETO_QWEN_THRESH) & valid_mask

    orig_apex = bundle.scores["apex_ens"].copy()
    strat = QlibUsApexStrategy()

    # Five required candidates
    candidates = [
        ("1_Base_(rf20,b10)", "base", False, 20, 10),
        ("2_A1_5seed_(rf10,b15)", "a1", False, 10, 15),
        ("3_A1+qw_earn_pead", "a1_qpead", False, 10, 15),
        ("4_A1+Qwen_HardVeto", "a1", True, 10, 15),
        ("5_A1+qpead+HardVeto", "a1_qpead", True, 10, 15),
    ]
    base_mats = {
        "base": orig_apex[:end_idx],  # Official production Base signal
        "a1": sig_a1,
        "a1_qpead": sig_a1_qpead,
    }

    windows = [
        ("IS_2018_2022", "20180102", "20221230"),
        ("OOS_2023_2026", "20230103", "20261211"),
        ("POST_2025_2026", "20250102", "20261211"),
        ("FULL_9Y_2018_2026", "20180102", "20261211"),
    ]

    all_rows = []
    full_9y_returns: dict[str, pd.Series] = {}

    for wname, s_d, e_d in windows:
        i0 = bundle.dates.index(s_d)
        i1 = bundle.dates.index(e_d) + 1
        print(f"\n================ STAGE 1A FLAGSHIP WHOLE-SHARE IB: {wname} ({s_d}~{e_d}) ================")
        print(
            f"{'Candidate':<24} | {'Slip':>4} | {'CAGR':>7} | {'Total':>8} | {'Sharpe':>6} | {'MaxDD':>7} | {'Calmar':>6} | {'IB_Fees':>8} | {'2022':>7} | {'2025':>7} | {'2026':>7}"
        )
        print("-" * 118)
        for cname, mkey, use_veto, rf, buf in candidates:
            mat_full = base_mats[mkey].copy()
            if use_veto:
                # Apply strictly causal entry-only veto aligned to this window's rebalance schedule
                mat_full[i0:i1] = apply_entry_only_veto(
                    mat_full[i0:i1], veto_mask[i0:i1], k_long=15, buffer=buf, rebal_freq=rf
                )
            padded = np.full((T_full, len(syms)), np.nan, dtype=np.float64)
            padded[:end_idx] = mat_full
            bundle.scores["apex_ens"] = padded

            spec = dict(US_APEX_SPEC_BY_KEY["us_apex_flagship"])
            spec["rebal_freq"] = rf
            spec["buffer"] = buf

            for slip in (5.0, 10.0):
                sim = strat.execute_on_bundle(
                    bundle,
                    spec,
                    cash=100_000.0,
                    slippage_bps=slip,
                    commission_plan="tiered",
                    start_date=s_d,
                    end_date=e_d,
                    deal_price="open",
                    short_drag_ann=0.0085,
                    lot_mode=1,
                    record_trades=False,
                )
                m = sim["metrics"]
                yr = sim.get("yearly_returns", {})
                fees = float(sim.get("total_ib_fees", 0.0))
                print(
                    f"{cname:<24} | {slip:3.0f}bp | {m['cagr']*100:+6.2f}% | {m['total_return']*100:+7.1f}% | "
                    f"{m['sharpe']:+6.2f} | {-m['max_drawdown']*100:+6.2f}% | {m['calmar']:6.2f} | "
                    f"${fees:>7,.0f} | {yr.get('2022', 0.0)*100:+6.1f}% | {yr.get('2025', 0.0)*100:+6.1f}% | {yr.get('2026', 0.0)*100:+6.1f}%"
                )
                all_rows.append(
                    {
                        "preset": "us_apex_flagship",
                        "window": wname,
                        "candidate": cname,
                        "slippage_bps": slip,
                        "deal_price": "open",
                        "cagr": m["cagr"],
                        "total_return": m["total_return"],
                        "sharpe": m["sharpe"],
                        "max_drawdown": m["max_drawdown"],
                        "calmar": m["calmar"],
                        "ib_fees": fees,
                        "yearly_returns": yr,
                    }
                )
                if wname == "FULL_9Y_2018_2026" and slip == 5.0:
                    eq_s = pd.Series(sim["equity"], index=pd.to_datetime(sim["dates"], format="%Y%m%d"))
                    ret_s = eq_s.pct_change().fillna(eq_s.iloc[0] / 100_000.0 - 1.0)
                    full_9y_returns[cname] = ret_s

    # Additional preset & delay_close verification for Top candidates on FULL_9Y & OOS_2023_2026
    print("\n================ PRESET & DELAY-CLOSE ROBUSTNESS (FULL 9Y & OOS 2023-2026) ================")
    print(f"{'Preset':<20} | {'Window':<14} | {'Candidate':<22} | {'Deal':<5} | {'Slip':>4} | {'CAGR':>7} | {'Sharpe':>6} | {'MaxDD':>7} | {'Calmar':>6}")
    print("-" * 112)
    for preset_key in ("us_apex_flagship", "us_apex_long_only", "us_apex_conservative"):
        for wname, s_d, e_d in [("OOS_2023_2026", "20230103", "20261211"), ("FULL_9Y", "20180102", "20261211")]:
            i0 = bundle.dates.index(s_d)
            i1 = bundle.dates.index(e_d) + 1
            for cname, mkey, use_veto, rf, buf in [
                ("1_Base_(rf20,b10)", "base", False, 20, 10),
                ("2_A1_5seed_(rf10,b15)", "a1", False, 10, 15),
                ("4_A1+Qwen_HardVeto", "a1", True, 10, 15),
            ]:
                mat_full = base_mats[mkey].copy()
                if use_veto:
                    mat_full[i0:i1] = apply_entry_only_veto(
                        mat_full[i0:i1], veto_mask[i0:i1], k_long=15, buffer=buf, rebal_freq=rf
                    )
                padded = np.full((T_full, len(syms)), np.nan, dtype=np.float64)
                padded[:end_idx] = mat_full
                bundle.scores["apex_ens"] = padded
                spec = dict(US_APEX_SPEC_BY_KEY[preset_key])
                spec["rebal_freq"] = rf
                spec["buffer"] = buf
                deals = [("open", 5.0), ("open", 10.0)]
                if preset_key == "us_apex_flagship" and wname == "FULL_9Y":
                    deals.append(("close", 5.0))
                for dp, slip in deals:
                    sim = strat.execute_on_bundle(
                        bundle,
                        spec,
                        cash=100_000.0,
                        slippage_bps=slip,
                        commission_plan="tiered",
                        start_date=s_d,
                        end_date=e_d,
                        deal_price=dp,
                        short_drag_ann=0.0085,
                        lot_mode=1,
                        record_trades=False,
                    )
                    m = sim["metrics"]
                    print(
                        f"{preset_key:<20} | {wname:<14} | {cname:<22} | {dp:<5} | {slip:3.0f}bp | "
                        f"{m['cagr']*100:+6.2f}% | {m['sharpe']:+6.2f} | {-m['max_drawdown']*100:+6.2f}% | {m['calmar']:6.2f}"
                    )
                    all_rows.append(
                        {
                            "preset": preset_key,
                            "window": wname,
                            "candidate": cname,
                            "slippage_bps": slip,
                            "deal_price": dp,
                            "cagr": m["cagr"],
                            "total_return": m["total_return"],
                            "sharpe": m["sharpe"],
                            "max_drawdown": m["max_drawdown"],
                            "calmar": m["calmar"],
                            "ib_fees": float(sim.get("total_ib_fees", 0.0)),
                            "yearly_returns": sim.get("yearly_returns", {}),
                        }
                    )

    bundle.scores["apex_ens"] = orig_apex

    # Unbiased 20-phase paired robustness audit (LCM(10, 20) = 20, full rebalance cycle coverage)
    if "--with-phase-audit" in sys.argv:
        print("\n================ UNBIASED 20-PHASE PAIRED AUDIT: Base_bundle (10,15) vs (20,10) ================")
        for preset in ("us_apex_flagship", "us_apex_conservative", "us_apex_long_only"):
            for wname, s_d, e_d in windows:
                i0 = bundle.dates.index(s_d)
                for slip in (5.0, 10.0):
                    r20, r10 = [], []
                    for off in range(20):
                        s_off = bundle.dates[i0 + off]
                        sp20 = dict(US_APEX_SPEC_BY_KEY[preset]); sp20["rebal_freq"] = 20; sp20["buffer"] = 10
                        sp10 = dict(US_APEX_SPEC_BY_KEY[preset]); sp10["rebal_freq"] = 10; sp10["buffer"] = 15
                        m20 = strat.execute_on_bundle(
                            bundle, sp20, cash=100_000.0, slippage_bps=slip, commission_plan="tiered",
                            start_date=s_off, end_date=e_d, deal_price="open", short_drag_ann=0.0085, lot_mode=1, record_trades=False,
                        )["metrics"]
                        m10 = strat.execute_on_bundle(
                            bundle, sp10, cash=100_000.0, slippage_bps=slip, commission_plan="tiered",
                            start_date=s_off, end_date=e_d, deal_price="open", short_drag_ann=0.0085, lot_mode=1, record_trades=False,
                        )["metrics"]
                        r20.append((m20["cagr"] * 100, m20["sharpe"], -m20["max_drawdown"] * 100))
                        r10.append((m10["cagr"] * 100, m10["sharpe"], -m10["max_drawdown"] * 100))
                    a20, a10 = np.array(r20), np.array(r10)
                    ds = a10[:, 1] - a20[:, 1]
                    # Note: 1-day shifted 9Y paths share ~99.5% overlap; report paired mean diff & win count (NOT independent t-test)
                    print(
                        f"{preset:<20} | {wname:<17} | {slip:2.0f}bp | "
                        f"(20,10): {a20[:,0].mean():+6.2f}%/{a20[:,1].mean():+.3f}/{a20[:,2].mean():+6.2f}% [p0:{a20[0,0]:+6.2f}%/{a20[0,1]:+.2f}] | "
                        f"(10,15): {a10[:,0].mean():+6.2f}%/{a10[:,1].mean():+.3f}/{a10[:,2].mean():+6.2f}% [p0:{a10[0,0]:+6.2f}%/{a10[0,1]:+.2f}] | "
                        f"dSh={ds.mean():+.3f} (win={int((ds>0).sum())}/20)"
                    )

    # Persist artifacts strictly in ~/.qlib/us_opt_roadmap/stage1/
    ret_df = pd.DataFrame(full_9y_returns)
    ret_df.index.name = "date"
    ret_df.to_parquet(OUT_DIR / "stage1a_flagship_returns.parquet")
    (OUT_DIR / "stage1a_eval_results.json").write_text(
        json.dumps(all_rows, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[Stage 1A DONE] in {time.time()-t0:.1f}s -> saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
