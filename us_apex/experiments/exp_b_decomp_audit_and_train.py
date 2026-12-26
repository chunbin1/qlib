"""实验 B Step 2 & Step 3：9年 vs 截断后双窗口因子审计 + 严格三组解耦对照实验。

对照组（完全同架构、同 18 折 Walk-Forward、同 5-Seed MASTER-Gate bf16）：
  - Exp_A1             : 现行 FinBERT 特征（复用 preds_exp_a.parquet）
  - Exp_B0_Decomp_FB   : 纯 FinBERT 特征解耦（拆出 +log_news_cnt_20d 与 -fb_mean_20d）
  - Exp_B1_Decomp_Qwen : Qwen2.5-3B 特征解耦（拆出 +log_news_cnt_20d 与 -qwen_mean_20d + qwen_earn_pead）

严格隔离：只读 ~/.qlib/us_apex_cache，所有产物写入 ~/.qlib/us_apex_exp/exp_b/。
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

US_APEX_DIR = Path(__file__).resolve().parents[1]
if str(US_APEX_DIR) not in sys.path:
    sys.path.insert(0, str(US_APEX_DIR))

CACHE_DIR = Path("~/.qlib/us_apex_cache").expanduser()
EXP_A_DIR = Path("~/.qlib/us_apex_exp/exp_a").expanduser()
EXP_B_DIR = Path("~/.qlib/us_apex_exp/exp_b").expanduser()


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m_exp_a = _load_mod("exp_a", Path(__file__).resolve().parent / "exp_a_multi_horizon.py")
m06 = m_exp_a.m06


def compute_news_matrices(
    scored_df: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    stock_cols: list[str],
    eps_spy_arr: np.ndarray,
    prefix: str,
) -> dict[str, pd.DataFrame]:
    date_idx = {d: i for i, d in enumerate(calendar)}
    col_idx = {s: i for i, s in enumerate(stock_cols)}
    T, N = len(calendar), len(stock_cols)

    s_sum = np.zeros((T, N), dtype=np.float32)
    s_cnt = np.zeros((T, N), dtype=np.float32)
    e_sum = np.zeros((T, N), dtype=np.float32)
    e_cnt = np.zeros((T, N), dtype=np.float32)
    a_sum = np.zeros((T, N), dtype=np.float32)
    a_cnt = np.zeros((T, N), dtype=np.float32)

    df = scored_df.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    for td, syms_str, is_e, is_a, sc in zip(
        df["trade_date"], df["symbols"], df["is_earnings"], df["is_analyst"], df["fb_score"]
    ):
        ti = date_idx.get(td)
        if ti is None:
            continue
        for s in str(syms_str).split("|"):
            si = col_idx.get(s)
            if si is None:
                continue
            s_sum[ti, si] += sc
            s_cnt[ti, si] += 1.0
            if is_e:
                e_sum[ti, si] += sc
                e_cnt[ti, si] += 1.0
            if is_a:
                a_sum[ti, si] += sc
                a_cnt[ti, si] += 1.0

    sum_df = pd.DataFrame(s_sum, index=calendar, columns=stock_cols)
    cnt_df = pd.DataFrame(s_cnt, index=calendar, columns=stock_cols)
    anal_sum_df = pd.DataFrame(a_sum, index=calendar, columns=stock_cols)
    anal_cnt_df = pd.DataFrame(a_cnt, index=calendar, columns=stock_cols)

    cnt5 = cnt_df.rolling(5, min_periods=1).sum()
    cnt20 = cnt_df.rolling(20, min_periods=1).sum()
    sum5 = sum_df.rolling(5, min_periods=1).sum()
    sum20 = sum_df.rolling(20, min_periods=1).sum()
    sum60 = sum_df.rolling(60, min_periods=1).sum()
    mean5 = sum5 / (cnt5 + 1e-3)
    mean20 = sum20 / (cnt20 + 1e-3)
    mean60 = sum60 / (cnt_df.rolling(60, min_periods=1).sum() + 1e-3)

    # PEAD composite with 20d half-life decay
    earn_pead = np.zeros((T, N), dtype=np.float32)
    earn_dec = np.zeros((T, N), dtype=np.float32)
    last_t = np.full(N, -999, dtype=np.int32)
    last_sc = np.zeros(N, dtype=np.float32)
    last_gap = np.zeros(N, dtype=np.float32)
    for ti in range(T):
        hit = e_cnt[ti] > 0
        if hit.any():
            last_t[hit] = ti
            last_sc[hit] = e_sum[ti, hit] / e_cnt[ti, hit]
            last_gap[hit] = eps_spy_arr[ti, hit]
        age = ti - last_t
        active = (age >= 0) & (age <= 60)
        decay = np.where(active, np.exp(-age / 20.0), 0.0).astype(np.float32)
        earn_dec[ti] = last_sc * decay
        earn_pead[ti] = (last_sc * np.sign(last_gap) + last_gap * 5.0) * decay

    return {
        "log_news_cnt_20d": np.log1p(cnt20).astype(np.float32),
        f"{prefix}_mean_5d": mean5.astype(np.float32),
        f"{prefix}_mean_20d": mean20.astype(np.float32),
        f"{prefix}_sent_accel": (mean5 - mean60).astype(np.float32),
        f"{prefix}_anal_mean_60d": (anal_sum_df.rolling(60, min_periods=1).sum() / (anal_cnt_df.rolling(60, min_periods=1).sum() + 1e-3)).astype(np.float32),
        f"{prefix}_anal_sum_60d": anal_sum_df.rolling(60, min_periods=1).sum().astype(np.float32),
        f"{prefix}_earn_decay": pd.DataFrame(earn_dec, index=calendar, columns=stock_cols),
        f"{prefix}_earn_pead": pd.DataFrame(earn_pead, index=calendar, columns=stock_cols),
    }


def _mat_to_panel(mats: dict[str, pd.DataFrame]) -> pd.DataFrame:
    out = None
    for col, mat in mats.items():
        s = mat.stack().reset_index()
        s.columns = ["date", "symbol", col]
        if out is None:
            out = s
        else:
            out[col] = s[col].to_numpy(dtype=np.float32)
    assert out is not None
    return out


def run_dual_window_audit(panel: pd.DataFrame, feat_cols: list[str]) -> str:
    lines = [
        "\n================ STEP 2: DUAL-WINDOW FACTOR AUDIT (2018-2024 vs 2025-2026) ================",
        f"{'Feature':<22} | {'Window':<10} | {'H=10 IC(t)':>14} | {'H=20 IC(t)':>14} | {'H=40 IC(t)':>14}",
        "-" * 86,
    ]
    w1 = panel[(panel["date"] >= "2018-01-01") & (panel["date"] < "2025-01-01")]
    w2 = panel[panel["date"] >= "2025-01-01"]
    for col in feat_cols:
        for wname, sub in [("2018-2024", w1), ("2025-2026", w2)]:
            cells = []
            for H in [10, 20, 40]:
                s = sub[["date", col, f"fwd_open_{H}"]].dropna().copy()
                s["rf"] = s.groupby("date")[col].rank(pct=True)
                s["rl"] = s.groupby("date")[f"fwd_open_{H}"].rank(pct=True)
                ics = s.groupby("date").apply(lambda g: np.corrcoef(g["rf"], g["rl"])[0, 1], include_groups=False).dropna()
                ic_m = float(ics.mean())
                t_st = float(ic_m / (ics.std() / np.sqrt(len(ics)) + 1e-12)) if len(ics) > 1 else 0.0
                cells.append(f"{ic_m:+.4f}({t_st:+.1f})")
            lines.append(f"{col:<22} | {wname:<10} | {cells[0]:>14} | {cells[1]:>14} | {cells[2]:>14}")
        lines.append("-" * 86)
    rep = "\n".join(lines)
    print(rep, flush=True)
    return rep


def train_trees_h40_custom(panel: pd.DataFrame, mono_spec: list[tuple[str, int]], prefix: str) -> pd.DataFrame:
    feats = [f for f, _ in mono_spec]
    signs = [s for _, s in mono_spec]
    df = panel[["date", "symbol", "fwd_open_40"] + feats].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"] >= "2015-06-01"].sort_values(["date", "symbol"]).reset_index(drop=True)
    for c in feats:
        rk = df.groupby("date")[c].rank(pct=True)
        df[c] = (rk * 2.0 - 1.0).fillna(0.0).astype(np.float32)

    has_label = df["fwd_open_40"].notna()
    ex40 = df["fwd_open_40"] - df.groupby("date")["fwd_open_40"].transform("mean")
    df["y"] = ex40.clip(-0.40, 0.40).astype(np.float32)

    all_dates = np.sort(df["date"].unique())
    max_date = pd.Timestamp(all_dates[-1])
    end_bound = (max_date + pd.DateOffset(months=6)).strftime("%Y-%m-%d")
    split_points = pd.date_range("2018-01-01", end_bound, freq="6MS")
    embargo = 42

    p_lgb = np.full(len(df), np.nan, dtype=np.float32)
    p_cat = np.full(len(df), np.nan, dtype=np.float32)
    for i in range(len(split_points) - 1):
        t_s, t_e = pd.Timestamp(split_points[i]), pd.Timestamp(split_points[i + 1])
        te = (df["date"] >= t_s) & (df["date"] < t_e)
        if not te.any():
            continue
        prior = all_dates[all_dates < t_s]
        if len(prior) <= embargo + 120:
            continue
        train_cutoff = prior[-embargo - 1]
        tr = (df["date"] <= train_cutoff) & has_label
        if not tr.any():
            continue
        X_tr = df.loc[tr, feats].to_numpy(dtype=np.float32)
        y_tr = df.loc[tr, "y"].to_numpy(dtype=np.float32)
        X_te = df.loc[te, feats].to_numpy(dtype=np.float32)

        m_lgb = lgb.LGBMRegressor(
            n_estimators=180, learning_rate=0.03, max_depth=4, num_leaves=12,
            min_child_samples=250, colsample_bytree=0.75, subsample=0.8, subsample_freq=1,
            reg_alpha=10.0, reg_lambda=40.0, monotone_constraints=signs,
            n_jobs=4, random_state=42, verbose=-1,
        )
        m_lgb.fit(X_tr, y_tr)
        p_lgb[te.to_numpy()] = m_lgb.predict(X_te)

        m_cat = CatBoostRegressor(
            iterations=250, learning_rate=0.03, depth=4, l2_leaf_reg=40.0,
            monotone_constraints=signs, random_seed=42, thread_count=4, verbose=0,
            allow_writing_files=False,
        )
        m_cat.fit(X_tr, y_tr)
        p_cat[te.to_numpy()] = m_cat.predict(X_te)

    oos_mask = df["date"] >= "2018-01-01"
    out = df.loc[oos_mask, ["date", "symbol"]].copy()
    out[f"{prefix}_lgb"] = p_lgb[oos_mask.to_numpy()]
    out[f"{prefix}_cat"] = p_cat[oos_mask.to_numpy()]
    return out


def compute_causal_consistent_sign(
    panel: pd.DataFrame,
    col: str,
    default_sign: int,
    *,
    cutoff_date: str | pd.Timestamp = "2018-01-01",
    horizon_td: int = 40,
    label_col: str = "fwd_open_40",
    min_days_per_half: int = 20,
) -> int:
    """Strictly causal sign estimation using ONLY historical data strictly before `cutoff_date`
    (with `horizon_td + 2` trading-day embargo so no label matures on or after `cutoff_date`).
    """
    cut_ts = pd.Timestamp(cutoff_date)
    dates_pre = np.sort(pd.to_datetime(panel.loc[panel["date"] < cut_ts, "date"]).unique())
    embargo_buf = int(horizon_td) + 2
    if len(dates_pre) <= embargo_buf + 2 * int(min_days_per_half):
        return int(default_sign)
    safe_end = pd.Timestamp(dates_pre[-(embargo_buf + 1)])
    hist = panel[pd.to_datetime(panel["date"]) <= safe_end][["date", col, label_col]].dropna()
    u_dates = np.sort(hist["date"].unique())
    if len(u_dates) < 2 * int(min_days_per_half):
        return int(default_sign)

    mid = len(u_dates) // 2
    w1 = hist[hist["date"] < u_dates[mid]]
    w2 = hist[hist["date"] >= u_dates[mid]]
    ics: list[float] = []
    for sub in (w1, w2):
        s = sub.copy()
        s["rf"] = s.groupby("date")[col].rank(pct=True)
        s["rl"] = s.groupby("date")[label_col].rank(pct=True)
        day_ics = s.groupby("date").apply(
            lambda g: np.corrcoef(g["rf"], g["rl"])[0, 1]
            if len(g) >= 20 and g["rf"].std() > 0 and g["rl"].std() > 0
            else np.nan,
            include_groups=False,
        ).dropna()
        if len(day_ics) < int(min_days_per_half):
            return int(default_sign)
        ics.append(float(day_ics.mean()))
    if np.isfinite(ics[0]) and np.isfinite(ics[1]) and ics[0] * ics[1] > 0:
        return 1 if ics[0] > 0 else -1
    return int(default_sign)


def main() -> None:
    t0 = time.time()
    EXP_B_DIR.mkdir(parents=True, exist_ok=True)
    qwen_full = pd.read_parquet(EXP_B_DIR / "qwen_scored_full.parquet")
    fb_full = pd.read_parquet(CACHE_DIR / "finbert_scored.parquet")
    mkt_raw = pd.read_parquet(CACHE_DIR / "market_state.parquet")

    base_tech_cols = [
        "date", "symbol", "open", "close", "fwd_open_1", "fwd_open_10", "fwd_open_20", "fwd_open_40",
        "raw_log_dv_20d" if False else "log_dv_20d",
        "beta_spy_60", "idio_mom_120d", "fip_cont_60d", "fip_cont_120d",
        "mom_252_21", "sharpe_mom_120d", "high_252_ratio", "m5_late_early_diff_20d_fill",
        "m5_amihud_20d_fill", "ivol_60d", "max_ret_20d",
        "anal_fb_60d", "fb_sent_20d",
    ]
    panel = pd.read_parquet(CACHE_DIR / "us_apex_panel.parquet", columns=base_tech_cols)
    panel["date"] = pd.to_datetime(panel["date"])
    panel = panel.sort_values(["date", "symbol"]).reset_index(drop=True)

    calendar = pd.DatetimeIndex(np.sort(panel["date"].unique()))
    stock_cols = sorted(panel["symbol"].unique())
    open_m = panel.pivot(index="date", columns="symbol", values="open").reindex(calendar)
    close_m = panel.pivot(index="date", columns="symbol", values="close").reindex(calendar)
    gap_m = open_m / close_m.shift(1) - 1.0
    spy_o = pd.read_parquet(CACHE_DIR / "wide_open.parquet")[["SPY"]].reindex(calendar)
    spy_c = pd.read_parquet(CACHE_DIR / "wide_close.parquet")[["SPY"]].reindex(calendar)
    spy_gap = (spy_o["SPY"] / spy_c["SPY"].shift(1) - 1.0).to_numpy(dtype=np.float32)[:, None]
    eps_spy_arr = np.nan_to_num(gap_m.to_numpy(dtype=np.float32) - spy_gap, nan=0.0)

    print("[Exp B] Recomputing decoupled news matrices (FinBERT & Qwen2.5-3B)...", flush=True)
    mats_fb = compute_news_matrices(fb_full, calendar, stock_cols, eps_spy_arr, "fb")
    mats_qw = compute_news_matrices(qwen_full, calendar, stock_cols, eps_spy_arr, "qw")
    all_mats = {**mats_fb, **{k: v for k, v in mats_qw.items() if k != "log_news_cnt_20d"}}
    news_panel = _mat_to_panel(all_mats)
    panel = panel.merge(news_panel, on=["date", "symbol"], how="left")

    audit_cols = [
        "log_news_cnt_20d",
        "fb_mean_5d", "qw_mean_5d",
        "fb_mean_20d", "qw_mean_20d",
        "fb_sent_accel", "qw_sent_accel",
        "fb_anal_mean_60d", "qw_anal_mean_60d",
        "fb_anal_sum_60d", "qw_anal_sum_60d",
        "fb_earn_pead", "qw_earn_pead",
    ]
    audit_rep = run_dual_window_audit(panel, audit_cols)

    # 构建双窗口方向一致的解耦特征规格
    base_tree_nonnews = [
        ("idio_mom_120d", 1), ("fip_cont_60d", 1), ("fip_cont_120d", 1),
        ("mom_252_21", 1), ("sharpe_mom_120d", 1), ("high_252_ratio", 1),
        ("log_dv_20d", 1), ("m5_late_early_diff_20d_fill", 1),
        ("m5_amihud_20d_fill", -1), ("ivol_60d", -1), ("max_ret_20d", -1),
    ]
    base_mg_nonnews = [
        ("idio_mom_120d", 1), ("fip_cont_60d", 1), ("fip_cont_120d", 1),
        ("sharpe_mom_120d", 1), ("m5_late_early_diff_20d_fill", 1),
        ("m5_amihud_20d_fill", -1), ("ivol_60d", -1),
    ]

    # Strictly causal pre-2018 sign check (never reads 2018-2026 OOS fwd_open_40!)
    fb_news_spec = [
        ("log_news_cnt_20d", 1),
        ("fb_mean_20d", -1),
        ("fb_mean_5d", -1),
        ("fb_sent_accel", compute_causal_consistent_sign(panel, "fb_sent_accel", 1, cutoff_date="2018-01-01")),
    ]
    qw_news_spec = [
        ("log_news_cnt_20d", 1),
        ("qw_mean_20d", -1),
        ("qw_mean_5d", -1),
        ("qw_sent_accel", compute_causal_consistent_sign(panel, "qw_sent_accel", 1, cutoff_date="2018-01-01")),
        ("qw_earn_pead", compute_causal_consistent_sign(panel, "qw_earn_pead", 1, cutoff_date="2018-01-01")),
    ]

    print("\n=== Step 3a: Training Exp_B0_Decomp_FB (Trees + 5-Seed MASTER) ===", flush=True)
    b0_trees = train_trees_h40_custom(panel, base_tree_nonnews + fb_news_spec, "b0")
    b0_mg = m_exp_a.train_master_multiseed(panel, mkt_raw, base_mg_nonnews + fb_news_spec, "fwd_open_40", 0.40, 42, m_exp_a.SEEDS, "b0_mg")

    print("\n=== Step 3b: Training Exp_B1_Decomp_Qwen (Trees + 5-Seed MASTER) ===", flush=True)
    b1_trees = train_trees_h40_custom(panel, base_tree_nonnews + qw_news_spec, "b1")
    b1_mg = m_exp_a.train_master_multiseed(panel, mkt_raw, base_mg_nonnews + qw_news_spec, "fwd_open_40", 0.40, 42, m_exp_a.SEEDS, "b1_mg")

    exp_a_preds = pd.read_parquet(EXP_A_DIR / "preds_exp_a.parquet")
    exp_a_preds["date"] = pd.to_datetime(exp_a_preds["date"])
    merged = exp_a_preds.merge(b0_trees, on=["date", "symbol"], how="left")
    merged = merged.merge(b0_mg[["date", "symbol", "b0_mg_5s"]], on=["date", "symbol"], how="left")
    merged = merged.merge(b1_trees, on=["date", "symbol"], how="left")
    merged = merged.merge(b1_mg[["date", "symbol", "b1_mg_5s"]], on=["date", "symbol"], how="left")
    merged.to_parquet(EXP_B_DIR / "preds_exp_b.parquet", index=False)

    # Continuous backtest comparison
    oos_dates = pd.DatetimeIndex(np.sort(merged["date"].unique()))
    wide_open = pd.read_parquet(CACHE_DIR / "wide_open.parquet")
    wide_close = pd.read_parquet(CACHE_DIR / "wide_close.parquet")
    etf_exit_open = wide_open.shift(-2).where(wide_open.shift(-2).notna(), wide_close.shift(-1))
    etf_open_r = (etf_exit_open / wide_open.shift(-1) - 1.0).reindex(oos_dates).fillna(0.0)
    ms = mkt_raw.reindex(oos_dates).ffill().fillna(0.0)

    dv_m = merged.pivot(index="date", columns="symbol", values="raw_log_dv_20d").reindex(oos_dates).ffill().fillna(15.0)
    beta_m = merged.pivot(index="date", columns="symbol", values="beta_spy_60").reindex(oos_dates).ffill().fillna(1.0)
    ret1_m = m06.build_stock_ret1_open_matrix(
        merged.pivot(index="date", columns="symbol", values="fwd_open_1"),
        wide_open,
        wide_close,
        oos_dates,
    )
    tradable_open_m = wide_open.shift(-1).notna().reindex(index=oos_dates, columns=ret1_m.columns).fillna(False)

    for col in ["zero_ml_rule", "pred_lgb_mono", "pred_cat_mono", "pred_master_gate", "pred_master_h40_5s", "b0_lgb", "b0_cat", "b0_mg_5s", "b1_lgb", "b1_cat", "b1_mg_5s"]:
        merged[f"{col}_z"] = m_exp_a._cs_z(merged, col)

    merged["sig_Base"] = 0.50 * merged["zero_ml_rule_z"] + 0.25 * merged["pred_master_gate_z"] + 0.125 * (merged["pred_lgb_mono_z"] + merged["pred_cat_mono_z"])
    merged["sig_A1"] = 0.50 * merged["zero_ml_rule_z"] + 0.25 * merged["pred_master_h40_5s_z"] + 0.125 * (merged["pred_lgb_mono_z"] + merged["pred_cat_mono_z"])
    merged["sig_B0_Decomp_FB"] = 0.50 * merged["zero_ml_rule_z"] + 0.25 * merged["b0_mg_5s_z"] + 0.125 * (merged["b0_lgb_z"] + merged["b0_cat_z"])
    merged["sig_B1_Decomp_Qwen"] = 0.50 * merged["zero_ml_rule_z"] + 0.25 * merged["b1_mg_5s_z"] + 0.125 * (merged["b1_lgb_z"] + merged["b1_cat_z"])

    lines = [audit_rep, "\n================ STEP 3: CONTINUOUS OOS ABLATION (Flagship Adaptive IWM tv22%) ================"]
    lines.append(f"{'Signal':<20} | {'Sched':<10} | {'NetCAGR':>8} | {'Sharpe':>6} | {'MaxDD':>7} | {'2022':>7} | {'2025':>7} | {'2026':>7}")
    lines.append("-" * 88)
    for sname in ["Base", "A1", "B0_Decomp_FB", "B1_Decomp_Qwen"]:
        sm = merged.pivot(index="date", columns="symbol", values=f"sig_{sname}").reindex(oos_dates)
        for rf, buf in [(20, 10), (10, 15)]:
            res = m06.run_apex_sim(sm, dv_m, beta_m, ret1_m, etf_open_r, ms, 15, buf, rf, "adaptive", "dv_cap12", "IWM", 0.22, use_gld=True, tradable_open_m=tradable_open_m)
            n = res["net"]
            yr = res["yearly"]
            lines.append(
                f"{sname:<20} | rf={rf:2d},b={buf:2d} | {n['cagr']*100:+7.2f}% | {n['sharpe']:+6.2f} | "
                f"{n['max_dd']*100:+6.2f}% | {yr.get(2022,0)*100:+6.1f}% | {yr.get(2025,0)*100:+6.1f}% | {yr.get(2026,0)*100:+6.1f}%"
            )
    full_rep = "\n".join(lines)
    print(full_rep, flush=True)
    (EXP_B_DIR / "exp_b_full_report.txt").write_text(full_rep, encoding="utf-8")
    print(f"[Exp B Step 2+3 DONE] in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
