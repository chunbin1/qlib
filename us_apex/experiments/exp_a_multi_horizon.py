"""实验 A：多周期 (H=10 + H=40) + 5-Seed MASTER-FactorGate + 双周宽缓冲带消融。

严格隔离：只读 ~/.qlib/us_apex_cache，所有产物写入 ~/.qlib/us_apex_exp/exp_a/。
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor

US_APEX_DIR = Path(__file__).resolve().parents[1]
if str(US_APEX_DIR) not in sys.path:
    sys.path.insert(0, str(US_APEX_DIR))

CACHE_DIR = Path("~/.qlib/us_apex_cache").expanduser()
EXP_DIR = Path("~/.qlib/us_apex_exp/exp_a").expanduser()


def _load_mod(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, US_APEX_DIR / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m05 = _load_mod("m05_master", "05_train_master_gate_gpu.py")
m06 = _load_mod("m06_backtest", "06_backtest_and_stress.py")

SEEDS = [42, 102, 202, 302, 402]

H10_MONO_SPEC: list[tuple[str, int]] = [
    ("m5_late_early_diff_20d_fill", 1),
    ("fip_cont_60d", 1),
    ("fip_cont_120d", 1),
    ("idio_mom_120d", 1),
    ("mom_252_21", 1),
    ("earn_pead_score", 1),
    ("earn_fb_decay", 1),
    ("no_news_rev_5d", 1),
    ("anal_fb_60d", 1),
    ("fb_sent_5d", 1),
    ("fb_sent_20d", 1),
    ("fb_sent_accel", 1),
    ("m5_amihud_20d_fill", -1),
    ("ivol_60d", -1),
]
H10_FEATS = [f for f, _ in H10_MONO_SPEC]
H10_SIGNS = [s for _, s in H10_MONO_SPEC]


def _cs_z(df: pd.DataFrame, col: str) -> pd.Series:
    m = df.groupby("date")[col].transform("mean")
    s = df.groupby("date")[col].transform("std").replace(0, np.nan)
    return ((df[col] - m) / (s + 1e-9)).fillna(0.0).astype(np.float32)


def _eval_horizon(df: pd.DataFrame, pred_col: str, label_col: str, horizon: int) -> tuple[float, float, float]:
    s = df[["date", pred_col, label_col]].dropna().copy()
    s["rk"] = s.groupby("date")[pred_col].rank(ascending=False, method="first")
    s["rk_b"] = s.groupby("date")[pred_col].rank(ascending=True, method="first")
    ann = 252.0 / float(horizon) * 100.0
    top15 = float(s[s["rk"] <= 15].groupby("date")[label_col].mean().mean() * ann)
    bot15 = float(s[s["rk_b"] <= 15].groupby("date")[label_col].mean().mean() * ann)
    s["rf"] = s.groupby("date")[pred_col].rank(pct=True)
    s["rl"] = s.groupby("date")[label_col].rank(pct=True)
    ics = s.groupby("date").apply(lambda g: np.corrcoef(g["rf"], g["rl"])[0, 1], include_groups=False).dropna()
    return top15, bot15, float(ics.mean())


def train_master_multiseed(
    panel_df: pd.DataFrame,
    mkt_raw: pd.DataFrame,
    mono_spec: list[tuple[str, int]],
    label_col: str,
    y_clip: float,
    embargo: int,
    seeds: list[int],
    prefix: str,
) -> pd.DataFrame:
    t0 = time.time()
    device = m05._pick_device()
    feats = [f for f, _ in mono_spec]
    need_cols = ["date", "symbol", label_col] + feats
    df = panel_df[need_cols].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"] >= pd.Timestamp(m05.TRAIN_START_DATE)].sort_values(["date", "symbol"]).reset_index(drop=True)

    for c, sgn in mono_spec:
        rk = df.groupby("date")[c].rank(pct=True)
        df[c] = ((rk * 2.0 - 1.0) * sgn).fillna(0.0).astype(np.float32)

    ex = df[label_col] - df.groupby("date")[label_col].transform("mean")
    df["y_ex"] = ex.clip(-y_clip, y_clip).astype(np.float32)

    dates = pd.DatetimeIndex(np.sort(df["date"].unique()))
    syms = sorted(df["symbol"].unique())
    T, N = len(dates), len(syms)
    d_idx = {d: i for i, d in enumerate(dates)}
    s_idx = {s: i for i, s in enumerate(syms)}

    X_grid = np.zeros((T, N, len(feats)), dtype=np.float32)
    Y_grid = np.zeros((T, N), dtype=np.float32)
    Valid_label = np.zeros((T, N), dtype=bool)
    Active_grid = np.zeros((T, N), dtype=bool)

    ti = np.array([d_idx[d] for d in df["date"]], dtype=np.int32)
    si = np.array([s_idx[s] for s in df["symbol"]], dtype=np.int32)
    X_grid[ti, si, :] = df[feats].to_numpy(dtype=np.float32)
    y_vals = df["y_ex"].to_numpy(dtype=np.float32)
    Valid_label[ti, si] = ~np.isnan(y_vals)
    Y_grid[ti, si] = np.nan_to_num(y_vals, nan=0.0)
    Active_grid[ti, si] = True

    mkt_cols = [c for c in m05.DEFAULT_MKT_COLS if c in mkt_raw.columns] or m05.DEFAULT_MKT_COLS
    mkt_z_arr = m05._compute_mkt_z(mkt_raw, dates, mkt_cols)

    X_t = torch.from_numpy(X_grid).float().to(device)
    Y_t = torch.from_numpy(Y_grid).float().to(device)
    V_t = torch.from_numpy(Valid_label).to(device)
    A_t = torch.from_numpy(Active_grid).to(device)
    M_t = torch.from_numpy(mkt_z_arr).float().to(device)

    max_date = dates[-1]
    end_bound = (max_date + pd.DateOffset(months=6)).strftime("%Y-%m-%d")
    split_points = pd.date_range("2018-01-01", end_bound, freq="6MS")

    oos_mask = df["date"] >= "2018-01-01"
    oos_ti = ti[oos_mask.to_numpy()]
    oos_si = si[oos_mask.to_numpy()]
    out = df.loc[oos_mask, ["date", "symbol", label_col]].copy()

    z_cols: list[str] = []
    horizon = 10 if "10" in label_col else (20 if "20" in label_col else 40)
    for seed in seeds:
        ts_seed = time.time()
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)

        pred_grid = np.full((T, N), np.nan, dtype=np.float32)
        for i in range(len(split_points) - 1):
            t_s, t_e = pd.Timestamp(split_points[i]), pd.Timestamp(split_points[i + 1])
            test_t = [t for t in range(T) if t_s <= dates[t] < t_e]
            if not test_t:
                continue
            train_end_t = test_t[0] - embargo - 1
            all_tr_t = [t for t in range(train_end_t + 1) if int(Valid_label[t].sum()) >= 50]
            if len(all_tr_t) < 120:
                continue

            tr_t, va_t = m05.split_train_val_with_embargo(all_tr_t, embargo_td=embargo, horizon_td=horizon)

            model = m05.MASTERFactorGateNet(d_feat=len(feats), d_mkt=M_t.shape[1]).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)

            best_val, best_state, bad_ep = 1e9, None, 0
            use_amp = device.type == "cuda"
            for _ep in range(20):
                model.train()
                perm = np.random.permutation(tr_t)
                for b_start in range(0, len(perm), 64):
                    b_idx = torch.tensor(perm[b_start : b_start + 64], device=device)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        p = model(X_t[b_idx], M_t[b_idx], ~V_t[b_idx])
                    loss = m05.batched_topk_ic_loss(p.float(), Y_t[b_idx], V_t[b_idx])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

                model.eval()
                with torch.inference_mode():
                    va_preds = []
                    for v_start in range(0, len(va_t), 64):
                        v_idx = torch.tensor(va_t[v_start : v_start + 64], device=device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                            va_preds.append(model(X_t[v_idx], M_t[v_idx], ~V_t[v_idx]).float())
                    pv = torch.cat(va_preds, dim=0)
                    va_idx_all = torch.tensor(va_t, device=device)
                    v_loss = float(m05.batched_topk_ic_loss(pv, Y_t[va_idx_all], V_t[va_idx_all]).item())
                if v_loss < best_val:
                    best_val = v_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    bad_ep = 0
                else:
                    bad_ep += 1
                    if bad_ep >= 5:
                        break

            if best_state is not None:
                model.load_state_dict(best_state)
            model.eval()
            with torch.inference_mode():
                te_preds = []
                for t_start in range(0, len(test_t), 64):
                    te_idx = torch.tensor(test_t[t_start : t_start + 64], device=device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        te_preds.append(model(X_t[te_idx], M_t[te_idx], ~A_t[te_idx]).float().cpu().numpy())
                pred_grid[test_t] = np.concatenate(te_preds, axis=0)
            del model, opt, sched
        if device.type == "cuda":
            torch.cuda.empty_cache()

        col = f"{prefix}_s{seed}"
        out[col] = pred_grid[oos_ti, oos_si]
        z_col = f"{col}_z"
        out[z_col] = _cs_z(out, col)
        z_cols.append(z_col)
        t15, b15, ic = _eval_horizon(out, col, label_col, horizon)
        print(
            f"  [{prefix} seed={seed}] Top15={t15:+.2f}%, Bot15={b15:+.2f}%, "
            f"Spread={t15-b15:+.2f}%, IC={ic:+.4f} ({time.time()-ts_seed:.1f}s)",
            flush=True,
        )

    ens_col = f"{prefix}_5s"
    out[ens_col] = out[z_cols].mean(axis=1).astype(np.float32)
    t15, b15, ic = _eval_horizon(out, ens_col, label_col, horizon)
    print(
        f"  [{prefix} 5-SEED ENS] Top15={t15:+.2f}%, Bot15={b15:+.2f}%, "
        f"Spread={t15-b15:+.2f}%, IC={ic:+.4f} (total {time.time()-t0:.1f}s)",
        flush=True,
    )
    return out


def train_trees_h10(panel_df: pd.DataFrame) -> pd.DataFrame:
    t0 = time.time()
    need_cols = ["date", "symbol", "fwd_open_10"] + H10_FEATS
    df = panel_df[need_cols].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"] >= "2015-06-01"].sort_values(["date", "symbol"]).reset_index(drop=True)

    for c in H10_FEATS:
        rk = df.groupby("date")[c].rank(pct=True)
        df[c] = (rk * 2.0 - 1.0).fillna(0.0).astype(np.float32)

    has_label = df["fwd_open_10"].notna()
    ex10 = df["fwd_open_10"] - df.groupby("date")["fwd_open_10"].transform("mean")
    df["y"] = ex10.clip(-0.25, 0.25).astype(np.float32)

    all_dates = np.sort(df["date"].unique())
    max_date = pd.Timestamp(all_dates[-1])
    end_bound = (max_date + pd.DateOffset(months=6)).strftime("%Y-%m-%d")
    split_points = pd.date_range("2018-01-01", end_bound, freq="6MS")
    embargo = 12

    p_lgb = np.full(len(df), np.nan, dtype=np.float32)
    p_cat = np.full(len(df), np.nan, dtype=np.float32)

    print("[MonoTrees H=10] Training Monotone LGB & CatBoost (Embargo=12d)...", flush=True)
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

        X_tr = df.loc[tr, H10_FEATS].to_numpy(dtype=np.float32)
        y_tr = df.loc[tr, "y"].to_numpy(dtype=np.float32)
        X_te = df.loc[te, H10_FEATS].to_numpy(dtype=np.float32)

        m_lgb = lgb.LGBMRegressor(
            n_estimators=180, learning_rate=0.03, max_depth=4, num_leaves=12,
            min_child_samples=250, colsample_bytree=0.75, subsample=0.8, subsample_freq=1,
            reg_alpha=10.0, reg_lambda=40.0, monotone_constraints=H10_SIGNS,
            n_jobs=4, random_state=42, verbose=-1,
        )
        m_lgb.fit(X_tr, y_tr)
        p_lgb[te.to_numpy()] = m_lgb.predict(X_te)

        m_cat = CatBoostRegressor(
            iterations=250, learning_rate=0.03, depth=4, l2_leaf_reg=40.0,
            monotone_constraints=H10_SIGNS, random_seed=42, thread_count=4, verbose=0,
            allow_writing_files=False,
        )
        m_cat.fit(X_tr, y_tr)
        p_cat[te.to_numpy()] = m_cat.predict(X_te)

    oos_mask = df["date"] >= "2018-01-01"
    out = df.loc[oos_mask, ["date", "symbol", "fwd_open_10"]].copy()
    out["pred_lgb_h10"] = p_lgb[oos_mask.to_numpy()]
    out["pred_cat_h10"] = p_cat[oos_mask.to_numpy()]
    for col in ["pred_lgb_h10", "pred_cat_h10"]:
        t15, b15, ic = _eval_horizon(out, col, "fwd_open_10", 10)
        print(f"  [Mono H=10] {col:<15}: Top15={t15:+.2f}%, Bot15={b15:+.2f}%, Spread={t15-b15:+.2f}%, IC={ic:+.4f}", flush=True)
    print(f"[MonoTrees H=10] Finished in {time.time()-t0:.1f}s", flush=True)
    return out


def run_ablation_suite(preds: pd.DataFrame) -> str:
    oos_dates = pd.DatetimeIndex(np.sort(preds["date"].unique()))
    wide_open = pd.read_parquet(CACHE_DIR / "wide_open.parquet")
    wide_close = pd.read_parquet(CACHE_DIR / "wide_close.parquet")
    wo_s1 = wide_open.shift(-1)
    wo_s2 = wide_open.shift(-2)
    wc_s1 = wide_close.shift(-1)
    etf_exit_open = wo_s2.where(wo_s2.notna(), wc_s1)
    etf_open_r = (etf_exit_open / wo_s1 - 1.0).reindex(oos_dates).fillna(0.0)
    etf_close_r = (wide_close.shift(-2) / wc_s1 - 1.0).reindex(oos_dates).fillna(0.0)
    ms = pd.read_parquet(CACHE_DIR / "market_state.parquet").reindex(oos_dates).ffill().fillna(0.0)

    dv_m = preds.pivot(index="date", columns="symbol", values="raw_log_dv_20d").reindex(oos_dates).ffill().fillna(15.0)
    beta_m = preds.pivot(index="date", columns="symbol", values="beta_spy_60").reindex(oos_dates).ffill().fillna(1.0)
    ret1_m = m06.build_stock_ret1_open_matrix(
        preds.pivot(index="date", columns="symbol", values="fwd_open_1"),
        wide_open,
        wide_close,
        oos_dates,
    )
    tradable_open_m = wide_open.shift(-1).notna().reindex(index=oos_dates, columns=ret1_m.columns).fillna(False)
    ret1_close_m = (wide_close.shift(-2) / wide_close.shift(-1) - 1.0)[ret1_m.columns].reindex(oos_dates).fillna(0.0)

    for col in [
        "zero_ml_rule",
        "pred_lgb_mono",
        "pred_cat_mono",
        "pred_master_gate",
        "pred_master_h40_5s",
        "pred_lgb_h10",
        "pred_cat_h10",
        "pred_master_h10_5s",
    ]:
        preds[f"{col}_z"] = _cs_z(preds, col)

    trees_h40 = 0.5 * (preds["pred_lgb_mono_z"] + preds["pred_cat_mono_z"])
    ml_h40_5s = 0.5 * preds["pred_master_h40_5s_z"] + 0.25 * preds["pred_lgb_mono_z"] + 0.25 * preds["pred_cat_mono_z"]
    ml_h10_5s = 0.5 * preds["pred_master_h10_5s_z"] + 0.25 * preds["pred_lgb_h10_z"] + 0.25 * preds["pred_cat_h10_z"]

    preds["sig_Baseline"] = 0.50 * preds["zero_ml_rule_z"] + 0.25 * preds["pred_master_gate_z"] + 0.25 * trees_h40
    preds["sig_A1_5seed"] = 0.50 * preds["zero_ml_rule_z"] + 0.25 * preds["pred_master_h40_5s_z"] + 0.25 * trees_h40
    preds["sig_A2_70_30"] = 0.50 * preds["zero_ml_rule_z"] + 0.50 * (0.70 * ml_h40_5s + 0.30 * ml_h10_5s)
    preds["sig_A2_50_50"] = 0.50 * preds["zero_ml_rule_z"] + 0.50 * (0.50 * ml_h40_5s + 0.50 * ml_h10_5s)
    preds["sig_A2_40_35_25"] = 0.40 * preds["zero_ml_rule_z"] + 0.35 * ml_h40_5s + 0.25 * ml_h10_5s

    sig_names = ["Baseline", "A1_5seed", "A2_70_30", "A2_50_50", "A2_40_35_25"]
    sig_mats = {
        name: preds.pivot(index="date", columns="symbol", values=f"sig_{name}").reindex(oos_dates)
        for name in sig_names
    }

    lines: list[str] = []
    def log(s: str = "") -> None:
        print(s, flush=True)
        lines.append(s)

    modes = [
        ("Flagship_Adapt_IWM_tv22", "adaptive", "IWM", 0.22, True),
        ("LongOnly_DV12", "long_only", "IWM", 0.0, False),
        ("Conserv_QQQIWM_tv16", "adaptive", "QQQ+IWM", 0.16, True),
    ]
    scheds = [(20, 10), (10, 15), (10, 20)]

    log("\n================ EXPERIMENT A: CONTINUOUS OOS ABLATION (2018-01 ~ 2026-12-11) ================")
    for mode_label, mode, hedge, tv, use_gld in modes:
        log(f"\n--- Mode: {mode_label} ---")
        log(f"{'Signal':<15} | {'Sched':<10} | {'NetCAGR':>8} | {'Sharpe':>6} | {'MaxDD':>7} | {'Calmar':>6} | {'Turn':>6} | {'2022':>7} | {'2025':>7} | {'2026':>7}")
        log("-" * 102)
        for sname in sig_names:
            sm = sig_mats[sname]
            for rf, buf in scheds:
                res = m06.run_apex_sim(sm, dv_m, beta_m, ret1_m, etf_open_r, ms, 15, buf, rf, mode, "dv_cap12", hedge, tv, use_gld=use_gld, tradable_open_m=tradable_open_m)
                n = res["net"]
                yr = res["yearly"]
                log(
                    f"{sname:<15} | rf={rf:2d},b={buf:2d} | {n['cagr']*100:+7.2f}% | {n['sharpe']:+6.2f} | "
                    f"{n['max_dd']*100:+6.2f}% | {n['calmar']:6.2f} | {res['turn_stock']*100:5.0f}% | "
                    f"{yr.get(2022, 0)*100:+6.1f}% | {yr.get(2025, 0)*100:+6.1f}% | {yr.get(2026, 0)*100:+6.1f}%"
                )

    log("\n--- Stress Test on Baseline vs Top Candidates (Flagship Adaptive IWM tv22%) ---")
    for sname in sig_names:
        sm = sig_mats[sname]
        for rf, buf in [(20, 10), (10, 15)]:
            r_2x = m06.run_apex_sim(sm, dv_m, beta_m, ret1_m, etf_open_r, ms, 15, buf, rf, "adaptive", "dv_cap12", "IWM", 0.22, True, 12.0, 4.0, 0.0150, tradable_open_m=tradable_open_m)
            r_3x = m06.run_apex_sim(sm, dv_m, beta_m, ret1_m, etf_open_r, ms, 15, buf, rf, "adaptive", "dv_cap12", "IWM", 0.22, True, 20.0, 6.0, 0.0200, tradable_open_m=tradable_open_m)
            r_dl = m06.run_apex_sim(sm, dv_m, beta_m, ret1_close_m, etf_close_r, ms, 15, buf, rf, "adaptive", "dv_cap12", "IWM", 0.22, True, 6.0, 2.0, 0.0085, tradable_open_m=tradable_open_m)
            log(
                f"  {sname:<15} (rf={rf:2d},b={buf:2d}): 2x={r_2x['net']['cagr']*100:+6.2f}%({r_2x['net']['sharpe']:.2f}), "
                f"3x={r_3x['net']['cagr']*100:+6.2f}%({r_3x['net']['sharpe']:.2f}), "
                f"DelayClose={r_dl['net']['cagr']*100:+6.2f}%({r_dl['net']['sharpe']:.2f})"
            )

    return "\n".join(lines)


def main() -> None:
    t0 = time.time()
    EXP_DIR.mkdir(parents=True, exist_ok=True)

    print("[Exp A] Loading panel & market state...", flush=True)
    need_cols = sorted(
        set(
            ["date", "symbol", "fwd_open_40", "fwd_open_10", "fwd_open_1", "beta_spy_60",
             "m5_amihud_20d_fill", "idio_mom_120d", "fip_cont_60d", "anal_fb_60d", "fb_sent_20d"]
            + [f for f, _ in m05.MONO_SPEC]
            + H10_FEATS
        )
    )
    panel = pd.read_parquet(CACHE_DIR / "us_apex_panel.parquet", columns=need_cols)
    panel["date"] = pd.to_datetime(panel["date"])
    mkt_raw = pd.read_parquet(CACHE_DIR / "market_state.parquet")

    mg_h40_path = EXP_DIR / "mg_h40.parquet"
    if mg_h40_path.is_file():
        print("\n=== Step 1.1: Reusing cached mg_h40.parquet ===", flush=True)
        mg_h40 = pd.read_parquet(mg_h40_path)
    else:
        print("\n=== Step 1.1: 5-Seed MASTER-FactorGate (H=40) ===", flush=True)
        mg_h40 = train_master_multiseed(panel, mkt_raw, m05.MONO_SPEC, "fwd_open_40", 0.40, 42, SEEDS, "pred_master_h40")
        mg_h40.to_parquet(mg_h40_path, index=False)

    trees_h10_path = EXP_DIR / "trees_h10.parquet"
    if trees_h10_path.is_file():
        print("\n=== Step 1.2a: Reusing cached trees_h10.parquet ===", flush=True)
        trees_h10 = pd.read_parquet(trees_h10_path)
    else:
        print("\n=== Step 1.2a: Monotone LGB & CatBoost (H=10) ===", flush=True)
        trees_h10 = train_trees_h10(panel)
        trees_h10.to_parquet(trees_h10_path, index=False)

    mg_h10_path = EXP_DIR / "mg_h10.parquet"
    if mg_h10_path.is_file():
        print("\n=== Step 1.2b: Reusing cached mg_h10.parquet ===", flush=True)
        mg_h10 = pd.read_parquet(mg_h10_path)
    else:
        print("\n=== Step 1.2b: 5-Seed MASTER-FactorGate (H=10) ===", flush=True)
        mg_h10 = train_master_multiseed(panel, mkt_raw, H10_MONO_SPEC, "fwd_open_10", 0.25, 12, SEEDS, "pred_master_h10")
        mg_h10.to_parquet(mg_h10_path, index=False)

    print("\n=== Merging all Experiment A predictions & Baseline ===", flush=True)
    base_trees = pd.read_parquet(CACHE_DIR / "pred_monotone_trees.parquet")
    base_trees["date"] = pd.to_datetime(base_trees["date"])
    base_mg = pd.read_parquet(CACHE_DIR / "pred_master_gate.parquet")
    base_mg["date"] = pd.to_datetime(base_mg["date"])

    rp = panel[panel["date"] >= "2018-01-01"][
        ["date", "symbol", "beta_spy_60", "m5_amihud_20d_fill", "idio_mom_120d", "fip_cont_60d", "anal_fb_60d", "fb_sent_20d"]
    ].copy()
    for c in ["m5_amihud_20d_fill", "idio_mom_120d", "fip_cont_60d", "anal_fb_60d", "fb_sent_20d"]:
        rp[f"rk_{c}"] = rp.groupby("date")[c].rank(pct=True).fillna(0.5)
    rp["zero_ml_rule"] = (
        (1.0 - rp["rk_m5_amihud_20d_fill"]) + rp["rk_idio_mom_120d"] + rp["rk_fip_cont_60d"]
        + 0.5 * rp["rk_anal_fb_60d"] + 0.5 * rp["rk_fb_sent_20d"]
    ).astype(np.float32)

    preds = base_trees.merge(base_mg[["date", "symbol", "pred_master_gate"]], on=["date", "symbol"], how="left")
    preds = preds.merge(rp[["date", "symbol", "beta_spy_60", "zero_ml_rule"]], on=["date", "symbol"], how="left")
    preds = preds.merge(mg_h40.drop(columns=["fwd_open_40"]), on=["date", "symbol"], how="left")
    preds = preds.merge(trees_h10.drop(columns=["fwd_open_10"]), on=["date", "symbol"], how="left")
    preds = preds.merge(mg_h10.drop(columns=["fwd_open_10"]), on=["date", "symbol"], how="left")

    out_parquet = EXP_DIR / "preds_exp_a.parquet"
    preds.to_parquet(out_parquet, index=False)
    print(f"[Exp A] Saved {out_parquet} ({len(preds):,} rows)", flush=True)

    report = run_ablation_suite(preds)
    (EXP_DIR / "exp_a_report.txt").write_text(report, encoding="utf-8")
    print(f"\n[Exp A DONE] Total elapsed {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
