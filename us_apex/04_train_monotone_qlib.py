"""US Apex Step 3a: Economic Monotone-Constrained Qlib Trees (LGB_Mono, Cat_Mono, Ablations) on H=40."""
from __future__ import annotations

import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import qlib
from catboost import CatBoostRegressor
from qlib.data import D

CACHE_DIR = Path("~/.qlib/us_apex_cache").expanduser()
QLIB_DIR = Path("~/.qlib/qlib_data/us_apex").expanduser()

# 16 orthogonal multimodal features with strict economic monotonicity signs
MONO_SPEC: list[tuple[str, int]] = [
    ("idio_mom_120d", 1),
    ("fip_cont_60d", 1),
    ("fip_cont_120d", 1),
    ("mom_252_21", 1),
    ("sharpe_mom_120d", 1),
    ("high_252_ratio", 1),
    ("log_dv_20d", 1),
    ("m5_late_early_diff_20d_fill", 1),
    ("anal_fb_60d", 1),
    ("fb_sent_20d", 1),
    ("fb_sent_accel", 1),
    ("earn_pead_score", 1),
    ("earn_fb_decay", 1),
    ("m5_amihud_20d_fill", -1),
    ("ivol_60d", -1),
    ("max_ret_20d", -1),
]
FEATS = [f for f, _ in MONO_SPEC]
SIGNS = [s for _, s in MONO_SPEC]

NO_FB_MASK = [
    not (f.startswith("fb_") or f.startswith("earn_") or f.startswith("anal_"))
    for f in FEATS
]
NO_5M_MASK = [not f.startswith("m5_") for f in FEATS]


def load_from_qlib() -> pd.DataFrame:
    qlib.init(provider_uri=str(QLIB_DIR), region="us")
    inst = D.instruments("spx_ndx")
    extra = ["fwd_open_40", "fwd_open_1", "open", "close", "vol_20d", "log_dv_20d"]
    all_fields = list(dict.fromkeys(FEATS + extra))
    df = D.features(inst, [f"${c.lower()}" for c in all_fields], start_time="2015-06-01", end_time="2026-12-10")
    df.columns = all_fields
    df = df.reset_index().rename(columns={"instrument": "symbol", "datetime": "date"})
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["date", "symbol"]).reset_index(drop=True)


def main() -> None:
    t0 = time.time()
    df = load_from_qlib()
    df["raw_vol_20d"] = df["vol_20d"].astype(np.float32)
    df["raw_log_dv_20d"] = df["log_dv_20d"].astype(np.float32)

    # CSRankNorm [-1, 1] per date
    for c in FEATS:
        rk = df.groupby("date")[c].rank(pct=True)
        df[c] = (rk * 2.0 - 1.0).fillna(0.0).astype(np.float32)

    sub = df.dropna(subset=["fwd_open_40"]).copy().reset_index(drop=True)
    # Cross-sectional demeaned & winsorized 40d open->open excess return (no vol division!)
    ex40 = sub["fwd_open_40"] - sub.groupby("date")["fwd_open_40"].transform("mean")
    sub["y"] = ex40.clip(-0.40, 0.40).astype(np.float32)

    all_dates = np.sort(sub["date"].unique())
    split_points = pd.date_range("2018-01-01", "2027-01-01", freq="6MS")
    embargo = 42

    p_lgb = np.full(len(sub), np.nan, dtype=np.float32)
    p_cat = np.full(len(sub), np.nan, dtype=np.float32)
    p_nofb = np.full(len(sub), np.nan, dtype=np.float32)
    p_no5m = np.full(len(sub), np.nan, dtype=np.float32)

    nofb_feats = [f for f, m in zip(FEATS, NO_FB_MASK) if m]
    nofb_signs = [s for s, m in zip(SIGNS, NO_FB_MASK) if m]
    no5m_feats = [f for f, m in zip(FEATS, NO_5M_MASK) if m]
    no5m_signs = [s for s, m in zip(SIGNS, NO_5M_MASK) if m]

    print("[MonoQlib] Training Monotone LGB / CatBoost / Ablations (H=40, Embargo=42d)...", flush=True)
    for i in range(len(split_points) - 1):
        t_s, t_e = pd.Timestamp(split_points[i]), pd.Timestamp(split_points[i + 1])
        te = (sub["date"] >= t_s) & (sub["date"] < t_e)
        if not te.any():
            continue
        prior = all_dates[all_dates < t_s]
        if len(prior) <= embargo + 120:
            continue
        tr = sub["date"] <= prior[-embargo - 1]

        X_tr = sub.loc[tr, FEATS].to_numpy(dtype=np.float32)
        y_tr = sub.loc[tr, "y"].to_numpy(dtype=np.float32)
        X_te = sub.loc[te, FEATS].to_numpy(dtype=np.float32)

        m_lgb = lgb.LGBMRegressor(
            n_estimators=180, learning_rate=0.03, max_depth=4, num_leaves=12,
            min_child_samples=250, colsample_bytree=0.75, subsample=0.8, subsample_freq=1,
            reg_alpha=10.0, reg_lambda=40.0, monotone_constraints=SIGNS,
            n_jobs=4, random_state=42, verbose=-1,
        )
        m_lgb.fit(X_tr, y_tr)
        p_lgb[te.to_numpy()] = m_lgb.predict(X_te)

        m_cat = CatBoostRegressor(
            iterations=250, learning_rate=0.03, depth=4, l2_leaf_reg=40.0,
            monotone_constraints=SIGNS, random_seed=42, thread_count=4, verbose=0,
        )
        m_cat.fit(X_tr, y_tr)
        p_cat[te.to_numpy()] = m_cat.predict(X_te)

        m_nf = lgb.LGBMRegressor(
            n_estimators=180, learning_rate=0.03, max_depth=4, num_leaves=12,
            min_child_samples=250, colsample_bytree=0.75, subsample=0.8, subsample_freq=1,
            reg_alpha=10.0, reg_lambda=40.0, monotone_constraints=nofb_signs,
            n_jobs=4, random_state=42, verbose=-1,
        )
        m_nf.fit(sub.loc[tr, nofb_feats].to_numpy(dtype=np.float32), y_tr)
        p_nofb[te.to_numpy()] = m_nf.predict(sub.loc[te, nofb_feats].to_numpy(dtype=np.float32))

        m_n5 = lgb.LGBMRegressor(
            n_estimators=180, learning_rate=0.03, max_depth=4, num_leaves=12,
            min_child_samples=250, colsample_bytree=0.75, subsample=0.8, subsample_freq=1,
            reg_alpha=10.0, reg_lambda=40.0, monotone_constraints=no5m_signs,
            n_jobs=4, random_state=42, verbose=-1,
        )
        m_n5.fit(sub.loc[tr, no5m_feats].to_numpy(dtype=np.float32), y_tr)
        p_no5m[te.to_numpy()] = m_n5.predict(sub.loc[te, no5m_feats].to_numpy(dtype=np.float32))

    oos = sub[sub["date"] >= "2018-01-01"][
        ["date", "symbol", "fwd_open_40", "fwd_open_1", "raw_vol_20d", "raw_log_dv_20d"]
    ].copy()
    oos["pred_lgb_mono"] = p_lgb[sub["date"] >= "2018-01-01"]
    oos["pred_cat_mono"] = p_cat[sub["date"] >= "2018-01-01"]
    oos["pred_nofb_mono"] = p_nofb[sub["date"] >= "2018-01-01"]
    oos["pred_no5m_mono"] = p_no5m[sub["date"] >= "2018-01-01"]
    oos.to_parquet(CACHE_DIR / "pred_monotone_trees.parquet", index=False)

    for col in ["pred_lgb_mono", "pred_cat_mono", "pred_nofb_mono", "pred_no5m_mono"]:
        s = oos[["date", col, "fwd_open_40"]].dropna().copy()
        s["rk"] = s.groupby("date")[col].rank(ascending=False, method="first")
        s["rk_b"] = s.groupby("date")[col].rank(ascending=True, method="first")
        top15 = s[s["rk"] <= 15].groupby("date")["fwd_open_40"].mean().mean() * (252.0 / 40.0) * 100
        bot15 = s[s["rk_b"] <= 15].groupby("date")["fwd_open_40"].mean().mean() * (252.0 / 40.0) * 100
        s["rf"] = s.groupby("date")[col].rank(pct=True)
        s["rl"] = s.groupby("date")["fwd_open_40"].rank(pct=True)
        ics = s.groupby("date").apply(lambda g: np.corrcoef(g["rf"], g["rl"])[0, 1], include_groups=False).dropna()
        print(f"  [Mono H=40] {col:<15}: Top15={top15:+.2f}%, Bot15={bot15:+.2f}%, Spread={top15-bot15:+.2f}%, IC={ics.mean():+.4f}")
    print(f"[DONE] Monotone Qlib Trees finished in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
