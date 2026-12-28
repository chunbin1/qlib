"""US Apex Step 3a: Economic Monotone-Constrained Qlib Trees (LGB_Mono, Cat_Mono, Ablations) on H=40."""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import qlib
from catboost import CatBoostRegressor
from qlib.data import D

CACHE_DIR = Path(os.environ.get("CBQ_US_APEX_CACHE_DIR", "~/.qlib/us_apex_cache")).expanduser()
MODELS_DIR = Path(os.environ.get("CBQ_US_APEX_MODELS_DIR", "~/.qlib/us_apex_models")).expanduser()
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


def _cs_rank_norm(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        rk = out.groupby("date")[c].rank(pct=True)
        out[c] = (rk * 2.0 - 1.0).fillna(0.0).astype(np.float32)
    return out


def _atomic_to_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def load_from_qlib() -> pd.DataFrame:
    qlib.init(provider_uri=str(QLIB_DIR), region="us")
    inst = D.instruments("spx_ndx")
    extra = ["fwd_open_40", "fwd_open_1", "open", "close", "vol_20d", "log_dv_20d"]
    all_fields = list(dict.fromkeys(FEATS + extra))
    df = D.features(inst, [f"${c.lower()}" for c in all_fields], start_time="2015-06-01", end_time=None)
    df.columns = all_fields
    df = df.reset_index().rename(columns={"instrument": "symbol", "datetime": "date"})
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["date", "symbol"]).reset_index(drop=True)


def predict_trees_from_models(panel_df: pd.DataFrame, models_dir: Path = MODELS_DIR) -> pd.DataFrame:
    """加载已保存的单调树权重，对输入面板（含无 fwd_open_40 的最新交易日）做快速前向打分。"""
    lgb_path = models_dir / "lgb_mono.txt"
    cat_path = models_dir / "cat_mono.cbm"
    meta_path = models_dir / "trees_meta.json"
    if not (lgb_path.is_file() and cat_path.is_file() and meta_path.is_file()):
        raise FileNotFoundError(f"未找到单调树持久化权重：{models_dir}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    feats = list(meta["feats"])
    sub = panel_df.copy()
    sub["date"] = pd.to_datetime(sub["date"])
    sub = sub.sort_values(["date", "symbol"]).reset_index(drop=True)
    if "raw_vol_20d" not in sub.columns:
        sub["raw_vol_20d"] = sub["vol_20d"].astype(np.float32)
    if "raw_log_dv_20d" not in sub.columns:
        sub["raw_log_dv_20d"] = sub["log_dv_20d"].astype(np.float32)

    sub_norm = _cs_rank_norm(sub, feats)
    X = sub_norm[feats].to_numpy(dtype=np.float32)

    booster = lgb.Booster(model_file=str(lgb_path))
    m_cat = CatBoostRegressor(allow_writing_files=False)
    m_cat.load_model(str(cat_path))

    out = sub[["date", "symbol", "fwd_open_40", "fwd_open_1", "raw_vol_20d", "raw_log_dv_20d"]].copy()
    out["pred_lgb_mono"] = booster.predict(X).astype(np.float32)
    out["pred_cat_mono"] = np.asarray(m_cat.predict(X), dtype=np.float32)

    nofb_path = models_dir / "lgb_nofb.txt"
    if nofb_path.is_file():
        nofb_feats = list(
            meta.get("nofb_feats")
            or [f for f in feats if not (f.startswith("fb_") or f.startswith("earn_") or f.startswith("anal_"))]
        )
        m_nf = lgb.Booster(model_file=str(nofb_path))
        out["pred_nofb_mono"] = m_nf.predict(sub_norm[nofb_feats].to_numpy(dtype=np.float32)).astype(np.float32)
    else:
        out["pred_nofb_mono"] = np.nan

    no5m_path = models_dir / "lgb_no5m.txt"
    if no5m_path.is_file():
        no5m_feats = list(
            meta.get("no5m_feats")
            or [f for f in feats if not f.startswith("m5_")]
        )
        m_n5 = lgb.Booster(model_file=str(no5m_path))
        out["pred_no5m_mono"] = m_n5.predict(sub_norm[no5m_feats].to_numpy(dtype=np.float32)).astype(np.float32)
    else:
        out["pred_no5m_mono"] = np.nan
    return out


def main() -> None:
    t0 = time.time()
    df = load_from_qlib()
    df["raw_vol_20d"] = df["vol_20d"].astype(np.float32)
    df["raw_log_dv_20d"] = df["log_dv_20d"].astype(np.float32)
    df = _cs_rank_norm(df, FEATS)

    # 仅在训练集筛选 fwd_open_40 非空；预测覆盖包括最新无标签交易日在内的全量日期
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
    p_nofb = np.full(len(df), np.nan, dtype=np.float32)
    p_no5m = np.full(len(df), np.nan, dtype=np.float32)

    nofb_feats = [f for f, m in zip(FEATS, NO_FB_MASK) if m]
    nofb_signs = [s for s, m in zip(SIGNS, NO_FB_MASK) if m]
    no5m_feats = [f for f, m in zip(FEATS, NO_5M_MASK) if m]
    no5m_signs = [s for s, m in zip(SIGNS, NO_5M_MASK) if m]

    last_lgb = None
    last_cat = None
    last_nofb = None
    last_no5m = None
    last_meta: dict | None = None

    print("[MonoQlib] Training Monotone LGB / CatBoost / Ablations (H=40, Embargo=42d)...", flush=True)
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

        X_tr = df.loc[tr, FEATS].to_numpy(dtype=np.float32)
        y_tr = df.loc[tr, "y"].to_numpy(dtype=np.float32)
        X_te = df.loc[te, FEATS].to_numpy(dtype=np.float32)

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
            allow_writing_files=False,
        )
        m_cat.fit(X_tr, y_tr)
        p_cat[te.to_numpy()] = m_cat.predict(X_te)

        m_nf = lgb.LGBMRegressor(
            n_estimators=180, learning_rate=0.03, max_depth=4, num_leaves=12,
            min_child_samples=250, colsample_bytree=0.75, subsample=0.8, subsample_freq=1,
            reg_alpha=10.0, reg_lambda=40.0, monotone_constraints=nofb_signs,
            n_jobs=4, random_state=42, verbose=-1,
        )
        m_nf.fit(df.loc[tr, nofb_feats].to_numpy(dtype=np.float32), y_tr)
        p_nofb[te.to_numpy()] = m_nf.predict(df.loc[te, nofb_feats].to_numpy(dtype=np.float32))

        m_n5 = lgb.LGBMRegressor(
            n_estimators=180, learning_rate=0.03, max_depth=4, num_leaves=12,
            min_child_samples=250, colsample_bytree=0.75, subsample=0.8, subsample_freq=1,
            reg_alpha=10.0, reg_lambda=40.0, monotone_constraints=no5m_signs,
            n_jobs=4, random_state=42, verbose=-1,
        )
        m_n5.fit(df.loc[tr, no5m_feats].to_numpy(dtype=np.float32), y_tr)
        p_no5m[te.to_numpy()] = m_n5.predict(df.loc[te, no5m_feats].to_numpy(dtype=np.float32))

        last_lgb, last_cat, last_nofb, last_no5m = m_lgb, m_cat, m_nf, m_n5
        last_meta = {
            "feats": FEATS,
            "signs": SIGNS,
            "nofb_feats": nofb_feats,
            "no5m_feats": no5m_feats,
            "fold_start": t_s.strftime("%Y-%m-%d"),
            "train_end_date": pd.Timestamp(train_cutoff).strftime("%Y-%m-%d"),
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

    oos_mask = df["date"] >= "2018-01-01"
    oos = df.loc[
        oos_mask,
        ["date", "symbol", "fwd_open_40", "fwd_open_1", "raw_vol_20d", "raw_log_dv_20d"],
    ].copy()
    oos["pred_lgb_mono"] = p_lgb[oos_mask.to_numpy()]
    oos["pred_cat_mono"] = p_cat[oos_mask.to_numpy()]
    oos["pred_nofb_mono"] = p_nofb[oos_mask.to_numpy()]
    oos["pred_no5m_mono"] = p_no5m[oos_mask.to_numpy()]
    _atomic_to_parquet(oos, CACHE_DIR / "pred_monotone_trees.parquet")

    if (
        last_lgb is not None
        and last_cat is not None
        and last_nofb is not None
        and last_no5m is not None
        and last_meta is not None
    ):
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        pid = os.getpid()

        tmp_lgb = MODELS_DIR / f"lgb_mono.txt.{pid}.tmp"
        last_lgb.booster_.save_model(str(tmp_lgb))
        tmp_lgb.replace(MODELS_DIR / "lgb_mono.txt")

        tmp_cat = MODELS_DIR / f"cat_mono.cbm.{pid}.tmp"
        last_cat.save_model(str(tmp_cat))
        tmp_cat.replace(MODELS_DIR / "cat_mono.cbm")

        tmp_nofb = MODELS_DIR / f"lgb_nofb.txt.{pid}.tmp"
        last_nofb.booster_.save_model(str(tmp_nofb))
        tmp_nofb.replace(MODELS_DIR / "lgb_nofb.txt")

        tmp_no5m = MODELS_DIR / f"lgb_no5m.txt.{pid}.tmp"
        last_no5m.booster_.save_model(str(tmp_no5m))
        tmp_no5m.replace(MODELS_DIR / "lgb_no5m.txt")

        # 最后原子写入 trees_meta.json，确保消费端看到元数据时全部权重文件已就绪
        tmp_meta = MODELS_DIR / f"trees_meta.json.{pid}.tmp"
        tmp_meta.write_text(json.dumps(last_meta, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_meta.replace(MODELS_DIR / "trees_meta.json")
        print(f"[MonoQlib] Saved latest models (incl. ablations) to {MODELS_DIR} (fold_start={last_meta['fold_start']})")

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
    print(f"[DONE] Monotone Qlib Trees finished in {time.time() - t0:.1f}s (max_date={max_date.strftime('%Y-%m-%d')})")


if __name__ == "__main__":
    main()
