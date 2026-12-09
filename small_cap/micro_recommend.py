"""Generate daily micro-cap candidate pool, ML/LowTurn scores & MA60/120 regime signals."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import lightgbm as lgb
import numpy as np
import pandas as pd

from small_cap.engine import load_panels
from small_cap.research_v2_factors import cs_rank_pct
from small_cap.train_rolling_lgb import build_feature_dict

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "outputs" / "micro_picks"
MAIN_OUT_DIR = Path("/Users/lee/code/qlib/outputs/micro_picks")
MODEL_DIR = Path("/Users/lee/.qlib/models/micro_picker")
NAMES_CACHE = Path("/Users/lee/.qlib/qlib_data/cn_data_full/cn_stock_names.json")


def load_stock_names() -> dict[str, str]:
    if NAMES_CACHE.exists():
        try:
            data = json.loads(NAMES_CACHE.read_text(encoding="utf-8"))
            if isinstance(data, dict) and len(data) > 1000:
                return data
        except Exception:
            pass
    try:
        import akshare as ak

        df = ak.stock_info_a_code_name()
        mapping: dict[str, str] = {}
        for _, row in df.iterrows():
            raw = str(row["code"]).zfill(6)
            nm = str(row["name"]).strip()
            if raw.startswith(("6", "9")):
                mapping[f"SH{raw}"] = nm
            elif raw.startswith(("0", "3")):
                mapping[f"SZ{raw}"] = nm
        if mapping:
            NAMES_CACHE.write_text(json.dumps(mapping, ensure_ascii=False), encoding="utf-8")
            return mapping
    except Exception:
        pass
    return {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-fetch", action="store_true", help="Use cached panels without updating")
    parser.add_argument("--date", default=None, help="Target signal date YYYY-MM-DD")
    parser.add_argument("--mirror-main", action="store_true", help="Mirror outputs to /Users/lee/code/qlib/outputs/micro_picks")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panels = load_panels()
    cal = panels.cal
    codes = panels.codes
    names_map = load_stock_names()

    if args.date:
        ts = pd.Timestamp(args.date)
        idx = cal.searchsorted(ts, side="right") - 1
        idx = max(0, min(idx, len(cal) - 1))
    else:
        idx = len(cal) - 1
    target_dt = cal[idx]
    date_str = target_dt.strftime("%Y-%m-%d")

    feats = build_feature_dict(panels)
    feat_names = json.loads((MODEL_DIR / "feature_names.json").read_text(encoding="utf-8"))
    b5 = lgb.Booster(model_file=str(MODEL_DIR / "lgb_micro_5d.txt"))
    b10 = lgb.Booster(model_file=str(MODEL_DIR / "lgb_micro_10d.txt"))

    base_elig = (
        (panels.amount_yuan > 0)
        & (~panels.is_st)
        & (panels.listed_days >= 60)
        & panels.circ_mv.notna()
        & panels.adj_close.notna()
    )
    amt_med20 = panels.amount_yuan.rolling(20, min_periods=5).median()
    turn20 = panels.turn_pct.rolling(20, min_periods=5).mean()
    vol20 = panels.adj_ret.rolling(20, min_periods=10).std()
    pb_ratio = (panels.raw_close / panels.pit_bps.where(panels.pit_bps > 0.05)).clip(0.0, 100.0)

    elig_safe = (
        (panels.amount_yuan > 0)
        & (~panels.is_st)
        & (panels.listed_days >= 1095)
        & (panels.raw_close >= 2.0)
        & (amt_med20 >= 2e7)
        & (~panels.pit_fin_risk)
        & panels.circ_mv.notna()
        & panels.adj_close.notna()
    )
    mv_rk = panels.circ_mv.where(elig_safe).rank(axis=1, ascending=True, method="first")
    pool400 = elig_safe & (mv_rk <= 400)

    # Causal EW index of Safe Bottom-400 (1095d+) & Slow MA60/MA120 regime
    ew_ret = panels.adj_ret.where(pool400.shift(1)).mean(axis=1).fillna(0.0)
    micro_ew = (1.0 + ew_ret).cumprod()
    ma60 = micro_ew.rolling(60, min_periods=60).mean()
    ma120 = micro_ew.rolling(120, min_periods=120).mean()

    ew_val = float(micro_ew.loc[target_dt])
    ma60_val = float(ma60.loc[target_dt])
    ma120_val = float(ma120.loc[target_dt])
    if ew_val > ma60_val:
        regime = "bull"
        target_exp = 1.00
    elif ew_val > ma120_val:
        regime = "neutral"
        target_exp = 0.70
    else:
        regime = "bear"
        target_exp = 0.35

    csi_px = panels.benchmarks["SH000300"].reindex(cal).ffill()
    csi_ma60 = csi_px.rolling(60, min_periods=30).mean()
    csi_close = float(csi_px.loc[target_dt])
    csi_ma60_val = float(csi_ma60.loc[target_dt])
    csi_bull = bool(csi_close > csi_ma60_val)
    csi_rot_exp = round(max(0.0, 1.0 - target_exp), 2) if csi_bull else 0.0

    # Score target date cross-section
    row_base = base_elig.loc[target_dt]
    X_row = {}
    for fn in feat_names:
        s = feats[fn].loc[target_dt].where(row_base).rank(pct=True)
        X_row[fn] = s
    X_mat = pd.DataFrame(X_row).reindex(codes).astype("float32")

    p5 = pd.Series(b5.predict(X_mat), index=codes)
    p10 = pd.Series(b10.predict(X_mat), index=codes)

    pool_codes = mv_rk.loc[target_dt][pool400.loc[target_dt]].sort_values().index.tolist()
    p5_sub = p5.reindex(pool_codes)
    p10_sub = p10.reindex(pool_codes)
    ml_blend_pct = (0.5 * p5_sub.rank(pct=True) + 0.5 * p10_sub.rank(pct=True)).rank(pct=True)
    lowturn_pct = (-turn20.loc[target_dt, pool_codes]).rank(pct=True)

    rows = []
    for rk_i, code in enumerate(pool_codes, start=1):
        ml_pct = float(ml_blend_pct.loc[code])
        lt_pct = float(lowturn_pct.loc[code])
        board = "主板" if code.startswith(("SH60", "SZ00")) else ("创业板" if code.startswith("SZ30") else "科创板")
        rows.append({
            "code": code,
            "name": names_map.get(code, code),
            "board": board,
            "raw_close": round(float(panels.raw_close.loc[target_dt, code]), 2),
            "circ_mv_yi": round(float(panels.circ_mv.loc[target_dt, code]) / 1e8, 2),
            "amt_med20_wan": round(float(amt_med20.loc[target_dt, code]) / 1e4, 1),
            "turn_20d": round(float(turn20.loc[target_dt, code]), 2),
            "vol_20d": round(float(vol20.loc[target_dt, code]) * 100.0, 2),
            "pit_pb": round(float(pb_ratio.loc[target_dt, code]), 2) if pd.notna(pb_ratio.loc[target_dt, code]) else None,
            "pit_roe": round(float(panels.pit_roe.loc[target_dt, code]), 2) if pd.notna(panels.pit_roe.loc[target_dt, code]) else None,
            "mv_rank": rk_i,
            "in_main_chinext": bool(code.startswith(("SH60", "SZ00", "SZ30"))),
            "score_lgb_5d": round(float(p5_sub.loc[code]), 5),
            "score_lgb_10d": round(float(p10_sub.loc[code]), 5),
            "ml_blend_pct": round(ml_pct, 4),
            "lowturn_pct": round(lt_pct, 4),
            "is_ml_mine_25": bool(ml_pct <= 0.25),
            "is_turn_mine_20": bool(lt_pct <= 0.20),
        })

    df_out = pd.DataFrame(rows)
    csv_path = OUT_DIR / f"picks_{date_str}.csv"
    df_out.to_csv(csv_path, index=False, encoding="utf-8-sig")

    model_meta = {}
    meta_file = MODEL_DIR / "model_meta.json"
    if meta_file.exists():
        model_meta = json.loads(meta_file.read_text(encoding="utf-8"))

    meta_payload = {
        "date": date_str,
        "pool_count": len(df_out),
        "regime": regime,
        "ew_close": round(ew_val, 4),
        "ma60": round(ma60_val, 4),
        "ma120": round(ma120_val, 4),
        "csi300_close": round(csi_close, 2),
        "csi300_ma60": round(csi_ma60_val, 2),
        "csi300_bull": csi_bull,
        "target_exposure": target_exp,
        "csi300_rot_exposure": csi_rot_exp,
        "model_meta": model_meta,
    }
    meta_path = OUT_DIR / f"picks_{date_str}.meta.json"
    meta_path.write_text(json.dumps(meta_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        f"# 小微盘每日信号 ({date_str})",
        f"- 趋势状态：`{regime}`（微盘指数={ew_val:.3f} | MA60={ma60_val:.3f} | MA120={ma120_val:.3f}）",
        f"- 建议微盘仓位：**{int(target_exp*100)}%** | 沪深300轮动仓位：**{int(csi_rot_exp*100)}%**",
        f"- 安全底400池数量：{len(df_out)} 只",
    ]
    md_path = OUT_DIR / f"picks_{date_str}.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"[micro_recommend] Saved {csv_path}, {meta_path}, {md_path}")

    if args.mirror_main:
        MAIN_OUT_DIR.mkdir(parents=True, exist_ok=True)
        for p in [csv_path, meta_path, md_path]:
            shutil.copy2(p, MAIN_OUT_DIR / p.name)
        print(f"[micro_recommend] Mirrored to {MAIN_OUT_DIR}")


if __name__ == "__main__":
    main()
