"""US Apex Step 2: Engineer 80+ multimodal features, dump Qlib binary DB, and run factor IC/spread audit."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import os
import sys
import time
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

_QLIB_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_QLIB_REPO_ROOT) not in sys.path:
    sys.path.append(str(_QLIB_REPO_ROOT))

CACHE_DIR = Path(os.environ.get("CBQ_US_APEX_CACHE_DIR", "~/.qlib/us_apex_cache")).expanduser()
QLIB_DIR = Path("~/.qlib/qlib_data/us_apex").expanduser()
HORIZONS = [1, 5, 10, 20, 40]


def rolling_slope_r2(log_px: pd.DataFrame, win: int) -> pd.DataFrame:
    """Vectorized rolling OLS slope * R^2 of log(close) over window."""
    arr = log_px.to_numpy(dtype=np.float64)
    T, N = arr.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    x = np.arange(win, dtype=np.float64)
    x_dm = x - x.mean()
    ss_x = np.sum(x_dm ** 2)
    for t in range(win - 1, T):
        sub = arr[t - win + 1 : t + 1, :]
        valid = ~np.isnan(sub).any(axis=0)
        if not valid.any():
            continue
        y = sub[:, valid]
        y_dm = y - y.mean(axis=0, keepdims=True)
        ss_y = np.sum(y_dm ** 2, axis=0)
        cov_xy = np.sum(x_dm[:, None] * y_dm, axis=0)
        slope = cov_xy / ss_x
        r2 = np.where(ss_y > 1e-12, (cov_xy ** 2) / (ss_x * ss_y + 1e-12), 0.0)
        out[t, valid] = (slope * r2 * 252.0).astype(np.float32)
    return pd.DataFrame(out, index=log_px.index, columns=log_px.columns)


def compute_rolling_pca(ret_s: pd.DataFrame, spx_m: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    R = ret_s.to_numpy(dtype=np.float64)
    M = spx_m.to_numpy(dtype=bool)
    T, N = R.shape
    R_win = np.clip(R, -0.30, 0.30)
    eps5 = np.full((T, N), np.nan, dtype=np.float64)
    W = 60
    V5 = None
    for t in range(W, T):
        if (t - W) % 5 == 0 or V5 is None:
            win_R = R_win[t - W + 1 : t + 1, :]
            valid_cnt = np.sum(~np.isnan(win_R), axis=0)
            idx = np.where(M[t, :] & (valid_cnt >= 45))[0]
            if len(idx) >= 30:
                sub = win_R[:, idx].copy()
                cm = np.nanmean(sub, axis=0)
                cs = np.nanstd(sub, axis=0)
                cs = np.where(cs < 1e-6, 1.0, cs)
                nm = np.isnan(sub)
                if nm.any():
                    sub[nm] = np.take(cm, np.where(nm)[1])
                Z = (sub - cm) / cs
                _, _, Vt = np.linalg.svd(Z, full_matrices=False)
                V5 = np.zeros((5, N), dtype=np.float64)
                V5[:, idx] = Vt[:5, :]
        if V5 is not None:
            r_t = R[t, :].copy()
            elig = M[t, :] & (~np.isnan(r_t))
            if np.sum(elig) >= 30:
                mu = np.mean(r_t[elig])
                r_dm = np.where(elig, r_t - mu, 0.0)
                proj = (r_dm @ V5.T) @ V5
                eps5[t, :] = np.where(elig, r_dm - proj, np.nan)
    eps5_df = pd.DataFrame(eps5, index=ret_s.index, columns=ret_s.columns)
    vol5_60 = eps5_df.rolling(60, min_periods=30).std()
    out = {}
    for L in [1, 3, 5, 10, 20]:
        c5 = eps5_df.rolling(L, min_periods=max(1, L // 2)).sum()
        out[f"pca5_s_{L}"] = c5 / (vol5_60 * np.sqrt(L) + 1e-6)
    return eps5_df, out


def dump_qlib_bin(panel: pd.DataFrame, calendar: pd.DatetimeIndex, univ_mask: pd.DataFrame, feat_cols: list[str]) -> None:
    t0 = time.time()
    (QLIB_DIR / "calendars").mkdir(parents=True, exist_ok=True)
    (QLIB_DIR / "instruments").mkdir(parents=True, exist_ok=True)
    (QLIB_DIR / "features").mkdir(parents=True, exist_ok=True)

    cal_strs = [d.strftime("%Y-%m-%d") for d in calendar]
    (QLIB_DIR / "calendars" / "day.txt").write_text("\n".join(cal_strs) + "\n", encoding="utf-8")
    date_to_idx = {d: i for i, d in enumerate(calendar)}

    # Dynamic instruments intervals from univ_mask (zero survivorship bias)
    intervals = []
    for sym in univ_mask.columns:
        s = univ_mask[sym].to_numpy()
        if not s.any():
            continue
        in_seg = False
        seg_start = None
        for ti, flag in enumerate(s):
            if flag and not in_seg:
                in_seg = True
                seg_start = cal_strs[ti]
            elif not flag and in_seg:
                in_seg = False
                intervals.append((sym, seg_start, cal_strs[ti - 1]))
        if in_seg:
            intervals.append((sym, seg_start, cal_strs[-1]))
    with (QLIB_DIR / "instruments" / "spx_ndx.txt").open("w", encoding="utf-8") as f:
        for sym, s_d, e_d in sorted(intervals):
            f.write(f"{sym}\t{s_d}\t{e_d}\n")

    # Write native Qlib .day.bin files per symbol
    dump_cols = ["open", "close"] + feat_cols + [f"fwd_open_{H}" for H in HORIZONS]
    for sym, grp in panel.groupby("symbol", sort=False):
        sym_dir = QLIB_DIR / "features" / sym.lower()
        sym_dir.mkdir(parents=True, exist_ok=True)
        grp_s = grp.sort_values("date")
        s_idx = date_to_idx[grp_s["date"].iloc[0]]
        e_idx = date_to_idx[grp_s["date"].iloc[-1]]
        sub_cal = calendar[s_idx : e_idx + 1]
        reindexed = grp_s.set_index("date").reindex(sub_cal)
        for col in dump_cols:
            arr = reindexed[col].to_numpy(dtype="<f4")
            header = np.array([float(s_idx)], dtype="<f4")
            with (sym_dir / f"{col.lower()}.day.bin").open("wb") as bf:
                header.tofile(bf)
                arr.tofile(bf)
    print(f"[QlibDump] Dumped {len(intervals)} dynamic intervals & {len(dump_cols)} bins/sym to {QLIB_DIR} in {time.time() - t0:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="US Apex Step 3: Build features & dump Qlib DB")
    parser.add_argument(
        "--skip-audit",
        action="store_true",
        help="Skip diagnostic 2018-latest multi-horizon IC table computation during daily incremental refresh",
    )
    args, _ = parser.parse_known_args()
    t0 = time.time()
    open_m = pd.read_parquet(CACHE_DIR / "wide_open.parquet")
    high_m = pd.read_parquet(CACHE_DIR / "wide_high.parquet")
    low_m = pd.read_parquet(CACHE_DIR / "wide_low.parquet")
    close_m = pd.read_parquet(CACHE_DIR / "wide_close.parquet")
    vol_m = pd.read_parquet(CACHE_DIR / "wide_vol.parquet")
    univ_mask = pd.read_parquet(CACHE_DIR / "wide_univ_mask.parquet")
    spx_mask = pd.read_parquet(CACHE_DIR / "wide_spx_mask.parquet")

    calendar = close_m.index
    stock_cols = [c for c in close_m.columns if c not in {"SPY", "QQQ", "SPMO", "BIL", "TLT", "GLD", "IWM"}]
    open_s = open_m[stock_cols]
    high_s = high_m[stock_cols]
    low_s = low_m[stock_cols]
    close_s = close_m[stock_cols]
    vol_s = vol_m[stock_cols]
    univ_s = univ_mask[stock_cols]

    ret_1d = close_s / close_s.shift(1) - 1.0
    spy_ret = close_m["SPY"] / close_m["SPY"].shift(1) - 1.0

    # --- Group E: Market State (strictly <= t) ---
    ms = pd.DataFrame(index=calendar)
    for etf in ["SPY", "QQQ", "SPMO", "IWM", "TLT", "GLD", "BIL"]:
        c = close_m[etf]
        r = c / c.shift(1) - 1.0
        ms[f"{etf.lower()}_ret_1d"] = r
        ms[f"{etf.lower()}_mom_5d"] = c / c.shift(5) - 1.0
        ms[f"{etf.lower()}_mom_20d"] = c / c.shift(20) - 1.0
        ms[f"{etf.lower()}_mom_60d"] = c / c.shift(60) - 1.0
        ms[f"{etf.lower()}_mom_120d"] = c / c.shift(120) - 1.0
    ms["spy_vol_20d"] = ms["spy_ret_1d"].rolling(20).std() * np.sqrt(252.0)
    ms["spy_vol_60d"] = ms["spy_ret_1d"].rolling(60).std() * np.sqrt(252.0)
    sma50 = close_m["SPY"].rolling(50).mean()
    sma200 = close_m["SPY"].rolling(200).mean()
    ms["spy_above_sma200"] = (close_m["SPY"] / sma200 - 1.0).fillna(0.0)
    ms["spy_sma50_200"] = (sma50 / sma200 - 1.0).fillna(0.0)
    ms["qqq_spy_rel_20d"] = ms["qqq_mom_20d"] - ms["spy_mom_20d"]
    ms["qqq_spy_rel_60d"] = ms["qqq_mom_60d"] - ms["spy_mom_60d"]
    ms["iwm_spy_rel_20d"] = ms["iwm_mom_20d"] - ms["spy_mom_20d"]
    above50 = (close_s > close_s.rolling(50).mean()) & univ_s
    above200 = (close_s > close_s.rolling(200).mean()) & univ_s
    ms["spx_breadth_50"] = above50.sum(axis=1) / univ_s.sum(axis=1).clip(lower=1)
    ms["spx_breadth_200"] = above200.sum(axis=1) / univ_s.sum(axis=1).clip(lower=1)
    ms["spx_cs_disp_20d"] = (close_s / close_s.shift(20) - 1.0).where(univ_s).std(axis=1)
    tmp_ms = CACHE_DIR / f"market_state.parquet.{os.getpid()}.tmp"
    ms.to_parquet(tmp_ms)
    tmp_ms.replace(CACHE_DIR / "market_state.parquet")
    print(f"[MarketState] Saved market_state.parquet ({ms.shape[1]} dims)")

    # --- Group A: Quality Momentum & Persistence ---
    mats: dict[str, pd.DataFrame] = {"open": open_s, "close": close_s}
    mats["ret_1d"] = ret_1d
    for L in [5, 10, 20, 60, 120]:
        mats[f"mom_{L}d"] = close_s / close_s.shift(L) - 1.0
    mats["mom_252_21"] = close_s.shift(21) / close_s.shift(252) - 1.0
    mats["mom_126_21"] = close_s.shift(21) / close_s.shift(126) - 1.0
    mats["overnight_ret"] = open_s / close_s.shift(1) - 1.0
    mats["intraday_ret_1d"] = close_s / open_s - 1.0

    vol20 = ret_1d.rolling(20, min_periods=15).std()
    vol60 = ret_1d.rolling(60, min_periods=40).std()
    vol120 = ret_1d.rolling(120, min_periods=80).std()
    vol252 = ret_1d.rolling(252, min_periods=160).std()
    mats["vol_20d"] = vol20
    mats["vol_60d"] = vol60
    mats["sharpe_mom_20d"] = mats["mom_20d"] / (vol20 * np.sqrt(20) + 1e-6)
    mats["sharpe_mom_60d"] = mats["mom_60d"] / (vol60 * np.sqrt(60) + 1e-6)
    mats["sharpe_mom_120d"] = mats["mom_120d"] / (vol120 * np.sqrt(120) + 1e-6)
    mats["sharpe_mom_252_21"] = mats["mom_252_21"] / (vol252 * np.sqrt(231) + 1e-6)

    # Frog-in-the-pan continuous momentum (higher = smoother trend in direction of mom)
    pos_day = (ret_1d > 0).astype(np.float32)
    neg_day = (ret_1d < 0).astype(np.float32)
    mats["fip_cont_60d"] = np.sign(mats["mom_60d"]) * (pos_day.rolling(60, min_periods=40).mean() - neg_day.rolling(60, min_periods=40).mean())
    mats["fip_cont_120d"] = np.sign(mats["mom_120d"]) * (pos_day.rolling(120, min_periods=80).mean() - neg_day.rolling(120, min_periods=80).mean())

    mats["high_252_ratio"] = close_s / (high_s.rolling(252, min_periods=120).max() + 1e-6)
    mats["low_252_ratio"] = close_s / (low_s.rolling(252, min_periods=120).min() + 1e-6)
    log_c = np.log(close_s.clip(lower=1e-4))
    mats["slope_r2_20d"] = rolling_slope_r2(log_c, 20)
    mats["slope_r2_60d"] = rolling_slope_r2(log_c, 60)
    mats["slope_r2_120d"] = rolling_slope_r2(log_c, 120)

    dv = close_s * vol_s
    mats["log_dv_20d"] = np.log1p(dv.rolling(20, min_periods=10).mean())
    mats["dv_surge_20_120"] = dv.rolling(20, min_periods=10).mean() / (dv.rolling(120, min_periods=60).mean() + 1.0)
    mats["rel_vol_20d"] = vol_s / (vol_s.rolling(20, min_periods=10).mean() + 1.0)
    mats["pos_20d"] = (close_s - low_s.rolling(20, min_periods=10).min()) / (high_s.rolling(20, min_periods=10).max() - low_s.rolling(20, min_periods=10).min() + 1e-9)
    mats["pos_60d"] = (close_s - low_s.rolling(60, min_periods=30).min()) / (high_s.rolling(60, min_periods=30).max() - low_s.rolling(60, min_periods=30).min() + 1e-9)
    mats["tug_5d"] = mats["overnight_ret"].rolling(5, min_periods=3).mean() - mats["intraday_ret_1d"].rolling(5, min_periods=3).mean()
    mats["tug_20d"] = mats["overnight_ret"].rolling(20, min_periods=10).mean() - mats["intraday_ret_1d"].rolling(20, min_periods=10).mean()

    # --- Group B: Idiosyncratic Momentum, Vol Structure & PCA ---
    spy_var60 = spy_ret.rolling(60, min_periods=40).var()
    beta_spy_60 = (ret_1d.rolling(60, min_periods=40).cov(spy_ret).div(spy_var60, axis=0)).clip(-1.0, 3.5).fillna(1.0)
    eps_spy = ret_1d - beta_spy_60.mul(spy_ret, axis=0)
    ivol20 = eps_spy.rolling(20, min_periods=15).std()
    ivol60 = eps_spy.rolling(60, min_periods=40).std()
    mats["beta_spy_60"] = beta_spy_60
    mats["ivol_20d"] = ivol20
    mats["ivol_60d"] = ivol60
    mats["idio_mom_20d"] = eps_spy.rolling(20, min_periods=15).sum() / (ivol60 * np.sqrt(20) + 1e-6)
    mats["idio_mom_60d"] = eps_spy.rolling(60, min_periods=40).sum() / (ivol60 * np.sqrt(60) + 1e-6)
    mats["idio_mom_120d"] = eps_spy.rolling(120, min_periods=80).sum() / (ivol60 * np.sqrt(120) + 1e-6)
    mats["skew_60d"] = ret_1d.rolling(60, min_periods=40).skew()
    mats["max_ret_20d"] = ret_1d.rolling(20, min_periods=15).max()
    mats["min_ret_20d"] = ret_1d.rolling(20, min_periods=15).min()
    # Downside beta (on SPY < 0 days)
    spy_neg = spy_ret.where(spy_ret < 0)
    mats["down_beta_60"] = (ret_1d.rolling(60, min_periods=20).cov(spy_neg).div(spy_neg.rolling(60, min_periods=20).var(), axis=0)).clip(-1.0, 4.0).fillna(1.0)

    eps5_df, pca_dict = compute_rolling_pca(ret_1d, spx_mask[stock_cols])
    mats.update(pca_dict)
    mats["pca5_vol_60"] = eps5_df.rolling(60, min_periods=30).std()

    # --- Group C: FinBERT News, PEAD & Co-mention Spillover ---
    fb = pd.read_parquet(CACHE_DIR / "finbert_scored.parquet")
    date_idx = {d: i for i, d in enumerate(calendar)}
    col_idx = {s: i for i, s in enumerate(stock_cols)}
    T, N = len(calendar), len(stock_cols)

    fb_sum = np.zeros((T, N), dtype=np.float32)
    fb_cnt = np.zeros((T, N), dtype=np.float32)
    fb_pos = np.zeros((T, N), dtype=np.float32)
    fb_neg = np.zeros((T, N), dtype=np.float32)
    earn_fb = np.zeros((T, N), dtype=np.float32)
    earn_cnt = np.zeros((T, N), dtype=np.float32)
    anal_fb = np.zeros((T, N), dtype=np.float32)
    anal_cnt = np.zeros((T, N), dtype=np.float32)
    co_mentions: dict[int, list[tuple[int, int]]] = defaultdict(list)

    for td, syms_str, is_e, is_a, sc in zip(fb["trade_date"], fb["symbols"], fb["is_earnings"], fb["is_analyst"], fb["fb_score"]):
        ti = date_idx.get(td)
        if ti is None:
            continue
        idxs = [col_idx[s] for s in syms_str.split("|") if s in col_idx]
        for si in idxs:
            fb_sum[ti, si] += sc
            fb_cnt[ti, si] += 1.0
            if sc > 0.25:
                fb_pos[ti, si] += 1.0
            elif sc < -0.25:
                fb_neg[ti, si] += 1.0
            if is_e:
                earn_fb[ti, si] += sc
                earn_cnt[ti, si] += 1.0
            if is_a:
                anal_fb[ti, si] += sc
                anal_cnt[ti, si] += 1.0
        if len(idxs) >= 2:
            for a in range(len(idxs)):
                for b in range(a + 1, len(idxs)):
                    if idxs[a] != idxs[b]:
                        co_mentions[ti].append((idxs[a], idxs[b]))

    fb_sum_df = pd.DataFrame(fb_sum, index=calendar, columns=stock_cols)
    fb_cnt_df = pd.DataFrame(fb_cnt, index=calendar, columns=stock_cols)
    fb_pos_df = pd.DataFrame(fb_pos, index=calendar, columns=stock_cols)
    fb_neg_df = pd.DataFrame(fb_neg, index=calendar, columns=stock_cols)
    anal_fb_df = pd.DataFrame(anal_fb, index=calendar, columns=stock_cols)

    mats["fb_sent_1d"] = fb_sum_df
    mats["fb_sent_5d"] = fb_sum_df.rolling(5, min_periods=1).sum()
    mats["fb_sent_10d"] = fb_sum_df.rolling(10, min_periods=1).sum()
    mats["fb_sent_20d"] = fb_sum_df.rolling(20, min_periods=1).sum()
    mats["fb_sent_60d"] = fb_sum_df.rolling(60, min_periods=1).sum()
    mats["fb_mean_5d"] = mats["fb_sent_5d"] / (fb_cnt_df.rolling(5, min_periods=1).sum() + 1e-3)
    mats["fb_mean_20d"] = mats["fb_sent_20d"] / (fb_cnt_df.rolling(20, min_periods=1).sum() + 1e-3)
    mats["fb_sent_accel"] = mats["fb_sent_10d"] - mats["fb_sent_60d"] / 6.0
    mats["fb_surprise_5d"] = mats["fb_sent_5d"] - 5.0 * fb_sum_df.rolling(60, min_periods=10).mean()
    mats["fb_pos_cnt_5d"] = fb_pos_df.rolling(5, min_periods=1).sum()
    mats["fb_neg_cnt_5d"] = fb_neg_df.rolling(5, min_periods=1).sum()
    mats["fb_pos_cnt_20d"] = fb_pos_df.rolling(20, min_periods=1).sum()
    mats["fb_neg_cnt_20d"] = fb_neg_df.rolling(20, min_periods=1).sum()
    mats["news_shock_5d"] = fb_cnt_df.rolling(5, min_periods=1).sum() - 5.0 * fb_cnt_df.rolling(60, min_periods=10).mean()
    mats["anal_fb_30d"] = anal_fb_df.rolling(30, min_periods=1).sum()
    mats["anal_fb_60d"] = anal_fb_df.rolling(60, min_periods=1).sum()

    # PEAD composite with 20d half-life decay up to 60 trading days
    eps_spy_arr = eps_spy.fillna(0.0).to_numpy(dtype=np.float32)
    earn_fb_decay = np.zeros((T, N), dtype=np.float32)
    earn_gap_decay = np.zeros((T, N), dtype=np.float32)
    earn_pead_score = np.zeros((T, N), dtype=np.float32)
    last_t = np.full(N, -999, dtype=np.int32)
    last_fb = np.zeros(N, dtype=np.float32)
    last_gap = np.zeros(N, dtype=np.float32)
    for ti in range(T):
        hit = earn_cnt[ti] > 0
        if hit.any():
            last_t[hit] = ti
            last_fb[hit] = earn_fb[ti, hit] / earn_cnt[ti, hit]
            last_gap[hit] = eps_spy_arr[ti, hit]
        age = ti - last_t
        active = (age >= 0) & (age <= 60)
        decay = np.where(active, np.exp(-age / 20.0), 0.0).astype(np.float32)
        earn_fb_decay[ti] = last_fb * decay
        earn_gap_decay[ti] = last_gap * decay
        earn_pead_score[ti] = (last_fb * np.sign(last_gap) + last_gap * 5.0) * decay
    mats["earn_fb_decay"] = pd.DataFrame(earn_fb_decay, index=calendar, columns=stock_cols)
    mats["earn_gap_decay"] = pd.DataFrame(earn_gap_decay, index=calendar, columns=stock_cols)
    mats["earn_pead_score"] = pd.DataFrame(earn_pead_score, index=calendar, columns=stock_cols)

    # PIT 252d co-mention spillover (peer returns + peer FinBERT); strictly require univ_s[ti, :] == True on both ends!
    univ_arr = univ_s.to_numpy(dtype=bool)
    r5_arr = mats["mom_5d"].fillna(0.0).to_numpy(dtype=np.float64)
    r20_arr = mats["mom_20d"].fillna(0.0).to_numpy(dtype=np.float64)
    fb5_arr = mats["fb_sent_5d"].fillna(0.0).to_numpy(dtype=np.float64)
    fb20_arr = mats["fb_sent_20d"].fillna(0.0).to_numpy(dtype=np.float64)
    pr5 = np.zeros((T, N), dtype=np.float32)
    pr20 = np.zeros((T, N), dtype=np.float32)
    pf5 = np.zeros((T, N), dtype=np.float32)
    pf20 = np.zeros((T, N), dtype=np.float32)
    win_edges: deque[tuple[int, list[tuple[int, int]]]] = deque()
    adj: dict[int, Counter[int]] = defaultdict(Counter)
    for ti in range(T):
        raw_pairs = co_mentions.get(ti, [])
        pairs = [(i1, i2) for i1, i2 in raw_pairs if univ_arr[ti, i1] and univ_arr[ti, i2]]
        for i1, i2 in pairs:
            adj[i1][i2] += 1
            adj[i2][i1] += 1
        win_edges.append((ti, pairs))
        while win_edges and win_edges[0][0] < ti - 252:
            _, old = win_edges.popleft()
            for i1, i2 in old:
                adj[i1][i2] -= 1
                if adj[i1][i2] <= 0:
                    del adj[i1][i2]
                adj[i2][i1] -= 1
                if adj[i2][i1] <= 0:
                    del adj[i2][i1]
        for i1, nbrs in adj.items():
            if not univ_arr[ti, i1]:
                continue
            ws, s_r5, s_r20, s_f5, s_f20 = 0.0, 0.0, 0.0, 0.0, 0.0
            for j, w in nbrs.items():
                if w >= 2 and univ_arr[ti, j]:
                    ws += w
                    s_r5 += w * r5_arr[ti, j]
                    s_r20 += w * r20_arr[ti, j]
                    s_f5 += w * fb5_arr[ti, j]
                    s_f20 += w * fb20_arr[ti, j]
            if ws > 0:
                pr5[ti, i1] = s_r5 / ws
                pr20[ti, i1] = s_r20 / ws
                pf5[ti, i1] = s_f5 / ws
                pf20[ti, i1] = s_f20 / ws
    mats["peer_ret_5d"] = pd.DataFrame(pr5, index=calendar, columns=stock_cols)
    mats["peer_ret_20d"] = pd.DataFrame(pr20, index=calendar, columns=stock_cols)
    mats["peer_fb_5d"] = pd.DataFrame(pf5, index=calendar, columns=stock_cols)
    mats["peer_fb_20d"] = pd.DataFrame(pf20, index=calendar, columns=stock_cols)

    mats["no_news_rev_5d"] = -mats["pca5_s_5"] * (fb_cnt_df.rolling(3, min_periods=1).sum() == 0).astype(np.float32)
    mats["news_mom_20d"] = mats["fb_sent_20d"] * np.sign(mats["mom_20d"])

    # --- Forward tradable labels (open[t+1] -> open[t+1+H], with active-tail NaN & distress delisting haircut) ---
    fwd_labels = compute_forward_open_labels(open_s, close_s, horizons=HORIZONS)
    mats.update(fwd_labels)

    # Stack active universe rows (2015-01-01 onward)
    keep = univ_s & (close_s.index.to_series().values[:, None] >= pd.Timestamp("2015-01-01"))
    mi = keep.stack()
    mi = mi[mi].index
    panel = pd.DataFrame({k: m.stack().reindex(mi).to_numpy(dtype=np.float32) for k, m in mats.items()})
    panel["date"] = mi.get_level_values(0).to_numpy()
    panel["symbol"] = mi.get_level_values(1).to_numpy()

    # Merge Group D: 5m microstructure (with staleness gate & degraded marker)
    m5 = pd.read_parquet(CACHE_DIR / "micro_5m.parquet")
    m5_stale_marker = CACHE_DIR / "micro_5m_freshness.json"
    if not m5.empty and "date" in m5.columns and not panel.empty:
        from cn_data_hub import io as hub_io

        m5_max = pd.to_datetime(m5["date"]).max()
        pan_max = pd.to_datetime(panel["date"]).max()
        stale_days = int((pan_max - m5_max).days) if (pd.notna(m5_max) and pd.notna(pan_max)) else 999
        is_stale_5m = stale_days > 10
        hub_io.save_json_atomic(
            m5_stale_marker,
            {
                "micro_5m_max_date": str(m5_max.date()) if pd.notna(m5_max) else None,
                "panel_max_date": str(pan_max.date()) if pd.notna(pan_max) else None,
                "stale_calendar_days": stale_days,
                "degraded": is_stale_5m,
                "reason": f"stale_micro_5m:{stale_days}d" if is_stale_5m else None,
            },
        )
        if is_stale_5m:
            msg = (
                f"[Features][WARN][STALE_MICRO_5M] micro_5m.parquet max_date={m5_max.date()} lags panel "
                f"max_date={pan_max.date()} by {stale_days} calendar days (>10d)."
            )
            print(msg, file=sys.stderr, flush=True)
            if os.environ.get("CBQ_STRICT_MICRO_5M_FRESHNESS", "0").strip() == "1":
                raise RuntimeError(msg)
    m5_keep = [
        "date", "symbol",
        "m5_late_early_diff_5d", "m5_late_early_diff_20d",
        "m5_amihud_20d", "m5_rsj_5d", "m5_rsj_20d",
        "m5_smart_money_5d", "m5_smart_money_20d",
        "m5_close_vwap_5d", "m5_close_vwap_20d",
        "m5_vol_last30_ratio_20d",
    ]
    panel = panel.merge(m5[m5_keep], on=["date", "symbol"], how="left")
    m5_fill_cols = []
    for c in m5_keep[2:]:
        med = panel.groupby("date")[c].transform("median").fillna(0.0)
        fc = f"{c}_fill"
        panel[fc] = panel[c].fillna(med).astype(np.float32)
        m5_fill_cols.append(fc)
    panel = panel.drop(columns=m5_keep[2:])

    label_cols = [f"fwd_open_{H}" for H in HORIZONS]
    meta_cols = ["date", "symbol", "open", "close"]
    feat_cols = [c for c in panel.columns if c not in set(label_cols + meta_cols)]
    print(f"[Features] Built {len(feat_cols)} features on {len(panel):,} rows in {time.time() - t0:.1f}s")

    tmp_panel = CACHE_DIR / f"us_apex_panel.parquet.{os.getpid()}.tmp"
    panel.to_parquet(tmp_panel, index=False)
    tmp_panel.replace(CACHE_DIR / "us_apex_panel.parquet")
    dump_qlib_bin(panel, calendar, univ_s, feat_cols)

    if args.skip_audit:
        print(f"[Audit] Skipped full historical IC audit (--skip-audit, total step elapsed {time.time() - t0:.1f}s)")
        return

    # --- Factor Audit v2 (2018 ~ latest, right-tail incomplete horizons filtered) ---
    rep = format_factor_audit_v2(panel, len(feat_cols), calendar=calendar)
    print("\n" + rep)
    (CACHE_DIR / "factor_audit_v2.txt").write_text(rep, encoding="utf-8")


def compute_forward_open_labels(
    open_s: pd.DataFrame,
    close_s: pd.DataFrame,
    horizons: Sequence[int] = HORIZONS,
    *,
    active_tail_buffer: int = 5,
    distress_haircut: float = 0.70,
    distress_price_threshold: float = 2.0,
    distress_drop_20d: float = -0.50,
) -> dict[str, pd.DataFrame]:
    """Compute forward open returns `open[t+1+H]/open[t+1] - 1` with PIT right-tail & distress delisting rules.

    - Active stocks (`lv >= T - 1 - active_tail_buffer`): whenever `target = t + 1 + H > lv`
      (including `target > T - 1`), `exit_arr[t, j]` is strictly `np.nan` so right-tail dates
      never forge truncated 1..(H-1)-day returns.
    - Truly delisted stocks (`lv < T - 1 - active_tail_buffer`): settled at `close[lv]` for
      orderly/M&A delistings, or `close[lv] * distress_haircut` (0.70, CRSP/Shumway distress
      haircut) when `close[lv] < $2.0` or pre-delisting 20-bar drop `<= -50%`.
    """
    open_arr = open_s.to_numpy(dtype=np.float64)
    close_arr = close_s.to_numpy(dtype=np.float64)
    T, N = open_arr.shape
    entry_open = np.full((T, N), np.nan, dtype=np.float64)
    if T > 1:
        entry_open[:-1] = open_arr[1:]

    last_valid = np.full(N, -1, dtype=np.int64)
    is_active_tail = np.zeros(N, dtype=bool)
    delist_settle_px = np.full(N, np.nan, dtype=np.float64)

    for j in range(N):
        vr = np.where(np.isfinite(close_arr[:, j]) & (close_arr[:, j] > 0.0))[0]
        if len(vr) == 0:
            continue
        lv = int(vr[-1])
        last_valid[j] = lv
        if lv >= T - 1 - int(active_tail_buffer):
            is_active_tail[j] = True
            continue
        last_c = float(close_arr[lv, j])
        prev_idx = int(vr[max(0, len(vr) - 21)])
        prev_c = float(close_arr[prev_idx, j])
        drop_20d = (last_c / prev_c - 1.0) if (np.isfinite(prev_c) and prev_c > 0.0) else 0.0
        is_distress = bool(
            (np.isfinite(last_c) and last_c < float(distress_price_threshold))
            or (drop_20d <= float(distress_drop_20d))
        )
        delist_settle_px[j] = last_c * (float(distress_haircut) if is_distress else 1.0)

    out: dict[str, pd.DataFrame] = {}
    for H in horizons:
        exit_arr = np.full((T, N), np.nan, dtype=np.float64)
        for j in range(N):
            lv = int(last_valid[j])
            if lv < 0:
                continue
            active_j = bool(is_active_tail[j])
            settle_j = delist_settle_px[j]
            for t in range(T - 1):
                if not (np.isfinite(entry_open[t, j]) and entry_open[t, j] > 0.0):
                    continue
                target = t + 1 + int(H)
                if target <= lv:
                    px = open_arr[target, j]
                    if np.isnan(px):
                        sub = close_arr[t + 1 : target + 1, j]
                        v = sub[np.isfinite(sub) & (sub > 0.0)]
                        px = float(v[-1]) if len(v) > 0 else np.nan
                    exit_arr[t, j] = px
                elif active_j:
                    # Right-tail active stock with incomplete horizon: strictly NaN (never forge short return)
                    exit_arr[t, j] = np.nan
                elif t + 1 <= lv:
                    # Permanently delisted mid-sample while held: settle with distress haircut if applicable
                    exit_arr[t, j] = settle_j
        out[f"fwd_open_{H}"] = pd.DataFrame(
            exit_arr / entry_open - 1.0,
            index=open_s.index,
            columns=open_s.columns,
        )
    return out


def filter_mature_horizon_rows(
    df: pd.DataFrame,
    horizon: int,
    calendar: pd.DatetimeIndex | Sequence[pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """Drop right-tail dates that do not have a full `horizon` forward trading-day window (`t + 1 + H <= T - 1`)."""
    if df.empty:
        return df
    cal = (
        pd.DatetimeIndex(pd.to_datetime(calendar)).sort_values().unique()
        if calendar is not None
        else pd.DatetimeIndex(pd.to_datetime(df["date"]).sort_values().unique())
    )
    need_tail = int(horizon) + 1
    if len(cal) <= need_tail:
        return df.iloc[0:0].copy()
    max_mature_date = cal[-(need_tail + 1)]
    return df[pd.to_datetime(df["date"]) <= max_mature_date]


def format_factor_audit_v2(
    panel: pd.DataFrame,
    n_feat_cols: int,
    *,
    calendar: pd.DatetimeIndex | None = None,
    key_audit: Sequence[str] | None = None,
) -> str:
    sub18 = panel[panel["date"] >= "2018-01-01"].copy()
    max_d_str = pd.to_datetime(sub18["date"]).max().strftime("%Y-%m") if len(sub18) else "N/A"
    audit_lines = [f"=== US APEX FACTOR AUDIT v2 (2018-01 ~ {max_d_str}, {n_feat_cols} features) ==="]
    audit_lines.append(f"{'Feature':<26} | {'H=10 IC(t)':<15} | {'H=20 IC(t)':<15} | {'H=40 IC(t)':<15} | {'H=20 Top20-Bot20 Ann'}")
    audit_lines.append("-" * 98)

    feats_to_audit = list(key_audit) if key_audit is not None else [
        "mom_20d", "mom_60d", "mom_120d", "mom_252_21", "sharpe_mom_60d", "sharpe_mom_120d",
        "fip_cont_60d", "fip_cont_120d", "high_252_ratio", "slope_r2_60d", "slope_r2_120d",
        "idio_mom_60d", "idio_mom_120d", "max_ret_20d", "ivol_60d", "beta_spy_60", "pca5_s_5",
        "fb_sent_5d", "fb_sent_20d", "fb_sent_60d", "fb_sent_accel", "earn_pead_score",
        "anal_fb_60d", "peer_ret_20d", "peer_fb_20d", "no_news_rev_5d", "news_mom_20d",
        "tug_5d", "m5_late_early_diff_20d_fill", "m5_amihud_20d_fill",
    ]
    mature_by_h = {H: filter_mature_horizon_rows(sub18, H, calendar=calendar) for H in (10, 20, 40)}
    for fcol in feats_to_audit:
        cells = []
        for H in (10, 20, 40):
            s = mature_by_h[H][["date", fcol, f"fwd_open_{H}"]].dropna().copy()
            if s.empty:
                cells.append("N/A")
                continue
            s["rf"] = s.groupby("date")[fcol].rank(pct=True)
            s["rl"] = s.groupby("date")[f"fwd_open_{H}"].rank(pct=True)
            ics = s.groupby("date").apply(
                lambda g: np.corrcoef(g["rf"], g["rl"])[0, 1] if len(g) >= 50 and g["rf"].std() > 0 else np.nan,
                include_groups=False,
            ).dropna()
            if len(ics) == 0:
                cells.append("N/A")
                continue
            m_ic = float(ics.mean())
            t_ic = float(m_ic / (ics.std() / np.sqrt(len(ics)) + 1e-12))
            cells.append(f"{m_ic:+.4f}({t_ic:+.1f})")
        s20 = mature_by_h[20][["date", fcol, "fwd_open_20"]].dropna().copy()
        if s20.empty:
            spread_ann = 0.0
        else:
            s20["rk"] = s20.groupby("date")[fcol].rank(ascending=False, method="first")
            s20["rk_asc"] = s20.groupby("date")[fcol].rank(ascending=True, method="first")
            top20 = s20[s20["rk"] <= 20].groupby("date")["fwd_open_20"].mean()
            bot20 = s20[s20["rk_asc"] <= 20].groupby("date")["fwd_open_20"].mean()
            spread_ann = float((top20 - bot20).mean() * (252.0 / 20.0) * 100)
        audit_lines.append(f"{fcol:<26} | {cells[0]:<15} | {cells[1]:<15} | {cells[2]:<15} | {spread_ann:+.2f}%")

    return "\n".join(audit_lines)


if __name__ == "__main__":
    main()
