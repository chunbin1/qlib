"""Private submodule for Stage 6 CN `dyn_v2` dynamic clustering, popularity audit, IS-only FWL IC & truncation verification."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

IS_START_DATE = "2020-01-02"
IS_END_DATE = "2022-12-30"
DUAL_CUTOFF_DATES: tuple[date, date] = (date(2021, 6, 30), date(2024, 6, 28))
FWL_CONTROL_COLS: tuple[str, ...] = ("log_mv", "turn_20", "vol_20", "roc_20", "pit_roe_chg")

FG_DYN_CLUSTER_CN_COLS: tuple[str, ...] = (
    "dyn_cluster_mom_5d",
    "dyn_cluster_mom_20d",
    "dyn_cluster_cohesion",
    "dyn_intra_lag_20d",
    "is_blowoff_reversal_cn",
    "pit_quality_veto_cn",
)

DYN_ANCHOR_STEP_TD = 20
DYN_MIN_HISTORY_TD = 60
DYN_KNN_K = 15
DYN_MIN_CLUSTER_SIZE = 6
DYN_MAX_CLUSTER_SIZE = 80


# ---------------------------------------------------------------------------
# 1. Zero-Lookahead Dynamic Return-Graph Theme Clustering (`dyn_v2` CN Migration)
# ---------------------------------------------------------------------------


def _residualize_returns_mkt_size(ret_win: np.ndarray, log_mv_vec: np.ndarray) -> np.ndarray:
    """Cross-sectionally strip equal-weight market return and size (`log_mv`) on each day in `ret_win`."""
    W, N = ret_win.shape
    resid = np.full((W, N), np.nan, dtype=np.float64)
    fin_mv = np.isfinite(log_mv_vec)
    if fin_mv.sum() >= 5:
        mv_med = float(np.median(log_mv_vec[fin_mv]))
        mv_fill = np.where(fin_mv, log_mv_vec, mv_med)
        mv_sd = float(np.std(mv_fill))
        z_mv = (mv_fill - float(np.mean(mv_fill))) / max(mv_sd, 1e-6)
    else:
        z_mv = np.zeros(N, dtype=np.float64)

    for t in range(W):
        row = ret_win[t]
        m = np.isfinite(row)
        cnt = int(m.sum())
        if cnt < 5:
            continue
        y = row[m]
        x = z_mv[m]
        dx = x - float(x.mean())
        dy = y - float(y.mean())
        denom = float(np.dot(dx, dx))
        beta = float(np.dot(dx, dy) / denom) if denom > 1e-8 else 0.0
        resid[t, m] = dy - beta * dx
    return resid


def _compute_residual_corr_fast(resid_win: np.ndarray, *, min_obs: int = 12, shrinkage: float = 0.15) -> np.ndarray:
    """Compute `(N, N)` shrunk Pearson correlation on residual return window `(W, N)` via BLAS."""
    W, N = resid_win.shape
    if W < min_obs or N < 2:
        return np.zeros((N, N), dtype=np.float32)
    fin = np.isfinite(resid_win)
    cnt = fin.sum(axis=0)
    ok = cnt >= min_obs
    r0 = np.where(fin, resid_win, 0.0)
    n_c = np.maximum(cnt.astype(np.float64), 1.0)[None, :]
    mu = r0.sum(axis=0, keepdims=True) / n_c
    diff = np.where(fin, resid_win - mu, 0.0)
    sd = np.sqrt((diff * diff).sum(axis=0, keepdims=True) / n_c)
    z = np.where(fin & (sd > 1e-8), diff / np.maximum(sd, 1e-8), 0.0).astype(np.float32)
    f32 = fin.astype(np.float32)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        overlap = np.maximum(f32.T @ f32, np.float32(min_obs))
        corr = (z.T @ z) / overlap
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr = np.clip(corr, -1.0, 1.0) * np.float32(1.0 - shrinkage)
    corr[~ok, :] = 0.0
    corr[:, ~ok] = 0.0
    np.fill_diagonal(corr, 0.0)
    return corr


def _discover_snn_communities_fast(
    corr_mat: np.ndarray,
    *,
    k: int = DYN_KNN_K,
    min_size: int = DYN_MIN_CLUSTER_SIZE,
    max_size: int = DYN_MAX_CLUSTER_SIZE,
    max_passes: int = 8,
) -> np.ndarray:
    """Deterministic Top-K SNN sparse graph + fast modularity community detection for N up to 6,000."""
    N = corr_mat.shape[0]
    if N <= min_size * 2:
        return np.zeros(N, dtype=np.int32)

    k_eff = min(k, N - 1)
    top_idx = np.argpartition(-corr_mat, kth=k_eff, axis=1)[:, :k_eff]
    row_arange = np.arange(N)[:, None]
    top_vals = corr_mat[row_arange, top_idx]
    order = np.argsort(-top_vals * 1e6 + top_idx * 1e-6, axis=1, kind="mergesort")
    top_idx = np.take_along_axis(top_idx, order, axis=1)
    top_vals = np.take_along_axis(top_vals, order, axis=1)

    nbr_sets: list[set[int]] = [set() for _ in range(N)]
    dir_edges: list[dict[int, float]] = [{} for _ in range(N)]
    for i in range(N):
        ti = top_idx[i]
        tv = top_vals[i]
        s_i = nbr_sets[i]
        d_i = dir_edges[i]
        for r in range(k_eff):
            j = int(ti[r])
            v = float(tv[r])
            if j != i and v > 0.05:
                s_i.add(j)
                d_i[j] = v * (1.0 - 0.30 * (r / max(k_eff, 1)))

    sym_map: list[dict[int, float]] = [{} for _ in range(N)]
    for i in range(N):
        s_i = nbr_sets[i]
        for j, w_ij in dir_edges[i].items():
            w_ji = dir_edges[j].get(i, 0.0)
            mutual = 1.25 if w_ji > 0.0 else 0.65
            snn = len(s_i.intersection(nbr_sets[j])) / float(k_eff)
            w = 0.5 * (w_ij + w_ji) * mutual * (0.60 + 0.40 * snn)
            if w > 1e-5:
                sym_map[i][j] = w

    for i in range(N):
        for j, w in list(sym_map[i].items()):
            if i not in sym_map[j]:
                sym_map[j][i] = w
            else:
                avg_w = 0.5 * (w + sym_map[j][i])
                sym_map[i][j] = avg_w
                sym_map[j][i] = avg_w

    deg = np.zeros(N, dtype=np.float64)
    nbr_j: list[list[int]] = []
    nbr_w: list[list[float]] = []
    for i in range(N):
        items = sorted(sym_map[i].items())
        nbr_j.append([x[0] for x in items])
        ws = [x[1] for x in items]
        nbr_w.append(ws)
        deg[i] = float(sum(ws))

    total_2m = float(deg.sum())
    if total_2m <= 1e-12:
        return np.zeros(N, dtype=np.int32)

    resolution = 1.25
    comm = np.arange(N, dtype=np.int32)
    sigma_tot = deg.copy()
    for _p in range(max_passes):
        moved = 0
        for i in range(N):
            ki = deg[i]
            if ki <= 1e-12:
                continue
            ci = int(comm[i])
            js = nbr_j[i]
            ws = nbr_w[i]
            if not js:
                continue
            c_wt: dict[int, float] = defaultdict(float)
            for j, w in zip(js, ws):
                c_wt[int(comm[j])] += w
            k_in_old = c_wt.get(ci, 0.0)
            sigma_tot[ci] -= ki
            base_score = k_in_old - resolution * sigma_tot[ci] * ki / total_2m
            best_c = ci
            best_gain = 0.0
            for c_cand in sorted(c_wt.keys()):
                gain = (c_wt[c_cand] - resolution * sigma_tot[c_cand] * ki / total_2m) - base_score
                if gain > best_gain + 1e-11:
                    best_gain = gain
                    best_c = c_cand
            comm[i] = best_c
            sigma_tot[best_c] += ki
            if best_c != ci:
                moved += 1
        if moved == 0:
            break

    # Deterministic split of oversized clusters (> max_size)
    counts = Counter(comm.tolist())
    next_id = int(comm.max()) + 1
    for cid in sorted(counts.keys()):
        if counts[cid] <= max_size:
            continue
        members = np.flatnonzero(comm == cid)
        sub_c = corr_mat[np.ix_(members, members)]
        n_chunks = max(2, int(np.ceil(len(members) / float(max_size))))
        seeds = [int(np.argmax(sub_c.mean(axis=1)))]
        for _ in range(1, n_chunks):
            max_sim = np.max(sub_c[:, seeds], axis=1)
            max_sim[seeds] = 999.0
            seeds.append(int(np.argmin(max_sim)))
        assign = np.argmax(sub_c[:, seeds], axis=1)
        for ch in range(1, n_chunks):
            comm[members[assign == ch]] = next_id
            next_id += 1

    # Absorb tiny fragments (< min_size) into strongest neighboring valid cluster
    counts = Counter(comm.tolist())
    valid_cids = {c for c, cnt in counts.items() if cnt >= min_size}
    if valid_cids:
        for i in range(N):
            if int(comm[i]) in valid_cids:
                continue
            c_wt = defaultdict(float)
            for j, w in zip(nbr_j[i], nbr_w[i]):
                cj = int(comm[j])
                if cj in valid_cids:
                    c_wt[cj] += w
            if c_wt:
                best_c = max(sorted(c_wt.keys()), key=lambda c_cand: c_wt[c_cand])
                comm[i] = best_c

    remap: dict[int, int] = {}
    labels = np.empty(N, dtype=np.int32)
    for i, c in enumerate(comm.tolist()):
        if c not in remap:
            remap[c] = len(remap)
        labels[i] = remap[c]
    return labels


def build_dyn_cluster_and_veto_cn_features(
    adj_close_wide: pd.DataFrame,
    raw_open_wide: pd.DataFrame,
    raw_high_wide: pd.DataFrame,
    raw_low_wide: pd.DataFrame,
    raw_close_wide: pd.DataFrame,
    amount_yuan_wide: pd.DataFrame,
    circ_mv_wide: pd.DataFrame,
    pit_orth_feats: dict[str, pd.DataFrame],
    calendar_dates: list[date],
    codes: list[str],
    *,
    anchor_step: int = DYN_ANCHOR_STEP_TD,
) -> dict[str, pd.DataFrame]:
    """Build strictly causal `dyn_v2` return-graph theme cluster features + blowoff & quality vetoes."""
    n_td = len(calendar_dates)
    n_sym = len(codes)
    cal_index = pd.DatetimeIndex(pd.to_datetime(calendar_dates), name="date")

    adj_c = adj_close_wide.reindex(index=cal_index, columns=codes).to_numpy(dtype=np.float64)
    cmv = circ_mv_wide.reindex(index=cal_index, columns=codes).to_numpy(dtype=np.float64)
    log_mv = np.where(cmv > 0.0, np.log(np.maximum(cmv, 1.0)), np.nan)

    ret_1d = np.full((n_td, n_sym), np.nan, dtype=np.float64)
    ret_5d = np.full((n_td, n_sym), np.nan, dtype=np.float64)
    ret_20d = np.full((n_td, n_sym), np.nan, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret_1d[1:] = np.clip(adj_c[1:] / adj_c[:-1] - 1.0, -0.30, 0.30)
        if n_td > 5:
            ret_5d[5:] = np.clip(adj_c[5:] / adj_c[:-5] - 1.0, -0.60, 1.50)
        if n_td > 20:
            ret_20d[20:] = np.clip(adj_c[20:] / adj_c[:-20] - 1.0, -0.80, 3.00)

    daily_resid = np.full((n_td, n_sym), np.nan, dtype=np.float64)
    for t in range(1, n_td):
        daily_resid[t] = _residualize_returns_mkt_size(ret_1d[t : t + 1], log_mv[t])[0]

    mom5_out = np.full((n_td, n_sym), np.nan, dtype=np.float32)
    mom20_out = np.full((n_td, n_sym), np.nan, dtype=np.float32)
    cohesion_out = np.full((n_td, n_sym), np.nan, dtype=np.float32)
    intra_lag_out = np.full((n_td, n_sym), np.nan, dtype=np.float32)

    anchors = list(range(DYN_MIN_HISTORY_TD, n_td, anchor_step))
    for a_i, t_k in enumerate(anchors):
        t_next = anchors[a_i + 1] if (a_i + 1) < len(anchors) else n_td
        win60 = daily_resid[max(1, t_k - 59) : t_k + 1]
        win20 = daily_resid[max(1, t_k - 19) : t_k + 1]

        valid_cnt = np.isfinite(win60).sum(axis=0)
        active = np.flatnonzero((valid_cnt >= 25) & np.isfinite(adj_c[t_k]))
        if len(active) < DYN_MIN_CLUSTER_SIZE * 2:
            continue

        c60 = _compute_residual_corr_fast(win60[:, active], min_obs=20, shrinkage=0.15)
        c20 = _compute_residual_corr_fast(win20[:, active], min_obs=10, shrinkage=0.20)
        labels = _discover_snn_communities_fast(np.float32(0.60) * c60 + np.float32(0.40) * c20)

        clusters = [active[labels == cid] for cid in sorted(set(labels.tolist()))]
        clusters = [mems for mems in clusters if len(mems) >= 2]

        for t in range(t_k, t_next):
            r5_t = ret_5d[t]
            r20_t = ret_20d[t]
            w20_t = daily_resid[max(1, t - 19) : t + 1]
            for mems in clusters:
                v5 = r5_t[mems]
                f5 = np.isfinite(v5)
                c5 = int(f5.sum())
                if c5 >= 2:
                    s5 = float(v5[f5].sum())
                    loo5 = np.where(f5, (s5 - np.where(f5, v5, 0.0)) / (c5 - 1), s5 / c5)
                    mom5_out[t, mems] = loo5.astype(np.float32)

                v20 = r20_t[mems]
                f20 = np.isfinite(v20)
                c20_n = int(f20.sum())
                if c20_n >= 2:
                    s20 = float(v20[f20].sum())
                    loo20 = np.where(f20, (s20 - np.where(f20, v20, 0.0)) / (c20_n - 1), s20 / c20_n)
                    mom20_out[t, mems] = loo20.astype(np.float32)
                    intra_lag_out[t, mems] = np.where(f20, v20 - loo20, np.nan).astype(np.float32)

                sub_w = w20_t[:, mems]
                fin_w = np.isfinite(sub_w)
                ok_m = fin_w.sum(axis=0) >= 12
                if int(ok_m.sum()) >= 2:
                    sw = sub_w[:, ok_m]
                    fw = fin_w[:, ok_m]
                    cnt_j = fw.sum(axis=0, keepdims=True)
                    mu_j = np.where(fw, sw, 0.0).sum(axis=0, keepdims=True) / cnt_j
                    diff_j = np.where(fw, sw - mu_j, 0.0)
                    norm_j = np.sqrt((diff_j * diff_j).sum(axis=0, keepdims=True))
                    good_j = norm_j.squeeze(0) > 1e-8
                    m_good = int(good_j.sum())
                    if m_good >= 2:
                        u = diff_j[:, good_j] / norm_j[:, good_j]
                        sum_u = u.sum(axis=1)
                        coh = (float(np.dot(sum_u, sum_u)) - float(m_good)) / float(m_good * (m_good - 1))
                        cohesion_out[t, mems] = np.float32(np.clip(coh, -0.5, 1.0))

    # High-altitude blowoff / failed limit-up ("炸板反转") one-sided veto (strictly <= D)
    ro = raw_open_wide.reindex(index=cal_index, columns=codes)
    rh = raw_high_wide.reindex(index=cal_index, columns=codes)
    rl = raw_low_wide.reindex(index=cal_index, columns=codes)
    rc = raw_close_wide.reindex(index=cal_index, columns=codes)
    amt = amount_yuan_wide.reindex(index=cal_index, columns=codes)
    ac_df = adj_close_wide.reindex(index=cal_index, columns=codes)

    roc20 = pd.DataFrame(ret_20d, index=cal_index, columns=codes)
    hi60 = ac_df.rolling(60, min_periods=20).max()
    lo60 = ac_df.rolling(60, min_periods=20).min()
    pos60 = (ac_df - lo60) / (hi60 - lo60).where((hi60 - lo60) > 1e-8)

    amt_ma20 = amt.rolling(20, min_periods=10).mean()
    vol_surge = amt / amt_ma20.where(amt_ma20 > 1e5)

    hl_rng = (rh - rl).where((rh - rl) > 1e-6)
    upper_sh = (rh - np.maximum(ro, rc)) / hl_rng
    intraday_r = rc / ro.where(ro > 0.0) - 1.0
    prev_rc = rc.shift(1).where(lambda x: x > 0.0)
    hi_surge = rh / prev_rc - 1.0
    pullback_from_hi = rc / rh.where(rh > 0.0) - 1.0

    high_alt = (roc20 >= 0.25) | (pos60 >= 0.85)
    heavy_vol = vol_surge >= 2.0
    long_shadow_rev = (upper_sh >= 0.45) & (intraday_r <= -0.02)
    zhaban_rev = (hi_surge >= 0.07) & (pullback_from_hi <= -0.06)
    is_blowoff_reversal_cn = (high_alt & heavy_vol & (long_shadow_rev | zhaban_rev)).astype(np.float32)

    # One-sided bottom-10% composite financial / delayed-disclosure / pre-loss hard veto (strictly <= D)
    fcf_y = pit_orth_feats["pit_fcf_yield_cn"].reindex(index=cal_index, columns=codes)
    rec_r = pit_orth_feats["pit_recurring_np_ratio"].reindex(index=cal_index, columns=codes)
    nd_a = pit_orth_feats["pit_net_debt_to_assets_cn"].reindex(index=cal_index, columns=codes)
    sloan = pit_orth_feats["pit_sloan_accruals_cn"].reindex(index=cal_index, columns=codes)
    dil = pit_orth_feats["pit_share_dilution_yoy"].reindex(index=cal_index, columns=codes)
    yj_loss = pit_orth_feats["pit_yjyg_loss_veto"].reindex(index=cal_index, columns=codes).fillna(0.0)
    delayed = pit_orth_feats["pit_disclosure_delayed_flag"].reindex(index=cal_index, columns=codes).fillna(0.0)

    pct_fcf = fcf_y.rank(axis=1, pct=True)
    pct_rec = rec_r.rank(axis=1, pct=True)
    pct_nd = nd_a.rank(axis=1, pct=True)
    pct_sl = sloan.rank(axis=1, pct=True)
    pct_dil = dil.rank(axis=1, pct=True)

    f1 = ((pct_fcf < 0.15) & (fcf_y < 0.0)).astype(np.float32)
    f2 = ((pct_rec < 0.15) & (rec_r < 0.0)).astype(np.float32)
    f3 = (pct_nd > 0.85).astype(np.float32)
    f4 = (pct_sl < 0.15).astype(np.float32)
    f5 = ((pct_dil > 0.85) & (dil > 0.05)).astype(np.float32)
    frag_score = f1 + f2 + f3 + f4 + f5
    pit_quality_veto_cn = ((yj_loss >= 0.5) | (delayed >= 0.5) | (frag_score >= 3.0)).astype(np.float32)

    return {
        "dyn_cluster_mom_5d": pd.DataFrame(mom5_out, index=cal_index, columns=codes, dtype=np.float32),
        "dyn_cluster_mom_20d": pd.DataFrame(mom20_out, index=cal_index, columns=codes, dtype=np.float32),
        "dyn_cluster_cohesion": pd.DataFrame(cohesion_out, index=cal_index, columns=codes, dtype=np.float32),
        "dyn_intra_lag_20d": pd.DataFrame(intra_lag_out, index=cal_index, columns=codes, dtype=np.float32),
        "is_blowoff_reversal_cn": is_blowoff_reversal_cn.astype(np.float32),
        "pit_quality_veto_cn": pit_quality_veto_cn.astype(np.float32),
    }


# ---------------------------------------------------------------------------
# 2. Honest Boundary Audit for `popularity/cn.parquet` (1Y Pure-OOS Mechanism Only!)
# ---------------------------------------------------------------------------


def audit_popularity_1y_mechanism(
    popularity_df: pd.DataFrame,
    adj_open_wide: pd.DataFrame,
    calendar_dates: list[date],
    *,
    canonicalize_fn: Callable[[pd.Series, set[str] | None], pd.Series],
    to_date_fn: Callable[[Any], date | None],
) -> dict[str, Any]:
    """Standalone 1Y retail crowding mechanism audit for `popularity/cn` (NEVER added to main panel!)."""
    cal_index = pd.DatetimeIndex(pd.to_datetime(calendar_dates), name="date")
    codes = list(adj_open_wide.columns)
    code_set = set(codes)

    pop = popularity_df.copy()
    pop["_code"] = canonicalize_fn(pop["symbol"], code_set)
    pop["_d"] = pop["date"].map(to_date_fn)
    pop["eastmoney_rank"] = pd.to_numeric(pop["eastmoney_rank"], errors="coerce")
    pop = pop.dropna(subset=["_code", "_d", "eastmoney_rank"])

    fwd5 = (adj_open_wide.shift(-6) / adj_open_wide.shift(-1) - 1.0).clip(-0.5, 1.5)
    fwd10 = (adj_open_wide.shift(-11) / adj_open_wide.shift(-1) - 1.0).clip(-0.6, 2.0)

    cal_set = set(calendar_dates)
    pop_td = pop[pop["_d"].isin(cal_set)].copy()
    pop_td["date"] = pd.to_datetime(pop_td["_d"])
    pop_td = pop_td.drop_duplicates(subset=["date", "_code"], keep="last")

    rank_wide = pop_td.pivot(index="date", columns="_code", values="eastmoney_rank").reindex(
        index=cal_index, columns=codes
    )
    active_dates = rank_wide.index[rank_wide.notna().sum(axis=1) >= 200]

    bucket_stats: dict[str, Any] = {}
    for h_name, fwd_df in (("fwd_open_5d", fwd5), ("fwd_open_10d", fwd10)):
        top20_ex: list[float] = []
        top100_ex: list[float] = []
        rest_ret: list[float] = []
        rank_ics: list[float] = []
        for dt_ts in active_dates:
            rk = rank_wide.loc[dt_ts]
            y = fwd_df.loc[dt_ts]
            m = rk.notna() & y.notna()
            if int(m.sum()) < 200:
                continue
            rkv = rk[m].to_numpy(dtype=np.float64)
            yv = y[m].to_numpy(dtype=np.float64)
            mkt_mean = float(yv.mean())
            if (rkv <= 20.0).sum() >= 5:
                top20_ex.append(float(yv[rkv <= 20.0].mean() - mkt_mean))
            if (rkv <= 100.0).sum() >= 20:
                top100_ex.append(float(yv[rkv <= 100.0].mean() - mkt_mean))
            if (rkv > 100.0).sum() >= 50:
                rest_ret.append(float(yv[rkv > 100.0].mean() - mkt_mean))
            score = -np.log(np.maximum(rkv, 1.0))
            rs = pd.Series(score).rank().to_numpy(dtype=np.float64)
            ry = pd.Series(yv).rank().to_numpy(dtype=np.float64)
            if rs.std() > 1e-9 and ry.std() > 1e-9:
                rank_ics.append(float(np.corrcoef(rs, ry)[0, 1]))

        def _summ(vals: list[float]) -> dict[str, Any]:
            if not vals:
                return {"n_days": 0, "mean_pct": None, "t_stat": None}
            arr = np.asarray(vals, dtype=np.float64)
            mu = float(arr.mean())
            sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
            t_st = float(mu / (sd / np.sqrt(len(arr)))) if sd > 1e-12 else None
            return {"n_days": int(len(arr)), "mean_pct": round(mu * 100.0, 4), "t_stat": round(t_st, 3) if t_st is not None else None}

        mean_ic = float(np.mean(rank_ics)) if rank_ics else None
        sd_ic = float(np.std(rank_ics, ddof=1)) if len(rank_ics) > 1 else None
        icir = float(mean_ic / sd_ic * np.sqrt(252.0)) if (mean_ic is not None and sd_ic and sd_ic > 1e-9) else None
        bucket_stats[h_name] = {
            "top20_excess_vs_mkt": _summ(top20_ex),
            "top100_excess_vs_mkt": _summ(top100_ex),
            "rest_excess_vs_mkt": _summ(rest_ret),
            "popularity_score_rank_ic": round(mean_ic, 6) if mean_ic is not None else None,
            "popularity_score_icir": round(icir, 4) if icir is not None else None,
        }

    return {
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "included_in_main_panel": False,
        "exclusion_reason": "popularity/cn covers only 2025-12-22..2026-12-24 (pure OOS period); strictly excluded from 2019-2026 multi-cycle training panel to prevent OOS-only bias.",
        "raw_date_min": str(pop["_d"].min()) if len(pop) > 0 else None,
        "raw_date_max": str(pop["_d"].max()) if len(pop) > 0 else None,
        "n_trading_days_evaluated": int(len(active_dates)),
        "retail_crowding_mechanism_validation": bucket_stats,
    }


# ---------------------------------------------------------------------------
# 3. Zero-Peek IS-Only (`2020-01-02 .. 2022-12-30`) Single-Factor & FWL Audit
# ---------------------------------------------------------------------------


def compute_cn_is_ic_and_fwl_audit(
    stage6_panel: pd.DataFrame,
    adj_open_wide: pd.DataFrame,
    controls_df: pd.DataFrame,
    pool_masks: dict[str, pd.Series],
    feature_cols: Sequence[str],
    *,
    is_start: str = IS_START_DATE,
    is_end: str = IS_END_DATE,
) -> dict[str, Any]:
    """Audit raw RankIC/ICIR & FWL orthogonal residual ICIR strictly in IS (`2020-01-02..2022-12-30`)."""
    if pd.Timestamp(is_end) > pd.Timestamp(IS_END_DATE):
        raise ValueError(f"OOS PEEK VIOLATION: is_end={is_end} exceeds IS_END_DATE={IS_END_DATE}")
    print(f"[IS_SCREEN_GUARD] Screening strictly bounded to [{is_start}, {is_end}] — ZERO OOS peek!", flush=True)

    t0_ts = pd.Timestamp(is_start)
    t1_ts = pd.Timestamp(is_end)

    # Strictly clamp adj_open_wide <= is_end BEFORE shifting so zero 2023 return ever enters IS IC!
    ao_is = adj_open_wide.loc[:t1_ts].sort_index()
    fwd5_w = (ao_is.shift(-6) / ao_is.shift(-1) - 1.0).clip(-0.50, 1.50)
    fwd10_w = (ao_is.shift(-11) / ao_is.shift(-1) - 1.0).clip(-0.60, 2.00)

    s6 = stage6_panel.copy()
    s6["date"] = pd.to_datetime(s6["date"])
    s6_is_mask = (s6["date"] >= t0_ts) & (s6["date"] <= t1_ts)
    s6_is = s6.loc[s6_is_mask].reset_index(drop=True)

    base_mi = pd.MultiIndex.from_frame(s6_is[["date", "code"]])
    f5_s = fwd5_w.stack(future_stack=True)
    f5_s.index.names = ["date", "code"]
    f10_s = fwd10_w.stack(future_stack=True)
    f10_s.index.names = ["date", "code"]
    s6_is["fwd_open_5d"] = f5_s.reindex(base_mi).to_numpy(dtype=np.float64)
    s6_is["fwd_open_10d"] = f10_s.reindex(base_mi).to_numpy(dtype=np.float64)

    ctrl = controls_df.copy()
    ctrl["date"] = pd.to_datetime(ctrl["date"])
    ctrl = ctrl[(ctrl["date"] >= t0_ts) & (ctrl["date"] <= t1_ts)]
    avail_ctrls = [c for c in FWL_CONTROL_COLS if c in ctrl.columns]
    merged = s6_is.merge(ctrl[["date", "code", *avail_ctrls]], on=["date", "code"], how="left")

    aligned_pools: dict[str, np.ndarray] = {}
    for pname, pser in pool_masks.items():
        if len(pser) == len(s6):
            aligned_pools[pname] = pser.to_numpy(dtype=bool)[s6_is_mask.to_numpy()]
        else:
            aligned_pools[pname] = pser.reindex(merged.index).fillna(False).to_numpy(dtype=bool)

    all_dates = sorted(merged["date"].unique())
    date_to_rows = {d: idx.to_numpy() for d, idx in merged.groupby("date", sort=False).groups.items()}
    fwl_dates = all_dates[::3]

    pools_out: dict[str, Any] = {}
    for pname, pmask in aligned_pools.items():
        pool_date_rows: dict[pd.Timestamp, np.ndarray] = {}
        for d in all_dates:
            r = date_to_rows[d]
            rp = r[pmask[r]]
            if len(rp) >= 25:
                pool_date_rows[d] = rp

        ctrl_X_by_date: dict[pd.Timestamp, tuple[np.ndarray, np.ndarray]] = {}
        for d in fwl_dates:
            rp = pool_date_rows.get(d)
            if rp is None or len(rp) < 35:
                continue
            sub_c = merged.iloc[rp][avail_ctrls]
            rc = sub_c.rank(pct=True).to_numpy(dtype=np.float64) - 0.5
            rc = np.where(np.isfinite(rc), rc, 0.0)
            X = np.column_stack([np.ones(len(rp), dtype=np.float64), rc])
            ctrl_X_by_date[d] = (rp, X)

        feat_res: dict[str, Any] = {}
        for f in feature_cols:
            if f not in merged.columns:
                continue
            f_all = merged[f].to_numpy(dtype=np.float64)
            p_vals = f_all[pmask]
            cov = float(np.isfinite(p_vals).mean()) if len(p_vals) > 0 else 0.0
            entry: dict[str, Any] = {"coverage_is": round(cov, 4)}

            for lcol in ("fwd_open_5d", "fwd_open_10d"):
                y_all = merged[lcol].to_numpy(dtype=np.float64)
                ics: list[float] = []
                for _d, rp in pool_date_rows.items():
                    fv = f_all[rp]
                    yv = y_all[rp]
                    m = np.isfinite(fv) & np.isfinite(yv)
                    if int(m.sum()) < 25:
                        continue
                    fvm = fv[m]
                    if np.std(fvm) < 1e-12:
                        continue
                    rf = pd.Series(fvm).rank().to_numpy(dtype=np.float64)
                    ry = pd.Series(yv[m]).rank().to_numpy(dtype=np.float64)
                    if rf.std() > 1e-9 and ry.std() > 1e-9:
                        ics.append(float(np.corrcoef(rf, ry)[0, 1]))
                if len(ics) >= 20:
                    m_ic = float(np.mean(ics))
                    s_ic = float(np.std(ics, ddof=1))
                    icir = float(m_ic / s_ic * np.sqrt(252.0)) if s_ic > 1e-9 else float("nan")
                else:
                    m_ic, icir = float("nan"), float("nan")

                fwl_ics: list[float] = []
                for _d, (rp, X) in ctrl_X_by_date.items():
                    fv = f_all[rp]
                    yv = y_all[rp]
                    m = np.isfinite(fv) & np.isfinite(yv)
                    if int(m.sum()) < max(30, X.shape[1] + 8):
                        continue
                    fvm = fv[m]
                    if np.std(fvm) < 1e-12:
                        continue
                    rf = pd.Series(fvm).rank(pct=True).to_numpy(dtype=np.float64) - 0.5
                    ry = pd.Series(yv[m]).rank(pct=True).to_numpy(dtype=np.float64) - 0.5
                    Xm = X[m]
                    beta, *_ = np.linalg.lstsq(Xm, rf, rcond=None)
                    resid = rf - Xm @ beta
                    if resid.std() > 1e-9 and ry.std() > 1e-9:
                        fwl_ics.append(float(np.corrcoef(resid, ry)[0, 1]))
                if len(fwl_ics) >= 15:
                    fm_ic = float(np.mean(fwl_ics))
                    fs_ic = float(np.std(fwl_ics, ddof=1))
                    fwl_icir = float(fm_ic / fs_ic * np.sqrt(252.0 / 3.0)) if fs_ic > 1e-9 else float("nan")
                else:
                    fm_ic, fwl_icir = float("nan"), float("nan")

                entry[lcol] = {
                    "mean_ic": round(m_ic, 6) if np.isfinite(m_ic) else None,
                    "icir": round(icir, 4) if np.isfinite(icir) else None,
                    "fwl_resid_ic": round(fm_ic, 6) if np.isfinite(fm_ic) else None,
                    "fwl_resid_icir": round(fwl_icir, 4) if np.isfinite(fwl_icir) else None,
                    "n_days": int(len(ics)),
                }
            feat_res[f] = entry

        ranked = sorted(
            [
                (
                    f,
                    d.get("fwd_open_10d", {}).get("fwl_resid_icir") or 0.0,
                    d.get("fwd_open_10d", {}).get("fwl_resid_ic") or 0.0,
                    d.get("fwd_open_5d", {}).get("fwl_resid_icir") or 0.0,
                )
                for f, d in feat_res.items()
            ],
            key=lambda x: abs(x[1]),
            reverse=True,
        )
        pools_out[pname] = {
            "n_is_dates_active": int(len(pool_date_rows)),
            "n_fwl_sample_dates": int(len(ctrl_X_by_date)),
            "top_by_abs_fwl_icir_10d": [
                {"feature": f, "fwl_icir_10d": round(v10, 4), "fwl_ic_10d": round(ic10, 6), "fwl_icir_5d": round(v5, 4)}
                for f, v10, ic10, v5 in ranked[:10]
            ],
            "features": feat_res,
        }

    return {
        "is_window": [is_start, is_end],
        "zero_oos_peek": True,
        "fwl_control_cols": avail_ctrls,
        "pools": pools_out,
    }
