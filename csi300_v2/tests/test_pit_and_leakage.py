"""Independent PIT / anti-leakage / causality regression tests for CSI 300 V2.

Owner: pit-verifier. These tests re-derive ground truth from raw sources
(qlib bin files, csi300.txt membership, EastMoney yjbb announcements) and never
import the code under test for the dataset stage.

Run:
    KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 \
        .venv/bin/python -m pytest -q -s \
        csi300_v2/tests/test_pit_and_leakage.py

Stages whose artefacts do not exist yet are skipped (not failed).
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
CSI300_V2_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = CSI300_V2_DIR.parent
QLIB_DIR = Path(os.environ.get("QLIB_DATA_DIR", str(Path.home() / ".qlib/qlib_data/cn_data_csi300"))).expanduser()
PANEL_DIR = Path(os.environ.get("QLIB_PANEL_DIR", str(Path.home() / ".qlib/qlib_data/cn_data_full/small_cap_cache/panels"))).expanduser()
YJBB_DIR = Path(os.environ.get("QLIB_YJBB_DIR", str(Path.home() / ".qlib/qlib_data/cn_data_full/small_cap_cache/yjbb"))).expanduser()
CACHE = Path(os.environ.get("CSI300_V2_CACHE", str(Path.home() / ".qlib/csi300_v2_cache"))).expanduser()
DATASET = CACHE / "csi300_v2_dataset.parquet"
REGIME = CACHE / "benchmark_regime.parquet"
META = CACHE / "csi300_v2_meta.json"
PRED_GBDT = CACHE / "pred_gbdt_oof.parquet"
PRED_DEEP = CACHE / "pred_deep_oof.parquet"
GBDT_METRICS = CACHE / "gbdt_metrics.json"
DEEP_METRICS = CACHE / "deep_metrics.json"
OUT_DIR = REPO_ROOT / "outputs/csi300_v2"

LABEL_COLS = ["y_1d", "y_5d", "y_10d", "y_1d_open", "y_5d_open", "y_1d_neut", "y_5d_neut"]
# Columns that are allowed to carry T+1.. information (labels / execution flags)
NON_FEATURE_PREFIXES = ("y_", "is_limit_up_t1", "is_limit_down_t1", "is_suspended_t1", "fold")
NON_FEATURE_COLS = {
    "industry", "pit_notice_date", "pit_report_date",
    "raw_close", "raw_open", "adj_close", "open", "vwap", "amount_yuan",
    "instrument", "datetime",
}
PURE_FUNDAMENTAL_COLS = ["roe", "gross_margin", "ocf_to_np", "rev_yoy", "np_yoy", "np_qoq", "earnings_accel"]
SPOT_STOCKS = ["SH600519", "SH601318", "SH600036", "SZ000858", "SZ300750"]
MIN_PURGE_TD = 15


def need(*paths: Path):
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        pytest.skip(f"artefact not ready: {missing}")


# ----------------------------------------------------------------------------
# Raw ground-truth loaders (independent of code under test)
# ----------------------------------------------------------------------------
@lru_cache(maxsize=1)
def calendar() -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime((QLIB_DIR / "calendars/day.txt").read_text().split()))


@lru_cache(maxsize=4096)
def qlib_series(inst: str, field: str) -> pd.Series:
    """Read a qlib .day.bin directly -> Series on the full trading calendar."""
    cal = calendar()
    p = QLIB_DIR / "features" / inst.lower() / f"{field}.day.bin"
    if not p.exists():
        return pd.Series(np.nan, index=cal)
    a = np.fromfile(p, dtype="<f4")
    start = int(a[0])
    vals = a[1:].astype("float64")
    s = pd.Series(np.nan, index=cal)
    s.iloc[start : start + len(vals)] = vals
    return s


@lru_cache(maxsize=1)
def membership() -> pd.DataFrame:
    m = pd.read_csv(QLIB_DIR / "instruments/csi300.txt", sep="\t", header=None, names=["inst", "start", "end"])
    m["start"] = pd.to_datetime(m["start"])
    m["end"] = pd.to_datetime(m["end"])
    return m


@lru_cache(maxsize=1)
def announcements() -> pd.DataFrame:
    """Load filing announcement dates.

    Prefers EastMoney RPT_LICO_FN_CPD raw cache (`NOTICE_DATE`, original filing
    date) if present, and also provides a cross-check loader for local `yjbb`.
    """
    em_path = CACHE / "raw_sources" / "raw_em_pit_financials.parquet"
    if em_path.exists():
        em = pd.read_parquet(em_path)
        a = pd.DataFrame({
            "inst": em["code"],
            "period": pd.to_datetime(em["report_date"], errors="coerce"),
            "ann": pd.to_datetime(em["notice_date"], errors="coerce"),
            "update_date": pd.to_datetime(em["update_date"], errors="coerce"),
        }).dropna(subset=["inst", "ann"])
        return a
    rows = []
    for f in sorted(YJBB_DIR.glob("*.parquet")):
        d = pd.read_parquet(f)
        d = d[["股票代码", "最新公告日期", "净资产收益率", "销售毛利率", "营业总收入-同比增长", "净利润-同比增长"]].copy()
        d["period"] = pd.Timestamp(f.stem)
        rows.append(d)
    a = pd.concat(rows, ignore_index=True)
    code = a["股票代码"].astype(str).str.zfill(6)
    a["inst"] = np.where(code.str[0] == "6", "SH" + code, np.where(code.str[0].isin(["0", "3"]), "SZ" + code, None))
    a["ann"] = pd.to_datetime(a["最新公告日期"], errors="coerce")
    return a.dropna(subset=["inst", "ann"])


@lru_cache(maxsize=1)
def yjbb_announcements() -> pd.DataFrame:
    """Raw local EastMoney yjbb parquets (independent of build_dataset.py)."""
    rows = []
    for f in sorted(YJBB_DIR.glob("*.parquet")):
        d = pd.read_parquet(f)[["股票代码", "最新公告日期"]].copy()
        d["period"] = pd.Timestamp(f.stem)
        rows.append(d)
    a = pd.concat(rows, ignore_index=True)
    code = a["股票代码"].astype(str).str.zfill(6)
    a["inst"] = np.where(code.str[0] == "6", "SH" + code, np.where(code.str[0].isin(["0", "3"]), "SZ" + code, None))
    a["ann"] = pd.to_datetime(a["最新公告日期"], errors="coerce")
    return a.dropna(subset=["inst", "ann"])


@lru_cache(maxsize=1)
def dataset() -> pd.DataFrame:
    df = pd.read_parquet(DATASET)
    if not isinstance(df.index, pd.MultiIndex):
        df = df.set_index(["datetime", "instrument"])
    names = list(df.index.names)
    if names != ["datetime", "instrument"]:
        df.index = df.index.set_names(["datetime", "instrument"]) if set(names) == {None} else df.index
        if list(df.index.names) == ["instrument", "datetime"]:
            df = df.swaplevel().sort_index()
    df = df.sort_index()
    return df


@lru_cache(maxsize=1)
def meta() -> dict:
    return json.loads(META.read_text())


def feature_cols(df: pd.DataFrame) -> list[str]:
    m = meta() if META.exists() else {}
    schema = m.get("schema", {}) if isinstance(m.get("schema"), dict) else {}
    declared = schema.get("feature_cols") or m.get("feature_cols") or m.get("features")
    if isinstance(declared, list) and declared and all(isinstance(c, str) for c in declared):
        return [c for c in declared if c in df.columns]
    fg = schema.get("feature_groups") or m.get("feature_groups")
    if isinstance(fg, dict):
        cols = [c for v in fg.values() for c in (v if isinstance(v, list) else [])]
        if cols:
            return [c for c in cols if c in df.columns]
    return [
        c
        for c in df.columns
        if c not in NON_FEATURE_COLS
        and not c.startswith(NON_FEATURE_PREFIXES)
        and pd.api.types.is_numeric_dtype(df[c])
    ]


def daily_rank_ic(x: pd.Series, y: pd.Series) -> pd.Series:
    """Vectorized daily cross-sectional Spearman rank IC (fast)."""
    d = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
    if d.empty:
        return pd.Series(dtype=float)
    g = d.groupby(level="datetime")
    cnt = g["x"].transform("count")
    d = d[cnt > 20]
    if d.empty:
        return pd.Series(dtype=float)
    dt = d.index.get_level_values("datetime")
    rx = d.groupby(dt)["x"].rank()
    ry = d.groupby(dt)["y"].rank()
    dx = rx - rx.groupby(dt).transform("mean")
    dy = ry - ry.groupby(dt).transform("mean")
    num = (dx * dy).groupby(dt).sum()
    den = np.sqrt((dx * dx).groupby(dt).sum() * (dy * dy).groupby(dt).sum())
    return (num / den.replace(0, np.nan)).dropna()


# ============================================================================
# STAGE 1 — dataset
# ============================================================================
class TestDatasetStructure:
    def test_index_unique_and_range(self):
        need(DATASET)
        df = dataset()
        assert not df.index.duplicated().any(), "duplicate (datetime, instrument) rows"
        dts = df.index.get_level_values("datetime")
        assert dts.min() <= pd.Timestamp("2015-01-31"), dts.min()
        assert dts.max() >= pd.Timestamp("2026-11-20"), dts.max()
        assert set(dts.unique()) <= set(calendar()), "dates outside qlib trading calendar"

    def test_labels_not_in_feature_list(self):
        need(DATASET)
        df = dataset()
        feats = feature_cols(df)
        bad = [c for c in feats if c.startswith(NON_FEATURE_PREFIXES) or c in NON_FEATURE_COLS]
        assert not bad, f"label/execution columns declared as features: {bad}"


class TestMembership:
    def test_rows_inside_historical_membership(self):
        need(DATASET)
        df = dataset()
        idx = df.index.to_frame(index=False)
        m = membership()
        merged = idx.merge(m, left_on="instrument", right_on="inst", how="left")
        merged["ok"] = (merged["datetime"] >= merged["start"]) & (merged["datetime"] <= merged["end"])
        ok = merged.groupby(["datetime", "instrument"])["ok"].any()
        frac_bad = 1 - ok.mean()
        print(f"\n[membership] rows outside csi300.txt intervals: {frac_bad:.5%} ({(~ok).sum()} rows)")
        assert frac_bad == 0, ok[~ok].head(10)

    def test_daily_count_and_survivorship(self):
        need(DATASET)
        df = dataset()
        cnt = df.groupby(level="datetime").size()
        n_inst = df.index.get_level_values("instrument").nunique()
        print(f"\n[membership] daily count min/median/max={cnt.min()}/{cnt.median()}/{cnt.max()}, unique={n_inst}")
        assert 285 <= cnt.median() <= 305
        # 2015 crash had massive suspensions (Qlib adj_close=NaN); post-2019 should be >=270 at p01
        cnt_19 = cnt[cnt.index >= "2019-01-01"]
        assert cnt.quantile(0.01) >= 245 and cnt_19.quantile(0.01) >= 270, (cnt.quantile(0.01), cnt_19.quantile(0.01))
        assert n_inst >= 660, "too few historical instruments -> survivorship bias?"
        # delisted / removed names must be present (survivorship check)
        m = membership()
        last_end = m.groupby("inst")["end"].max()
        exited = last_end[last_end < pd.Timestamp("2022-01-01")].index
        present = set(df.index.get_level_values("instrument"))
        frac = np.mean([i in present for i in exited])
        print(f"[membership] names that left CSI300 before 2022 present in dataset: {frac:.1%} of {len(exited)}")
        assert frac >= 0.95

    def test_membership_coverage(self):
        need(DATASET)
        df = dataset()
        cal = calendar()
        dmin, dmax = df.index.get_level_values("datetime").min(), df.index.get_level_values("datetime").max()
        pairs = []
        for r in membership().itertuples():
            ds = cal[(cal >= max(r.start, dmin)) & (cal <= min(r.end, dmax))]
            pairs.append(pd.DataFrame({"datetime": ds, "instrument": r.inst}))
        exp = pd.MultiIndex.from_frame(pd.concat(pairs).drop_duplicates())
        cov = exp.isin(df.index).mean()
        # Check non-suspended member-days (where qlib close is non-NaN) are 100% covered
        missing = exp.difference(df.index)
        miss_has_close = 0
        for inst, grp in missing.to_frame(index=False).groupby("instrument"):
            c = qlib_series(inst, "close")
            miss_has_close += int(c.reindex(grp["datetime"]).notna().sum())
        print(f"\n[membership] expected member-days covered={cov:.3%}, missing rows with non-NaN qlib close={miss_has_close}/{len(missing)}")
        assert cov >= 0.97
        assert miss_has_close == 0, f"{miss_has_close} active non-suspended member-days dropped!"


class TestLabels:
    def _sample(self):
        df = dataset()
        insts = sorted(df.index.get_level_values("instrument").unique())
        rng = np.random.default_rng(0)
        return df, list(rng.choice(insts, size=min(60, len(insts)), replace=False)) + SPOT_STOCKS

    @pytest.mark.parametrize(
        "col,field,a,b",
        [("y_1d", "close", 1, 2), ("y_5d", "close", 1, 6), ("y_10d", "close", 1, 11),
         ("y_1d_open", "open", 1, 2), ("y_5d_open", "open", 1, 6)],
    )
    def test_label_matches_independent_recompute(self, col, field, a, b):
        need(DATASET)
        df, insts = self._sample()
        if col not in df.columns:
            pytest.skip(f"{col} missing")
        errs, n = [], 0
        for inst in insts:
            if inst not in df.index.get_level_values("instrument"):
                continue
            px = qlib_series(inst, field)
            truth = px.shift(-b) / px.shift(-a) - 1
            got = df.xs(inst, level="instrument")[col]
            j = pd.concat([got.rename("got"), truth.reindex(got.index).rename("truth")], axis=1).dropna()
            n += len(j)
            errs.append((j["got"] - j["truth"]).abs())
        e = pd.concat(errs)
        bad = (e > 1e-4).mean()
        print(f"\n[label] {col}: n={n}, frac |err|>1e-4 = {bad:.4%}, max err={e.max():.3g}")
        assert bad < 0.005, f"{col} does not equal {field}(T+{b})/{field}(T+{a})-1 on qlib calendar"

    def test_raw_columns_are_same_day(self):
        """adj_close/open/vwap at T must be T-day values, not shifted."""
        need(DATASET)
        df, insts = self._sample()
        for col, field in [("adj_close", "close"), ("open", "open"), ("vwap", "vwap")]:
            if col not in df.columns:
                continue
            cors = []
            for inst in insts[:30]:
                if inst not in df.index.get_level_values("instrument"):
                    continue
                g = df.xs(inst, level="instrument")[col]
                t = qlib_series(inst, field).reindex(g.index)
                # compare daily log changes (scale-free, robust to raw vs adj)
                c = np.log(g).diff().corr(np.log(t).diff())
                if np.isfinite(c):
                    cors.append(c)
            print(f"\n[raw] {col}: median corr of daily log-changes vs qlib T-day {field} = {np.median(cors):.4f}")
            assert np.median(cors) > 0.99, f"{col} is not the T-day {field}"

    def test_limit_flags_are_t_plus_1(self):
        need(DATASET)
        df = dataset()
        for col, panel in [("is_limit_up_t1", "limit_up"), ("is_limit_down_t1", "limit_down")]:
            if col not in df.columns:
                continue
            p = pd.read_parquet(PANEL_DIR / f"{panel}.parquet").astype(float)
            cal = calendar()
            p = p.reindex(cal[(cal >= p.index.min()) & (cal <= p.index.max())])
            t1 = p.shift(-1).stack().rename("t1")
            t0 = p.stack().rename("t0")
            j = pd.concat([df[col].astype(float), t1, t0], axis=1, join="inner").dropna()
            a1 = (j[col] == j["t1"]).mean()
            a0 = (j[col] == j["t0"]).mean()
            pos = j[j[col] == 1]
            print(f"\n[limit] {col}: agree with panel(T+1)={a1:.4%}, with panel(T)={a0:.4%}, positives={len(pos)}")
            assert a1 >= 0.995 and (len(pos) == 0 or (pos["t1"] == 1).mean() > 0.95)


class TestPIT:
    def _fund_cols(self):
        df = dataset()
        return [c for c in PURE_FUNDAMENTAL_COLS if c in df.columns]

    def test_days_since_ann_strictly_positive(self):
        need(DATASET)
        df = dataset()
        if "days_since_ann" not in df.columns:
            pytest.skip("no days_since_ann")
        v = df["days_since_ann"].dropna()
        print(f"\n[PIT] days_since_ann min={v.min()}, frac==0: {(v <= 0).mean():.5%}")
        assert (v >= 1).all(), "same-day (or future) announcement used"

    def test_ann_date_strictly_before_trade_date(self):
        need(DATASET)
        df = dataset()
        col = next((c for c in ("pit_notice_date", "ann_date", "fin_ann_date", "pit_ann_date") if c in df.columns), None)
        if col is None:
            pytest.skip("no per-row ann_date column")
        a = pd.to_datetime(df[col])
        d = df.index.get_level_values("datetime")
        m = a.notna()
        bad = (a[m].values >= d[m.values].values)
        print(f"\n[PIT] {col}: rows with ann_date >= trade_date: {bad.mean():.6%} of {m.sum()}")
        assert bad.sum() == 0
        # each ann_date must be a real public date for that stock
        ann = announcements()
        real = pd.MultiIndex.from_frame(ann[["inst", "ann"]].drop_duplicates())
        got = pd.MultiIndex.from_arrays([df.index.get_level_values("instrument")[m.values], a[m].values])
        frac_real = got.isin(real).mean()
        print(f"[PIT] {col}: fraction matching raw filing NOTICE_DATE: {frac_real:.3%}")
        assert frac_real >= 0.99
        # Independent cross-check vs local yjbb (2021-2025): P's NOTICE_DATE should match
        # a real yjbb 最新公告日期 for that stock (because yjbb's P-1y 最新公告日期 == P's NOTICE_DATE)
        if YJBB_DIR.exists():
            yj = yjbb_announcements()
            yj_pairs = pd.MultiIndex.from_frame(yj[["inst", "ann"]].drop_duplicates())
            m_21_25 = m & (a >= "2021-01-01") & (a <= "2025-12-31")
            got_21_25 = pd.MultiIndex.from_arrays([df.index.get_level_values("instrument")[m_21_25.values], a[m_21_25].values])
            frac_yj = got_21_25.isin(yj_pairs).mean()
            print(f"[PIT] {col}: 2021-2025 fraction independently confirmed in local yjbb: {frac_yj:.3%}")
            assert frac_yj >= 0.90, f"EM NOTICE_DATE diverges from local yjbb ({frac_yj:.3%})"

    def test_fundamental_change_points_strictly_after_announcement(self):
        """Every change of a pure fundamental feature on trade date d must be
        explained by an announcement A with prev_td(d) <= A < d (strict gating).
        A change on d == A with no such A is a same-day leak."""
        need(DATASET)
        df = dataset()
        cols = self._fund_cols()
        if not cols:
            pytest.skip("no pure fundamental columns")
        cal = calendar()
        prev_td = pd.Series(cal[:-1], index=cal[1:])
        ann = announcements()
        ann_by = {k: set(v) for k, v in ann.groupby("inst")["ann"]}
        report = {}
        for col in cols:
            s = df[col].unstack("instrument")
            s = s.reindex(cal[(cal >= s.index.min()) & (cal <= s.index.max())])
            prev = s.shift(1)
            chg = (s.notna() & prev.notna() & ((s - prev).abs() > 1e-9 * (1 + prev.abs())))
            st = chg.stack()
            pts = st[st].index  # (datetime, instrument)
            n = expl = leak = 0
            for d, inst in pts:
                if d not in prev_td.index:
                    continue
                A = ann_by.get(inst, set())
                p = prev_td[d]
                n += 1
                ok = any(p <= a < d for a in A)
                expl += ok
                if not ok and d in A:
                    leak += 1
            report[col] = (n, expl / max(n, 1), leak / max(n, 1))
        print("\n[PIT] change points: col -> (n, explained_by_strict_ann, same_day_leak_frac)")
        for k, v in report.items():
            print(f"   {k:16s} n={v[0]:7d} explained={v[1]:.3%} same_day_leak={v[2]:.4%}")
        for k, (n, e, l) in report.items():
            assert l <= 0.001, f"{k}: {l:.3%} of changes happen ON announcement day (<= gating leak)"
            assert n == 0 or e >= 0.80, f"{k}: only {e:.1%} of changes explained by prior announcements"

    def test_spot_check_five_stocks(self):
        need(DATASET)
        df = dataset()
        cols = self._fund_cols()
        if not cols:
            pytest.skip("no pure fundamental columns")
        col = "roe" if "roe" in cols else cols[0]
        cal = calendar()
        ann = announcements()
        lines, failures = [], []
        for inst in SPOT_STOCKS:
            if inst not in df.index.get_level_values("instrument"):
                continue
            s = df.xs(inst, level="instrument")[col].reindex(cal)
            # every distinct public date for this stock (covers both strict 最新公告日期
            # gating and the 'P-1y 最新公告日期' first-release proxy)
            a_inst = ann[(ann.inst == inst) & (ann.ann >= "2021-01-01")].drop_duplicates("ann").sort_values("ann")
            for r in a_inst.itertuples():
                A = r.ann
                before = cal[cal < A]
                after = cal[cal > A]
                if len(before) == 0 or len(after) < 2:
                    continue
                p, n1 = before[-1], after[0]
                on = A if A in cal else None
                vp, vn = s.get(p), s.get(n1)
                von = s.get(on) if on is not None else np.nan
                if pd.isna(vp) or pd.isna(vn):
                    continue
                lines.append(f"   {inst} period={r.period.date()} ann={A.date()} {col}: prev_td={vp:.4g} "
                             f"on_ann={von if pd.isna(von) else round(von, 4)} next_td={vn:.4g}")
                if on is not None and not pd.isna(von) and abs(von - vp) > 1e-9 and abs(von - vn) < 1e-9 and abs(vn - vp) > 1e-9:
                    failures.append(lines[-1])
        print("\n[PIT] spot check (value must not move on announcement day itself):")
        print("\n".join(lines[:40]))
        assert lines, "no spot-check rows evaluated"
        assert not failures, f"value updated ON announcement day: {failures[:5]}"


class TestFeatureLeakage:
    def test_no_feature_predicts_future_implausibly(self):
        need(DATASET)
        df = dataset()
        feats = feature_cols(df)
        dts = df.index.get_level_values("datetime").unique()
        sample_dates = dts[(dts >= "2019-01-01")][::5]
        sub = df.loc[df.index.get_level_values("datetime").isin(sample_dates)]
        # T->T+1 close return (realised at T+1 close; a feature must not know it)
        rows = []
        for inst, g in sub.groupby(level="instrument"):
            c = qlib_series(inst, "close")
            r_next = (c.shift(-1) / c - 1).reindex(g.index.get_level_values("datetime"))
            r_today = (c / c.shift(1) - 1).reindex(g.index.get_level_values("datetime"))
            rows.append(pd.DataFrame({"r_next": r_next.values, "r_today": r_today.values}, index=g.index))
        aux = pd.concat(rows).reindex(sub.index)
        res = []
        for f in feats:
            x = sub[f].astype(float)
            if x.notna().mean() < 0.2:
                continue
            ic_next = daily_rank_ic(x, aux["r_next"]).mean()
            ic_y5 = daily_rank_ic(x, sub["y_5d"]).mean() if "y_5d" in sub else np.nan
            ic_today = daily_rank_ic(x, aux["r_today"]).mean()
            res.append((f, ic_today, ic_next, ic_y5))
        r = pd.DataFrame(res, columns=["feature", "ic_T", "ic_T_T1", "ic_y5d"]).set_index("feature")
        print("\n[leak] top |IC| vs future returns:")
        print(r.reindex(r[["ic_T_T1", "ic_y5d"]].abs().max(axis=1).sort_values(ascending=False).index).head(12).round(4))
        # legit CSI300 daily features rarely exceed |0.08| mean rank IC; a 3-day close
        # leak on a momentum feature measured ~0.175 in mutation testing.
        bad = r[(r["ic_T_T1"].abs() > 0.10) | (r["ic_y5d"].abs() > 0.12)]
        assert bad.empty, f"features with implausible future IC (leak?): {bad.round(3).to_dict('index')}"

    def test_no_feature_is_a_label_copy(self):
        need(DATASET)
        df = dataset()
        feats = feature_cols(df)
        labs = [c for c in LABEL_COLS if c in df.columns]
        sub = df[feats + labs].sample(n=min(80_000, len(df)), random_state=0)
        # Rank once, then Pearson corr on ranks = Spearman (50x faster than nested loop)
        ranked = sub.astype(float).rank()
        corr_mat = ranked.corr().loc[feats, labs]
        max_abs = float(corr_mat.abs().max().max())
        print(f"\n[leak] max |spearman(feature, label)| across {len(feats)}x{len(labs)} pairs = {max_abs:.4f}")
        bad = [
            (f, lab, round(float(corr_mat.loc[f, lab]), 3))
            for f in feats for lab in labs
            if np.isfinite(corr_mat.loc[f, lab]) and abs(corr_mat.loc[f, lab]) > 0.5
        ]
        assert not bad, f"feature ~ label copies: {bad}"


class TestNeutralization:
    def test_y5d_neut_is_same_day_cross_sectional(self):
        need(DATASET)
        df = dataset()
        if "y_5d_neut" not in df.columns:
            pytest.skip("no y_5d_neut")
        assert {"industry", "log_circ_mv", "y_5d"} <= set(df.columns)
        dts = df.index.get_level_values("datetime").unique()
        dts = dts[dts >= "2019-06-01"][::40]
        corr_resid, max_err, size_corr, ind_r2 = [], [], [], []
        for d in dts:
            g = df.xs(d, level="datetime")[["y_5d", "y_5d_neut", "industry", "log_circ_mv"]].dropna(subset=["y_5d", "y_5d_neut"])
            if len(g) < 100:
                continue
            ind = g["industry"].astype(str)
            vc = ind.value_counts()
            ind_pooled = ind.where(ind.isin(vc[vc >= 3].index), "__OTHER__")
            sz = g["log_circ_mv"].fillna(g["log_circ_mv"].median())
            X = pd.get_dummies(ind_pooled, dtype=float)
            X["size"] = (sz - sz.mean()) / (sz.std() + 1e-12)
            beta, *_ = np.linalg.lstsq(X.values, g["y_5d"].values, rcond=None)
            resid = g["y_5d"].values - X.values @ beta
            corr_resid.append(pd.Series(resid).corr(pd.Series(g["y_5d_neut"].values), method="spearman"))
            max_err.append(float(np.max(np.abs(resid - g["y_5d_neut"].values))))
            size_corr.append(abs(g["y_5d_neut"].corr(sz, method="pearson")))
            # fraction of y_5d_neut variance explained by same-day pooled industry dummies
            gm = g["y_5d_neut"].groupby(ind_pooled).transform("mean")
            ind_r2.append(gm.var() / g["y_5d_neut"].var())
        print(f"\n[neut] dates={len(corr_resid)} median spearman(own OLS resid, y_5d_neut)={np.median(corr_resid):.6f}, "
              f"max|err|={np.max(max_err):.2e}, median |r(size)|={np.median(size_corr):.6f}, median pooled-ind R2={np.median(ind_r2):.6f}")
        assert np.median(corr_resid) > 0.999
        assert np.max(max_err) < 1e-3, f"y_5d_neut differs from same-day OLS resid by {np.max(max_err)}"
        assert np.median(size_corr) < 0.01
        assert np.median(ind_r2) < 0.01

    def test_neut_nan_where_raw_label_nan(self):
        need(DATASET)
        df = dataset()
        for raw, neu in [("y_5d", "y_5d_neut"), ("y_1d", "y_1d_neut")]:
            if neu in df.columns:
                assert not (df[raw].isna() & df[neu].notna()).any(), f"{neu} defined where {raw} is NaN"


class TestRegime:
    def test_regime_causal(self):
        need(REGIME)
        r = pd.read_parquet(REGIME)
        if not isinstance(r.index, pd.DatetimeIndex):
            r = r.set_index("datetime")
        c = qlib_series("SH000300", "close")
        exp = {
            "close": c, "ret": c.pct_change(), "ma20": c.rolling(20).mean(), "ma60": c.rolling(60).mean(),
            "ma120": c.rolling(120).mean(), "ma200": c.rolling(200).mean(),
            "vol20": c.pct_change().rolling(20).std(), "vol60": c.pct_change().rolling(60).std(),
        }
        checked = 0
        for k, s in exp.items():
            cands = [col for col in r.columns if col.lower() in (
                k, f"csi300_{k}", f"bench_{k}", f"{k}_d",
                f"ret_1d" if k == "ret" else k,
                f"vol_{k[3:]}d" if k.startswith("vol") else k,
                f"rv{k[3:]}" if k.startswith("vol") else k,
            )]
            for col in cands:
                j = pd.concat([r[col], s.reindex(r.index)], axis=1).dropna()
                if k.startswith("vol"):
                    # allow annualisation; require perfect correlation at lag 0, worse at lag -1
                    c0 = j.iloc[:, 0].corr(j.iloc[:, 1])
                    c_fut = j.iloc[:, 0].corr(s.shift(-1).reindex(j.index))
                    assert c0 > 0.999 and c0 > c_fut, f"{col} not trailing {k} at T (c0={c0:.5f}, c_fut={c_fut:.5f})"
                else:
                    abs_err = (j.iloc[:, 0] - j.iloc[:, 1]).abs()
                    tol = 1e-5 + 1e-4 * j.iloc[:, 1].abs()
                    assert (abs_err <= tol).mean() > 0.995, f"{col} != trailing {k} computed through T"
                checked += 1
        print(f"\n[regime] verified {checked} columns against trailing recompute: {list(r.columns)}")
        assert checked >= 6, f"could not map regime columns: {list(r.columns)}"


class TestMeta:
    def test_meta_pit_selfcheck(self):
        need(META)
        m = meta()
        s = json.dumps(m, ensure_ascii=False)
        print(f"\n[meta] keys={list(m.keys())}")
        assert any(k in s for k in ("pit", "PIT")), "meta lacks PIT self-check"


# ============================================================================
# STAGE 2 — model OOS predictions
# ============================================================================
def _load_pred(path: Path) -> pd.DataFrame:
    p = pd.read_parquet(path)
    if not isinstance(p.index, pd.MultiIndex):
        p = p.set_index(["datetime", "instrument"])
    if list(p.index.names) == ["instrument", "datetime"]:
        p = p.swaplevel()
    return p.sort_index()


def _folds(metrics_path: Path) -> list[dict]:
    m = json.loads(metrics_path.read_text())
    f = m.get("folds")
    if isinstance(f, dict):
        f = [dict(name=k, **v) for k, v in f.items()]
    return f or []


@pytest.mark.parametrize("pred_path,metrics_path", [(PRED_GBDT, GBDT_METRICS), (PRED_DEEP, DEEP_METRICS)])
class TestModelStage:
    def test_purge_gap(self, pred_path, metrics_path):
        need(metrics_path)
        folds = _folds(metrics_path)
        assert len(folds) == 14, f"expected 14 folds, got {len(folds)}"
        cal = calendar()

        def gap(a, b):  # trading days strictly between a and b
            return int(((cal > pd.Timestamp(a)) & (cal < pd.Timestamp(b))).sum())

        rows = []
        for f in folds:
            g1 = gap(f["train_end"], f["valid_start"])
            g2 = gap(f["valid_end"], f["test_start"])
            rows.append((f.get("name"), g1, g2))
            assert pd.Timestamp(f["train_end"]) < pd.Timestamp(f["valid_start"]) <= pd.Timestamp(f["valid_end"]) < pd.Timestamp(f["test_start"]) <= pd.Timestamp(f["test_end"])
        print(f"\n[purge] {metrics_path.name}: (fold, train->valid td, valid->test td) {rows}")
        assert all(g1 >= MIN_PURGE_TD and g2 >= MIN_PURGE_TD for _, g1, g2 in rows)
        tests = sorted((pd.Timestamp(f["test_start"]), pd.Timestamp(f["test_end"])) for f in folds)
        for (_s0, e0), (s1, _) in zip(tests, tests[1:]):
            assert e0 < s1, "overlapping test windows"

    def test_oos_coverage_and_alignment(self, pred_path, metrics_path):
        need(pred_path, metrics_path, DATASET)
        p = _load_pred(pred_path)
        assert not p.index.duplicated().any()
        folds = _folds(metrics_path)
        df = dataset()
        dts = p.index.get_level_values("datetime")
        in_test = np.zeros(len(p), bool)
        for f in folds:
            in_test |= (dts >= pd.Timestamp(f["test_start"])) & (dts <= pd.Timestamp(f["test_end"]))
        assert in_test.all(), f"{(~in_test).sum()} predictions outside any test window"
        assert p.index.isin(df.index).all(), "predictions for (date, inst) not in dataset universe"
        lo, hi = dts.min(), dts.max()
        uni = df.loc[(df.index.get_level_values("datetime") >= lo) & (df.index.get_level_values("datetime") <= hi)].index
        cov = uni.isin(p.index).mean()
        print(f"\n[oos] {pred_path.name}: {lo.date()}..{hi.date()} rows={len(p)} coverage of universe={cov:.3%} cols={list(p.columns)}")
        assert lo <= pd.Timestamp("2020-01-10") and hi >= pd.Timestamp("2026-11-20")
        assert cov >= 0.98

    def test_no_lookahead_spike(self, pred_path, metrics_path):
        need(pred_path, DATASET)
        p = _load_pred(pred_path)
        df = dataset()
        rows = []
        for inst in p.index.get_level_values("instrument").unique():
            c = qlib_series(inst, "close")
            rows.append(pd.DataFrame({"r_next": (c.shift(-1) / c - 1), "r_today": c / c.shift(1) - 1}).assign(instrument=inst))
        aux = pd.concat(rows).rename_axis("datetime").set_index("instrument", append=True).reindex(p.index)
        y = df["y_1d"].reindex(p.index)
        y5 = df["y_5d"].reindex(p.index)
        out = {}
        for col in [c for c in p.columns if pd.api.types.is_numeric_dtype(p[c])]:
            ic_y1 = daily_rank_ic(p[col], y)
            ic_y5 = daily_rank_ic(p[col], y5)
            ic_next = daily_rank_ic(p[col], aux["r_next"]).mean()
            ic_today = daily_rank_ic(p[col], aux["r_today"]).mean()
            yr = ic_y5.groupby(ic_y5.index.year).mean()
            is_ic, oos_ic = ic_y5[ic_y5.index.year <= 2022].mean(), ic_y5[ic_y5.index.year >= 2023].mean()
            out[col] = dict(ic_y1=ic_y1.mean(), ic_y5=ic_y5.mean(), ic_T_T1=ic_next, ic_T=ic_today, IS=is_ic, OOS=oos_ic,
                            yearly=yr.round(4).to_dict())
            print(f"\n[lookahead] {pred_path.name}:{col} {json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[col].items()}, default=str)}")
            assert abs(ic_next) < 0.12, f"{col}: IC vs T->T+1 return {ic_next:.3f} (uses T+1 close?)"
            assert yr.abs().max() < 0.15, f"{col}: implausible yearly rank IC {yr.abs().max():.3f}"
            assert abs(ic_y5.mean()) < 0.12


# ============================================================================
# STAGE 2 — additional code-level fold-scaling invariance tests
# ============================================================================
class TestFoldScalingInvariance:
    def test_deep_fold_scaler_ignores_valid_and_test_rows(self):
        import importlib.util, sys
        p = CSI300_V2_DIR / "train_deep_colab.py"
        need(p)
        spec = importlib.util.spec_from_file_location("train_deep_colab", p)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["train_deep_colab"] = mod
        spec.loader.exec_module(mod)
        rng = np.random.default_rng(7)
        x = rng.normal(size=(200, 10)).astype(np.float32)
        tr_mask = np.zeros(200, dtype=bool)
        tr_mask[:120] = True
        x_corr = x.copy()
        x_corr[120:] = 1e6  # corrupt valid/test wildly
        out1, _ = mod._fit_transform_fold_features(x, tr_mask)
        out2, _ = mod._fit_transform_fold_features(x_corr, tr_mask)
        assert np.allclose(out1[:120], out2[:120], atol=0.0), "train scaling leaked valid/test stats!"
        m = rng.normal(size=(100, 5)).astype(np.float32)
        m_corr = m.copy()
        m_corr[60:] = -1e5
        mt = np.arange(100) < 60
        mo1 = mod._fit_transform_fold_market(m, mt)
        mo2 = mod._fit_transform_fold_market(m_corr, mt)
        assert np.allclose(mo1[:60], mo2[:60], atol=0.0), "market scaler leaked valid/test stats!"


# ============================================================================
# STAGE 3 — backtest execution causality, blocking & OOS audit
# ============================================================================
def _load_bt_module():
    import importlib.util, sys
    p = CSI300_V2_DIR / "backtest_dual_track.py"
    need(p)
    if "backtest_dual_track" in sys.modules:
        return sys.modules["backtest_dual_track"]
    spec = importlib.util.spec_from_file_location("backtest_dual_track", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["backtest_dual_track"] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_synth_market(bt, T: int = 30, N: int = 6):
    dates = pd.bdate_range("2023-01-02", periods=T)
    rng = np.random.default_rng(123)
    rets = rng.normal(0.001, 0.015, size=(T, N))
    close_px = 10.0 * np.cumprod(1.0 + rets, axis=0)
    open_px = close_px * (1.0 + rng.normal(0.0, 0.003, size=(T, N)))
    prev_close = np.vstack([np.full((1, N), 10.0), close_px[:-1]])
    bench_close = np.mean(close_px, axis=1) * 400.0
    bench_ret = np.concatenate([[0.0], bench_close[1:] / bench_close[:-1] - 1.0])
    br = pd.DataFrame({
        "bench_close": bench_close, "bench_ret": bench_ret,
        "ma20": pd.Series(bench_close).rolling(5, min_periods=1).mean().values,
        "ma60": pd.Series(bench_close).rolling(10, min_periods=1).mean().values,
        "ma120": pd.Series(bench_close).rolling(15, min_periods=1).mean().values,
        "ma200": pd.Series(bench_close).rolling(20, min_periods=1).mean().values,
        "vol20": pd.Series(bench_ret).rolling(5, min_periods=2).std().fillna(0.01).values * np.sqrt(252.0),
        "vol60": pd.Series(bench_ret).rolling(10, min_periods=2).std().fillna(0.01).values * np.sqrt(252.0),
        "breadth_ma60": np.full(T, 0.6),
    }, index=dates)
    insts = [f"SH60000{i}" for i in range(N)]
    return bt.MarketData(
        dates=dates,
        date_to_idx={d: i for i, d in enumerate(dates)},
        instruments=insts,
        inst_to_idx={c: i for i, c in enumerate(insts)},
        open_px=open_px,
        close_px=close_px,
        raw_px=close_px.copy(),
        volume=np.full((T, N), 1e6),
        prev_close=prev_close,
        limit_thresh=np.full((T, N), 0.095),
        in_universe=np.ones((T, N), dtype=bool),
        industry_id=np.tile(np.arange(N, dtype=np.int32) % 3, (T, 1)),
        industry_names=["I0", "I1", "I2"],
        circ_mv=np.full((T, N), 1e10),
        bench_close=bench_close,
        bench_ret=bench_ret,
        bench_regime=br,
    )


class TestBacktestStage:
    def test_execution_signal_and_regime_causality(self):
        """Mutating signal_mat[t_cut:] or regime_exposure[t_cut:] must have ZERO
        effect on NAV or exposure through dates[t_cut] (inclusive)."""
        bt = _load_bt_module()
        mkt = _make_synth_market(bt, T=30, N=6)
        rng = np.random.default_rng(42)
        sig = rng.normal(size=(30, 6))
        reg = np.ones(30, dtype=np.float64)
        t_cut = 15
        sig_mut = sig.copy()
        sig_mut[t_cut:] = -sig_mut[t_cut:] * 100.0
        reg_mut = reg.copy()
        reg_mut[t_cut:] = 0.0

        cfg = bt.ExecutionConfig(
            start_date=str(mkt.dates[0].date()),
            end_date=str(mkt.dates[-1].date()),
            slippage_bps=5.0,
        )
        for ctor in (
            bt.TopKConfig(topk=3, n_drop=1, hold_thresh=2),
            bt.CVXPYConfig(max_weight=0.40, ind_active_cap=0.20, lam=0.5, gamma=2.0),
        ):
            r0 = bt.run_simulation("base", mkt, sig, ctor, cfg, regime_exposure=reg)
            r_sig = bt.run_simulation("sig_mut", mkt, sig_mut, ctor, cfg, regime_exposure=reg)
            r_reg = bt.run_simulation("reg_mut", mkt, sig, ctor, cfg, regime_exposure=reg_mut)
            cut_dt = mkt.dates[t_cut]
            # Through cut_dt inclusive, decisions could only read index <= t_cut - 1!
            assert np.allclose(r0.daily.loc[:cut_dt, "nav"], r_sig.daily.loc[:cut_dt, "nav"], atol=0.0), f"{type(ctor).__name__}: future signal leaked!"
            assert np.allclose(r0.daily.loc[:cut_dt, "nav"], r_reg.daily.loc[:cut_dt, "nav"], atol=0.0), f"{type(ctor).__name__}: future regime leaked!"
            assert np.allclose(r0.daily.loc[:cut_dt, "exposure"], r_reg.daily.loc[:cut_dt, "exposure"], atol=0.0)
            # After cut_dt, regime=0.0 must actually reduce exposure on t_cut + 1!
            assert r_reg.daily.loc[mkt.dates[t_cut + 1], "exposure"] < 0.01

    def test_limit_up_limit_down_and_suspended_blocking(self):
        """Limit-up blocks buy; limit-down blocks sell; suspended blocks both."""
        bt = _load_bt_module()
        mkt = _make_synth_market(bt, T=6, N=3)
        # Flat 10.0 prices except engineered limit events
        mkt.close_px[:] = 10.0
        mkt.open_px[:] = 10.0
        mkt.raw_px[:] = 10.0
        mkt.prev_close[:] = 10.0
        # Day 1: Stock 0 hits limit-up (+10%), Stock 1 is suspended (volume=0), Stock 2 normal
        mkt.close_px[1, 0] = 11.0
        mkt.prev_close[2, 0] = 11.0
        mkt.volume[1, 1] = 0.0
        # Day 2: Stock 2 hits limit-down (-10%) while regime turns 0.0 after Day 1 close!
        mkt.close_px[2, 2] = 9.0
        mkt.prev_close[3, 2] = 9.0
        mkt.close_px[3, 2] = 9.0

        sig = np.zeros((6, 3))
        sig[:, 0] = 3.0  # highest score, but limit-up on Day 1
        sig[:, 1] = 2.0  # second highest, but suspended on Day 1
        sig[:, 2] = 1.0  # only tradable stock on Day 1

        reg = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # Day 1 trades with reg[0]=1.0; Day 2 trades with reg[1]=0.0
        cfg = bt.ExecutionConfig(
            start_date=str(mkt.dates[0].date()),
            end_date=str(mkt.dates[-1].date()),
            risk_degree=1.0,
        )
        res = bt.run_simulation("lim", mkt, sig, bt.TopKConfig(topk=1, n_drop=1, hold_thresh=1), cfg, regime_exposure=reg)
        # Day 1: topk=1 wants Stock 0 -> blocked by limit-up! So 0 positions held on Day 1!
        assert res.daily.iloc[1]["n_pos"] == 0, "bought limit-up stock!"

        # Now test topk=3 on Day 1: Stock 0 blocked (limit-up), Stock 1 blocked (suspended), ONLY Stock 2 bought!
        res3 = bt.run_simulation("lim3", mkt, sig, bt.TopKConfig(topk=3, n_drop=1, hold_thresh=1), cfg, regime_exposure=reg)
        assert res3.daily.iloc[1]["n_pos"] == 1, f"expected only 1 tradable stock bought on Day 1, got {res3.daily.iloc[1]['n_pos']}"
        # Day 2: regime[1]=0.0 wants full liquidation, but Stock 2 is limit-down -> CANNOT sell on Day 2!
        assert res3.daily.iloc[2]["n_pos"] == 1, "sold a limit-down stock!"
        # Day 3: Stock 2 is no longer limit-down -> MUST liquidate on Day 3!
        assert res3.daily.iloc[3]["n_pos"] == 0, "failed to liquidate after limit-down cleared!"

    def test_summary_audit_and_stress_tests(self):
        need(OUT_DIR / "summary.json", OUT_DIR / "comparison_report.md")
        data = json.loads((OUT_DIR / "summary.json").read_text())
        md = (OUT_DIR / "comparison_report.md").read_text().lower()

        # 1. Verify zero OOS tuning claims & IS cutoff date
        ca = data["causality_and_anti_leakage"]
        assert ca["t_plus_1_holding_enforced"] is True
        assert ca["limit_up_blocks_buy"] is True
        assert ca["limit_down_blocks_sell"] is True
        assert ca["is_window_for_all_selection"][1] <= "2022-12-31"
        ens = data["ensemble_audit"]
        assert ens["tuned_on_oos"] is False
        assert ens["icir_frozen_last_ic_date"] <= "2022-12-20", ens["icir_frozen_last_ic_date"]
        if "hybrid_50_50_audit" in ens:
            assert ens["hybrid_50_50_audit"]["tuned_on_oos"] is False
        for rname, rmeta in data["regime_overlays"].items():
            assert rmeta.get("tuned_on_oos") is False, f"regime {rname} tuned on OOS!"

        # 2. Verify BOTH cash_yield=0% and cash_yield=2% reported for Track B
        strats = data["strategies"]
        assert any(k.endswith("_cy0") for k in strats), "Track B cash_yield=0% missing"
        assert any(k.endswith("_cy2") for k in strats), "Track B cash_yield=2% missing"

        # 3. Verify all mandatory stress tests actually ran and monotonic cost impact
        st = data["stress_tests"]
        req_scenarios = [
            "close_0bp", "close_5bp", "close_10bp_2x",
            "open_0bp", "open_5bp", "open_10bp_2x",
            "lot_50w_close_5bp", "lot_100w_close_5bp",
        ]
        assert len(st) >= 2, "expected stress tests for both Track A and Track B"
        for cid, entry in st.items():
            sc = entry["scenarios"]
            for req in req_scenarios:
                assert req in sc, f"{cid} missing stress scenario {req}"
                w23 = sc[req]["windows"]["2023-2026"]
                assert np.isfinite(w23["tot_ret"]) and np.isfinite(w23["sharpe"])
            # 2x slippage must not beat 0bp slippage on identical execution price
            r0 = sc["close_0bp"]["windows"]["2023-2026"]["tot_ret"]
            r10 = sc["close_10bp_2x"]["windows"]["2023-2026"]["tot_ret"]
            assert r10 <= r0 + 1e-6, f"{cid}: 2x slip ({r10:.4f}) > 0bp ({r0:.4f})!"
        for kw in ["next_open", "slip", "100"]:
            assert kw in md or kw in json.dumps(data).lower(), f"stress test '{kw}' not reported"
