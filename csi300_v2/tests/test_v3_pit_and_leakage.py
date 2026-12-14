"""Independent PIT / anti-leakage / NextOpen causality tests for CSI 300 V3.

Owner: pit-verifier. Never modifies authors' source files.
Re-derives ground truth from raw Qlib bin files and V2 dataset/membership.

Run:
    KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 \
        .venv/bin/python -m pytest -q -s \
        csi300_v2/tests/test_v3_pit_and_leakage.py

Stages whose artefacts do not exist yet are skipped cleanly.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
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
CACHE = Path(os.environ.get("CSI300_V2_CACHE", str(Path.home() / ".qlib/csi300_v2_cache"))).expanduser()
V2_DATASET = CACHE / "csi300_v2_dataset.parquet"
V3_EXTRA = CACHE / "csi300_v3_extra_features.parquet"
V3_META = CACHE / "csi300_v3_meta.json"
PRED_GBDT_V3 = CACHE / "pred_gbdt_v3_oof.parquet"
GBDT_V3_METRICS = CACHE / "gbdt_v3_metrics.json"
PRED_DEEP_V3 = CACHE / "pred_deep_v3_oof.parquet"
DEEP_V3_METRICS = CACHE / "deep_v3_metrics.json"
OUT_DIR = REPO_ROOT / "outputs/csi300_v2"

V3_LABEL_COLS = ["y_3d", "y_3d_open", "y_3d_neut", "y_1d_soft", "y_3d_soft"]
NON_FEATURE_PREFIXES = ("y_", "is_limit", "is_suspend", "fold", "label", "fwd_", "target_")
NON_FEATURE_COLS = {"industry", "datetime", "instrument", "raw_close", "raw_open", "adj_close", "open", "vwap"}
SPOT_STOCKS = ["SH600519", "SH601318", "SH600036", "SZ000858", "SZ300750"]
MIN_PURGE_TD = 15


def need(*paths: Path):
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        pytest.skip(f"artefact not ready: {missing}")


# ----------------------------------------------------------------------------
# Independent ground-truth loaders
# ----------------------------------------------------------------------------
@lru_cache(maxsize=1)
def calendar() -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime((QLIB_DIR / "calendars/day.txt").read_text().split()))


@lru_cache(maxsize=4096)
def qlib_series(inst: str, field: str) -> pd.Series:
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


def _norm_multiindex(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df.index, pd.MultiIndex):
        if {"datetime", "instrument"} <= set(df.columns):
            df = df.set_index(["datetime", "instrument"])
    if list(df.index.names) == ["instrument", "datetime"]:
        df = df.swaplevel()
    df.index = pd.MultiIndex.from_arrays(
        [pd.to_datetime(df.index.get_level_values(0)), df.index.get_level_values(1).astype(str)],
        names=["datetime", "instrument"],
    )
    return df.sort_index()


@lru_cache(maxsize=1)
def v2_base() -> pd.DataFrame:
    cols = ["y_1d", "y_1d_open", "y_1d_neut", "y_5d", "y_5d_neut", "industry", "log_circ_mv", "adj_close", "open"]
    return _norm_multiindex(pd.read_parquet(V2_DATASET, columns=cols))


@lru_cache(maxsize=1)
def v3_extra() -> pd.DataFrame:
    return _norm_multiindex(pd.read_parquet(V3_EXTRA))


@lru_cache(maxsize=1)
def v3_meta() -> dict:
    return json.loads(V3_META.read_text())


def v3_feature_cols(df: pd.DataFrame) -> list[str]:
    m = v3_meta() if V3_META.exists() else {}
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
        c for c in df.columns
        if c not in NON_FEATURE_COLS
        and not c.startswith(NON_FEATURE_PREFIXES)
        and pd.api.types.is_numeric_dtype(df[c])
    ]


def daily_rank_ic(x: pd.Series, y: pd.Series) -> pd.Series:
    d = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
    if d.empty:
        return pd.Series(dtype=float)
    dt = d.index.get_level_values("datetime")
    cnt = d.groupby(dt)["x"].transform("count")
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


def _load_module(name: str, path: Path):
    need(path)
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ============================================================================
# STAGE 1 — V3 Intraday Microstructure & Short-Horizon Labels
# ============================================================================
class TestV3DatasetStage:
    def test_exact_index_match_with_v2(self):
        need(V2_DATASET, V3_EXTRA)
        v2 = v2_base()
        v3 = v3_extra()
        assert not v3.index.duplicated().any(), "duplicate rows in V3 extra parquet"
        assert v3.index.equals(v2.index), f"V3 index ({len(v3)}) != V2 index ({len(v2)})!"
        feats = v3_feature_cols(v3)
        bad = [c for c in feats if c.startswith(NON_FEATURE_PREFIXES) or c in NON_FEATURE_COLS]
        assert not bad, f"label/non-feature columns declared as features: {bad}"
        print(f"\n[v3-schema] rows={len(v3):,}, cols={v3.shape[1]}, features={len(feats)}")

    @pytest.mark.parametrize(
        "col,field,a,b",
        [("y_3d", "close", 1, 4), ("y_3d_open", "open", 1, 4)],
    )
    def test_v3_raw_labels_match_qlib(self, col, field, a, b):
        need(V3_EXTRA)
        v3 = v3_extra()
        assert col in v3.columns, f"{col} missing from V3 parquet"
        insts = sorted(v3.index.get_level_values("instrument").unique())
        rng = np.random.default_rng(1)
        sample = list(rng.choice(insts, size=min(60, len(insts)), replace=False)) + SPOT_STOCKS
        errs, n = [], 0
        for inst in sample:
            if inst not in v3.index.get_level_values("instrument"):
                continue
            px = qlib_series(inst, field)
            truth = px.shift(-b) / px.shift(-a) - 1.0
            got = v3.xs(inst, level="instrument")[col]
            j = pd.concat([got.rename("got"), truth.reindex(got.index).rename("truth")], axis=1).dropna()
            n += len(j)
            errs.append((j["got"] - j["truth"]).abs())
        e = pd.concat(errs)
        bad = (e > 1e-4).mean()
        print(f"\n[v3-label] {col}: n={n}, frac |err|>1e-4={bad:.4%}, max err={e.max():.3g}")
        assert bad < 0.005, f"{col} != {field}(T+{b})/{field}(T+{a})-1"

    def test_v3_neut_and_soft_labels_exact_same_day_ols(self):
        """Verify y_3d_neut == same-day OLS residual, y_3d_soft == 0.5*y_3d + 0.5*y_3d_neut,
        and y_1d_soft == 0.5*y_1d + 0.5*y_1d_neut with ZERO cross-date leakage."""
        need(V2_DATASET, V3_EXTRA)
        v2 = v2_base()
        v3 = v3_extra()
        for c in ("y_3d", "y_3d_neut", "y_1d_soft", "y_3d_soft"):
            assert c in v3.columns, f"{c} missing"

        # Exact algebraic identity: y - 0.5 * y_hat == 0.5 * y + 0.5 * resid
        j1 = pd.concat([v2["y_1d"], v2["y_1d_neut"], v3["y_1d_soft"]], axis=1).dropna()
        err1 = (j1["y_1d_soft"] - (0.5 * j1["y_1d"] + 0.5 * j1["y_1d_neut"])).abs()
        j3 = pd.concat([v3["y_3d"], v3["y_3d_neut"], v3["y_3d_soft"]], axis=1).dropna()
        err3 = (j3["y_3d_soft"] - (0.5 * j3["y_3d"] + 0.5 * j3["y_3d_neut"])).abs()
        print(f"\n[v3-soft] y_1d_soft max|err|={err1.max():.2e}, y_3d_soft max|err|={err3.max():.2e}")
        assert err1.quantile(0.999) < 1e-3, f"y_1d_soft identity violated (p999={err1.quantile(0.999):.3g})"
        assert err3.quantile(0.999) < 1e-3, f"y_3d_soft identity violated (p999={err3.quantile(0.999):.3g})"

        # Same-day OLS residual verification on sampled dates
        dts = v3.index.get_level_values("datetime").unique()
        dts = dts[dts >= "2019-06-01"][::40]
        corrs, max_errs, size_rs = [], [], []
        for d in dts:
            g2 = v2.xs(d, level="datetime")[["industry", "log_circ_mv"]]
            g3 = v3.xs(d, level="datetime")[["y_3d", "y_3d_neut"]]
            g = g2.join(g3).dropna(subset=["y_3d", "y_3d_neut"])
            if len(g) < 100:
                continue
            ind = g["industry"].astype(str)
            vc = ind.value_counts()
            ind_p = ind.where(ind.isin(vc[vc >= 3].index), "__OTHER__")
            sz = g["log_circ_mv"].fillna(g["log_circ_mv"].median())
            X = pd.get_dummies(ind_p, dtype=float)
            X["size"] = (sz - sz.mean()) / (sz.std() + 1e-12)
            beta, *_ = np.linalg.lstsq(X.values, g["y_3d"].values, rcond=None)
            resid = g["y_3d"].values - X.values @ beta
            corrs.append(pd.Series(resid).corr(pd.Series(g["y_3d_neut"].values), method="spearman"))
            max_errs.append(float(np.max(np.abs(resid - g["y_3d_neut"].values))))
            size_rs.append(abs(g["y_3d_neut"].corr(sz)))
        print(f"[v3-neut] dates={len(corrs)} med spearman={np.median(corrs):.6f} max|err|={np.max(max_errs):.2e} med|r(size)|={np.median(size_rs):.6f}")
        assert np.median(corrs) > 0.995
        assert np.median(size_rs) < 0.02

    def test_intraday_and_v3_features_zero_t_plus_1_bleed(self):
        """Verify NO V3 feature peeks at T+1 open (overnight_next) or T+1 close (r_next) or y_1d/y_3d!

        CRITICAL for intraday 30m/60m bars & overnight decomposition:
        - A day-T feature MAY correlate strongly with day-T open->close or prev_close->open(T).
        - It MUST NOT have implausible IC vs T_close -> T+1_open (overnight_next) or T_close -> T+1_close (r_next)
          or T+1_open -> T+2_open (y_1d_open) or y_3d!
        """
        need(V2_DATASET, V3_EXTRA)
        v2 = v2_base()
        v3 = v3_extra()
        feats = v3_feature_cols(v3)
        dts = v3.index.get_level_values("datetime").unique()
        sample_dts = dts[dts >= "2019-01-01"][::5]
        sub3 = v3.loc[v3.index.get_level_values("datetime").isin(sample_dts)]
        sub2 = v2.reindex(sub3.index)

        # Build independent future return targets strictly > T 15:00
        rows = []
        for inst, g in sub3.groupby(level="instrument"):
            c = qlib_series(inst, "close")
            o = qlib_series(inst, "open")
            g_dts = g.index.get_level_values("datetime")
            rows.append(pd.DataFrame({
                "r_today_oc": (c / o - 1.0).reindex(g_dts).values,               # T open -> T close (causal!)
                "r_ovn_next": (o.shift(-1) / c - 1.0).reindex(g_dts).values,     # T close -> T+1 open (FUTURE!)
                "r_next_cc": (c.shift(-1) / c - 1.0).reindex(g_dts).values,      # T close -> T+1 close (FUTURE!)
            }, index=g.index))
        aux = pd.concat(rows).reindex(sub3.index)

        recs = []
        for f in feats:
            x = sub3[f].astype(float)
            if x.notna().mean() < 0.15:
                continue
            ic_oc = daily_rank_ic(x, aux["r_today_oc"]).mean()
            ic_ovn_next = daily_rank_ic(x, aux["r_ovn_next"]).mean()
            ic_next_cc = daily_rank_ic(x, aux["r_next_cc"]).mean()
            ic_y1o = daily_rank_ic(x, sub2["y_1d_open"]).mean()
            ic_y3 = daily_rank_ic(x, sub3["y_3d"]).mean() if "y_3d" in sub3 else np.nan
            recs.append((f, ic_oc, ic_ovn_next, ic_next_cc, ic_y1o, ic_y3))
        res = pd.DataFrame(recs, columns=["feature", "ic_T_oc", "ic_T_T1open", "ic_T_T1cc", "ic_y1d_open", "ic_y3d"]).set_index("feature")
        fut_cols = ["ic_T_T1open", "ic_T_T1cc", "ic_y1d_open", "ic_y3d"]
        print("\n[v3-leak] top |IC| vs strictly future (>T 15:00) returns:")
        print(res.reindex(res[fut_cols].abs().max(axis=1).sort_values(ascending=False).index).head(15).round(4))
        bad_ovn = res[res["ic_T_T1open"].abs() > 0.12]
        bad_cc = res[res["ic_T_T1cc"].abs() > 0.12]
        bad_y = res[(res["ic_y1d_open"].abs() > 0.12) | (res["ic_y3d"].abs() > 0.12)]
        assert bad_ovn.empty, f"T+1 open bleed detected: {bad_ovn.round(4).to_dict('index')}"
        assert bad_cc.empty, f"T+1 close bleed detected: {bad_cc.round(4).to_dict('index')}"
        assert bad_y.empty, f"forward label bleed detected: {bad_y.round(4).to_dict('index')}"

    def test_v3_meta_exists_and_documents_coverage(self):
        need(V3_META)
        m = v3_meta()
        print(f"\n[v3-meta] keys={list(m.keys())}")
        assert len(m) > 0


# ============================================================================
# STAGE 2 — V3 GBDT & Colab Deep Models
# ============================================================================
def _folds(metrics_path: Path) -> list[dict]:
    m = json.loads(metrics_path.read_text())
    f = m.get("folds")
    if isinstance(f, dict):
        f = [dict(name=k, **v) for k, v in f.items()]
    return f or []


@pytest.mark.parametrize(
    "pred_path,metrics_path",
    [(PRED_GBDT_V3, GBDT_V3_METRICS), (PRED_DEEP_V3, DEEP_V3_METRICS)],
    ids=["gbdt_v3", "deep_v3"],
)
class TestV3ModelStage:
    def test_v3_purge_gaps(self, pred_path, metrics_path):
        need(metrics_path)
        folds = _folds(metrics_path)
        assert len(folds) == 14, f"expected 14 folds, got {len(folds)}"
        cal = calendar()

        def gap(a, b):
            return int(((cal > pd.Timestamp(a)) & (cal < pd.Timestamp(b))).sum())

        rows = []
        for f in folds:
            g1 = gap(f["train_end"], f["valid_start"])
            g2 = gap(f["valid_end"], f["test_start"])
            rows.append((f.get("name"), g1, g2))
            assert pd.Timestamp(f["train_end"]) < pd.Timestamp(f["valid_start"]) <= pd.Timestamp(f["valid_end"]) < pd.Timestamp(f["test_start"]) <= pd.Timestamp(f["test_end"])
        print(f"\n[v3-purge] {metrics_path.name}: {rows}")
        assert all(g1 >= MIN_PURGE_TD and g2 >= MIN_PURGE_TD for _, g1, g2 in rows)
        tests = sorted((pd.Timestamp(f["test_start"]), pd.Timestamp(f["test_end"])) for f in folds)
        for (_, e0), (s1, _) in zip(tests, tests[1:]):
            assert e0 < s1, "overlapping test windows"

    def test_v3_oos_alignment_and_fold_boundaries(self, pred_path, metrics_path):
        need(pred_path, metrics_path, V2_DATASET)
        p = _norm_multiindex(pd.read_parquet(pred_path))
        assert not p.index.duplicated().any()
        v2 = v2_base()
        v2_20 = v2.loc[v2.index.get_level_values("datetime") >= "2020-01-01"]
        assert p.index.equals(v2_20.index), f"{pred_path.name}: index mismatch vs V2 2020-2026 ({len(p)} vs {len(v2_20)})"
        num_cols = [c for c in p.columns if pd.api.types.is_numeric_dtype(p[c])]
        assert len(num_cols) >= 2
        for c in num_cols:
            assert p[c].notna().all() and np.isfinite(p[c].to_numpy()).all(), f"{pred_path.name}:{c} has NaN/inf"
        if "fold" in p.columns:
            for f in _folds(metrics_path):
                sub = p[p["fold"] == f["name"]]
                dts = sub.index.get_level_values("datetime")
                assert len(sub) > 0, f"missing fold {f['name']}"
                assert str(dts.min().date()) >= f["test_start"] and str(dts.max().date()) <= f["test_end"]
        print(f"\n[v3-oos] {pred_path.name}: {len(p):,} rows, exact V2 2020-2026 match, cols={list(p.columns)}")

    def test_v3_no_lookahead_spike_close_and_open(self, pred_path, metrics_path):
        """Check ALL V3 prediction columns against T->T+1 open, T->T+1 close, y_1d, y_1d_open, y_3d."""
        need(pred_path, V2_DATASET, V3_EXTRA)
        p = _norm_multiindex(pd.read_parquet(pred_path))
        v2 = v2_base().reindex(p.index)
        v3 = v3_extra().reindex(p.index)

        rows = []
        for inst in p.index.get_level_values("instrument").unique():
            c = qlib_series(inst, "close")
            o = qlib_series(inst, "open")
            rows.append(pd.DataFrame({
                "r_ovn_next": o.shift(-1) / c - 1.0,
                "r_next_cc": c.shift(-1) / c - 1.0,
            }).assign(instrument=inst))
        aux = pd.concat(rows).rename_axis("datetime").set_index("instrument", append=True).reindex(p.index)

        for col in [c for c in p.columns if pd.api.types.is_numeric_dtype(p[c])]:
            ic_ovn = daily_rank_ic(p[col], aux["r_ovn_next"]).mean()
            ic_cc = daily_rank_ic(p[col], aux["r_next_cc"]).mean()
            ic_y1 = daily_rank_ic(p[col], v2["y_1d"])
            ic_y1o = daily_rank_ic(p[col], v2["y_1d_open"])
            ic_y3 = daily_rank_ic(p[col], v3["y_3d"])
            is_ic = ic_y1[ic_y1.index.year <= 2022].mean()
            oos_ic = ic_y1[ic_y1.index.year >= 2023].mean()
            is_o = ic_y1o[ic_y1o.index.year <= 2022].mean()
            oos_o = ic_y1o[ic_y1o.index.year >= 2023].mean()
            print(
                f"\n[v3-lookahead] {pred_path.name}:{col} "
                f"ic_T_T1open={ic_ovn:+.4f} ic_T_T1cc={ic_cc:+.4f} "
                f"y1d={ic_y1.mean():+.4f} (IS={is_ic:+.4f}/OOS={oos_ic:+.4f}) "
                f"y1d_open={ic_y1o.mean():+.4f} (IS={is_o:+.4f}/OOS={oos_o:+.4f}) "
                f"y3d={ic_y3.mean():+.4f}"
            )
            assert abs(ic_ovn) < 0.12, f"{col}: implausible IC vs T_close->T+1_open ({ic_ovn:.4f})!"
            assert abs(ic_cc) < 0.12, f"{col}: implausible IC vs T_close->T+1_close ({ic_cc:.4f})!"
            assert abs(ic_y1.mean()) < 0.12 and abs(ic_y1o.mean()) < 0.12 and abs(ic_y3.mean()) < 0.12
            yr = ic_y3.groupby(ic_y3.index.year).mean()
            assert yr.abs().max() < 0.16, f"{col}: implausible yearly y_3d IC {yr.to_dict()}"


class TestV3CodeHygiene:
    def test_v3_deep_fold_scaler_strictly_train_only(self):
        import inspect
        p = CSI300_V2_DIR / "train_deep_v3_colab.py"
        mod = _load_module("train_deep_v3_colab", p)
        fn = getattr(mod, "_fit_transform_fold_features", None)
        if fn is None:
            pytest.skip("custom scaler name; verify manually")
        rng = np.random.default_rng(11)
        x = rng.normal(size=(200, 12)).astype(np.float32)
        tr = np.arange(200) < 120
        x_corr = x.copy()
        x_corr[120:] = 1e6
        n_params = len(inspect.signature(fn).parameters)
        o1 = fn(x, tr, 8) if n_params >= 3 else fn(x, tr)
        o2 = fn(x_corr, tr, 8) if n_params >= 3 else fn(x_corr, tr)
        a1 = o1[0] if isinstance(o1, tuple) else o1
        a2 = o2[0] if isinstance(o2, tuple) else o2
        assert np.allclose(a1[:120], a2[:120], atol=0.0), "V3 deep scaler leaked valid/test rows!"
        fn_m = getattr(mod, "_fit_transform_fold_market", None)
        if fn_m is not None:
            m = rng.normal(size=(100, 5)).astype(np.float32)
            m_corr = m.copy()
            m_corr[60:] = -1e5
            mt = np.arange(100) < 60
            assert np.allclose(fn_m(m, mt)[:60], fn_m(m_corr, mt)[:60], atol=0.0), "V3 market scaler leaked valid/test!"

    def test_no_hardcoded_colab_jwt_tokens_in_v3_scripts(self):
        import io
        import tokenize

        py_files = sorted(CSI300_V2_DIR.rglob("*.py"))
        assert len(py_files) >= 14, f"Expected >= 14 python files under {CSI300_V2_DIR}, found {len(py_files)}"
        jwt_prefix = "eyJ" + "hbGci"
        forbidden_user_prefix = "/Users/" + "lee"
        for py in py_files:
            txt = py.read_text(encoding="utf-8", errors="ignore")
            assert jwt_prefix not in txt, f"Hardcoded JWT token found in {py}!"
            # Check functional code tokens (excluding comments & module/function docstrings)
            prev_tok_type = tokenize.INDENT
            for tok in tokenize.generate_tokens(io.StringIO(txt).readline):
                if tok.type == tokenize.COMMENT:
                    continue
                is_docstring = tok.type == tokenize.STRING and prev_tok_type in (
                    tokenize.INDENT,
                    tokenize.NEWLINE,
                    tokenize.NL,
                    tokenize.ENCODING,
                )
                if not is_docstring and forbidden_user_prefix in tok.string:
                    raise AssertionError(f"Hardcoded user path found in {py}:{tok.start[0]}: {tok.string}")
                if tok.type not in (tokenize.NL, tokenize.COMMENT):
                    prev_tok_type = tok.type


# ============================================================================
# STAGE 3 — NextOpen Execution Causality & V3 Final Report Audit
# ============================================================================
def _make_synth_market(bt, T: int = 30, N: int = 6):
    dates = pd.bdate_range("2023-01-02", periods=T)
    rng = np.random.default_rng(321)
    rets = rng.normal(0.001, 0.015, size=(T, N))
    close_px = 10.0 * np.cumprod(1.0 + rets, axis=0)
    open_px = close_px * (1.0 + rng.normal(0.0, 0.005, size=(T, N)))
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


class TestV3NextOpenAndBacktestStage:
    def test_next_open_strict_causality(self):
        """In deal_price='open' mode:
        1) Signal at T close (signal_mat[t_cut]) must ONLY trade at T+1 open (dates[t_cut+1]),
           NEVER at T open (dates[t_cut])!
        2) Regime at T close (regime_exposure[t_cut]) must ONLY apply on T+1 open, NEVER T open!
        3) Mutating close_px[t_cut] (15:00 close) must have ZERO effect on day t_cut's 09:30 open
           trades (turnover & n_pos) in deal_price='open' mode!
        """
        bt = _load_module("backtest_dual_track", CSI300_V2_DIR / "backtest_dual_track.py")
        mkt = _make_synth_market(bt, T=30, N=6)
        # Assign realistic 5x adjustment factor so real_100 lot rounding actually depends on adj/raw factor
        mkt.open_px = mkt.open_px * 5.0
        mkt.close_px = mkt.close_px * 5.0
        mkt.prev_close = mkt.prev_close * 5.0
        mkt.raw_open = mkt.open_px / 5.0
        mkt.raw_px = mkt.close_px / 5.0

        rng = np.random.default_rng(99)
        sig = rng.normal(size=(30, 6))
        reg = np.ones(30, dtype=np.float64)
        t_cut = 15
        cut_dt = mkt.dates[t_cut]

        sig_mut = sig.copy()
        sig_mut[t_cut:] = -sig_mut[t_cut:] * 100.0
        reg_mut = reg.copy()
        reg_mut[t_cut:] = 0.0

        # Mutate ONLY day t_cut's 15:00 close_px (keeping open_px & raw_open fixed) — tests both none & real_100!
        mkt_close_mut = _make_synth_market(bt, T=30, N=6)
        mkt_close_mut.open_px = mkt.open_px.copy()
        mkt_close_mut.close_px = mkt.close_px.copy()
        mkt_close_mut.prev_close = mkt.prev_close.copy()
        mkt_close_mut.raw_open = mkt.raw_open.copy()
        mkt_close_mut.raw_px = mkt.raw_px.copy()
        mkt_close_mut.close_px[t_cut] *= 1.15  # drastically alter 15:00 close without changing 09:30 open

        for lot_mode, init_cash in (("none", 100_000_000.0), ("real_100", 500_000.0)):
            cfg = bt.ExecutionConfig(
                start_date=str(mkt.dates[0].date()),
                end_date=str(mkt.dates[-1].date()),
                initial_cash=init_cash,
                deal_price="open",
                slippage_bps=5.0,
                lot_mode=lot_mode,
            )
            for ctor in (
                bt.TopKConfig(topk=3, n_drop=1, hold_thresh=2),
                bt.CVXPYConfig(max_weight=0.40, ind_active_cap=0.20, lam=0.5, gamma=2.0),
            ):
                r0 = bt.run_simulation("base_open", mkt, sig, ctor, cfg, regime_exposure=reg)
                r_sig = bt.run_simulation("sig_mut_open", mkt, sig_mut, ctor, cfg, regime_exposure=reg)
                r_reg = bt.run_simulation("reg_mut_open", mkt, sig, ctor, cfg, regime_exposure=reg_mut)
                r_cls = bt.run_simulation("cls_mut_open", mkt_close_mut, sig, ctor, cfg, regime_exposure=reg)

                # Through cut_dt inclusive, neither signal[t_cut] nor regime[t_cut] could have been traded!
                assert np.allclose(r0.daily.loc[:cut_dt, "nav"], r_sig.daily.loc[:cut_dt, "nav"], atol=0.0), (
                    f"{type(ctor).__name__} ({lot_mode}) NextOpen leaked T-day signal into T-day open!"
                )
                assert np.allclose(r0.daily.loc[:cut_dt, "nav"], r_reg.daily.loc[:cut_dt, "nav"], atol=0.0), (
                    f"{type(ctor).__name__} ({lot_mode}) NextOpen leaked T-day regime into T-day open!"
                )
                # And mutating T-day 15:00 close must NOT alter T-day 09:30 open executed turnover or n_pos!
                assert np.isclose(r0.daily.loc[cut_dt, "turnover"], r_cls.daily.loc[cut_dt, "turnover"], atol=1e-12), (
                    f"{type(ctor).__name__} ({lot_mode}) NextOpen used T-day close to decide T-day open trade!"
                )
                assert r0.daily.loc[cut_dt, "n_pos"] == r_cls.daily.loc[cut_dt, "n_pos"]
                # Regime=0.0 at t_cut MUST execute at t_cut + 1 open
                assert r_reg.daily.loc[mkt.dates[t_cut + 1], "exposure"] < 0.01

    def test_qlib_open_price_matches_independent_raw_open(self):
        """Verify Qlib adjusted open/close intraday ratios match independent small_cap_cache raw_open/raw_close."""
        need(V2_DATASET)
        ds = pd.read_parquet(V2_DATASET, columns=["open", "adj_close", "raw_open", "raw_close"])
        sub = ds.loc["2023-01-01":].dropna()
        diff = ((sub["adj_close"] / sub["open"] - 1.0) - (sub["raw_close"] / sub["raw_open"] - 1.0)).abs()
        bad_frac = float((diff > 1e-3).mean())
        print(f"\n[v3-open-px] 2023-2026 n={len(sub):,}, frac |qlib_oc - raw_oc|>1e-3 = {bad_frac:.4%}, p99={diff.quantile(0.99):.2e}")
        assert bad_frac < 0.001, f"Qlib open prices diverge from independent raw_open ({bad_frac:.4%})"

    def test_v3_report_and_stress_tests(self):
        v3_json = OUT_DIR / "v3_summary.json"
        v3_md = OUT_DIR / "v3_comparison_report.md"
        need(v3_json, v3_md)
        data = json.loads(v3_json.read_text())
        md = v3_md.read_text()

        # 1. Zero-OOS-tuning audit fields
        assert data["is_selection"]["window"][1] <= "2022-12-31"
        assert data["v3_signal_audit"]["tuned_on_oos"] is False
        assert data["is_selection"]["cvxpy_lam_frozen_from_v2_is"] == 1.0

        # 2. All stress targets exist, finite, and monotonic in slippage
        st = data["stress_tests"]
        assert len(st) >= 10
        req_min = ("close_0bp", "close_5bp", "close_10bp_2x", "open_5bp", "lot_50w_open_5bp", "lot_100w_open_5bp")
        for cid, entry in st.items():
            sc = entry["scenarios"]
            for req in req_min:
                assert req in sc, f"{cid} missing stress scenario {req}"
                w23 = sc[req]["windows"]["2023-2026"]
                assert np.isfinite(w23["tot_ret"]) and np.isfinite(w23["sharpe"])
            for k0, k5, k10 in (("close_0bp", "close_5bp", "close_10bp_2x"), ("open_0bp", "open_5bp", "open_10bp_2x")):
                if k0 in sc and k5 in sc and k10 in sc:
                    r0 = sc[k0]["windows"]["2023-2026"]["tot_ret"]
                    r5 = sc[k5]["windows"]["2023-2026"]["tot_ret"]
                    r10 = sc[k10]["windows"]["2023-2026"]["tot_ret"]
                    assert r10 <= r5 + 1e-6 and r5 <= r0 + 1e-6, f"{cid} non-monotonic slip ({k0}={r0}, {k5}={r5}, {k10}={r10})"

        # 3. Markdown report integrity (no broken table rows, stress sections present)
        md_l = md.lower()
        for kw in ("open 0bp", "open +10bp", "50万 open+5bp", "100万 open+5bp"):
            assert kw in md_l, f"V3 report missing stress row '{kw}'"
        print(f"\n[v3-report] verified {v3_json.name} ({len(data['strategies'])} strats, {len(st)} stress targets) & {v3_md.name}")


class TestPhaseACRRegressions:
    def test_align_vwap_to_adj_ohlc_handles_unadjusted_and_adjusted_bars(self):
        bd = _load_module("build_dataset", CSI300_V2_DIR / "build_dataset.py")
        idx = pd.bdate_range("2026-12-10", periods=3)
        open_ = pd.Series([11200.0, 11300.0, 11800.0], index=idx)
        high = pd.Series([11400.0, 11500.0, 11950.0], index=idx)
        low = pd.Series([11100.0, 11200.0, 11700.0], index=idx)
        close = pd.Series([11266.0, 11400.0, 11840.0], index=idx)
        raw_close = pd.Series([1465.0, 1482.5, np.nan], index=idx)
        # Day 0-1: unadjusted $vwap (~1465); Day 2: flipped to adjusted $vwap (11840.9)
        vwap = pd.Series([1462.0, 1480.0, 11840.9], index=idx)

        aligned_with_rc = bd.align_vwap_to_adj_ohlc(vwap, open_, high, low, close, raw_close=raw_close)
        # Day 0-1 scaled cleanly via close/raw_close into [low, high]
        assert np.isclose(aligned_with_rc.iloc[0], 1462.0 * (11266.0 / 1465.0), rtol=1e-4)
        assert np.isclose(aligned_with_rc.iloc[1], 1480.0 * (11400.0 / 1482.5), rtol=1e-4)
        # Day 2 already in [low, high] -> kept verbatim
        assert np.isclose(aligned_with_rc.iloc[2], 11840.9, rtol=1e-5)

        # Without raw_close, unadjusted bars fall back to OHLC4 while adjusted bar is preserved
        aligned_no_rc = bd.align_vwap_to_adj_ohlc(vwap, open_, high, low, close, raw_close=None)
        assert np.isclose(aligned_no_rc.iloc[0], (11200.0 + 11400.0 + 11100.0 + 11266.0) / 4.0, rtol=1e-4)
        assert np.isclose(aligned_no_rc.iloc[2], 11840.9, rtol=1e-5)

    def test_discover_feature_groups_excludes_future_and_bool_cols_without_meta(self, tmp_path):
        tg = _load_module("train_gbdt", CSI300_V2_DIR / "train_gbdt.py")
        tg3 = _load_module("train_gbdt_v3_short", CSI300_V2_DIR / "train_gbdt_v3_short.py")
        df = pd.DataFrame({
            "alpha_ok": [0.1, 0.2, 0.3],
            "is_suspended_t1": [False, True, False],
            "is_limit_up_t1": [False, False, True],
            "pit_notice_date": [1, 2, 3],
            "pit_report_date": [1, 2, 3],
            "bool_flag": [True, False, True],
            "y_1d": [0.01, -0.02, 0.03],
        })
        all_feats, _ = tg.discover_feature_groups(df, tmp_path / "missing_meta.json")
        assert all_feats == ["alpha_ok"], f"Leaked non-feature cols: {all_feats}"
        valid_v3 = [c for c in df.columns if tg3._is_valid_feature_col(df, c)]
        assert valid_v3 == ["alpha_ok"], f"V3 GBDT leaked non-feature cols: {valid_v3}"

    def test_board_limit_threshold_covers_all_chinext_and_star_prefixes(self):
        bt = _load_module("backtest_dual_track", CSI300_V2_DIR / "backtest_dual_track.py")
        post = pd.Timestamp("2025-01-02")
        pre = pd.Timestamp("2020-01-02")
        for code in ("SH688001", "SH689009"):
            assert bt._board_limit_threshold(code, pre) == 0.195
            assert bt._board_limit_threshold(code, post) == 0.195
        for code in ("SZ300750", "SZ301165", "SZ302132"):
            assert bt._board_limit_threshold(code, pre) == 0.095
            assert bt._board_limit_threshold(code, post) == 0.195
        for code in ("SH600519", "SZ000858"):
            assert bt._board_limit_threshold(code, post) == 0.095

    def test_run_on_colab_resolve_upload_file_fallback(self, tmp_path):
        roc = _load_module("run_on_colab", CSI300_V2_DIR / "run_on_colab.py")
        empty_upload = tmp_path / "upload"
        empty_upload.mkdir()
        local_cache = tmp_path / "cache"
        local_cache.mkdir()
        (local_cache / "custom.parquet").write_bytes(b"ok")

        # Resolves script from csi300_v2 directory even if missing in upload_dir
        resolved_script = roc._resolve_upload_file("train_gbdt_v3_short.py", empty_upload, local_cache)
        assert resolved_script.resolve() == (CSI300_V2_DIR / "train_gbdt_v3_short.py").resolve()
        # Resolves data file from local_out_dir fallback
        resolved_data = roc._resolve_upload_file("custom.parquet", empty_upload, local_cache)
        assert resolved_data == local_cache / "custom.parquet"
        with pytest.raises(FileNotFoundError):
            roc._resolve_upload_file("definitely_missing.bin", empty_upload, local_cache)

    def test_ridge_neut_fallback_when_all_valid_ic_nan(self):
        tg = _load_module("train_gbdt", CSI300_V2_DIR / "train_gbdt.py")
        dts = pd.bdate_range("2023-01-02", periods=3)
        insts = [f"SH60000{i}" for i in range(6)]
        idx_tr = pd.MultiIndex.from_product([dts[:2], insts], names=["datetime", "instrument"])
        idx_va = pd.MultiIndex.from_product([dts[2:], insts[:3]], names=["datetime", "instrument"])  # < 10 -> NaN IC
        rng = np.random.default_rng(7)
        X_tr = pd.DataFrame(rng.normal(size=(len(idx_tr), 4)), index=idx_tr, columns=["f0", "f1", "f2", "f3"])
        y_tr = pd.Series(rng.normal(size=len(idx_tr)), index=idx_tr)
        X_va = pd.DataFrame(rng.normal(size=(len(idx_va), 4)), index=idx_va, columns=["f0", "f1", "f2", "f3"])
        y_va = pd.Series(np.zeros(len(idx_va)), index=idx_va)  # constant -> NaN Spearman IC
        log_mv = pd.Series(np.ones(len(idx_va)) * 20.0, index=idx_va)
        industry = pd.Series(["I0"] * len(idx_va), index=idx_va)
        preds, info = tg.train_predict_ridge_neut(X_tr, y_tr, X_va, y_va, X_va, log_mv, industry)
        assert len(preds) == len(X_va) and np.all(np.isfinite(preds))
        assert info["best_alpha"] == 1e4
        assert info["valid_rank_ic"] is None

    def test_cvxpy_solve_day_nan_alpha_and_bound_preserving_rescale(self):
        bt = _load_module("backtest_dual_track", CSI300_V2_DIR / "backtest_dual_track.py")
        solver = bt._CVXPYSolverCache(bt.CVXPYConfig(max_weight=0.40, ind_active_cap=0.30, lam=0.2, gamma=1.0))
        alpha = np.array([1.5, np.nan, 0.8, -0.5, 0.2], dtype=np.float64)
        w_prev = np.array([0.20, 0.30, 0.20, 0.20, 0.10], dtype=np.float64)
        ind_ids = np.array([0, 0, 1, 1, 2], dtype=np.int32)
        bench_ind_w = np.array([0.4, 0.4, 0.2], dtype=np.float64)
        can_buy = np.array([True, False, True, True, True])
        can_sell = np.array([True, False, True, True, True])  # stock 1 locked at 0.30
        in_univ = np.array([True, True, True, True, True])
        w_opt = solver.solve_day(alpha, w_prev, ind_ids, bench_ind_w, can_buy, can_sell, in_univ, target_exp=0.98)
        assert np.all(np.isfinite(w_opt))
        assert np.isclose(w_opt[1], 0.30, atol=1e-6), "Locked stock weight was altered!"
        assert np.all(w_opt <= 0.40 + 1e-6)
        assert np.isclose(w_opt.sum(), 0.98, atol=1e-4)
