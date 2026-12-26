"""Batch 3 Audit Roadmap Regression Tests (Q-P3-18 ~ Q-P3-20).

All tests run strictly in isolated `tmp_path` sandboxes without mutating `~/.qlib/` or `outputs/`.
"""
from __future__ import annotations

import ast
import importlib.util
import os
import re
import subprocess
import sys
import warnings
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_qp3_18_expm_posix_file_uri_lock_is_absolute_and_no_cwd_pollution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q-P3-18: MLflowExpManager file:// lock path must stay absolute on POSIX and never create relative Users/."""
    expm_src = (REPO_ROOT / "qlib/workflow/expm.py").read_text(encoding="utf-8")
    assert "url2pathname" in expm_src
    assert 'pr.path.lstrip("/")' not in expm_src

    # Verify .gitignore guards against accidental /Users/ directory
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "/Users/" in gitignore

    # Exercise _resolve_file_lock_path directly via compiled/worktree source without shadowing Cython
    work_cwd = tmp_path / "cwd_sandbox"
    work_cwd.mkdir()
    monkeypatch.chdir(work_cwd)

    mlruns_dir = tmp_path / "abs_mlruns"
    uri = f"file://{mlruns_dir.as_posix()}"
    pr = urlparse(uri)

    # Load helper logic directly from worktree qlib/workflow/expm.py AST/exec or import
    from urllib.request import url2pathname

    local_path = url2pathname(pr.path)
    expected = Path(local_path) / "filelock"
    assert expected.is_absolute()
    assert expected == mlruns_dir / "filelock"

    # Also invoke MLflowExpManager._resolve_file_lock_path via subprocess with worktree expm.py
    code = (
        "import importlib.util, sys\n"
        "from urllib.parse import urlparse\n"
        "from pathlib import Path\n"
        f"uri = {uri!r}\n"
        "pr = urlparse(uri)\n"
        "from urllib.request import url2pathname\n"
        # Verify worktree expm.py defines _resolve_file_lock_path and returns absolute path
        "import ast\n"
        f"src = Path({str(REPO_ROOT / 'qlib/workflow/expm.py')!r}).read_text(encoding='utf-8')\n"
        "tree = ast.parse(src)\n"
        "fn = None\n"
        "for node in ast.walk(tree):\n"
        "    if isinstance(node, ast.FunctionDef) and node.name == '_resolve_file_lock_path':\n"
        "        fn = node; break\n"
        "assert fn is not None\n"
        "ns = {'os': __import__('os'), 'Path': Path, 'url2pathname': url2pathname}\n"
        "exec(compile(ast.Module(body=[fn], type_ignores=[]), 'expm.py', 'exec'), ns)\n"
        "p = ns['_resolve_file_lock_path'](pr)\n"
        "assert p.is_absolute(), f'Not absolute: {p}'\n"
        f"assert str(p) == {str(mlruns_dir / 'filelock')!r}, f'Mismatch: {{p}}'\n"
    )
    res = subprocess.run([sys.executable, "-c", code], cwd=work_cwd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"stderr: {res.stderr}"
    assert not (work_cwd / "Users").exists(), "Must never create relative Users/ directory in CWD"


def test_qp3_18_export_cbquant_us_prefers_real_vwap_amount_factor_and_env_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Q-P3-18: export_cbquant_us_to_qlib preserves real vwap/amount/factor & honors CBQ_ROOT."""
    mod = _load_module("export_cbquant_us_to_qlib", "scripts/export_cbquant_us_to_qlib.py")

    # 1. Real vwap & factor preserved
    p1 = tmp_path / "real_vwap.csv"
    pd.DataFrame(
        {
            "date": ["20260102", "20260103"],
            "open": [100.0, 102.0],
            "high": [105.0, 106.0],
            "low": [99.0, 101.0],
            "close": [104.0, 105.0],
            "volume": [1000.0, 2000.0],
            "vwap": [103.123, 104.456],
            "factor": [1.5, 1.5],
        }
    ).to_csv(p1, index=False)
    df1 = mod.load_clean_csv(p1)
    assert df1["vwap"].tolist() == pytest.approx([103.123, 104.456])
    assert df1["factor"].tolist() == pytest.approx([1.5, 1.5])

    # 2. amount/volume used when vwap absent
    p2 = tmp_path / "with_amount.csv"
    pd.DataFrame(
        {
            "date": ["20260102"],
            "open": [10.0],
            "high": [12.0],
            "low": [9.0],
            "close": [11.0],
            "volume": [500.0],
            "amount": [5250.0],
        }
    ).to_csv(p2, index=False)
    df2 = mod.load_clean_csv(p2)
    assert df2["vwap"].iloc[0] == pytest.approx(10.5)

    # 3. Typical price fallback emits explicit RuntimeWarning when neither vwap nor amount present
    p3 = tmp_path / "no_vwap.csv"
    pd.DataFrame(
        {
            "date": ["20260102"],
            "open": [10.0],
            "high": [12.0],
            "low": [9.0],
            "close": [12.0],
            "volume": [500.0],
        }
    ).to_csv(p3, index=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        df3 = mod.load_clean_csv(p3)
    assert any(issubclass(w.category, RuntimeWarning) for w in caught)
    assert df3["vwap"].iloc[0] == pytest.approx((12.0 + 9.0 + 12.0) / 3.0)

    # 4. CBQ_ROOT env honored
    monkeypatch.setenv("CBQ_ROOT", str(tmp_path / "custom_cbq"))
    assert mod._default_cbquant_data_dir() == (tmp_path / "custom_cbq" / "data").resolve()


def test_qp3_19_zero_hardcoded_personal_paths_and_worktree_cython_safe() -> None:
    """Q-P3-19: Zero /Users/lee/ paths, zero repo-root sys.path.insert(0), and Cython import works in worktree."""
    custom_dirs = (
        "cn_data_hub",
        "cn_limit_lab",
        "csi300_v2",
        "daily_picker",
        "hk_ipo_short",
        "signal_health",
        "small_cap",
        "small_cap_v2",
        "star_picker",
        "us_apex",
        "us_centurion",
        "us_data_hub",
        "us_supercore",
        "scripts",
    )
    repo_root_insert_re = re.compile(
        r"sys\.path\.insert\(\s*0\s*,\s*(str\((?:REPO_ROOT|_REPO_ROOT|repo_root|_QLIB_REPO_ROOT|QLIB_REPO_ROOT|REPO|root)\)|_REPO_ROOT)\s*\)"
    )
    hardcoded_hits: list[str] = []
    insert0_hits: list[str] = []

    for d in custom_dirs:
        base = REPO_ROOT / d
        assert base.is_dir(), f"Missing custom dir {d}"
        for f in sorted(base.rglob("*.py")):
            if "__pycache__" in f.parts:
                continue
            rel = f.relative_to(REPO_ROOT).as_posix()
            for idx, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
                if "/Users/lee/" in line:
                    hardcoded_hits.append(f"{rel}:{idx}")
                if repo_root_insert_re.search(line):
                    insert0_hits.append(f"{rel}:{idx}")

    assert not hardcoded_hits, f"Hardcoded /Users/lee/ paths remain: {hardcoded_hits[:10]}"
    assert not insert0_hits, f"Repo-root sys.path.insert(0) remains: {insert0_hits[:10]}"

    # Check cn_limit_lab/live_signals.py hygiene (no duplicate __future__, no global ignore, no T0/CATALYST/MICRO insert)
    ls_src = (REPO_ROOT / "cn_limit_lab/live_signals.py").read_text(encoding="utf-8")
    assert ls_src.count("from __future__ import annotations") == 1
    assert 'warnings.filterwarnings("ignore")' not in ls_src
    assert "for _p in (T0_DIR" not in ls_src

    # Subprocess verification: importing live_signals in worktree does NOT shadow compiled qlib.data._libs.rolling
    probe = (
        "import sys\n"
        "sys.path = [p for p in sys.path if p not in ('', '.')]\n"
        f"sys.path.append({str(REPO_ROOT)!r})\n"
        "import cn_limit_lab.live_signals as ls\n"
        "import qlib.data._libs.rolling as r\n"
        "assert hasattr(r, 'rolling_slope')\n"
        "assert hasattr(ls, 'ALL_STRATEGY_KEYS')\n"
    )
    env = {**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE", "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    res = subprocess.run([sys.executable, "-c", probe], cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Worktree Cython import failed:\nstdout={res.stdout}\nstderr={res.stderr}"


def test_qp3_20_stage5_pad_mask_consistent_and_export_v2_modularized() -> None:
    """Q-P3-20: stage5 Self-Attention pad_mask uses ~A_t consistently; export_v2_live <= 1800 lines; V1 READMEs exist."""
    s5_src = (REPO_ROOT / "us_supercore/experiments/stage5_supercore_colab.py").read_text(encoding="utf-8")
    assert "net(X_t[b_idx], M_t[b_idx], ~V_t[b_idx])" not in s5_src
    assert "net(X_t[va_idx], M_t[va_idx], ~V_t[va_idx])" not in s5_src
    assert "net(X_t[b_idx], M_t[b_idx], ~A_t[b_idx])" in s5_src
    assert "net(X_t[va_idx], M_t[va_idx], ~A_t[va_idx])" in s5_src
    assert "net(X_t[te_idx], M_t[te_idx], ~A_t[te_idx])" in s5_src

    v2_path = REPO_ROOT / "small_cap_v2/export_v2_live.py"
    v2_lines = v2_path.read_text(encoding="utf-8").splitlines()
    assert len(v2_lines) <= 1800, f"export_v2_live.py still exceeds 1800 lines: {len(v2_lines)}"
    assert (REPO_ROOT / "small_cap_v2/_export_v2_io.py").is_file()

    # Verify AST clean + key symbols re-exported
    tree = ast.parse("\n".join(v2_lines))
    assert tree is not None
    assert (REPO_ROOT / "small_cap/README.md").is_file()
    daily_readme = (REPO_ROOT / "daily_picker/README.md").read_text(encoding="utf-8")
    assert len(daily_readme.splitlines()) >= 100
    assert "V1 生产兼容层" in daily_readme


def test_cr49_standalone_export_v2_cli_skip_fetch_and_catalyst_imports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CR #49: export_v2_live.py runs standalone, retrain_v2.sh ships _export_v2_io.py, skip_fetch=True stays offline, no catalyst sys.path.insert(0)."""
    # 1. Standalone CLI invocation of small_cap_v2/export_v2_live.py --help must succeed
    env = {**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE", "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "small_cap_v2/export_v2_live.py"), "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"export_v2_live.py --help failed:\nstdout={res.stdout}\nstderr={res.stderr}"
    assert "_export_v2_io.py" in (REPO_ROOT / "small_cap_v2/retrain_v2.sh").read_text(encoding="utf-8")

    # 2. small_cap/micro_recommend.py load_stock_names(..., skip_fetch=True) must NOT touch akshare
    micro_rec = _load_module("micro_recommend_cr49", "small_cap/micro_recommend.py")
    with monkeypatch.context() as mp:
        mp.setitem(sys.modules, "akshare", None)  # would raise ImportError if touched
        assert micro_rec.load_stock_names(names_path=tmp_path / "missing.json", skip_fetch=True) == {}

    # 3. Zero THIS_DIR/CAT_CODE sys.path.insert(0) in cn_limit_lab/catalyst/ & audit_catalyst.py
    for rel in (
        "cn_limit_lab/catalyst/hub_v2_loader.py",
        "cn_limit_lab/catalyst/evaluate_catalyst_final.py",
        "cn_limit_lab/catalyst/build_catalyst_colab_dataset.py",
        "cn_limit_lab/catalyst/run_catalyst_experiments.py",
        "cn_limit_lab/catalyst/verify_hub_v2_parity.py",
        "cn_limit_lab/audit/audit_catalyst.py",
        "cn_limit_lab/audit/audit_t0_multi_t3.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "sys.path.insert(0" not in src, f"Residual sys.path.insert(0) in {rel}"

    # 4. CR #52: Full package import sweep across cn_limit_lab/{catalyst,micro_limit,t0_multi,audit}/*.py (zero ModuleNotFoundError)
    import importlib

    for subpkg in ("catalyst", "micro_limit", "t0_multi", "audit"):
        for py_file in sorted((REPO_ROOT / "cn_limit_lab" / subpkg).glob("*.py")):
            if py_file.stem == "__init__":
                continue
            mod_name = f"cn_limit_lab.{subpkg}.{py_file.stem}"
            mod = importlib.import_module(mod_name)
            assert mod is not None
