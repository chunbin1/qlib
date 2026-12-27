"""AST-based code quality, timezone, atomic-I/O, and fail-closed contract guardrails for Qlib custom modules."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

QLIB_ROOT = Path(__file__).resolve().parents[1]

CUSTOM_MODULE_DIRS: tuple[str, ...] = (
    "us_supercore",
    "us_centurion",
    "us_apex",
    "us_data_hub",
    "cn_data_hub",
    "cn_limit_lab",
    "signal_health",
    "csi300_v2",
    "daily_picker",
    "star_picker",
    "small_cap",
    "small_cap_v2",
    "hk_ipo_short",
)

PRODUCTION_DAILY_SCRIPTS: tuple[str, ...] = (
    "us_supercore/daily_refresh.py",
    "us_supercore/score_single_ticker.py",
    "us_centurion/daily_refresh.py",
    "us_apex/daily_refresh.py",
    "us_apex/us_apex_recommend.py",
    "cn_limit_lab/live_signals.py",
    "small_cap_v2/export_v2_live.py",
    "csi300_v2/export_v3_live.py",
    "daily_picker/csi300_recommend.py",
    "star_picker/star_recommend.py",
    "small_cap/micro_recommend.py",
)

PRODUCTION_SPLIT_MODULE_GLOBS: tuple[str, ...] = (
    "us_supercore/_refresh_*.py",
    "us_centurion/_post_close_helpers.py",
    "us_apex/_refresh_*.py",
    "cn_limit_lab/_live_signals_*.py",
    "small_cap_v2/_export_v2_*.py",
)

PRODUCTION_SHARED_INFRA_GLOBS: tuple[str, ...] = (
    "signal_health/*.py",
    "us_data_hub/v1/cli.py",
    "us_data_hub/v1/hub.py",
    "us_data_hub/v1/pit_common.py",
    "cn_data_hub/adjust.py",
    "cn_data_hub/calendar.py",
    "cn_data_hub/chain.py",
    "cn_data_hub/codes.py",
    "cn_data_hub/io.py",
    "cn_data_hub/schema.py",
    "cn_data_hub/universe.py",
    "cn_data_hub/pipelines/csi300_csv.py",
    "cn_data_hub/pipelines/star_full.py",
    "cn_data_hub/v2/bitemporal.py",
    "cn_data_hub/v2/cli.py",
    "cn_data_hub/v2/contract.py",
    "cn_data_hub/v2/features.py",
    "cn_data_hub/v2/legacy_views.py",
    "cn_data_hub/v2/query.py",
    "star_picker/update_star_data.py",
)

MAX_PRODUCTION_SCRIPT_LINES = 1800


def _iter_custom_python_files() -> list[Path]:
    files: list[Path] = []
    for rel_dir in CUSTOM_MODULE_DIRS:
        base = QLIB_ROOT / rel_dir
        assert base.is_dir(), f"Missing expected custom module directory: {rel_dir}"
        files.extend(p for p in sorted(base.rglob("*.py")) if "__pycache__" not in p.parts)
    return files


def _iter_production_script_files(*, include_shared_infra: bool = False) -> list[Path]:
    seen: set[Path] = set()
    files: list[Path] = []
    for rel in PRODUCTION_DAILY_SCRIPTS:
        path = QLIB_ROOT / rel
        assert path.is_file(), f"Missing expected production script: {rel}"
        if path not in seen:
            seen.add(path)
            files.append(path)
    globs = PRODUCTION_SPLIT_MODULE_GLOBS + (PRODUCTION_SHARED_INFRA_GLOBS if include_shared_infra else ())
    for pattern in globs:
        matched = [p for p in sorted(QLIB_ROOT.glob(pattern)) if p.name != "__init__.py"]
        assert matched, f"Expected at least one module matching {pattern!r}"
        for path in matched:
            if path not in seen:
                seen.add(path)
                files.append(path)
    return files


def _is_broad_exception(exc_node: ast.expr | None) -> bool:
    if exc_node is None:
        return True
    if isinstance(exc_node, ast.Name):
        return exc_node.id in {"Exception", "BaseException"}
    if isinstance(exc_node, ast.Attribute):
        return exc_node.attr in {"Exception", "BaseException"}
    if isinstance(exc_node, ast.Tuple):
        return any(_is_broad_exception(elt) for elt in exc_node.elts)
    return False


def _scan_silent_broad_excepts(tree: ast.AST, rel: str) -> list[str]:
    violations: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ExceptHandler):
            continue
        if not _is_broad_exception(node.type):
            continue
        if len(node.body) == 1 and isinstance(node.body[0], (ast.Pass, ast.Continue, ast.Return)):
            if isinstance(node.body[0], ast.Pass):
                action = "pass"
            elif isinstance(node.body[0], ast.Continue):
                action = "continue"
            else:
                action = f"return ({ast.unparse(node.body[0])})"
            violations.append(f"{rel}:{node.lineno}: silent broad except -> {action}")
    return violations


def _scan_naive_datetime_calls(tree: ast.AST, rel: str) -> list[str]:
    """Detect naive `datetime.now()`, `date.today()`, `datetime.utcnow()`, `pd.Timestamp.now()/today()` calls."""
    violations: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        attr = node.func.attr
        owner = ast.unparse(node.func.value)
        kw_names = {k.arg for k in node.keywords if k.arg is not None}
        has_arg_or_tz = bool(node.args) or ("tz" in kw_names) or any(k.arg is None for k in node.keywords)

        if attr == "utcnow" and owner in {"datetime", "dt.datetime", "datetime.datetime"}:
            violations.append(f"{rel}:{node.lineno}: deprecated naive {owner}.utcnow()")
        elif attr == "today" and owner in {"date", "dt.date", "datetime.date", "datetime", "dt.datetime", "datetime.datetime"}:
            violations.append(f"{rel}:{node.lineno}: timezone-naive {owner}.today()")
        elif attr == "now" and owner in {"datetime", "dt.datetime", "datetime.datetime"} and not has_arg_or_tz:
            violations.append(f"{rel}:{node.lineno}: timezone-naive {owner}.now()")
        elif attr in {"now", "today"} and owner in {"Timestamp", "pd.Timestamp", "pandas.Timestamp"} and not has_arg_or_tz:
            violations.append(f"{rel}:{node.lineno}: timezone-naive {owner}.{attr}()")
    return violations


def _scan_subprocess_missing_timeout(tree: ast.AST, rel: str) -> list[str]:
    """Detect `subprocess.run / check_output / check_call / call` calls missing an explicit `timeout=`."""
    violations: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if isinstance(node.func.value, ast.Name) and node.func.value.id == "subprocess":
            if node.func.attr in {"run", "check_output", "check_call", "call"}:
                kw_names = {k.arg for k in node.keywords}
                if "timeout" not in kw_names and None not in kw_names:
                    violations.append(f"{rel}:{node.lineno}: subprocess.{node.func.attr}() missing timeout=")
    return violations


def test_custom_modules_parse_cleanly_and_have_no_bare_except() -> None:
    """Every custom .py module must parse without SyntaxError and forbid bare `except:`."""
    py_files = _iter_custom_python_files()
    assert py_files, "Expected at least one Python file under custom module directories"

    syntax_errors: list[str] = []
    bare_excepts: list[str] = []

    for path in py_files:
        rel = path.relative_to(QLIB_ROOT).as_posix()
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        except SyntaxError as exc:
            syntax_errors.append(f"{rel}:{exc.lineno}: {exc.msg}")
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler) and node.type is None:
                bare_excepts.append(f"{rel}:{node.lineno}")

    assert not syntax_errors, "Syntax errors in custom modules:\n" + "\n".join(syntax_errors)
    assert not bare_excepts, "Bare `except:` handlers forbidden in custom modules:\n" + "\n".join(bare_excepts)


def test_custom_modules_forbid_naive_datetime_and_today() -> None:
    """All 13 custom module directories must use explicit timezones (ET / CN_TZ / HK_TZ / UTC)."""
    violations: list[str] = []
    for path in _iter_custom_python_files():
        rel = path.relative_to(QLIB_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        violations.extend(_scan_naive_datetime_calls(tree, rel))

    assert not violations, "Timezone-naive datetime/date/Timestamp calls found:\n" + "\n".join(violations)


def test_production_scripts_have_no_silent_broad_except() -> None:
    """Production refresh & live-signal entrypoints, split helpers, and shared infra must never silently swallow Exception."""
    violations: list[str] = []

    for path in _iter_production_script_files(include_shared_infra=True):
        rel = path.relative_to(QLIB_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        violations.extend(_scan_silent_broad_excepts(tree, rel))

    assert not violations, (
        "Silent broad `except (Exception|BaseException): pass|continue|return` found in production paths:\n"
        + "\n".join(violations)
    )


def test_production_scripts_enforce_subprocess_timeouts_and_future_hygiene() -> None:
    """Production scripts & split modules must set subprocess `timeout=` and avoid duplicate `__future__` imports."""
    missing_timeouts: list[str] = []
    dup_futures: list[str] = []

    for path in _iter_production_script_files(include_shared_infra=False):
        rel = path.relative_to(QLIB_ROOT).as_posix()
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        missing_timeouts.extend(_scan_subprocess_missing_timeout(tree, rel))
        future_count = sum(
            1
            for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.module == "__future__"
        )
        if future_count > 1:
            dup_futures.append(f"{rel}: {future_count} `from __future__ import ...` statements")

    assert not missing_timeouts, "Production subprocess calls missing explicit timeout:\n" + "\n".join(missing_timeouts)
    assert not dup_futures, "Duplicate __future__ imports:\n" + "\n".join(dup_futures)


def test_production_scripts_stay_within_line_limit() -> None:
    """Production daily refresh & live-signal entrypoints and split submodules must stay <= 1,800 lines."""
    oversized: list[str] = []

    for path in _iter_production_script_files(include_shared_infra=False):
        rel = path.relative_to(QLIB_ROOT).as_posix()
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        if line_count > MAX_PRODUCTION_SCRIPT_LINES:
            oversized.append(f"{rel}: {line_count} lines > {MAX_PRODUCTION_SCRIPT_LINES}")

    assert not oversized, (
        f"Production scripts exceeding {MAX_PRODUCTION_SCRIPT_LINES}-line ceiling:\n"
        + "\n".join(oversized)
    )


def test_ast_guardrail_scanners_catch_synthetic_violations() -> None:
    """Verify AST scanners positively flag naive timezones, silent broad excepts, and untimed subprocess calls."""
    bad_src = (
        "import subprocess\n"
        "from datetime import date, datetime, timezone\n"
        "import pandas as pd\n"
        "a = datetime.now()\n"
        "b = date.today()\n"
        "c = datetime.utcnow()\n"
        "d = pd.Timestamp.now()\n"
        "ok1 = datetime.now(timezone.utc)\n"
        "ok2 = pd.Timestamp.now(tz='Asia/Shanghai')\n"
        "try:\n"
        "    subprocess.run(['echo', 'hi'])\n"
        "except Exception:\n"
        "    pass\n"
    )
    tree = ast.parse(bad_src, filename="synthetic_bad.py")
    assert len(_scan_naive_datetime_calls(tree, "synthetic_bad.py")) == 4
    assert len(_scan_silent_broad_excepts(tree, "synthetic_bad.py")) == 1
    assert len(_scan_subprocess_missing_timeout(tree, "synthetic_bad.py")) == 1


def test_us_apex_recommend_fail_closed_when_master_gate_or_rule_cols_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`us_apex_recommend.py` must fail-closed if `pred_master_gate.parquet` is absent unless `--allow-missing-master-gate`."""
    import us_apex.us_apex_recommend as rec

    cache_dir = tmp_path / "us_apex_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    as_of = pd.Timestamp("2026-12-18")
    syms = [f"SYM{i:02d}" for i in range(6)]
    pd.DataFrame(
        {
            "date": [as_of] * len(syms),
            "symbol": syms,
            "fwd_open_1": [0.01] * len(syms),
            "raw_log_dv_20d": [18.5] * len(syms),
            "pred_lgb_mono": np.linspace(-0.2, 0.3, len(syms), dtype=np.float32),
            "pred_cat_mono": np.linspace(-0.1, 0.25, len(syms), dtype=np.float32),
        }
    ).to_parquet(cache_dir / "pred_monotone_trees.parquet", index=False)
    panel_df = pd.DataFrame(
        {
            "date": [as_of] * len(syms),
            "symbol": syms,
            "close": np.linspace(50.0, 120.0, len(syms)),
            "beta_spy_60": [1.05] * len(syms),
            "fip_cont_60d": np.linspace(-0.1, 0.2, len(syms)),
            "idio_mom_120d": np.linspace(-0.05, 0.3, len(syms)),
            "fb_sent_20d": np.linspace(-0.2, 0.4, len(syms)),
            "fb_sent_accel": [0.05] * len(syms),
            "earn_pead_score": [0.1] * len(syms),
            "m5_amihud_20d_fill": np.linspace(0.01, 0.06, len(syms)),
            "anal_fb_60d": np.linspace(-0.1, 0.3, len(syms)),
        }
    )
    panel_df.to_parquet(cache_dir / "us_apex_panel.parquet", index=False)
    pd.DataFrame(
        {"spy_above_sma200": [0.04], "spy_sma50_200": [0.02], "spy_mom_20d": [0.03], "spx_breadth_200": [0.62], "gld_mom_60d": [0.05]},
        index=pd.DatetimeIndex([as_of]),
    ).to_parquet(cache_dir / "market_state.parquet")

    out_json = tmp_path / "rec.json"
    monkeypatch.setattr(rec, "CACHE_DIR", cache_dir)

    # 1) Default: fail-closed when pred_master_gate.parquet is missing
    monkeypatch.setattr(sys, "argv", ["us_apex_recommend.py", "--k", "3", "--json-out", str(out_json)])
    with pytest.raises(FileNotFoundError, match="pred_master_gate.parquet"):
        rec.main()
    assert not out_json.exists()

    # 2) Explicit degraded opt-in records degraded=True & missing_pred_master_gate
    monkeypatch.setattr(
        sys,
        "argv",
        ["us_apex_recommend.py", "--k", "3", "--json-out", str(out_json), "--allow-missing-master-gate"],
    )
    rec.main()
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["degraded"] is True
    assert "missing_pred_master_gate" in saved["degraded_reasons"]

    # 3) All-NaN zero_ml_rule column must fail-closed instead of ranking all-NaN into constant 0.5
    bad_panel = panel_df.copy()
    bad_panel["idio_mom_120d"] = np.nan
    bad_panel.to_parquet(cache_dir / "us_apex_panel.parquet", index=False)
    with pytest.raises(RuntimeError, match="zero_ml_rule"):
        rec.main()


def _expand_braces(pattern: str) -> list[str]:
    """Expand a single `{a,b,c}` brace group in a relative path pattern."""
    import re

    m = re.search(r"\{([^{}]+)\}", pattern)
    if not m:
        return [pattern]
    prefix, suffix = pattern[: m.start()], pattern[m.end() :]
    results: list[str] = []
    for opt in m.group(1).split(","):
        results.extend(_expand_braces(f"{prefix}{opt.strip()}{suffix}"))
    return results


def test_agent_docs_map_and_custom_doc_links_valid() -> None:
    """Root agent guides must index `docs/AGENT_MAP.md`, custom docs must have zero dead links, and AGENT_MAP backtick qlib paths must exist."""
    import re

    agent_map = QLIB_ROOT / "docs" / "AGENT_MAP.md"
    assert agent_map.is_file(), "Missing docs/AGENT_MAP.md"
    map_text = agent_map.read_text(encoding="utf-8")
    for mod in CUSTOM_MODULE_DIRS:
        assert f"`{mod}/`" in map_text, f"docs/AGENT_MAP.md must document custom directory {mod}/"

    # Verify every backtick-referenced qlib script/module/directory path in docs/AGENT_MAP.md exists on disk.
    qlib_top_prefixes = tuple(f"{d}/" for d in (*CUSTOM_MODULE_DIRS, "scripts", "tests", "docs"))
    missing_map_paths: list[str] = []
    checked_count = 0
    for m in re.finditer(r"`([^`\n]+)`", map_text):
        span = m.group(1).strip()
        tokens = span.split()
        if not tokens:
            continue
        # Handle `python -m pkg.mod ...` and `python dir/script.py ...`
        if tokens[0] == "python" and len(tokens) >= 2:
            if tokens[1] == "-m" and len(tokens) >= 3:
                mod_rel = tokens[2].replace(".", "/")
                candidates = [QLIB_ROOT / f"{mod_rel}.py", QLIB_ROOT / mod_rel / "__init__.py", QLIB_ROOT / mod_rel / "__main__.py"]
                checked_count += 1
                if not any(c.exists() for c in candidates):
                    missing_map_paths.append(f"`{span}` -> module {tokens[2]} not found")
            elif tokens[1].startswith(qlib_top_prefixes):
                checked_count += 1
                if not (QLIB_ROOT / tokens[1]).exists():
                    missing_map_paths.append(f"`{span}` -> {tokens[1]} not found")
            continue

        # Handle direct repo-relative paths (including `{a,b}` brace groups) under qlib custom/scripts/tests/docs prefixes.
        first = tokens[0].rstrip(".,;:")
        if first.startswith(qlib_top_prefixes) and "*" not in first and "<" not in first:
            for expanded in _expand_braces(first):
                # Runtime output artifact paths like `us_apex/latest_recommendation.json` may not exist in a fresh git checkout;
                # enforce strict existence for all directories, `.py`, `.sh`, `.md` scripts/modules/docs.
                if expanded.endswith(("/", ".py", ".sh", ".md")):
                    checked_count += 1
                    if not (QLIB_ROOT / expanded).exists():
                        missing_map_paths.append(f"`{span}` -> {expanded} not found")

    assert checked_count >= 45, f"Expected >=45 verified qlib paths in docs/AGENT_MAP.md, got {checked_count}"
    assert not missing_map_paths, "Non-existent qlib paths in docs/AGENT_MAP.md:\n" + "\n".join(missing_map_paths)

    for root_doc_name in ("GEMINI.md", "CLAUDE.md", "AGENTS.md"):
        doc_p = QLIB_ROOT / root_doc_name
        assert doc_p.is_file(), f"Missing root agent guide: {root_doc_name}"
        txt = doc_p.read_text(encoding="utf-8")
        assert "docs/AGENT_MAP.md" in txt, f"{root_doc_name} must index docs/AGENT_MAP.md"

    checked_docs = (
        "GEMINI.md",
        "CLAUDE.md",
        "AGENTS.md",
        "docs/AGENT_MAP.md",
        "docs/superpowers/README.md",
        "docs/cn_data_hub_architecture.md",
        "docs/cn_data_hub_runbook.md",
        "docs/RESEARCH_NOTES.md",
        "cn_data_hub/v2/AUDIT_REPORT.md",
        "cn_limit_lab/audit/HUB_V2_STRATEGY_CONVERGENCE.md",
    )
    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    dead_links: list[str] = []
    for rel_doc in checked_docs:
        dp = QLIB_ROOT / rel_doc
        assert dp.is_file(), f"Missing custom doc {rel_doc}"
        src = dp.read_text(encoding="utf-8")
        assert "worktrees/qlib/" not in src, f"Stale worktree path in {rel_doc}"
        for m in link_re.finditer(src):
            target = m.group(1).strip()
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path_part = target.split("#", 1)[0]
            if not path_part:
                continue
            resolved = (dp.parent / path_part).resolve()
            if not resolved.exists():
                dead_links.append(f"{rel_doc} -> {target}")
    assert not dead_links, "Dead links in custom docs:\n" + "\n".join(dead_links)
