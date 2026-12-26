"""AST-based code quality guardrails for Qlib custom research & production modules."""
from __future__ import annotations

import ast
from pathlib import Path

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
    "us_apex/_refresh_*.py",
    "cn_limit_lab/_live_signals_*.py",
    "small_cap_v2/_export_v2_*.py",
)

MAX_PRODUCTION_SCRIPT_LINES = 1800


def _iter_custom_python_files() -> list[Path]:
    files: list[Path] = []
    for rel_dir in CUSTOM_MODULE_DIRS:
        base = QLIB_ROOT / rel_dir
        assert base.is_dir(), f"Missing expected custom module directory: {rel_dir}"
        files.extend(sorted(base.rglob("*.py")))
    return files


def _iter_production_script_files() -> list[Path]:
    seen: set[Path] = set()
    files: list[Path] = []
    for rel in PRODUCTION_DAILY_SCRIPTS:
        path = QLIB_ROOT / rel
        assert path.is_file(), f"Missing expected production script: {rel}"
        if path not in seen:
            seen.add(path)
            files.append(path)
    for pattern in PRODUCTION_SPLIT_MODULE_GLOBS:
        matched = sorted(QLIB_ROOT.glob(pattern))
        assert matched, f"Expected at least one split module matching {pattern!r}"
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


def test_production_scripts_have_no_silent_broad_except() -> None:
    """Production refresh & live-signal entrypoints and their split modules must never silently swallow Exception/BaseException."""
    violations: list[str] = []

    for path in _iter_production_script_files():
        rel = path.relative_to(QLIB_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)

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

    assert not violations, (
        "Silent broad `except (Exception|BaseException): pass|continue|return` found in production scripts:\n"
        + "\n".join(violations)
    )


def test_production_scripts_stay_within_line_limit() -> None:
    """Production daily refresh & live-signal entrypoints and split submodules must stay <= 1,800 lines."""
    oversized: list[str] = []

    for path in _iter_production_script_files():
        rel = path.relative_to(QLIB_ROOT).as_posix()
        line_count = len(path.read_text(encoding="utf-8").splitlines())
        if line_count > MAX_PRODUCTION_SCRIPT_LINES:
            oversized.append(f"{rel}: {line_count} lines > {MAX_PRODUCTION_SCRIPT_LINES}")

    assert not oversized, (
        f"Production scripts exceeding {MAX_PRODUCTION_SCRIPT_LINES}-line ceiling:\n"
        + "\n".join(oversized)
    )
