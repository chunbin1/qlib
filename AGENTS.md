# Coding Agent Quickstart & Guardrails (`AGENTS.md`)

1. **Read First**: [`docs/AGENT_MAP.md`](docs/AGENT_MAP.md) — authoritative map of all 13 custom research/production directories, post-close & 09:35 morning entrypoints, Colab retrain scripts, and `qlib -> cb-quant` Parquet/JSON contracts (paired with [`GEMINI.md`](GEMINI.md) and [`CLAUDE.md`](CLAUDE.md)).
2. **Ownership & Isolation**:
   - Do **not** modify upstream Microsoft `qlib/` core framework packages or upstream Sphinx docs (`docs/{FAQ,advanced,changelog,component,developer,hidden,introduction,reference,start}/`).
   - Never mutate `~/.qlib/` production caches during unit tests (always isolate in `tmp_path`).
   - Never run `uv run` inside `qlib` (no `uv.lock` in this repo); invoke `/Users/lee/code/qlib/.venv/bin/python` directly.
   - Never use `sys.path.insert(0, str(REPO_ROOT))`; check `importlib.machinery.EXTENSION_SUFFIXES` to preload compiled `qlib.data._libs.rolling` when running inside an uncompiled git worktree.
3. **Compute Redline (Colab First)**:
   - Never run multi-fold training, hyperparameter sweeps, or full-history feature rebuilds on local Mac. Dispatch heavy compute to Colab (`agy-colab-panel`) and delete the runtime immediately after pulling artifacts.
   - On macOS, always export `KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1` (`n_jobs=0` for PyTorch DataLoader) when running lightweight tests mixing `lightgbm` and `torch`.
4. **Causality, Fail-Closed & I/O Invariants**:
   - **Fail-Closed**: Zero bare `except:` and zero silent `except Exception: pass/continue/return` in production paths; missing features/weights or stale upstream bars must raise immediately (no silent `0.0` / `0.5` fallback).
   - **Zero Silent Hardcoding**: Never silently hardcode ticker/sector/contract mappings, FX rates, placeholder constants, or heuristic thresholds; any hardcoded item or fallback seed MUST be explicitly disclosed to the user upfront.
   - **Append-Only & PIT**: Live prediction ledgers must default to `keep="first"` Append-Only and reject `<= train_end` / `<= valid_end + purge` in-sample overwrites.
   - **Explicit Timezones & Atomic Writes**: Zero naive `datetime.now()` / `date.today()` / `pd.Timestamp.now()` across all 13 custom modules (explicit `ET` / `CN_TZ` / `HK_TZ` / `UTC` enforced via AST test); write all disk artifacts via `PID+TID` `.tmp` + `os.replace` with `BaseException` cleanup; set `timeout=` on all `subprocess` calls; keep production scripts `<= 1,800` lines.
5. **Pre-Commit Gate** (use Simplified Chinese for commit messages and replies):
   - Run the `ruff check` and lightweight `pytest` commands in [`docs/AGENT_MAP.md`](docs/AGENT_MAP.md#62-提交前必跑验证门禁秒级完成零重算力) and ensure 100% pass before committing.
