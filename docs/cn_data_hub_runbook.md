# cn_data_hub v1 Operational Runbook

> [!NOTE]
> For the current Hub-v2 bitemporal data lake (`~/.qlib/hub_v2`, `python -m cn_data_hub.v2.cli`) and full cross-repo artifact contracts, see [`docs/AGENT_MAP.md`](./AGENT_MAP.md). This runbook covers the v1 `ProviderChain` pipelines (`star_picker` & `daily_picker`).

Unified A-share data layer powering `star_picker` (`cn_data_full` STAR Market) and `daily_picker` (`baostock_csi300` / `cn_data_csi300`) with zero BaoStock dependency.

---

## 1. Provider Chain & Credentials

Default chain order (override via `CN_DATA_HUB_PROVIDERS`, e.g. `CN_DATA_HUB_PROVIDERS=tencent` or `hithink,tencent`):

| Capability | Primary | Fallback 1 | Fallback 2 |
|---|---|---|---|
| Final daily bars (`daily_bars`) | Hithink (`daily-k-10d` dump if gap ≤ 7 trading days, else `historical-batch`) | Tencent `newfqkline/get` | Tushare (if configured) |
| Corp actions → `preclose` | Hithink `adjustment-factors` dump | Tencent `row[6]` (`FHcontent`/`fh_sh`) | Tencent `qfq` ratio (flagged) |
| Trading calendar (`trading_days`) | Final `SH000300` bars from the bars chain | — | — |
| Same-day provisional bar (`snapshots`) | Tencent `qt.gtimg.cn` (`ts >= 15:00`) | Hithink snapshot | — |
| STAR universe / names / ST / IPO `list_date` | Hithink `/meta/tickers/list` | Tencent `qt.gtimg.cn` range scan (`sh688/689`) | — |
| CSI300 constituents | AkShare `index_stock_cons_csindex("000300")` | Local `instruments/csi300.txt` (`stale=True`) | — |

### Credential setup (never commit or log keys / presigned URLs)
- **Hithink Financial-API** (optional primary): set env `HITHINK_FINANCE_API_KEY`, or store `HITHINK_FINANCE_API_KEY=...` in `~/.config/hithink-finance/credentials.env` (`chmod 600`).
- **Tencent / AkShare csindex**: zero auth required. If Hithink is unconfigured or returns auth/quota errors (`2001/2003/2004`), the chain automatically fails over to Tencent `newfqkline` and logs a secret-free warning.
- **Tushare Pro** (optional): install `tushare` and set `TUSHARE_TOKEN`.

---

## 2. Daily Commands (Preserved Legacy CLI)

```bash
# STAR Market incremental update
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 \
  /Users/lee/code/qlib/.venv/bin/python star_picker/update_star_data.py \
  --date 2026-12-14 [--no-tencent-patch] [--discover-new]

# STAR Market daily picks
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 \
  /Users/lee/code/qlib/.venv/bin/python star_picker/star_recommend.py \
  --date 2026-12-14 [--skip-fetch] [--no-tencent-patch]

# CSI300 daily update + recommendations
./daily_picker/run.sh --date 2026-12-14 [--skip-fetch] [--no-tencent-patch]
```

To force a specific provider order for diagnostics or failover testing:
```bash
CN_DATA_HUB_PROVIDERS=tencent \
  /Users/lee/code/qlib/.venv/bin/python star_picker/update_star_data.py --date 2026-12-14
```

---

## 3. Shadow-Mode Verification (Pre-Cutover & Forward Shadow)

Shadow runs copy production stores read-only into `~/.qlib/cn_data_hub_shadow/<run_id>/`, rewind to `--anchor`, replay to `--target`, and run strict numerical & corp-action checks without touching any live store.

```bash
# Full shadow replay with Hithink primary + Tencent cross-checker + corp-action gate
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 \
  /Users/lee/code/qlib/.venv/bin/python -m cn_data_hub.shadow \
  --stores star,csi300 \
  --anchor 2026-12-03 \
  --target 2026-12-14 \
  --providers hithink,tencent \
  --corp-actions

# Zero-key Tencent-only fallback verification
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 \
  /Users/lee/code/qlib/.venv/bin/python -m cn_data_hub.shadow \
  --stores star,csi300 \
  --anchor 2026-12-03 \
  --target 2026-12-14 \
  --providers tencent \
  --corp-actions
```

Artifacts written to `~/.qlib/cn_data_hub_shadow/<run_id>/`:
- `shadow_report.json` — machine-readable check results & metrics (`verdict: "PASS" | "FAIL"`)
- `shadow_report.md` — human-readable summary

### Pass Criteria
- **I1 (No history rewrite)**: float32 bytes `<= anchor` identical to production.
- **Calendar overlap**: identical trading dates over `(anchor, prod_official_end]`.
- **Prices**: rel err `<= 1e-5` on `>= 99.5%` of cells (`100%` on `close`).
- **Factor**: rel err `<= 1e-6`, factor event parity.
- **Volume**: rel err `<= 1e-3`, **0 unit-flip cells** (STAR shares vs Main lots).
- **CSI300 Raw VWAP**: `vwap = amount / volume` stays in raw price scale on all rows. Legacy prod rows corrupted by the old hfq-scaled Tencent patch (including `2026-12-14` and ~61 SZ codes on `2026-12-08..11`) are reported explicitly under **Prod Defects Fixed** when rewritten to raw `vwap`.
- **Corp-action replay (§7.5)**:
  - STAR: `SH688617@2025-06-19`, `SH688036@2026-08-31`, `SH688271@2026-09-09`. Note on tolerance: the hub reproduces the exact SSE exchange ex-rights factor jump to float32 precision (`~1e-8`); comparison against pre-Nov-2026 `cn_data_full` uses `5e-5` (instead of §7.5 nominal `1e-6`) because the pre-Nov-2026 community base dump carries ~`1e-5–2.5e-5` 2-decimal historical hfq quantization jitter.
  - CSI300: 5 BaoStock-origin 2026 dividend events (`SH600519@2026-06-26`, `SH600036@2026-07-10`, `SH601318@2026-06-10`, `SH600900@2026-07-17`, `SZ000858@2026-07-16`), checked strictly at `rel <= 1e-5` (empirically `~1e-8`).
- **Freshness**: sandbox calendar reaches `--target` (e.g. `2026-12-14`).

---

## 4. Production Cutover & Rollback (User-Approved Only)

Before enabling production writes on live stores:
1. Confirm ≥ 3 trading days of green forward shadow runs across both `hithink,tencent` and `tencent` orderings.
2. Create an APFS clone backup of touched production paths (never touch `small_cap_cache/`):
   ```bash
   TS=$(date +%Y%m%d_%H%M%S)
   BK="$HOME/.qlib/backups/cn_data_hub_cutover_$TS"
   mkdir -p "$BK"
   cp -cR ~/.qlib/qlib_data/cn_data_full/calendars "$BK/cn_data_full_calendars"
   cp -cR ~/.qlib/qlib_data/cn_data_full/instruments "$BK/cn_data_full_instruments"
   cp -cR ~/.qlib/stock_data/baostock_csi300 "$BK/baostock_csi300"
   cp -cR ~/.qlib/qlib_data/cn_data_csi300 "$BK/cn_data_csi300"
   ```
3. Run the updaters under `StoreLock`.
4. Verify `diff_full_store` / `diff_csi300_store` against the backup confirms bit-identical history `<= anchor`.
5. Retain backup for 14 days. Rollback = stop scheduled runs and restore from `$BK`.

---

## 5. Troubleshooting

| Symptom | Cause | Action |
|---|---|---|
| `StoreLockTimeout` | Another updater process holds `.cn_data_hub.lock` | Check holder PID/argv printed in the exception. Wait for completion or confirm PID is dead before retrying (fcntl locks auto-release on process exit). |
| `provider_disagreement` warning | Primary & secondary differed on >10% of cross-check sample | Hub automatically re-fetched the full batch from secondary. Inspect `meta.warnings` and provider health. |
| `Recovering from interrupted commit` | Previous run crashed mid-commit (`commit_in_progress` present) | Automatic recovery: pipeline re-syncs from `official_end_date` with `truncate_after_anchor=True` and clears marker on completion. |
| `anchor_mismatch` / `volume_postcondition_failed` | Single code had vendor price/unit anomaly | Code is added to `meta.failed_codes` without modifying its history; `official_end_date` holds until next clean run heals it. |
| `CalendarGapError` | Confirmed trading date fell inside existing calendar range | Aborts before any write to prevent bin index shifts. Inspect `calendars/day.txt` vs `SH000300` history. |
| `csi300_constituents_stale` | AkShare csindex unreachable | Pipeline safely fell back to local `instruments/csi300.txt` active constituents; next run refreshes automatically. |
| Hithink `code=4001` or `2001/2003/2004` | Rate limit or invalid/expired API key | `4001` retries with 1s/2s/4s backoff; auth errors automatically fail over to Tencent `newfqkline` and log once. Rotate key in `~/.config/hithink-finance/credentials.env`. |

---

## 6. Phase 2 Evolution Note (`small_cap_v2` & `hub_v2`)

`small_cap_v2` panel updates (`cn_data_hub/pipelines/micro_panels.py`) and the unified Hub-v2 bitemporal store (`cn_data_hub/v2/`) have since been delivered; see [`docs/AGENT_MAP.md`](./AGENT_MAP.md) for active production entrypoints.
