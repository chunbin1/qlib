# cn_data_hub — Unified A-share Data Layer (Design v1)

- Branch / worktree: `feat/cn-data-hub` @ `/Users/lee/.gemini/antigravity/worktrees/qlib/feat_cn_data_hub` (forked from `my-research` `24f118f`)
- Author: architect (swarm) · Date: 2026-12-15
- Status: **Approved for Wave 2 implementation** (Phase 1); Phase 2 is interface/documentation only.
- Evidence base: board #8, #9 (probe-sources live benchmarks), Hithink live probe (§3.4), and read-only inspection of production stores (§1.3).

> [!IMPORTANT]
> Hard safety rules for every Wave 2 worker: never edit `/Users/lee/code/qlib` main tree (esp. `small_cap/`, `small_cap_v2/`); never write to `~/.qlib/qlib_data/cn_data_full/**`, `~/.qlib/qlib_data/cn_data_csi300/**`, `~/.qlib/stock_data/baostock_csi300/**`, `~/.qlib/qlib_data/cn_data_full/small_cap_cache/**`, `/Users/lee/code/cb-quant/data/**`. All tests use `tmp_path`; shadow runs write only under `~/.qlib/cn_data_hub_shadow/<run_id>/`. Never print/log `HITHINK_FINANCE_API_KEY`, `TUSHARE_TOKEN`, or Hithink presigned S3 URLs. No service restarts, no QMT.

---

## 1. Audit of current pipelines

### 1.1 Pipelines

| # | Entry | Sources | Store (format) | Status |
|---|---|---|---|---|
| P1 | `daily_picker/csi300_recommend.py::update_csi300_data` (via `daily_picker/run.sh`) | BaoStock `query_hs300_stocks` + `query_history_k_data_plus(adjustflag=1)`; Tencent `qt.gtimg.cn` same-day patch | CSV `~/.qlib/stock_data/baostock_csi300/*.csv` → `scripts/dump_bin.py dump_all` → `~/.qlib/qlib_data/cn_data_csi300` | Degraded: BaoStock banned; survives on local constituents + Tencent single-day patch. **12-14 rebalance not applied** (constituents frozen). |
| P2 | `star_picker/update_star_data.py::update_star_data` (via `star_recommend.py`) | BaoStock `adjustflag=3` + `preclose`, `query_all_stock` (IPO discovery); Tencent `qt.gtimg.cn` same-day patch | Direct `.day.bin` write into `~/.qlib/qlib_data/cn_data_full` (STAR only, 10 fields) | **Broken since 12-14** (root cause §1.2). |
| P3 | `small_cap/update_micro_data.py` | Tencent `newfqkline/get` (raw + `row[6]` corp actions, qfq fallback), `qt.gtimg.cn`, AkShare (names/ST/yjbb) | Parquet panels `cn_data_full/small_cap_cache/` + OOS preds | Healthy (`official_end_date=2026-12-14`). **Out of scope for Phase 1 — active research.** |

Consumers (`/Users/lee/code/cb-quant/src/cb_quant`, read-only for us):
- `qlib_cn.py` → subprocess `daily_picker/run.sh` (cwd = qlib repo); reads picks CSV/MD, CSV dir `~/.qlib/stock_data/baostock_csi300` (env `CBQ_QLIB_CSV_DIR`), `cn_data_csi300`.
- `qlib_star.py` → subprocess `star_picker/star_recommend.py --out-dir … [--skip-fetch] [--date]`; reads `picks_<d>.{csv,meta.json}`, `cn_data_full` calendar, falls back to `cn_data_csi300/calendars/day.txt`.
- `qlib_micro.py` → `small_cap/run.sh`.
- `qmt_auto.py` → schedules `run_pick_once` at 17:00 / 17:15 (V3 slot) per strategy, retries on failure.
- **Contract we must preserve:** CLI flags of `run.sh` / `star_recommend.py` (incl. `--no-tencent-patch`), store paths, file formats, return-dict keys printed into reports/meta (§6.4). No cb-quant change is needed in Phase 1.

### 1.2 Root cause of the 2026-12-14 STAR failure (confirmed, board #8/#9)
1. `.star_updater_meta.json`: `official_end_date=2026-12-10`, `patched_dates=[2026-12-11]`; calendar tail `2026-12-11`.
2. 12-14 17:05: BaoStock `10001011 黑名单用户` → `prev_official_date` stays `2026-12-10`.
3. Tencent patch continuity check (L869/L887) anchors on `prev_official_idx` (12-10) instead of the last written bar (12-11). Tencent `pre_close` = 12-11 close → 0/5 within 0.5% (diffs −0.99%…+3.84%) while 5/5 match 12-11 at 0.000%. Patch skipped.
4. `tencent_error` empty → misleading `Tencent=无有效收盘快照`.

Design consequence: the single-day patch model cannot survive ≥2 consecutive days without an "official" source. cn_data_hub replaces it with a **multi-day, gap-healing bars source** (Hithink dump / Tencent `newfqkline`) and keeps snapshots only for the same-evening provisional bar, with the anchor rule fixed (§4.6).

### 1.3 Production store conventions (verified read-only)

**cn_data_full (STAR writer, 10 fields)** — `sh688617` tail: `close≈2.55, factor=0.00836355, adjclose≈655.3, volume≈1.29e6, amount≈330352`.
- `$open/$high/$low/$close/$vwap = raw × factor`
- `$factor[t] = factor[t-1] × prev_raw_close / preclose[t]` iff `|preclose − prev_raw_close| / prev_raw_close > 1e-4`, else carried
- `$volume = raw_shares / 100 / factor`; `$amount = amount_yuan / 1000` (千元, unadjusted)
- `$adjclose = $close × adj_scale` (adj_scale from anchor: `adjclose/close`)
- `$change = raw_close[t]/raw_close[t-1] − 1` (raw, not adjusted — legacy, keep)
- New stock: `factor0 = 1/first_close`, `adj_scale = first_close`.
- Calendar is shared by the whole store; non-STAR stocks end at `2026-11-30` (4,967 instruments) — unchanged by Phase 1.
- `instruments/star_market.txt` start = 6th bar (skip IPO 5d); `all.txt` start = 1st bar.

**cn_data_csi300 (CSV → dump_all)** — `SH600519` CSV: `date,open,high,low,close,volume,vwap,factor`.
- OHLC = BaoStock **hfq** (multiplicative "涨跌幅复权": `hfq[t] = hfq[t-1] × raw[t]/preclose[t]`), `factor = 1.0`, `volume = raw shares` (unadjusted).
- **`vwap = amount_yuan / raw_shares` = RAW (unadjusted) price** on every BaoStock row (e.g. 12-11: close 11825.99 vs vwap 1535.91).
- `SH000300`: raw (adjustflag 3), volume shares.

> [!WARNING]
> **Latent production defect:** the Tencent patch path scales vwap by the hfq ratio (`vwap × scale`) — 12-14 row `vwap=11840.87` vs raw 1535.91 the day before. Models were trained on years of raw-vwap history (`VWAP0 = $vwap/$close ≈ 0.13` for Moutai), so every Tencent-patched day injects a feature shock into Alpha158 vwap features. `test_tencent_patch_scales_vwap_with_post_adjust_factor` enshrines the bug. **Decision:** cn_data_hub writes **raw vwap** for all csi300 rows (legacy BaoStock convention); the existing 12-14 row is rewritten on the first hub run. That test must be inverted by coder-migrate.

---

## 2. Goals / non-goals

Goals (Phase 1): zero BaoStock dependency (not even an import); a single provider chain with automatic failover; exact continuity with existing `.day.bin`/CSV history (no history rewrite, no level shift); multi-day gap healing; correct STAR share-vs-lot handling; IPO/ST discovery without BaoStock; CSI300 constituents without BaoStock; fetch-then-commit with lock + atomic writes + crash recovery; shadow verification before production; identical CLI/return contracts.

Non-goals (Phase 1): touching `small_cap/`, `small_cap_v2/`, `small_cap_cache/`; refreshing non-STAR stocks in `cn_data_full` (Phase 3); cb-quant changes; minute data.

---

## 3. Provider decision (empirical)

### 3.1 Evidence summary

| Source | Auth | Latency (measured) | Accuracy vs prod | Multi-day | STAR volume | Corp actions | Verdict |
|---|---|---|---|---|---|---|---|
| BaoStock | — | login fails 1.08s `10001011` | — | — | — | — | **Removed** |
| Tencent `newfqkline/get` (`day`) | none | 30 STAR in 0.21s @16 thr → ~4.4s / 617 STAR, ~2.2s CSI300 | **5/5 exact** close/volume/amount on 12-10 (BaoStock-origin) & 12-11 | yes (window ≤320 bars/request) | **shares** (Main/ChiNext lots) | `row[6]` `{FHcontent, fh_sh, cqr, djr}` | **Zero-key backbone + always-on cross-checker** |
| Tencent `qt.gtimg.cn` | none | 5 codes 0.11s; 1,998-code range scan 0.37s | exchange `pre_close` exact | latest day only | STAR shares / others lots | — | Same-day provisional bar, names/ST, STAR universe scan |
| Hithink Financial-API | `X-api-key` (configured) | whole-market 10d dump **2.24s** (55,776 rows / 5,582 symbols / 618 STAR); adj-factors dump 0.87s; calendar 0.09s; tickers 0.07s/1000 | **100% exact** OHLC/volume/turnover on 688617, 688009, 601328 (12-10/11/14) vs prod & Tencent | `daily-k-10d` dump (whole market, 10 days, excludes intraday) / full `daily-k` dump / `historical-batch` (≤10 codes) | **shares uniformly** (all boards) | `adjustment-factors` dump 57,982 events, per-share units verified | **Primary (key present, live-verified)** |
| AkShare `index_stock_cons_csindex("000300")` | none | 0.35s, 300 rows, as-of 2026-12-14 | official csindex file | — | — | — | **CSI300 constituents primary** |
| Tushare Pro | token | not installed / no token | — | — | — | — | Optional pluggable slot (disabled) |

### 3.2 Chains (default order, env-overridable via `CN_DATA_HUB_PROVIDERS=hithink,tencent[,tushare]`)

| Capability | Primary | Fallback 1 | Fallback 2 | Fail mode |
|---|---|---|---|---|
| Final daily bars (stocks + index) | Hithink (`daily-k-10d` dump if gap ≤ 7 trading days else `historical-batch`) | Tencent `newfqkline` | Tushare (if configured) | per-code failure → `failed_codes`, don't advance `official_end_date` |
| Corp actions → `preclose` | Hithink `adjustment-factors` dump | Tencent `row[6]` parse | Tencent `qfq` ratio (2-dec, flagged) | unresolved event → code fails (never write a guessed factor) |
| Trading calendar (final dates) | Final `SH000300` bars from the bars chain | — | — | cannot confirm → no calendar append |
| Trading-day schedule (is `target` a session?) | Hithink `/calendar/trading-days` (includes today) | Tencent post-close `SH000300` snapshot | — | unknown → no provisional patch |
| Same-day provisional bar | Tencent `qt.gtimg.cn` (ts ≥ 15:00, date == target) | Hithink snapshot | — | skip patch (local stays at last final) |
| STAR universe / names / ST / list_date | Hithink `/meta/tickers/list?asset_type=a-share` (name incl. ST/退, `list_date`, `end_date`) | Tencent `qt.gtimg.cn` range scan `sh688001–999, sh689001–999` (625 named, 0.37s) | AkShare `stock_info_a_code_name` | keep last known universe |
| CSI300 constituents | AkShare csindex | Hithink (if endpoint exists) | local `instruments/csi300.txt` active set (warn, `constituents_stale=True`) | never empty |

Cross-validation (always on when ≥2 bar providers are available): after the primary returns, the chain re-fetches a deterministic sample (`min(20, n)` codes, always including `SH000300` and any code with a corp action in the window) from the secondary and compares final bars on overlapping dates: `|Δclose|/close ≤ 1e-4` and `|Δvolume_shares|/volume ≤ 1e-3`. If >10% of sampled cells disagree → primary marked unhealthy for this run, the **whole batch is re-fetched from the secondary**, and `meta.warnings` records `provider_disagreement`. Disagreement is never silently averaged.

### 3.3 Why Tencent is not demoted to "patch-only"
`newfqkline` reproduced BaoStock-origin history exactly on the probe sample, heals multi-day gaps, carries corp-action metadata, and costs ~4s for the whole STAR board. It therefore is a first-class final-bar provider, not just a patcher. Hithink is primary when present because it adds an independent, contractually-served feed (whole-market dump in 1–2 HTTP calls, structured corp-action table, uniform share units); Tencent then acts as the zero-key fallback **and** the cross-checker, so neither source is trusted alone when both are up.

### 3.4 Hithink live results (board #12, auth `code=0` on all endpoints)
- `daily-k-10d` dump: sign 0.13s + 1.05 MB download 2.11s; cols `thscode, currency, interval, adjusted='none', date_ms(int64), open_price, high_price, low_price, close_price, volume, turnover (float64)`; dates 12-01…12-14; **12-14 finalized, 12-15 intraday absent**.
- Exact match: `688617.SH` volume `1419054/1076474/1210466` sh, turnover `435877676.23/…` yuan; `688009.SH`; main board `601328.SH` volume `178880251` **shares** (Tencent `1788803` lots; BaoStock-origin csi300 CSV `178880256` float32) → Hithink is the most precise volume/amount source (Tencent amount has 100-yuan granularity).
- `adjustment-factors` dump: 57,982 rows, `thscode, ticker, ex_date_ms, dividend_per_share, per_share_bonus, allotment_ratio, allotment_price, currency`; `688617.SH@2025-06-19 div=1.75 bonus=0.45` (= `10转4.5股,10派17.5元`), `688036.SH@2026-08-31 div=0.8`.
- Index historical `000300.SH`/`000688.SH`: 0.06–0.10s, **includes intraday today** → finality filter mandatory.
- Tickers list: 1000/page, ~6 pages; `name` (ST/退), `list_date`, `end_date`, `last_trade_date`.
- Calendar: 243 days, includes today (schedule, not finality).

Hithink fetch strategy: gap ≤ 7 trading days → `daily-k-10d` dump (one download serves STAR + CSI300 + index-free stocks); gap > 7 → `historical-batch` (≤10 codes/request, `adjust=none`) for affected codes, or Tencent kline. `SH000300` bars from `/api/a-share-index/prices/historical` (finality-filtered). If the dump lacks `target` (e.g. 17:00 run before vendor publishes today), the chain fills that tail per code from Tencent kline (final after 15:35) — see §5.1 `daily_bars` tail-fill rule.

Implementation must still treat Hithink as optional (provider `available()` is False without key; any envelope `code` other than `0/4001/3002` marks it unhealthy for the run).

Hithink implementation rules (independent of probe numbers):
- Key resolution: `HITHINK_FINANCE_API_KEY` env → else parse `~/.config/hithink-finance/credentials.env` (`KEY=VALUE`, quotes stripped). Never log the value; `repr()` of the provider must mask it.
- Envelope: HTTP 200 + `code`: `0` ok; `4001` → exponential backoff 1s/2s/4s (max 3); `3002` (not ready) → treat date as not-yet-final (no failover error); `2001/2003/2004` → `ProviderAuthError` (unhealthy, fail over, warn once).
- Presigned dump URLs: download into memory (`io.BytesIO` → `pd.read_parquet`), never persisted, never logged (log only `"dump:daily-k-10d rows=N"`).
- `thscode` `688617.SH` ↔ qlib `SH688617`; `date_ms` → `Asia/Shanghai` date.
- Mapping: `open_price/high_price/low_price/close_price → open/high/low/close`, `volume` (shares) → `volume`, `turnover` (yuan) → `amount`.
- `preclose` from `adjustment-factors`: `preclose = round_half_up_2((prev_close − dividend_per_share + allotment_price × allotment_ratio) / (1 + per_share_bonus + allotment_ratio))` on `ex_date`, else `prev_close`. (Units confirmed live: 688617 2025-06-19 `10转4.5股,10派17.5元` → `per_share_bonus=0.45`, `dividend_per_share=1.75`.) Multiple events on the same `ex_date` are summed per field before applying the formula.

---

## 4. Canonical schema & invariants

### 4.1 Raw bar frame (provider output; the only thing pipelines consume)
`cn_data_hub.schema.RAW_BAR_COLUMNS = ("date", "open", "high", "low", "close", "preclose", "volume", "amount", "pctChg", "source", "preclose_source", "is_final")`

| column | dtype | unit / rule |
|---|---|---|
| `date` | str | `YYYY-MM-DD`, Asia/Shanghai, strictly increasing, unique |
| `open/high/low/close` | float64 | raw (unadjusted) yuan |
| `preclose` | float64 | exchange ex-rights reference price for `date` (NaN only on IPO day) |
| `volume` | float64 | **shares** (never lots) |
| `amount` | float64 | yuan |
| `pctChg` | float64 | percent, informational (`(close/preclose−1)×100` if absent) |
| `source` | str | provider name, e.g. `hithink`, `tencent_kline`, `tencent_quote` |
| `preclose_source` | str | `exchange` (snapshot/vendor field) · `prev_close` (no event) · `corp_action` (computed) · `qfq_fallback` · `ipo` |
| `is_final` | bool | §4.6 |

This is a **superset of the old `fetch_baostock_bars_raw` frame**, so the legacy normalizer math is reused verbatim. Rows with `volume ≤ 0` or `close ≤ 0` are dropped by providers (suspended day ⇒ no row).

`Snapshot` dataclass: `code, name, date, timestamp (YYYYMMDDHHMMSS str), open, high, low, close, preclose, volume (shares), amount (yuan), pct_chg, is_post_close (bool)`; `to_legacy_quote()` returns the old dict (`name,date,open,high,low,close,pre_close,volume,amount,pct_chg,timestamp`) used by `compute_market_stats`.

`InstrumentInfo`: `code, name, list_date|None, is_st (name contains "ST" (upper) or "退"), board ∈ {star, chinext, main_sh, main_sz, bj, index}`.

### 4.2 Codes
Canonical = Qlib upper `SH688617`. Helpers: `to_tencent()` → `sh688617`, `to_ths()` → `688617.SH`, `from_ths()`, `from_csindex(code, exchange_cn)`, `is_star()` (`SH688*`/`SH689*`, 8 chars, digits), `board()`, `limit_pct()` (STAR/ChiNext 20, main 10, main-ST 5).

### 4.3 STAR share-vs-lot guard (all providers, unit-agnostic)
`normalize_volume_to_shares(code, raw_vol, close, amount_yuan, low, high) -> (shares, multiplier)`:
1. Indices (`SH000*`, `SZ399*`): Tencent lots → ×100 (provider-specific hint passed in).
2. For candidate multipliers `m ∈ (1, 100)` compute `vwap_m = amount / (raw_vol × m)`; pick the unique `m` with `low×0.995 ≤ vwap_m ≤ high×1.005` (fallback band `0.8·close ≤ vwap_m ≤ 1.2·close` when high/low missing).
3. If none or both fit → if `amount` missing: STAR → shares, others → lots (legacy default); else **reject the row** (`ValueError` → code fails).
4. Post-condition asserted in pipelines before writing: `low×0.99 ≤ amount/volume ≤ high×1.01`.
This subsumes the legacy `ratio > 20` heuristic and catches a vendor flipping units on any board.

### 4.4 Adjustment invariants
- **I1 (no history rewrite):** every value at calendar index `≤ anchor_idx` is preserved bit-for-bit (float32 bytes identical) in bins; CSV rows `≤ anchor_date` untouched.
- **I2 (cn_data_full factor chain):** `factor[t] = factor[t-1] × prev_raw_close / preclose[t]` iff rel gap > 1e-4 else equal; normalized fields per §1.3. Implemented once in `adjust.compute_full_normalized_bars(raw_bars, anchor)` (verbatim port of legacy `compute_normalized_bars`).
- **I3 (csi300 hfq chain):** `hfq_close[t] = hfq_close[t-1] × close[t] / preclose[t]`; `s[t] = hfq_close[t]/close[t]`; `open/high/low = raw × s[t]`; `volume = raw shares`; `vwap = amount/volume` (RAW, §1.3); `factor = 1.0`. Index rows: raw, `s = 1`. Implemented in `adjust.extend_hfq_rows(raw_bars, anchor_row)`.
- **I4 (derived preclose):** `ex_rights_preclose(prev_close, div_ps, bonus_ps, rights_ps, rights_px) = (prev_close − div_ps + rights_px×rights_ps)/(1+bonus_ps+rights_ps)` rounded half-up to 0.01 (exchange rule; matches the 2-decimal BaoStock `preclose` that produced historical factors). Snapshot/vendor `preclose` is used as-is (`exchange`).
- **I5 (unannotated split guard):** if `close[t]/close[t-1] < 1 − limit_pct − 0.02` (or > `1 + limit_pct + 0.02`) with no corp action and not within the first 5 bars after IPO → resolve via secondary provider's corp-action/qfq; unresolved → code fails for this run.
- **I6 (anchor sanity):** before chaining, the provider's raw close on `anchor_date` must match the store's anchor raw close (`close/factor` for full store; for csi300 compare provider `close` vs `hfq_close/s_anchor` where `s_anchor` = last stored ratio derived from previous provider row, else skip) within 0.2%; mismatch → code fails (indicates wrong anchor or vendor error), never silently rescaled.
- **New stocks:** full store: `factor0 = 1/first_close`, `adj_scale = first_close` (legacy). csi300 new constituent without CSV: seed history from `start_history` (2015-01-01 or listing) with `hfq[first] = close[first]` then I3. Level differs from BaoStock (which anchors at listing) but all features are scale-free ratios; recorded in meta `seeded_codes`.

### 4.5 Calendar & suspended days
- A date `d` is appended to a store calendar iff it is confirmed by a **final** `SH000300` bar from the bars chain, or (same-day only) by a post-close `SH000300` snapshot with `date == d`, `ts ≥ 150000`, `volume > 0`.
- Append-only: `d > cal[-1]`; a confirmed date that would be inserted in the middle aborts the run (`CalendarGapError`), no writes.
- Calendar append happens before bins (indices of existing dates never shift).
- Suspended stock: no provider row ⇒ NaN slot in bins (`pad_to_idx` = last confirmed index), no CSV row (dump_all pads). Suspended stocks stay active (end_date extended) as in legacy.
- Weekends/holidays never appended (bars-derived).

### 4.6 Finality & provisional bars (fixes §1.2)
- `now_cn = datetime.now(ZoneInfo("Asia/Shanghai"))`. A bar for `d` is **final** iff `d < today_cn`, or `d == today_cn` and `now_cn ≥ 15:35` and the provider marks it complete (Tencent kline: `row[9] != ''`; Hithink: present in dump/not `3002`). Intraday rows (`d == today_cn` before that) are dropped by providers.
- If after the bars chain `target_date` is a confirmed trading day but some/all codes lack a final bar for it, pipelines may write a **provisional** bar from snapshots (`allow_snapshot_patch=True`): recorded in `meta.patched_dates` (legacy key kept).
- **Anchor rule:** a provisional bar chains from the **last written bar** (final or provisional) — never from `official_end_date` when later dates exist. On every run, all dates in `patched_dates` are re-fetched and rewritten from the last *final* anchor (`truncate_after_anchor=True`), so provisional values never persist once finals exist.
- `official_end_date` advances only to the last date for which **all** active codes either have a final bar or are confirmed suspended (no provider row while `SH000300` has one) and `failed_codes` is empty.

### 4.7 Universe, ST, IPO
- STAR universe: `universe.discover_star_universe(chain)` → `{code: InstrumentInfo}` from Hithink tickers list (`list_date` gives the exact IPO start), falling back to the `qt.gtimg.cn` range scan (probe: 625 named, 624 trading vs 617 active). Run weekly (`DISCOVERY_INTERVAL_DAYS=7`) or `--discover-new`; names merged into `star_stock_names.json`.
- IPO onboarding: unknown code → fetch final bars from `listing − 0` (`start = today − 365d`), init via `factor0 = 1/first_close`; add to `all.txt` from bar 1, to `star_market.txt` from bar 6 (`IPO_SKIP_DAYS=5`), else keep in `meta.pending_ipos` (legacy semantics preserved).
- ST: `is_st` from latest names (`"ST" in name.upper() or "退" in name`); stored in names JSON only (bins carry no ST flag; picker logic unchanged).
- Delisted: never deleted; simply stops being active (legacy).

### 4.8 Locking, atomicity, crash recovery
- `io.StoreLock(root, name=".cn_data_hub.lock", timeout_sec=900, poll_sec=1.0)`: `fcntl.flock(LOCK_EX|LOCK_NB)` loop; after acquisition writes holder JSON `{pid, host, argv0, started_at}` into the lock file; raises `StoreLockTimeout` with the holder info. One lock per store root (`cn_data_full` root for STAR; csi300 CSV dir for P1, covering the CSV + dump into `cn_data_csi300`).
- Every file write: `tmp = .<name>.tmp.<pid>` in the same dir → `fsync` → `os.replace` (bins, CSV, txt, json). Leftover `.*.tmp.*` files older than 1h are cleaned at lock acquisition.
- **Fetch-then-commit:** all network I/O and validation complete in memory before the first write.
- Commit order: `meta.commit_in_progress = {target, started_at, dates}` → calendar → per-stock files → instruments → names → meta finalize (clear `commit_in_progress`, update `official_end_date/patched_dates/failed_codes/pending_ipos/sources`).
- Recovery: if `commit_in_progress` is present at start → log warning, re-sync from `official_end_date` with `truncate_after_anchor=True` (idempotent rewrite).
- Meta files keep legacy names & keys (`.star_updater_meta.json`; `.tencent_patched.json` `{dates}`) and add: `hub_version`, `sources: {date: provider}`, `warnings: [...]` (bounded 50), `last_run`, `seeded_codes`, `constituents_asof`.

---

## 5. Module layout & public API (frozen contract for Wave 2)

```
cn_data_hub/
  __init__.py            (core)   __version__ = "1.0.0"; re-export ProviderChain, RAW_BAR_COLUMNS
  schema.py              (core)   RAW_BAR_COLUMNS, Snapshot, InstrumentInfo, BarsResult, Constituents, validate_raw_bars(df) -> df
  codes.py               (core)   to_tencent/to_ths/from_ths/from_csindex/is_star/board/limit_pct/normalize_volume_to_shares
  io.py                  (core)   read_bin/write_bin_atomic/write_text_atomic/write_csv_atomic/read_calendar/write_calendar/
                                  read_instruments/write_instruments/load_json/save_json_atomic/StoreLock/StoreLockTimeout/cleanup_stale_tmp
  adjust.py              (core)   round_half_up/ex_rights_preclose/derive_preclose(rows, actions)/compute_full_normalized_bars/extend_hfq_rows/detect_unannotated_split
  calendar.py            (core)   cn_now()/is_bar_final(date, now, provider_final_flag)/confirm_trading_days(chain, start, end, target)
  universe.py            (core)   is_st_name/discover_star_universe(chain)/fetch_csi300_constituents(chain, local_fallback)
  chain.py               (core)   ProviderChain
  providers/__init__.py  (core)   build_default_providers(env=os.environ)
  providers/base.py      (core)   Provider Protocol, ProviderError, ProviderAuthError, ProviderNotReady, NotSupported, Capability
  providers/tencent.py   (core)   TencentProvider (kline raw + row[6] + qfq fallback, qt snapshot, range scan)
  providers/hithink.py   (core)   HithinkProvider (dumps + REST, credential loader, masked repr)
  providers/csindex.py   (core)   CsindexConstituentsProvider (lazy `import akshare`)
  providers/tushare.py   (core)   TushareProvider (lazy import; available() False if package/token missing)
  providers/fake.py      (core)   FakeProvider (in-memory bars/snapshots/universe/constituents, failure injection)
  pipelines/__init__.py  (migrate)
  pipelines/star_full.py (migrate) update_star_market(...) + store helpers (read_stock_anchor, merge_stock_bins, update_instruments)
  pipelines/csi300_csv.py(migrate) update_csi300_store(...)
  shadow/__init__.py     (migrate)
  shadow/sandbox.py      (migrate) build_sandbox(...)/rewind_full_store(...)/rewind_csi300_store(...)
  shadow/diff.py         (migrate) diff_full_store(...)/diff_csi300_store(...)/render_report(...)
  shadow/__main__.py     (migrate) `python -m cn_data_hub.shadow --stores star,csi300 --anchor 2026-12-03 --target 2026-12-14`
  tests/__init__.py, tests/conftest.py (core)
  tests/test_{codes,io,adjust,calendar,universe,chain,provider_tencent,provider_hithink,provider_fake}.py (core)
  tests/test_{pipeline_star_full,pipeline_csi300,shadow_diff}.py (migrate)
  tests/fixtures/ (core: tencent_kline_*.txt, tencent_quote_*.txt, hithink_*.parquet synthetic; migrate may add files prefixed `pipeline_` or `shadow_`)
```

### 5.1 Core signatures (coder-core MUST implement exactly; coder-migrate codes against these)

```python
# providers/base.py
class Capability(str, Enum): BARS="bars"; SNAPSHOT="snapshot"; CALENDAR="calendar"; UNIVERSE="universe"; CONSTITUENTS="constituents"
class Provider(Protocol):
    name: str
    capabilities: frozenset[Capability]
    def available(self) -> bool: ...                      # no network
    def fetch_bars(self, codes: Sequence[str], start: str, end: str, *, now: datetime | None = None) -> BarsResult: ...
    def fetch_snapshots(self, codes: Sequence[str]) -> dict[str, Snapshot]: ...
    def fetch_trading_days(self, start: str, end: str) -> list[str]: ...
    def fetch_universe(self, board: str = "star") -> dict[str, InstrumentInfo]: ...
    def fetch_constituents(self, index: str = "csi300") -> Constituents: ...
# unsupported capability -> raise NotSupported

# schema.py
@dataclass
class BarsResult:
    bars: dict[str, pd.DataFrame]        # code -> RAW_BAR_COLUMNS frame, final bars only, date-sorted, preclose filled
    failed: dict[str, str]               # code -> error text (no secrets)
    source_by_code: dict[str, str]
@dataclass(frozen=True)
class Constituents: codes: tuple[str, ...]; names: dict[str, str]; asof: str | None; source: str; stale: bool

# chain.py
class ProviderChain:
    def __init__(self, providers: Sequence[Provider], *, cross_check_sample: int = 20, now_fn: Callable[[], datetime] | None = None): ...
    @classmethod
    def default(cls, env: Mapping[str, str] | None = None) -> "ProviderChain": ...
    def daily_bars(self, codes: Sequence[str], start: str, end: str) -> BarsResult: ...      # failover per-code + cross-check
    # Tail-fill rule: expected_last = last final trading day <= end (from trading_days). For each code whose
    # primary frame ends before expected_last (and is not confirmed suspended), the missing tail
    # (primary_last, expected_last] is requested from the next provider and appended (preclose re-derived at the seam);
    # source_by_code becomes e.g. "hithink+tencent_kline". Codes absent everywhere -> failed.
    def snapshots(self, codes: Sequence[str]) -> dict[str, Snapshot]: ...
    def trading_days(self, start: str, end: str) -> list[str]: ...                          # final dates only (SH000300-derived)
    def star_universe(self) -> dict[str, InstrumentInfo]: ...
    def csi300_constituents(self, local_fallback: Sequence[str] = ()) -> Constituents: ...
    def describe(self) -> list[str]: ...                                                     # provider names in order (for reports)
    warnings: list[str]                                                                      # accumulated, secret-free

# adjust.py
def compute_full_normalized_bars(raw_bars: pd.DataFrame, anchor: dict | None) -> dict[str, dict[str, float]]   # legacy-identical
def extend_hfq_rows(raw_bars: pd.DataFrame, anchor_row: dict | None, *, is_index: bool) -> pd.DataFrame        # cols date,open,high,low,close,volume,vwap,factor
def ex_rights_preclose(prev_close, div_ps=0.0, bonus_ps=0.0, rights_ps=0.0, rights_px=0.0) -> float | None
def round_half_up(x: float, nd: int = 2) -> float

# io.py
class StoreLock:  # context manager
    def __init__(self, root: Path, *, name: str = ".cn_data_hub.lock", timeout_sec: float = 900, poll_sec: float = 1.0): ...
```

### 5.2 Pipeline signatures (coder-migrate)

```python
# pipelines/star_full.py
def update_star_market(
    target_date: str | None = None,
    qlib_dir: Path | str = Path("~/.qlib/qlib_data/cn_data_full"),
    *, chain: ProviderChain | None = None, allow_snapshot_patch: bool = True,
    discover_new: bool = False, max_stocks: int | None = None, lock_timeout_sec: float = 900,
) -> dict
# keys: latest_date, official_end_date, official_updated_stocks, new_stocks_added,
#       snapshot_patched_today, snapshot_patched_stocks, tencent_patched_today, tencent_patched_stocks (aliases),
#       baostock_latest_date (= official_end_date, deprecated alias), baostock_available (= False),
#       providers (chain.describe()), sources_used, failed_codes, warnings, elapsed_sec
# raises RuntimeError (same semantics as legacy) only when local tail < last confirmed trading day ≤ target and nothing could be written.

# pipelines/csi300_csv.py
def update_csi300_store(
    target_date: str, csv_dir: Path, qlib_dir: Path, repo_root: Path,
    *, chain: ProviderChain | None = None, start_history: str = "2015-01-01",
    allow_snapshot_patch: bool = True, run_dump: bool = True, lock_timeout_sec: float = 900,
) -> dict
# keys: latest_date, official_end_date, baostock_latest_date (alias), tencent_patched_today, tencent_patched_stocks,
#       inc_updated_count, full_refetch_count (= seeded constituents), active_count, latest_quotes (legacy dict format),
#       constituents_source, constituents_asof, constituents_stale, providers, warnings
```

Legacy entry points become thin wrappers (same names/signatures):
- `star_picker/update_star_data.py::update_star_data(target_date, qlib_dir, *, allow_tencent_patch, discover_new, max_stocks)` → `update_star_market(..., allow_snapshot_patch=allow_tencent_patch)`; module re-exports `compute_normalized_bars = adjust.compute_full_normalized_bars`, `merge_stock_bins`, `_read_stock_anchor`, `_is_post_close_timestamp`, `is_star_qlib_code`, `fetch_tencent_quotes` (snapshot → legacy dict) for backward compatibility. `import baostock` removed; `--discover-new` help text updated.
- `daily_picker/csi300_recommend.py::update_csi300_data(target_date, csv_dir, qlib_dir, repo_root, start_history, allow_tencent_patch)` → `update_csi300_store(...)`. `import baostock` removed, `baostock_login_with_retry`, `_fetch_hs300_constituents_with_retry`, `fetch_baostock_bars` deleted; report text "BaoStock 官方…" → `"{providers[0]} 官方至 …"`. Both scripts add the repo root to `sys.path` (`Path(__file__).resolve().parents[1]`).

---

## 6. Pipeline behaviour (Phase 1)

### 6.1 STAR (`update_star_market`)
1. Lock `cn_data_full`; load meta/calendar/instruments/names; recovery check (§4.8).
2. `active` = legacy rule (end_date ≥ max end OR in failed_codes) [+ discovered IPOs/pending].
3. `anchor_date` = last final date (`official_end_date`); refetch window = `(anchor_date, target]` (includes all `patched_dates`).
4. `confirmed = chain.trading_days(anchor_date − 14d, target)`; new dates = confirmed > cal[-1].
5. `chain.daily_bars(active + ["SH000300"], anchor_date − 14d, target)` (lookback for preclose of the first new bar and I6 sanity).
6. Per code: I6 check → `compute_full_normalized_bars(rows > anchor, anchor)` → staged.
7. Optional snapshot patch for `target` codes lacking a final bar (anchor = last staged/written bar, §4.6).
8. Validate (I1, volume post-condition, no gaps) → commit (§4.8) → return dict.

### 6.2 CSI300 (`update_csi300_store`)
1. Lock CSV dir; constituents via chain (csindex → local fallback).
2. For each `SH000300 + constituents`: read CSV; `anchor_row` = last non-patched row; fetch final bars `(anchor − 14d, target]`; I6; `extend_hfq_rows` → replace rows `> anchor`.
3. Missing CSV → seed from `start_history` (§4.4) (`full_refetch_count += 1`).
4. Optional snapshot patch for target (raw vwap!). Update `.tencent_patched.json` atomically.
5. `dump_all` (unchanged include fields `open,high,low,close,volume,vwap,factor`) into `qlib_dir`; update `instruments/csi300.txt` with legacy interval logic (now atomic); `stock_names.json` atomic.
6. Return dict incl. `latest_quotes` (snapshot `to_legacy_quote()`), fetched once for report stats.

### 6.3 Runtime budget
STAR ≈ 617 codes: Tencent ~4.4s (+1 cross-check sample <1s); Hithink dump 1–2 calls. CSI300 ≈ 301 codes ~2.2s + dump_all (unchanged). Comfortably inside the 17:00 scheduler window.

### 6.4 Backward-compat matrix
| Consumer | Depends on | Kept |
|---|---|---|
| `star_recommend.generate_picks` | `update_star_data()` kwargs; keys `latest_date, official_updated_stocks, new_stocks_added, tencent_patched_stocks, elapsed_sec` | ✅ |
| `csi300_recommend.main/format_markdown_report` | keys `latest_date, baostock_latest_date, tencent_patched_today, tencent_patched_stocks, latest_quotes` | ✅ (aliases) |
| cb-quant `qlib_star/qlib_cn/qmt_auto` | CLI flags, picks file names, store paths | ✅ unchanged |

---

## 7. Shadow-mode verification (must pass before any production write)

All shadow artefacts under `~/.qlib/cn_data_hub_shadow/<run_id>/` (outside every production dir). Production is opened **read-only** (copy via `shutil.copy2`; never hardlink, never `cp -c` into prod paths).

1. **Sandbox build** (`shadow.sandbox.build_sandbox`): copy `cn_data_full/{calendars/, instruments/star_market.txt, instruments/all.txt, star_stock_names.json, .star_updater_meta.json, features/sh688*, features/sh689*}` and `baostock_csi300/*.csv + .tencent_patched.json` + `cn_data_csi300/{instruments/, stock_names.json}`.
2. **Rewind** to anchor `A` (default: 5 trading days before prod `official_end_date`, i.e. `2026-12-03`): slice bins/CSVs/calendar to `≤ A`, meta `official_end_date=A`, `patched_dates=[]`.
3. **Replay** hub pipelines with the real chain on the sandbox to `T` (default: last confirmed trading day). Variants: `--providers tencent`, `--providers hithink,tencent` (both reported).
4. **Diff** sandbox vs production over `(A, prod_official_end]` (STAR: 12-04…12-10 BaoStock-origin; CSI300: 12-04…12-11):
   - calendar dates identical over the overlap;
   - prices (`open/high/low/close/vwap` normalized / hfq): rel err ≤ 1e-5 (float32) on ≥ 99.5% of cells, 100% on `close`;
   - `factor`: identical within 1e-6 rel; any factor event must appear in both;
   - `volume`: rel ≤ 1e-3 (main-board odd lots) ; **zero** cells with ratio ∈ [50, 200] or [0.005, 0.02] (unit flip);
   - `amount`: rel ≤ 1e-4; `change`: abs ≤ 1e-6;
   - instruments: same codes; end dates ≥ prod; new codes only from discovered IPOs/constituent changes (listed).
   - Provisional prod dates (STAR 12-11, CSI300 12-14) → report-only; CSI300 12-14 `vwap` mismatch is the expected fix of §1.3.
5. **Corp-action replay** (adjustment correctness, the highest-risk path): for each STAR code with an ex-date in the last 18 months (at least `688617@2025-06-19 10转4.5派17.5`, `688036@2026-08-31 10派8`, `688271@2026-09-09 10派1.3`), rewind that stock in a dedicated sandbox to `ex_date − 1`, replay to `ex_date + 5`, compare `factor` jump ratio vs production: rel ≤ 1e-6 (proves I4 rounding matches BaoStock `preclose`). Same for 5 CSI300 names with 2026 dividends (hfq ratio).
6. **Gate:** all checks green → `shadow_report.{json,md}` with `verdict: PASS`. Any red → `FAIL`, cutover blocked.
7. **Forward shadow (post-merge, ≥3 trading days):** nightly sandbox run with each provider ordering; diff Hithink-primary vs Tencent-primary outputs (cross-provider agreement) before enabling production.
8. **Cutover (user-approved, out of this swarm):** APFS clone backup of touched prod paths to `~/.qlib/backups/cn_data_hub_cutover_<ts>/`, run hub on prod under lock, re-run diff against backup for `≤ A` (must be bit-identical, I1), keep backup 14 days.

Tests (`cn_data_hub/tests/test_shadow_diff.py`) exercise build/rewind/replay/diff on a synthetic store in `tmp_path` with `FakeProvider`, including injected unit-flip, factor drift, and calendar-gap failures → verdict FAIL.

---

## 8. Test plan (Phase 1, all offline, `tmp_path` only)

Core (`cn_data_hub/tests/`):
- `test_codes`: conversions round-trip; board/limit; volume guard on STAR shares, main lots, index lots, ambiguous → reject.
- `test_adjust`: legacy parity — `compute_full_normalized_bars` equals legacy function output on the existing test fixtures (copy expected values from `tests/test_star_data_updater.py`); `ex_rights_preclose` for `10转4.5派17.5`, `10派8`, rights issue; half-up rounding; hfq chain exactness incl. raw vwap; unannotated split detection.
- `test_io`: atomic write leaves no tmp on success/exception; lock contention (two processes via `multiprocessing`) → timeout with holder info; bin round-trip float32 bit-identical.
- `test_calendar`: finality rules at 15:34/15:35, intraday drop, `row[9]` flag.
- `test_provider_tencent`: parse recorded kline/quote fixtures (STAR shares, main lots, `row[6]` actions, intraday row dropped, `v_pv_none_match`); qfq fallback path; derived preclose.
- `test_provider_hithink`: envelope codes (0/4001 backoff/3002/2001), masked repr, credentials file parsing, dump → frame mapping with synthetic parquet, no URL/key in logs (`caplog`).
- `test_chain`: failover on exception/auth error, per-code partial failure fallback, cross-check disagreement → secondary, constituents fallback to local with `stale=True`.
- `test_universe`: range-scan parsing, ST detection, IPO candidates.

Migrate:
- `tests/test_star_data_updater.py` rewritten against `FakeProvider` (keep all legacy scenarios: non-STAR preservation, provisional→final overwrite, IPO 5-day skip, SH689 pending IPO, suspended resume, partial failure retry, missing anchor, both-providers-down raises) **plus** the 12-14 regression: `official_end=12-10, patched=[12-11]`, providers down for finals, snapshot for 12-14 with `pre_close == 12-11 close` → patch succeeds and chains from 12-11.
- `daily_picker/test_csi300_recommend.py` rewritten (fallback to local constituents, stale snapshot raises, raw-vwap invariant inverted from old test, mid-incremental IO error not remapped, constituents from csindex).
- `cn_data_hub/tests/test_pipeline_star_full.py`, `test_pipeline_csi300.py`, `test_shadow_diff.py`.
- Run: `cd <worktree> && KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 /Users/lee/code/qlib/.venv/bin/python -m pytest cn_data_hub/tests tests/test_star_data_updater.py daily_picker/test_csi300_recommend.py -q`.
- Live smoke (read-only network, no store writes): `python -m cn_data_hub.shadow …` into the shadow root only.

---

## 9. Phased rollout

| Phase | Scope | Exit criteria |
|---|---|---|
| **1 (this swarm)** | `cn_data_hub` core + providers; migrate P2 (STAR) and P1 (CSI300) to the hub; tests; shadow tool + one shadow run report | All tests green; shadow `PASS` (incl. corp-action replay); no BaoStock import anywhere in P1/P2 (`grep -r "import baostock" star_picker daily_picker/csi300_recommend.py cn_data_hub` empty); verifier sign-off |
| 1b (user-approved) | Forward shadow ≥3 trading days → production cutover (§7.8) | Cross-provider agreement, bit-identical history |
| **2 (doc/interface only now)** | small_cap / small_cap_v2 adapter (§10) | Implemented only after the active `small_cap_v2` research is finished and the user approves |
| 3 (later) | Refresh all non-STAR `cn_data_full` bins via Hithink whole-market dump (2 calls/day) | separate design review |

---

## 10. Phase 2 — small_cap / small_cap_v2 adapter (NO code changes now)

Principle: the research stack keeps reading `small_cap_cache/panels/*.parquet` exactly as today; only the **fetch layer** of `small_cap/update_micro_data.py` would later be swappable, behind a flag, after research ends.

- Planned module (Phase 2, not created in Phase 1): `cn_data_hub/adapters/small_cap.py`
  - `fetch_tx_kline_batch_compat(qcodes, start, end, *, chain=None) -> (bars_by_code, qfq_by_code, failed_codes)` returning the exact row dicts of `update_micro_data.fetch_tx_kline_batch` (`date, raw_open, raw_close, raw_high, raw_low, vol_shares, turn_pct, amount_yuan, corp_meta`) plus `pre_close` (hub `preclose`, which `stitch_adj_close_bars` already honours as path 1), `qfq_by_code = {}` (not needed when `pre_close` present).
  - `fetch_tencent_quotes_compat(qcodes)` → same dict shape as `update_micro_data.fetch_tencent_quotes`.
  - `turn_pct`: Tencent kline `row[7]`; Hithink path must compute `volume / float_shares` from the existing `float_shares` panel (or fall back to Tencent) — documented gap.
- Opt-in switch (Phase 2): `SMALL_CAP_DATA_SOURCE=hub` read once in `update_micro_data.py`; default stays `tencent` → zero behaviour change.
- Shadow for Phase 2: copy `small_cap_cache` to `~/.qlib/cn_data_hub_shadow/<id>/small_cap_cache`, run both sources, diff panels (`adj_close` rel ≤ 1e-6, `amount_yuan` ≤ 1e-4, `is_st` identical) and OOS preds.
- `small_cap_v2/` consumes only panels → no change ever required there.
- Lock: Phase 2 adds `StoreLock(small_cap_cache)` to the updater; readers stay lock-free (atomic parquet replace already guarantees whole-file consistency).

---

## 11. Wave 2 work split (zero file overlap)

Both workers edit **only inside** `/Users/lee/.gemini/antigravity/worktrees/qlib/feat_cn_data_hub`, never run `git add/commit/stash/checkout/reset` (architect/coordinator commits after verification), never touch production paths.

### coder-core — owns (create)
`cn_data_hub/__init__.py`, `schema.py`, `codes.py`, `io.py`, `adjust.py`, `calendar.py`, `universe.py`, `chain.py`, `providers/__init__.py`, `providers/base.py`, `providers/tencent.py`, `providers/hithink.py`, `providers/csindex.py`, `providers/tushare.py`, `providers/fake.py`, `cn_data_hub/tests/__init__.py`, `cn_data_hub/tests/conftest.py`, `cn_data_hub/tests/test_codes.py`, `test_io.py`, `test_adjust.py`, `test_calendar.py`, `test_universe.py`, `test_chain.py`, `test_provider_tencent.py`, `test_provider_hithink.py`, `test_provider_fake.py`, `cn_data_hub/tests/fixtures/*` (except `pipeline_*`/`shadow_*`).

Order: **first** land `schema.py`, `providers/base.py`, `providers/fake.py`, `io.py`, `adjust.py` (signatures per §5.1, can be complete) and post `@coder-migrate interfaces landed`; then Tencent, chain, calendar, universe, Hithink, csindex, tushare.

### coder-migrate — owns (create/modify)
Create: `cn_data_hub/pipelines/__init__.py`, `pipelines/star_full.py`, `pipelines/csi300_csv.py`, `cn_data_hub/shadow/__init__.py`, `shadow/sandbox.py`, `shadow/diff.py`, `shadow/__main__.py`, `cn_data_hub/tests/test_pipeline_star_full.py`, `test_pipeline_csi300.py`, `test_shadow_diff.py`, `cn_data_hub/tests/fixtures/pipeline_*`, `fixtures/shadow_*`, `docs/cn_data_hub_runbook.md`.
Modify: `star_picker/update_star_data.py`, `star_picker/star_recommend.py` (help text / meta keys only), `daily_picker/csi300_recommend.py`, `tests/test_star_data_updater.py`, `daily_picker/test_csi300_recommend.py`.
Until core posts "interfaces landed", start with pipeline store helpers (port `merge_stock_bins`, `_read_stock_anchor`, instruments logic verbatim) and the shadow diff module.

### Not owned by anyone (do not touch)
`small_cap/**`, `small_cap_v2/**`, `csi300_v2/**`, `scripts/dump_bin.py`, `qlib/**`, everything in cb-quant, this design doc (architect).

### Interface change protocol
If either worker needs a signature change in §5, post `@architect` with the proposed diff; architect updates this doc and notifies both. No cross-ownership edits.

---

## 12. Risks & mitigations

| Risk | Mitigation |
|---|---|
| Derived `preclose` rounding ≠ BaoStock on ex-dates → factor drift | I4 half-up 0.01; corp-action replay gate (§7.5); vendor/snapshot `preclose` preferred when available |
| Unannotated split / vendor gap | I5 guard + secondary provider; fail code rather than guess |
| Unit flip (lots vs shares) | §4.3 unit-agnostic guard + post-condition + shadow unit-flip check |
| Tencent schema change / throttling | Hithink primary; 16-thread cap, retries 3× with 0.35s·n backoff; per-code failover |
| Hithink key revoked / rate limit | `ProviderAuthError` → Tencent; 4001 backoff; `3002` = not ready |
| Same-evening provisional values differ (STAR after-hours fixed-price 15:05–15:30) | provisional only after 15:00, overwritten next run; finals require ≥15:35 |
| Concurrent runs (scheduler + manual) | `StoreLock` + cb-quant run locks |
| CSI300 rebalance 12-14 not applied in prod | csindex constituents (as-of 12-14) applied on first hub run; new names seeded (§4.4) |
| csi300 raw-vwap fix changes 12-14 features | Intended (restores training convention); called out in shadow report |
