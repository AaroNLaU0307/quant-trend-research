# Objective Breakout Trend Strategy — A Monte-Carlo & Controlled-Experiment Study (XAUUSD)

An institutional-grade, event-driven backtesting project that **systematically tests an objective
(Donchian / turtle-style) breakout trend strategy** on gold (XAUUSD), and rigorously evaluates its **risk
and validity** with Monte-Carlo simulation, controlled exit/filter experiments, and walk-forward analysis —
honestly enough to *falsify* it rather than flatter it.

`Python` · `pandas / numpy` · event-driven backtester · Monte-Carlo risk engine · controlled experiments · 91 unit tests

---

## What This Project Demonstrates

This is the **second** of two independent quant-research projects that stress-test the *trend-following
paradigm*. It pairs a rigorous backtesting engine with a **risk- and methodology toolbox** — Monte-Carlo
simulation, controlled before/after experiments, walk-forward — and the **anti-overfitting discipline** to
trust a negative result.

**The capability on display:** an objective, fully-mechanical breakout strategy (no discretionary pattern
reading); a no-look-ahead engine *proven* by truncation-invariance tests (not merely asserted); full
transaction-cost modelling; a Monte-Carlo risk module that separates *order risk* from *composition risk*;
and a controlled-experiment framework that isolates one variable at a time (exit logic, regime filter).

**The honest conclusion:** the finalized strategy — objective Donchian-20 breakout + pure structural
trailing exit (`trail_only`) — has **no statistically confirmable edge** on single-instrument XAUUSD
(2015–2023). Every stratum's expectancy confidence interval **crosses zero**:

| Headline (final `trail_only`, XAUUSD 2015–2023) | N | E[R] / trade | 95% bootstrap CI | PF |
|---|---:|---:|---|---:|
| **H4 (4-hour) pooled** | 242 | **+0.102 R** | **[−0.092, +0.329]** ← crosses 0 | 1.21 |
| **H1 (1-hour) pooled** | 743 | **−0.004 R** | **[−0.112, +0.108]** ← crosses 0 | 0.98 |

A point estimate of "+0.10 R" looks tradeable until you read the interval around it. **Surfacing that — and
refusing to curve-fit a few hundred trades into a pretty equity curve — is the point.** Honestly falsifying
a strategy is more representative of real quantitative research than showcasing a backtest that only looks
good because it was never stress-tested.

---

## How This Differs From V1 (complementary, not a repeat)

This repository is the second part of a two-project research arc into trend-following:

| | **V1** (separate repo) | **V2** (this repo) |
|---|---|---|
| Entry paradigm | **Subjective** Smart-Money-Concepts price-action (order blocks, FVG, MSS) | **Objective** Donchian-20 / turtle-style breakout (fully mechanical) |
| Primary verdict tool | **Walk-forward** out-of-sample falsification | **Monte-Carlo risk** + **controlled experiments** (exit modes, ADX regime filter) |
| Result | No robust edge (OOS E[R] significantly negative) | No confirmable edge (all CIs cross 0) |

Two different trend paradigms, evaluated with two different methodological lenses, **independently reach the
same conclusion**: a single-instrument trend strategy on gold does not carry a confirmable edge. Together
they form a coherent research narrative — *systematically test two trend paradigms → neither has
single-instrument alpha → the evidence points toward multi-asset diversification (time-series momentum).*

---

## Engineering Highlights

- **Modular, config-driven OOP architecture** (~20 single-responsibility modules): data loading, MTF
  alignment, indicators, market-structure detection, signal/entry engines, filters, risk manager, trade FSM,
  execution simulator, portfolio ledger, event-loop backtester, analytics, **Monte-Carlo risk module**.
- **Strict no-look-ahead / no-repaint, proven by tests — 9 dedicated no-look-ahead tests.** Higher-timeframe
  data is right-aligned with `resample(...).shift(1)` so a lower-TF bar only ever sees an *already-closed*
  higher-TF bar. This is **proven by truncation-invariance tests**: recomputing on the prefix `[0..i]` must
  reproduce every historical value — if deleting future bars changed a signal, the test fails. Covered:
  the **Donchian breakout level** (`rolling(N).shift(1)` → only the prior N *closed* bars), the **structural
  trailing stop** (the swing it follows must satisfy `swing.index + swing_lookback ≤ i`), and **ADX** (Wilder
  recursion is strictly causal).
- **Human-verifiable trailing stop.** Every closed trade logs `final_sl_price` — for a `trail_stop` exit
  this is the **confirmed swing ∓ 1 tick** that price broke. You can pull any sample trade and check against
  the chart that the trail followed an *already-confirmed* structure point (no peeking at future swings).
- **Full transaction-cost modelling** — half-spread per side, configurable slippage, per-lot commission,
  overnight swap/financing, and gap-aware stop fills. Spread is modelled (base × session multiplier) because
  raw OHLC carries none; this limitation is stated in every report.
- **Per-instrument correctness** — `InstrumentSpec` encodes pip/tick/contract/commission/swap per symbol
  (e.g. the classic `GBPJPY pip = 0.01` pitfall is handled explicitly).
- **Deterministic & reproducible** — fixed RNG seed; identical input + config ⇒ identical output; a config
  snapshot is saved per run.
- **91 unit tests** covering structure/breakout detection, no-look-ahead, position sizing & risk math,
  circuit breakers, all three exit modes, the Monte-Carlo module, and the full open→manage→close lifecycle.

## Strategy Logic (finalized version)

A pure, mechanical trend-follower — every decision is arithmetic on closed bars:

1. **Direction — HTF (Daily).** Vegas tunnel: price **above both** EMA-55 and EMA-144 → long-only; **below
   both** → short-only; in-between → no trade. The strategy never fades the higher-timeframe trend.
2. **Entry — ITF (H4 or H1), objective breakout.** Enter when the close breaks the **highest high / lowest
   low of the prior 20 closed bars** (Donchian-20), in the HTF-aligned direction. No FVG, no discretionary
   pattern — a level a script can compute identically every time.
3. **Initial stop — 2 × ATR** (turtle convention).
4. **Exit — pure structural trailing (`trail_only`).** The stop trails the **latest *confirmed* ITF swing**
   (swing low for longs / high for shorts), ratcheting only toward profit; the trade closes when price breaks
   that confirmed swing. No EMA cross, no fixed take-profit — let winners run, exit on a structural break.

> The repo also ships `trail_plus_ema_cross` and `ema_cross_only` exit modes — kept as the **controlled
> experiment** that motivated finalizing on `trail_only` (see below).

## Research Methodology & Modules

The technical heart of this project is *how* the strategy is evaluated. Each module exists to separate a
real edge from noise, regime luck, or risk dressed up as alpha.

### Monte-Carlo risk engine (`montecarlo.py`)
From the realized per-trade R sequence, it builds **10,000** equity paths two ways and reports the maximum
drawdown distribution, **risk of ruin** (P(drawdown ≥ 20% / 30%) at 0.5% risk/trade), the terminal-value
distribution + 95% interval, and a **fan chart**:

- **Shuffle** (order risk) — the *same* trades in a different sequence. Under compounding the terminal value
  is order-invariant, so shuffle isolates **drawdown/path risk**.
- **Bootstrap** (composition risk) — resample with replacement; both terminal value *and* drawdown vary.

This is what turns a deceptive point estimate into an honest risk picture: the H1 result, with a faintly
positive-looking expectancy, is revealed by Monte-Carlo to be **a coin flip** — a **~48–58% chance of ending
in a loss** and a **~46–58% chance of a ≥ 20% drawdown**. *(Monte-Carlo characterizes risk; it does not
validate edge.)*

![Monte-Carlo equity fan charts](assets/mc_fanchart.png)

### ADX regime-filter controlled experiment
An objective ADX(14) trend-strength filter (conventional threshold **25**, deliberately **not** tuned), with
a strict **before/after** comparison. Honest reading: ADX is a **trade-reducer / drawdown-reducer, not an
edge creator** — on H4 it cut trades ~42% with *no* expectancy gain; on H1 it improved expectancy and halved
drawdown — **but the CI still crosses zero in every case.**

### Exit-mode controlled experiment (single-variable isolation)
Same data, same entries, only the exit changes: `trail_only` vs `trail_plus_ema_cross` vs `ema_cross_only`.
Removing the EMA leg makes **almost no difference** to expectancy (it was a minor contributor), but —
exactly as hypothesised — trades **hold longer** and **give back more** from peak. A clean demonstration of
isolating one variable rather than changing several at once.

### Walk-forward / sequential out-of-sample
With fixed (un-optimized) parameters, walk-forward reduces to sequential OOS consistency across time folds.
Expectancy sign is **inconsistent** across folds (H4 positive in 3/5, H1 in 2/6) and every fold's CI crosses
zero — no stable out-of-sample signal.

## Key Findings (honest)

**Stratified expectancy — final `trail_only`, XAUUSD 2015–2023** (bootstrap 95% CI, 10k resamples):

| Stratum | N | E[R] | 95% CI | PF | Win % | Verdict |
|---|---:|---:|---|---:|---:|---|
| H4 — 2015–2019 | 123 | +0.167 | [−0.109, +0.492] | 1.37 | 37% | CI crosses 0 |
| H4 — 2020–2023 | 119 | +0.035 | [−0.221, +0.352] | 1.06 | 37% | CI crosses 0 |
| **H4 — pooled** | 242 | **+0.102** | **[−0.092, +0.329]** | 1.21 | 37% | **CI crosses 0** |
| H1 — 2015–2019 | 369 | −0.002 | [−0.149, +0.157] | 0.98 | 36% | CI crosses 0 |
| H1 — 2020–2023 | 374 | −0.005 | [−0.161, +0.162] | 0.98 | 33% | CI crosses 0 |
| **H1 — pooled** | 743 | **−0.004** | **[−0.112, +0.108]** | 0.98 | 34% | **CI crosses 0** |

![R distribution and equity (trail_only)](assets/r_distribution_and_equity.png)

- **Tail-driven, not edge-driven.** On H4 the positive pooled mean leans on a few large winners — drop the
  single best trade and E[R] falls to ≈ +0.05 R.
- **Exit comparison:** `trail_only` ≈ `trail_plus_ema_cross` (H4 +0.102 vs +0.093; H1 −0.004 vs +0.006) —
  removing EMA changes nothing material; all CIs cross 0. (Beware `ema_cross_only`'s flattering +0.25 R on
  H4 — N is small, the CI is enormous, and it rides a handful of 300-hour trades: noise, not advantage.)
- **Monte-Carlo:** H4 is low-risk-but-no-edge (median max-DD ~8%, P(loss) ~18%); H1 is a coin flip
  (median max-DD ~22%, P(ruin ≥ 20%) ~46–58%, P(loss) ~48–58%).
- **ADX:** reduces trades and drawdown, but never moves a CI off zero.

**Bottom line:** across two entry paradigms (subjective SMC in V1, objective breakout here) and a full
risk/experiment toolbox, **no confirmable single-instrument edge** on XAUUSD.

## What I Learned

- **Sample size decides whether you can even *see* an edge.** A 14-parameter space over a few hundred trades
  will always yield an in-sample winner; only N-aware CIs and out-of-sample tests tell you if it's real.
- **Point estimates lie; look at the distribution.** "+0.10 R/trade" and "a coin flip with a 50% chance of
  loss" were the *same* H1 result — the Monte-Carlo distribution made the difference legible.
- **Risk tooling is not an alpha source.** ADX and a tighter trailing stop reshape the *risk* profile; they
  do not manufacture expectancy. Conflating the two is a classic way to fool yourself.
- **Single-instrument trend alpha is thin** — which is *why* professional trend-following is **multi-asset
  and diversified**. That is the natural next step (below).
- **Backtest hygiene catches fake profits.** The shared engine's history includes defects that manufactured
  phantom gains until fixed — e.g. a **take-profit look-ahead** (a "nearest-liquidity" TP recomputed each bar
  drifted to the wrong side of entry, booking losses as "TP wins") and a **circuit-breaker with no reset**
  that silently truncated a multi-year run. Each was found, documented, and fixed as a *bug*, not tuned away.

## Architecture

**Data flow (finalized breakout pipeline):**

```
HistData M1 (.xlsx, EST) ─► DataLoader (EST→UTC, dedupe, MTF aggregate to H4/H1/D1)
        │
        ▼
HTF (D1)  EMA-55/144 Vegas trend filter ─► direction bias (long / short / none)
        │
ITF (H4/H1)  close breaks prior-20-bar high/low (Donchian, no look-ahead)  ─► objective breakout entry
        │                                                                      initial stop = 2 × ATR
        ▼
Filters (session / spread) ─► RiskManager (0.5% sizing, portfolio & correlation caps, circuit breakers)
        │
        ▼
ExecutionSimulator (spread / slippage / commission / swap / gaps)
        │
        ▼
Backtester event loop  ─►  exit = pure structural trailing (trail_only)  ─►  Analytics + Monte-Carlo
```

**Core modules (`smc_mtf/`):**

| Module | Responsibility |
|---|---|
| `config.py` | All parameters in one typed dataclass tree (entry strategy, exit mode, breakout/ADX params). |
| `instrument.py` | `InstrumentSpec`: pip/tick/contract/commission/swap/session per symbol. |
| `data_loader.py` | HistData M1 `.xlsx` → fixed-EST → UTC → MTF aggregation (M5/H1/**H4**/D1). |
| `data_handler.py` | MTF resample + `shift(1)` right-alignment; as-of "already-closed" slices (no-look-ahead core). |
| `indicators.py` | EMA(55/144) Vegas tunnel, ATR, **ADX (Wilder)**, directional bias. |
| `structure.py` / `smc_structure.py` | Swing points, BOS, confirmed-swing levels (causal); SMC detectors (used by the legacy formation entry). |
| `backtester.py` | Event loop; **Donchian breakout entry**; three V2 exit modes (`trail_only` / `trail_plus_ema_cross` / `ema_cross_only`); trade log (incl. `final_sl_price`). |
| `trade_manager.py` | Position FSM: structural trailing (`trail_v2`), EMA-reverse exit, exit-reason tagging. |
| `risk.py` / `execution.py` / `portfolio.py` | Sizing & breakers / fills & costs / account ledger. |
| `montecarlo.py` | **Monte-Carlo risk engine** (shuffle + bootstrap, drawdown / ruin / terminal / fan chart). |
| `analytics.py` | Expectancy (R & money) with bootstrap CIs, PF, drawdown, R histogram. |
| `poi.py` / `signals.py` / `filters.py` | Legacy formation entry (kept behind `entry_strategy="poi_formation"` for comparison). |

**Research scripts — the project's evolution, in order:**

| Script | Stage |
|---|---|
| `run_demo.py` | Synthetic end-to-end smoke test (no data download needed). |
| `run_stratified*.py`, `run_sensitivity*.py`, `run_walkforward*.py` | Inherited V1-style harness (formation entry, multi-instrument). |
| **`run_v2.py`** | **V2 · Phase 1** — formation entry with the new structural-trailing + EMA exit; regime expectancy, sample trades. |
| **`run_v3.py`** | **V2 · Phase 2** — the mechanism swap: **Donchian breakout** entry + **ADX before/after** + **Monte-Carlo** + breakout-vs-formation. |
| **`run_v3_final.py`** | **V2 · Final** — **`trail_only`** finalization + the **exit-mode controlled experiment** + Monte-Carlo. *(Generates the headline numbers above.)* |

## How to Run

```bash
# 1) Environment (Python 3.11+; developed on 3.13)
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt        # Windows
# source .venv/bin/activate && pip install -r requirements.txt # macOS/Linux

# 2) Test suite (includes the 9 no-look-ahead truncation tests)
python -m pytest -q                 # 91 passed

# 3) Synthetic end-to-end demo (no data download required)
python -m smc_mtf.run_demo

# 4) Real-data research (requires data — see below; set SMC_DATA_DIR)
#    Windows:  $env:SMC_DATA_DIR = "C:\path\to\extracted\histdata"
#    Unix:     export SMC_DATA_DIR=/path/to/extracted/histdata
python -m smc_mtf.run_v3_final      # FINAL: trail_only + exit experiment + Monte-Carlo (headline numbers)
python -m smc_mtf.run_v3            # Phase 2: breakout + ADX before/after + Monte-Carlo
python -m smc_mtf.run_v2            # Phase 1: formation-entry exit study
```

The engine is importable as a library:
`Backtester(StrategyConfig.default().override(**{"signal.entry_strategy": "donchian_breakout", "exit.exit_mode": "trail_only"})).run(df, instrument)`.

## Data

- **Source:** free M1 historical data from [HistData.com](https://www.histdata.com/) — **XAUUSD 2015–2023**
  for this study (the engine also handles EURUSD / GBPUSD / GBPJPY).
- **Not included in this repository** (size + HistData's redistribution terms). Download the per-year XLSX
  archives, extract them, and point `SMC_DATA_DIR` at the folder containing the
  `HISTDATA_COM_XLSX_<SYMBOL>_M1<YEAR>/` directories.
- **Format** (what the loader expects): each `.xlsx` has a year-named sheet, **no header row**, exactly 6
  columns — `datetime, open, high, low, close, volume(=0)`. Timestamps are **fixed Eastern Standard Time
  (UTC−5, no DST)**; the loader localizes them as such and converts to UTC for all internal logic.
- The synthetic demo (`run_demo`) needs no download and exercises the pipeline deterministically.

## Disclaimer

This is a **research and educational** project, **not investment advice**. The strategy studied here was
**found to have no confirmable edge and must not be traded.** Backtested results — even the negative ones —
do not guarantee future behaviour. Nothing here is a recommendation to buy or sell any instrument.

## Next

The conclusion across V1 and V2 — *single-instrument trend alpha is too thin to confirm* — points where
professional trend-following actually lives: **multi-asset, cross-sectional & time-series momentum**, where
diversification across many uncorrelated markets is the real source of the edge. That is the direction of
the next project.

---

*Part 2 of 2 in a trend-following research arc. Part 1 (subjective SMC price-action + walk-forward
falsification) is in a separate repository.*
