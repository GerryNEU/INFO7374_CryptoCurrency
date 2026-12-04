# Forecasting and Trading Bitcoin with GARCH, Kalman Filter, RNN and LSTM

*INFO7374 Trading System Engineering — final project report.*

> This file is generated. Edit `docs/report/final_report.template.md` and re-render with
> `python -m src.analysis.report`. Every table below is produced by the notebooks in `notebooks/`
> and embedded unchanged; the first line of each table states the asset, date range, target,
> horizon, validation scheme, whether the numbers come from walk-forward validation or the final
> holdout, and the cost assumption.

## 1. Goal and data

The project forecasts daily Bitcoin (`BTC-USD`) prices and log returns with four model families —
GARCH(1,1), a linear Gaussian Kalman filter, a recurrent neural network (RNN) and an LSTM — turns
the forecasts into trading signals, and measures the strategies out of sample net of transaction
costs. This is the cryptocurrency team's project (the course's FX team covers exchange rates): the
web UI (section 8) offers Bitcoin and four major coins (Ethereum, Solana, BNB, XRP), and this
report studies Bitcoin.

**Data conventions.**

- Daily bars from Yahoo Finance: `yf.download(ticker, start, end, interval="1d", auto_adjust=False)`;
  `end` is exclusive; the `Close` column is the series modelled.
- Log return `r_t = ln(Close_t) − ln(Close_{t−1})`; the return series is one observation shorter
  than the price series.
- One-day price spikes that fully reverse the next day are corrected by default (the raw close is
  kept as `close_raw`; the number of corrected bars is in the summary table).
- **Locked holdout.** Every bar on or after **2026-06-01** is the final holdout. It was never
  fetched, cached or used while models were developed and tuned; it was read exactly once per
  frozen configuration, after freezing (section 6).

## 2. Bitcoin: exploratory analysis (development data)

![BTC close price](../reports/figures/eda_price.png)

![BTC daily log returns](../reports/figures/eda_returns.png)

### Summary statistics

<!-- table:eda_summary -->

![Return distribution](../reports/figures/eda_hist_qq.png)

### Stationarity

ADF tests the null of a unit root; KPSS tests the null of stationarity. Reading both together
guards against the low power of either test alone.

<!-- table:eda_stationarity -->

### Autocorrelation and volatility clustering

![ACF/PACF of returns](../reports/figures/eda_acf_returns.png)

![ACF/PACF of squared returns](../reports/figures/eda_acf_sq_returns.png)

<!-- table:eda_ljung_box -->

<!-- table:eda_arch_lm -->

![Rolling volatility](../reports/figures/eda_rolling_vol.png)

**What this means for the models.** A non-stationary log price with stationary log returns means
the models should forecast returns; price forecasts are rebuilt from forecast returns. Weak linear
autocorrelation in returns means direction is hard to predict, so every model is compared with the
naive "tomorrow = today" baseline. Strongly autocorrelated squared returns and significant ARCH
effects mean volatility clusters, which is exactly what GARCH models. Heavy tails mean normal
prediction intervals understate extreme moves.

## 3. Models

All four models implement one interface (`fit(train) → predict(test)`, output column `y_pred`,
optional `sigma`, `lower`, `upper`) and support both targets and horizons h ∈ {1, 5, 10}.

**GARCH(1,1).** `r_t = μ + σ_t ε_t`, `σ_t² = ω + α (r_{t−1} − μ)² + β σ_{t−1}²`.
The guideline initialises the variance at `σ_1² = ω / (1 − α)`, which is the long-run variance of
an **ARCH(1)** model. For GARCH(1,1) the long-run variance is `ω / (1 − α − β)`; with Bitcoin's
high persistence (β well above α) the two differ by a large factor. The project uses
`ω / (1 − α − β)` by default and keeps the guideline's value as a configuration option; the
fitted parameters under both choices are compared below. Because the mean equation is the
constant `μ`, the GARCH price forecast is a straight line with drift by construction — that is
expected, and GARCH's value lies in `σ_t` and the prediction intervals.

<!-- table:dev_garch_params -->

**Kalman filter.** Measurement `y_t = Z α_t + ε_t`, `ε_t ~ N(0, H)`; transition
`α_t = T α_{t−1} + η_t`, `η_t ~ N(0, Q)` (local level). `Q` and `H` are estimated by maximum
likelihood on each training window. Forecasts and signals use **filtered** states only; the
smoother, which looks at future observations, is never used.

**RNN.** `a(t) = b + W h(t−1) + U x(t)`, `h(t) = tanh(a(t))`, `o(t) = c + V h(t)`.

**LSTM.** Input, forget and output gates; candidate memory `C̃(t)`;
`c(t) = f ∘ c(t−1) + i ∘ C̃(t)`; `h(t) = o ∘ tanh(c(t))`; `y(t) = h(t) W_y + b_y`.

For regression the RNN and LSTM use a **linear** output and mean-squared-error loss (the
guideline's softmax applies to classification). Networks trained directly on price learn
"tomorrow ≈ today", so for the price target they predict log returns internally and rebuild the
price; the naive baseline shows whether that adds anything. Two to three layers of about 16 units,
inputs scaled on the training window only, early stopping on a validation slice cut from the end
of the training window.

**Direction classifiers (softmax).** The guideline's `ŷ(t) = softmax(o(t))` output is implemented
as a separate pair of models, an RNN and an LSTM direction classifier, so that the regressors above
keep their linear output. They use the same recurrent body (window of 20 past log returns, two
layers of 16 units) with a three-logit head and a softmax over **down / flat / up**. The label is
the h-step log move compared with a flat band `k · σ_train · √h` (`k = 0.25` by default), where
`σ_train` is the standard deviation of returns in the training window only; training uses
class-weighted cross-entropy with the same chronological early stopping. They are scored with
accuracy, balanced accuracy, macro-F1, log loss and a confusion matrix against majority-class and
persistence baselines on the same walk-forward folds, and they can drive a backtest (up → long,
down → short, flat → no position). The classifiers were added **after** the configuration in
section 6 was frozen and its holdout read, so they are not part of the frozen comparison or the
holdout tables: evaluating them on a holdout that had already been seen would not be an
out-of-sample test. They are available in the UI (Model list, Forecast and Compare pages) for
walk-forward evaluation on development data.

## 4. Validation and backtest rules

- **Purged walk-forward validation** on development data: an expanding training window, 30-day
  test windows, a fresh model per fold, and a purge gap of at least the forecast horizon between
  training and test rows. Nothing is shuffled; every transform is fitted on training rows only.
- **Trading rule.** The sign of the forecast move gives the position; a forecast for day *d* is
  decided at *d − h* and trades at the next close (never the same bar). Horizons above 1 use *h*
  staggered sleeves, so exposure is fractional.
- **Costs.** 0.1% of traded notional per side on every entry and exit; every backtest table shows
  gross and net results side by side, with buy-and-hold over the same days.
- **Annualization** comes from the asset's calendar (Bitcoin trades 365 days a year).

## 5. Development results (walk-forward)

### Forecast accuracy

`rmse_ratio` and `mae_ratio` are relative to the naive baseline of the same target and horizon
(below 1 = better than naive).

<!-- table:dev_forecast_leaderboard -->

<!-- table:dev_failures -->

![GARCH log-return forecasts](../reports/figures/dev_forecast_garch_log_return_h1.png)

![LSTM price forecasts](../reports/figures/dev_forecast_lstm_price_h1.png)

### Trading performance

<!-- table:dev_backtest_net -->

<!-- table:dev_backtest_gross -->

**Why the Kalman price strategy loses almost everything.** The local-level filter runs on the log
price, and its forecast for every horizon is the filtered level `a_{t|t}`. The implied move is
therefore `a_{t|t} − y_t = (1 − K_t)(a_{t|t−1} − y_t)`, which always has the opposite sign of the
latest innovation: after an up day the filtered level lies below the close and the strategy goes
short, and after a down day it goes long. It is a one-day reversal bet of tiny size, so the
position flips on roughly every other day; compare its `turnover` and `total_cost` with every other
row. Its `hit_rate` stays near one half, so the reversal has no edge before costs either, and the
0.1% per-side charge on almost daily flips turns that into a near-total loss net of costs. The
log-return Kalman strategy does not have this problem: its forecast is the filtered mean return,
which hardly changes sign. A dead band on the implied move (`dead_band` in
`configs/backtest.yaml`) or a local linear trend would be the obvious remedies.

![GARCH strategy equity](../reports/figures/dev_equity_garch_log_return_h1.png)

### Volatility forecasts

GARCH's mean forecast for log returns is the constant `μ`, so the forecast-accuracy table above
says nothing about the part of GARCH that is meant to work: `σ_t`. Here GARCH's forecast is
scored against two simple baselines on the same walk-forward folds and the same target days. The
baselines are a 20-day rolling mean of squared log returns and a RiskMetrics EWMA (`λ = 0.94`);
both assume a zero mean (`configs/volatility.yaml`). Each forecast for day *t* uses returns up to
day *t − h* only, and the realized proxy is the squared log return `r_t²` of that day. Every model
is scored on its forecast of `E[r_t²] = σ_t² + μ²` (for the baselines `μ = 0`; GARCH's `μ²` is
tiny). Prices are the raw provider closes, not the spike-corrected series used elsewhere, because
the correction needs the next day's close to recognise a spike; on this development data it
changes no return. Two losses are reported: variance MAE `mean|p − r²|`, and QLIKE
`mean(log p + r²/p)` for a forecast `p` (lower is better; it can be negative). `qlike_diff` and
`variance_mae_ratio` are relative to the EWMA; `fold_win_share` is the share of folds in which a
model has the lowest QLIKE. Development data only: the holdout had already been read when this
evaluation was added (spec 011).

<!-- table:dev_volatility_btc -->

The same comparison for every coin in scope:

<!-- table:dev_volatility_summary -->

**The two losses disagree, and QLIKE is the one to trust.** By QLIKE, GARCH is the best of the
three models in 14 of the 15 asset × horizon cells; the exception, SOL-USD at h = 1, is a near tie
with the EWMA. By variance MAE, the EWMA is best everywhere and GARCH is last. The squared return
is a very noisy, right-skewed proxy for the true variance: on most days it is below its expected
value, with a few very large days. An absolute-error loss on it is minimised by a forecast near
the *median* of `r²`, so it rewards forecasts that sit low. QLIKE is one of the losses that rank
forecasts correctly despite a noisy proxy (Patton, 2011), and it penalises under-prediction more
than over-prediction. So the claim that GARCH's value lies in `σ_t` holds against simple baselines
under the robust loss, but the margin over the EWMA is small, and no test of its significance was
run.

Why GARCH does better under one loss and worse under the other is not established here. The chart
suggests two candidate explanations to investigate: GARCH's forecast jumps highest after large
moves, which QLIKE would reward; and from 2023 on it sits above realized volatility, perhaps
because it mean-reverts towards a long-run variance estimated on an expanding window that includes
the more turbulent early years, which variance MAE would punish.

![BTC forecast volatility](../reports/figures/dev_volatility_btc_h1.png)

### Position sizing by forecast volatility

The strategies above trade only the sign of the forecast: every sleeve is long, flat or short one
unit. Spec 012 adds volatility targeting. The direction is unchanged, but each decision is scaled
by `min(target_vol / σ̂_t, max_leverage)`, with `σ̂_t` the annualized daily volatility forecast
made on the decision day, a 20% target and a cap of 1 (`configs/backtest.yaml`). Each sleeve is
therefore never larger than its sign-only unit, and the total exposure stays within ±1. For
h > 1 the total can still differ from the sign-only total, because sleeves of opposite sign and
different size no longer cancel exactly. `σ̂_t` is either the EWMA of the closes (any model)
or the model's own `σ` (log-return target only). Timing, sleeves and costs are unchanged; costs
follow the change in position size. The saved walk-forward forecasts are backtested again without
refitting, so the sign-only rows equal the trading table above. Buy-and-hold appears unsized and
as a vol-targeted long position. Development data only (spec 012).

<!-- table:dev_sizing_btc_h1 -->

**Volatility targeting halves the risk but does not add return per unit of risk.** At a 20%
target the average absolute exposure falls to between 0.27 and 0.39. Annual volatility falls from about 61% to
16–23%, and the maximum drawdown roughly halves, for GARCH from 80% to 39–45% and for buy-and-hold
from 77% to 39%. The Sharpe ratio hardly moves. GARCH is at 0.58 unsized, 0.54 with the EWMA and
0.57 with its own `σ`; buy-and-hold is at 0.96 both ways. The cap of 1 rules out leverage, so total
returns fall with the exposure and are not comparable across sizings; compare Sharpe ratios and
drawdowns. Sizing does not rescue the models whose direction has no edge: RNN, LSTM and the naive
baseline lose less because they hold less, but their Sharpe ratios stay negative or near zero.
Resizing every day raises turnover (the summed position changes) for slow signals, for GARCH from
4 to 35–39, but its total cost stays below 0.04. For the fast-flipping models costs fall, because the positions they flip
are smaller.

### Are the forecast gains statistically significant?

A lower RMSE over 2,700 days can still be luck. The Diebold–Mariano test compares two forecasts'
squared errors on the same days (Newey–West variance with `h − 1` lags for overlapping horizons,
Harvey–Leybourne–Newbold small-sample correction, one-sided: *is the model's expected loss lower?*).
Each model is tested against two benchmarks:

- **naive**, the project's baseline (price: tomorrow = today; log return: repeat the last return);
- **zero** (log-return target only): forecast a zero return, i.e. the random walk. It needs no
  fitting, and it is the stricter benchmark for returns, because beating "repeat the last return"
  can come from shrinking towards zero alone.

<!-- table:dev_dm -->

- **Against naive on log returns, every model is significantly better** at every horizon
  (`significant` is true, with `p_value` far below 0.05).
- **Against the zero forecast, no model is better.** Every `rmse_ratio` against `zero` is at or
  slightly above 1 and none is significant. The log-return "edge" over naive is therefore the
  shrinkage effect, not information about the next move: the models forecast returns close to zero,
  and so does the random walk.
- **On price, no model is significantly better than naive** at any horizon.

### Are the prediction intervals calibrated?

GARCH, the Kalman filter and the networks also give central 95% prediction intervals. If they are
calibrated, about 95% of realised values fall inside. Kupiec's proportion-of-failures test checks
the miss rate against the nominal 5% (`calibrated` is true when it is not rejected at 5%).

<!-- table:dev_coverage -->

GARCH and the Kalman filter cover slightly **more** than 95% of the walk-forward days (their
intervals are a little too wide), the RNN and LSTM slightly **less** (a little too narrow). The
deviations are at most about one and a half percentage points; with 2,700 days Kupiec's test detects
even that, so most rows are formally rejected while the intervals remain usable risk bands. Misses
fall on both sides of the interval (`n_below`, `n_above`), with slightly more above than below.

### How much cost can the strategies bear?

Every walk-forward strategy is re-traded on the saved forecasts at costs from 0% to 1% per side (no
model is refitted). The break-even cost is where the net Sharpe reaches zero.

<!-- table:dev_break_even -->

![Net Sharpe against the cost per side](../reports/figures/dev_cost_sensitivity_h1.png)

- **Trading less is what survives costs.** GARCH almost never changes position (`turnover`), so its
  Sharpe barely moves with the cost; it is essentially a long position. The Kalman log-return
  strategy trades moderately and stays positive up to 1% per side.
- **The naive momentum signal is real before costs and gone after them.** At horizon 1 its Sharpe
  before costs is the highest of the log-return strategies, but it trades almost every day and its
  break-even cost is about the project's default of 0.1% per side; at horizons 5 and 10 it trades
  less and breaks even at about twice that.
- **The RNN, LSTM and the Kalman price strategy lose before any cost.**
- **No strategy beats buy-and-hold** at the default cost (`beats_buy_hold` is false for every row).

### Residual diagnostics (in-sample)

If GARCH captures the volatility clustering, its standardized residuals — and their squares —
should show no remaining autocorrelation. The Kalman filter's standardized innovations should be
close to white noise if the local-level model fits.

<!-- table:dev_garch_diagnostics -->

<!-- table:dev_kalman_diagnostics -->

## 6. Final holdout results

The configuration evaluated here was frozen before the holdout was read; its fingerprint and the
number of holdout runs are recorded below.

<!-- holdout:meta -->

<!-- table:holdout_forecast_metrics -->

<!-- table:holdout_vs_walk_forward -->

![Walk-forward vs holdout RMSE](../reports/figures/holdout_vs_wf_rmse.png)

<!-- table:holdout_backtest -->

![GARCH holdout equity](../reports/figures/holdout_equity_garch_log_return_h1.png)

### Significance and interval calibration on the holdout

Computed **after** the holdout was read, on the saved holdout forecasts of the frozen models: these
tests evaluate the frozen forecasts and informed no choice. Same methods as in section 5.

<!-- table:holdout_dm -->

<!-- table:holdout_coverage -->

### Does anything beat the naive baseline and buy-and-hold after costs?

Read with the three holdout tables above; no figure in this section is typed by hand.

- **Price target: no.** For every horizon, no model's `rmse` in *Holdout forecast accuracy* is
  below the naive row of the same horizon; the closest models stay within a fraction of a percent
  above it. This repeats
  the walk-forward result: with returns this close to unpredictable, "tomorrow = today" is very
  hard to beat on price error.
- **Log-return target: yes on error against naive, no against the random walk, no on direction.**
  All four models have a clearly lower `rmse` than the naive log-return baseline, and the
  Diebold–Mariano test finds the difference significant (*Significance and interval calibration on
  the holdout*). Against the zero-return forecast, though, no model is better and none is
  significant, the same result as in walk-forward: the gain over naive comes from shrinking forecasts
  towards zero, not from reading the next move. Directional accuracy (`dir_acc`) is below one half
  for every model.
- **Prediction intervals.** GARCH's 95% log-return intervals cover close to 95% of the holdout days
  and pass Kupiec's test at every horizon; the Kalman filter's are too wide on the log-return target.
- **Walk-forward vs holdout.** Return-forecast errors are lower on the holdout than in
  walk-forward for every model, including naive (*Holdout next to walk-forward*). The holdout was a
  calmer six months than the 2018–2026 average, so the lower error reflects the market, not better
  models. Price errors, which scale with the price level, are higher.
- **Trading, net of costs: nothing reliable.** GARCH and the Kalman log-return strategies forecast
  a positive mean throughout, so they stayed long and simply tracked buy-and-hold, which lost money
  over the holdout (*Holdout backtest*). RNN and LSTM traded more and paid more cost; LSTM lost less
  than buy-and-hold but still lost. The two positive net results are isolated: the Kalman price
  strategy at horizon 10 lost most of its capital in walk-forward (*Trading performance*), and the
  naive log-return strategy at horizon 5 earned only a small return there. Over 183 days they
  should be read as noise, not as an edge.

**Conclusion.** Over the frozen holdout no model family beats the naive baseline on price error,
no model beats a zero-return (random-walk) forecast on log returns, and none beats buy-and-hold
after costs in a way that is consistent with its walk-forward record. GARCH remains useful for what
it is built for: volatility and calibrated prediction intervals (its standardized residuals show no
remaining clustering in section 5, and its holdout intervals pass Kupiec's test), not direction.

## 7. Limitations and extensions

- One asset and one six-month holdout: the holdout estimate is unbiased but noisy, and it covers a
  single market regime.
- Signals use only the sign of the forecast with a fixed cost rate; no slippage model beyond the
  per-side cost. Volatility-targeted sizing was added afterwards (section 5, spec 012) and is
  evaluated on development data only; sizing by forecast confidence is not implemented.
- Residual diagnostics are in-sample by design.
- For horizons above 1 the first holdout forecasts are decided on the last development days, so
  those backtests start a few days before the cutoff (see `n_days` in the holdout backtest table).
  No holdout data enters any decision; only the profit-and-loss window is slightly wider.
- The Kalman filter's standardized innovations remain autocorrelated, so the local-level model
  leaves structure unexplained; a local linear trend or an ARMA measurement error are candidates.
- The softmax direction classifiers (section 3) were built after the holdout was read, so they have
  walk-forward results on development data only; a clean out-of-sample test needs a new holdout
  period that starts after they were frozen.
- Extensions: external factors (DXY, VIX, S&P 500, ETH) as model inputs (the data layer already
  builds them, lagged one bar) and volatility-targeted position sizing from GARCH's `σ_t`.

## 8. User interface

The guideline asks for a UI in which the user chooses the asset, the start and end dates, the model
and whether to predict the price or its log return. The project ships two front ends over **one**
service layer:

- **Web app (primary).** A React single-page app (`web/`, Vite, TypeScript, TradingView Lightweight
  Charts) served by a thin FastAPI adapter (`src/api/`). Pages: *Overview* (latest close and change
  per coin), *Forecast*, *Backtest*, *Compare*, *Models* (the guideline's equations next to what is
  implemented and the settings each model runs with) and *Findings* (the frozen holdout answers of
  section 6, read from the saved results).
- **Streamlit app (fallback).** `src/app/streamlit_app.py`, the original UI, kept working.

**Design rules that make the UI trustworthy.**

- *One source of numbers.* Every KPI, table and chart series is built once in `src/app/views.py`
  with its raw value and its display text; both front ends show that text, so they agree to the last
  digit. A test runs the Streamlit page and checks its metrics equal the API's on three reference
  runs (a GARCH walk-forward, a Kalman quick split and a direction classifier).
- *The holdout stays locked in the UI.* Every endpoint that loads data, fits, backtests or compares
  refuses with HTTP 423 unless `holdout.mode` is `dev`; the Overview is tested never to show a date
  on or after the cutoff. The Findings page reads only the files the recorded holdout run wrote.
- *Long runs are server jobs.* A walk-forward fit runs on one server worker; progress streams to
  the browser fold by fold; *Stop* takes effect at the next fold and stores nothing; a reloaded page
  reattaches to the running job. Changing a backtest setting re-trades the stored forecasts and never
  refits a model.
- *Accessible.* Keyboard-operable controls, WCAG AA text contrast in both themes, colour-blind-safe
  model colours (checked with a palette validator), chart text summaries and real tables; automated
  accessibility checks run on every page.

Screenshots below are taken on real Yahoo Finance data in development mode.

![Overview page](ui/real/overview.png)

![Forecast page: GARCH(1,1) walk-forward on BTC log returns](ui/real/forecast.png)

![Backtest page: the same forecasts traded after costs](ui/real/backtest.png)

![Compare page: leaderboard on one shared fold plan](ui/real/compare.png)

![Models page: guideline equations and implementation](ui/real/models.png)

![Findings page: the frozen holdout answers](ui/real/findings.png)

**Running it.** `npm --prefix web ci && npm --prefix web run build`, then `python -m src.api` serves
the app and the API on `http://127.0.0.1:8000`; the Streamlit fallback runs with
`streamlit run src/app/streamlit_app.py`.

## 9. How to reproduce

1. `source .venv/bin/activate && pip install -r requirements.txt`
2. Check `configs/data.yaml → holdout.mode: dev`.
3. Run `notebooks/01_btc_eda.ipynb`, then `notebooks/02_model_comparison.ipynb`
   (`RUN_GRID = True`; this fits every model and freezes the configuration).
4. Set `holdout.mode: final_eval` in `configs/data.yaml`, run
   `notebooks/03_holdout_evaluation.ipynb` (it re-renders this report), then set
   `holdout.mode: dev` again.
5. Significance, interval calibration and cost sensitivity (sections 5 and 6, `holdout.mode: dev`):
   `python -m src.analysis.significance` (settings in `configs/significance.yaml`; reads the saved
   forecasts, refits nothing).
6. Volatility forecasts (section 5, development data, `holdout.mode: dev`):
   `python -m src.analysis.volatility` (settings in `configs/volatility.yaml`) and position sizing:
   `python -m src.analysis.sizing` (uses the saved grid in `reports/dev`), then
   `python -m src.analysis.report` to re-render this report.
7. Seed, horizons, fold settings, costs and model hyperparameters live in `configs/`
   (`experiment.yaml`, `validation.yaml`, `backtest.yaml`, `models/*.yaml`, `analysis.yaml`);
   the frozen manifest under `reports/manifests/` records the exact values used.
8. Tests: `pytest` (fast, offline), `pytest -m slow` (full-training and notebook-execution tests);
   web UI: `npm --prefix web run typecheck`, `lint`, `test`, `build` and `e2e`.
