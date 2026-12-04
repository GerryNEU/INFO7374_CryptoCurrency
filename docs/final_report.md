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

BTC-USD · 2014-09-17..2026-05-31 · descriptive · no trading

|                                                 | value                 |
|:------------------------------------------------|:----------------------|
| observations                                    | 4274                  |
| first date                                      | 2014-09-18            |
| last date                                       | 2026-05-31            |
| mean daily log return                           | 0.0011887483087658474 |
| std of daily log return                         | 0.03513571354763848   |
| annualized volatility (x sqrt 365, 7d calendar) | 0.6712668647960532    |
| skewness                                        | -0.7092662646806767   |
| excess kurtosis                                 | 11.852005726314346    |
| minimum                                         | -0.4647301753397741   |
| minimum date                                    | 2020-03-12            |
| maximum                                         | 0.2251189543413279    |
| maximum date                                    | 2017-12-07            |
| Jarque-Bera statistic                           | 25309.073695382307    |
| Jarque-Bera p-value                             | 0.0                   |
| Jarque-Bera verdict                             | non-normal            |
| corrected spike bars                            | 0                     |

![Return distribution](../reports/figures/eda_hist_qq.png)

### Stationarity

ADF tests the null of a unit root; KPSS tests the null of stationarity. Reading both together
guards against the low power of either test alone.

BTC-USD · 2014-09-17..2026-05-31 · descriptive · no trading

|    | test   | series     |   lag |   statistic |   p_value |   alpha | reject   | verdict        | combined                   | p_value_bounded   | note                                                               | params                                                               |
|---:|:-------|:-----------|------:|------------:|----------:|--------:|:---------|:---------------|:---------------------------|:------------------|:-------------------------------------------------------------------|:---------------------------------------------------------------------|
|  0 | adf    | log_price  |    10 |      -1.46  |    0.8426 |    0.05 | False    | non-stationary | both agree: non-stationary | False             |                                                                    | {"autolag": "AIC", "n_dropped": 0, "nobs": 4264, "regression": "ct"} |
|  1 | kpss   | log_price  |    40 |       1.346 |    0.01   |    0.05 | True     | non-stationary | both agree: non-stationary | True              | p-value is at the edge of the KPSS table (true value is beyond it) | {"n_dropped": 0, "nlags": "auto", "nobs": 4275, "regression": "ct"}  |
|  2 | adf    | log_return |     9 |     -19.87  |    0      |    0.05 | True     | stationary     | both agree: stationary     | False             |                                                                    | {"autolag": "AIC", "n_dropped": 1, "nobs": 4264, "regression": "c"}  |
|  3 | kpss   | log_return |    13 |       0.141 |    0.1    |    0.05 | False    | stationary     | both agree: stationary     | True              | p-value is at the edge of the KPSS table (true value is beyond it) | {"n_dropped": 1, "nlags": "auto", "nobs": 4274, "regression": "c"}   |

### Autocorrelation and volatility clustering

![ACF/PACF of returns](../reports/figures/eda_acf_returns.png)

![ACF/PACF of squared returns](../reports/figures/eda_acf_sq_returns.png)

BTC-USD · 2014-09-17..2026-05-31 · descriptive · no trading

|    | test         | series       |   lag |   statistic |   p_value |   alpha | reject   | verdict            | p_value_bounded   | note   | params                         |
|---:|:-------------|:-------------|------:|------------:|----------:|--------:|:---------|:-------------------|:------------------|:-------|:-------------------------------|
|  0 | ljung_box    | log_return   |     5 |       4.236 | 0.516     |    0.05 | False    | no autocorrelation | False             |        | {"n_dropped": 1, "nobs": 4274} |
|  1 | ljung_box    | log_return   |    10 |      20.62  | 0.02392   |    0.05 | True     | autocorrelated     | False             |        | {"n_dropped": 1, "nobs": 4274} |
|  2 | ljung_box    | log_return   |    20 |      30.3   | 0.06506   |    0.05 | False    | no autocorrelation | False             |        | {"n_dropped": 1, "nobs": 4274} |
|  3 | ljung_box_sq | log_return^2 |     5 |     134.4   | 2.703e-27 |    0.05 | True     | autocorrelated     | False             |        | {"n_dropped": 1, "nobs": 4274} |
|  4 | ljung_box_sq | log_return^2 |    10 |     201.7   | 7.107e-38 |    0.05 | True     | autocorrelated     | False             |        | {"n_dropped": 1, "nobs": 4274} |
|  5 | ljung_box_sq | log_return^2 |    20 |     251.7   | 5.12e-42  |    0.05 | True     | autocorrelated     | False             |        | {"n_dropped": 1, "nobs": 4274} |

BTC-USD · 2014-09-17..2026-05-31 · descriptive · no trading

|    | test    | series     |   lag |   statistic |   p_value |   alpha | reject   | verdict      | p_value_bounded   | note   | params                         |
|---:|:--------|:-----------|------:|------------:|----------:|--------:|:---------|:-------------|:------------------|:-------|:-------------------------------|
|  0 | arch_lm | log_return |    10 |       149.1 | 5.738e-27 |    0.05 | True     | ARCH effects | False             |        | {"n_dropped": 1, "nobs": 4274} |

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

BTC-USD · 2018-01-01..2026-05-31 · log_return h=1 · in-sample diagnostics · no trading

|                   |   unconditional |    guideline |
|:------------------|----------------:|-------------:|
| mu                |       0.001148  |    0.001356  |
| omega             |       5.279e-05 |    0.0001121 |
| alpha             |       0.1096    |    0.157     |
| beta              |       0.8542    |    0.7635    |
| nu                |                 |              |
| persistence       |       0.9638    |    0.9205    |
| long_run_variance |       0.001457  |    0.001409  |
| init_variance     |       0.001457  |    0.0001329 |
| init_fallback     |       0         |    0         |
| n_obs             |    3072         | 3072         |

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

BTC-USD · 2018-01-01..2026-05-31 · expanding scheme · walk-forward · no trading

|    | model            | target     |   horizon |   n_scored |       rmse |        mae |   mape |   dir_acc |   rmse_ratio |   mae_ratio |
|---:|:-----------------|:-----------|----------:|-----------:|-----------:|-----------:|-------:|----------:|-------------:|------------:|
|  0 | garch            | price      |         1 |       2700 | 1422       |  866.3     |  2.148 |    0.5048 |       1.002  |      1.002  |
|  1 | kalman           | price      |         1 |       2700 | 1419       |  862.4     |  2.137 |    0.5263 |       0.9991 |      0.9977 |
|  2 | rnn              | price      |         1 |       2700 | 1424       |  866.1     |  2.152 |    0.5063 |       1.003  |      1.002  |
|  3 | lstm             | price      |         1 |       2700 | 1422       |  866.3     |  2.158 |    0.4952 |       1.001  |      1.002  |
|  4 | naive (baseline) | price      |         1 |       2700 | 1420       |  864.4     |  2.142 |           |       1      |      1      |
|  5 | garch            | log_return |         1 |       2700 |    0.03254 |    0.02144 |        |    0.5048 |       0.6887 |      0.6579 |
|  6 | kalman           | log_return |         1 |       2700 |    0.03259 |    0.02147 |        |    0.5015 |       0.6897 |      0.6588 |
|  7 | rnn              | log_return |         1 |       2700 |    0.03262 |    0.02148 |        |    0.5063 |       0.6904 |      0.659  |
|  8 | lstm             | log_return |         1 |       2700 |    0.03262 |    0.02155 |        |    0.4952 |       0.6904 |      0.6613 |
|  9 | naive (baseline) | log_return |         1 |       2700 |    0.04725 |    0.03259 |        |    0.4748 |       1      |      1      |
| 10 | garch            | price      |         5 |       2700 | 3082       | 2003       |  5.112 |    0.5259 |       1.008  |      1.008  |
| 11 | kalman           | price      |         5 |       2700 | 3057       | 1986       |  5.065 |    0.5193 |       1      |      0.9993 |
| 12 | naive (baseline) | price      |         5 |       2700 | 3057       | 1988       |  5.069 |           |       1      |      1      |
| 13 | garch            | price      |        10 |       2698 | 4404       | 2917       |  7.465 |    0.5315 |       1.017  |      1.017  |
| 14 | kalman           | price      |        10 |       2698 | 4333       | 2868       |  7.33  |    0.5015 |       1      |      1      |
| 15 | naive (baseline) | price      |        10 |       2698 | 4333       | 2868       |  7.331 |           |       1      |      1      |
| 16 | garch            | log_return |         5 |       2700 |    0.03254 |    0.02144 |        |    0.5052 |       0.7114 |      0.6687 |
| 17 | kalman           | log_return |         5 |       2700 |    0.03258 |    0.02145 |        |    0.5056 |       0.7124 |      0.6691 |
| 18 | naive (baseline) | log_return |         5 |       2700 |    0.04574 |    0.03206 |        |    0.4833 |       1      |      1      |
| 19 | garch            | log_return |        10 |       2698 |    0.03249 |    0.0214  |        |    0.5041 |       0.7153 |      0.6714 |
| 20 | kalman           | log_return |        10 |       2698 |    0.03252 |    0.0214  |        |    0.5044 |       0.716  |      0.6715 |
| 21 | naive (baseline) | log_return |        10 |       2698 |    0.04542 |    0.03187 |        |    0.5026 |       1      |      1      |

BTC-USD · 2018-01-01..2026-05-31 · expanding scheme · walk-forward · no trading

| model   | target   | horizon   | error   |
|---------|----------|-----------|---------|

![GARCH log-return forecasts](../reports/figures/dev_forecast_garch_log_return_h1.png)

![LSTM price forecasts](../reports/figures/dev_forecast_lstm_price_h1.png)

### Trading performance

BTC-USD · 2018-01-01..2026-05-31 · expanding scheme · walk-forward · 0.1% per side, gross and net

|    | model            | target     |   horizon |   total_return |   annual_return |   annual_vol |    sharpe |   max_drawdown |   calmar |   turnover |   exposure_share |   hit_rate |   total_cost |   n_days |
|---:|:-----------------|:-----------|----------:|---------------:|----------------:|-------------:|----------:|---------------:|---------:|-----------:|-----------------:|-----------:|-------------:|---------:|
|  0 | garch            | price      |         1 |         2.418  |         0.1808  |       0.6152 |  0.5761   |         0.7957 |  0.2272  |        4   |           0.9996 |     0.5054 |     0.004077 |     2700 |
|  1 | kalman           | price      |         1 |        -0.9993 |        -0.6224  |       0.615  | -1.266    |         0.9995 | -0.6227  |     2776   |           0.9996 |     0.4983 |     2.772    |     2700 |
|  2 | rnn              | price      |         1 |        -0.9883 |        -0.4518  |       0.6158 | -0.6606   |         0.9908 | -0.456   |     2108   |           0.9996 |     0.4876 |     2.105    |     2700 |
|  3 | lstm             | price      |         1 |        -0.9523 |        -0.3373  |       0.616  | -0.3609   |         0.9706 | -0.3475  |      552   |           0.9996 |     0.4854 |     0.5493   |     2700 |
|  4 | naive (baseline) | price      |         1 |         0      |         0       |       0      |           |         0      |          |        0   |           0      |            |     0        |     2700 |
|  5 | buy_and_hold     | price      |         1 |        18.48   |         0.494   |       0.6147 |  0.9644   |         0.7663 |  0.6446  |        2   |           0.9996 |     0.5106 |     0.002004 |     2700 |
|  6 | garch            | log_return |         1 |         2.418  |         0.1808  |       0.6152 |  0.5761   |         0.7957 |  0.2272  |        4   |           0.9996 |     0.5054 |     0.004077 |     2700 |
|  7 | kalman           | log_return |         1 |        -0.3377 |        -0.05417 |       0.6156 |  0.2159   |         0.9105 | -0.05949 |       56   |           0.9996 |     0.5013 |     0.05563  |     2700 |
|  8 | rnn              | log_return |         1 |        -0.9883 |        -0.4518  |       0.6158 | -0.6606   |         0.9908 | -0.456   |     2108   |           0.9996 |     0.4876 |     2.105    |     2700 |
|  9 | lstm             | log_return |         1 |        -0.9523 |        -0.3373  |       0.616  | -0.3609   |         0.9706 | -0.3475  |      552   |           0.9996 |     0.4854 |     0.5493   |     2700 |
| 10 | naive (baseline) | log_return |         1 |        -0.7376 |        -0.1654  |       0.6147 |  0.009615 |         0.8237 | -0.2009  |     2836   |           0.9996 |     0.5006 |     2.84     |     2700 |
| 11 | buy_and_hold     | log_return |         1 |        18.48   |         0.494   |       0.6147 |  0.9644   |         0.7663 |  0.6446  |        2   |           0.9996 |     0.5106 |     0.002004 |     2700 |
| 12 | garch            | price      |         5 |         2.486  |         0.1836  |       0.6134 |  0.58     |         0.7957 |  0.2308  |        4   |           0.9996 |     0.5057 |     0.00402  |     2704 |
| 13 | kalman           | price      |         5 |        -0.8757 |        -0.2453  |       0.3011 | -0.7797   |         0.9202 | -0.2666  |      555.2 |           0.9993 |     0.5063 |     0.555    |     2704 |
| 14 | naive (baseline) | price      |         5 |         0      |         0       |       0      |           |         0      |          |        0   |           0      |            |     0        |     2704 |
| 15 | buy_and_hold     | price      |         5 |        17.61   |         0.4839  |       0.6144 |  0.9536   |         0.7663 |  0.6314  |        2   |           0.9996 |     0.5102 |     0.001989 |     2704 |
| 16 | garch            | price      |        10 |         2.239  |         0.1717  |       0.6126 |  0.5634   |         0.7957 |  0.2158  |        4   |           0.9993 |     0.5046 |     0.004018 |     2707 |
| 17 | kalman           | price      |        10 |        -0.6597 |        -0.1353  |       0.198  | -0.6338   |         0.7414 | -0.1825  |      266.2 |           0.7377 |     0.5088 |     0.2662   |     2707 |
| 18 | naive (baseline) | price      |        10 |         0      |         0       |       0      |           |         0      |          |        0   |           0      |            |     0        |     2707 |
| 19 | buy_and_hold     | price      |        10 |        17.62   |         0.4833  |       0.6141 |  0.9532   |         0.7663 |  0.6307  |        2   |           0.9996 |     0.51   |     0.001998 |     2707 |
| 20 | garch            | log_return |         5 |         2.486  |         0.1836  |       0.6134 |  0.58     |         0.7957 |  0.2308  |        4   |           0.9996 |     0.5057 |     0.00402  |     2704 |
| 21 | kalman           | log_return |         5 |        -0.2807 |        -0.0435  |       0.5913 |  0.2215   |         0.9021 | -0.04822 |       27.2 |           0.9996 |     0.5043 |     0.02716  |     2704 |
| 22 | naive (baseline) | log_return |         5 |         0.2927 |         0.03526 |       0.3    |  0.2626   |         0.5533 |  0.06373 |      558.4 |           0.9993 |     0.4937 |     0.5586   |     2704 |
| 23 | buy_and_hold     | log_return |         5 |        17.61   |         0.4839  |       0.6144 |  0.9536   |         0.7663 |  0.6314  |        2   |           0.9996 |     0.5102 |     0.001989 |     2704 |
| 24 | garch            | log_return |        10 |         2.239  |         0.1717  |       0.6126 |  0.5634   |         0.7957 |  0.2158  |        4   |           0.9993 |     0.5046 |     0.004018 |     2707 |
| 25 | kalman           | log_return |        10 |        -0.3017 |        -0.04726 |       0.5916 |  0.2158   |         0.904  | -0.05228 |       22.4 |           0.9959 |     0.5056 |     0.02235  |     2707 |
| 26 | naive (baseline) | log_return |        10 |         0.1989 |         0.02476 |       0.1965 |  0.2217   |         0.5002 |  0.0495  |      269.8 |           0.7348 |     0.4877 |     0.2698   |     2707 |
| 27 | buy_and_hold     | log_return |        10 |        17.62   |         0.4833  |       0.6141 |  0.9532   |         0.7663 |  0.6307  |        2   |           0.9996 |     0.51   |     0.001998 |     2707 |

BTC-USD · 2018-01-01..2026-05-31 · expanding scheme · walk-forward · 0.1% per side, gross and net

|    | model            | target     |   horizon |   total_return |   annual_return |   annual_vol |   sharpe |   max_drawdown |   calmar |   turnover |   exposure_share |   hit_rate |   total_cost |   n_days |
|---:|:-----------------|:-----------|----------:|---------------:|----------------:|-------------:|---------:|---------------:|---------:|-----------:|-----------------:|-----------:|-------------:|---------:|
|  0 | garch            | price      |         1 |         2.432  |         0.1814  |       0.6152 |   0.577  |         0.7957 |  0.228   |        4   |           0.9996 |     0.5054 |     0.004077 |     2700 |
|  1 | kalman           | price      |         1 |        -0.988  |        -0.4502  |       0.6152 |  -0.6563 |         0.9958 | -0.4521  |     2776   |           0.9996 |     0.4983 |     2.772    |     2700 |
|  2 | rnn              | price      |         1 |        -0.9033 |        -0.2708  |       0.6155 |  -0.1985 |         0.9278 | -0.2918  |     2108   |           0.9996 |     0.4876 |     2.105    |     2700 |
|  3 | lstm             | price      |         1 |        -0.9172 |        -0.2859  |       0.6155 |  -0.2405 |         0.9595 | -0.298   |      552   |           0.9996 |     0.4854 |     0.5493   |     2700 |
|  4 | naive (baseline) | price      |         1 |         0      |         0       |       0      |          |         0      |          |        0   |           0      |            |     0        |     2700 |
|  5 | buy_and_hold     | price      |         1 |        18.52   |         0.4944  |       0.6147 |   0.9649 |         0.7663 |  0.6451  |        2   |           0.9996 |     0.5106 |     0.002004 |     2700 |
|  6 | garch            | log_return |         1 |         2.432  |         0.1814  |       0.6152 |   0.577  |         0.7957 |  0.228   |        4   |           0.9996 |     0.5054 |     0.004077 |     2700 |
|  7 | kalman           | log_return |         1 |        -0.2995 |        -0.04698 |       0.6155 |   0.2282 |         0.9093 | -0.05166 |       56   |           0.9996 |     0.5013 |     0.05563  |     2700 |
|  8 | rnn              | log_return |         1 |        -0.9033 |        -0.2708  |       0.6155 |  -0.1985 |         0.9278 | -0.2918  |     2108   |           0.9996 |     0.4876 |     2.105    |     2700 |
|  9 | lstm             | log_return |         1 |        -0.9172 |        -0.2859  |       0.6155 |  -0.2405 |         0.9595 | -0.298   |      552   |           0.9996 |     0.4854 |     0.5493   |     2700 |
| 10 | naive (baseline) | log_return |         1 |         3.486  |         0.225   |       0.6152 |   0.6337 |         0.715  |  0.3146  |     2836   |           0.9996 |     0.5006 |     2.84     |     2700 |
| 11 | buy_and_hold     | log_return |         1 |        18.52   |         0.4944  |       0.6147 |   0.9649 |         0.7663 |  0.6451  |        2   |           0.9996 |     0.5106 |     0.002004 |     2700 |
| 12 | garch            | price      |         5 |         2.5    |         0.1843  |       0.6135 |   0.5808 |         0.7957 |  0.2316  |        4   |           0.9996 |     0.5057 |     0.00402  |     2704 |
| 13 | kalman           | price      |         5 |        -0.7834 |        -0.1866  |       0.3011 |  -0.5309 |         0.8817 | -0.2116  |      555.2 |           0.9993 |     0.5063 |     0.555    |     2704 |
| 14 | naive (baseline) | price      |         5 |         0      |         0       |       0      |          |         0      |          |        0   |           0      |            |     0        |     2704 |
| 15 | buy_and_hold     | price      |         5 |        17.65   |         0.4843  |       0.6144 |   0.954  |         0.7663 |  0.6319  |        2   |           0.9996 |     0.5102 |     0.001989 |     2704 |
| 16 | garch            | price      |        10 |         2.252  |         0.1724  |       0.6126 |   0.5643 |         0.7957 |  0.2166  |        4   |           0.9993 |     0.5046 |     0.004018 |     2707 |
| 17 | kalman           | price      |        10 |        -0.5559 |        -0.1037  |       0.198  |  -0.4525 |         0.6907 | -0.1501  |      266.2 |           0.7377 |     0.5088 |     0.2662   |     2707 |
| 18 | naive (baseline) | price      |        10 |         0      |         0       |       0      |          |         0      |          |        0   |           0      |            |     0        |     2707 |
| 19 | buy_and_hold     | price      |        10 |        17.66   |         0.4837  |       0.6141 |   0.9536 |         0.7663 |  0.6312  |        2   |           0.9996 |     0.51   |     0.001998 |     2707 |
| 20 | garch            | log_return |         5 |         2.5    |         0.1843  |       0.6135 |   0.5808 |         0.7957 |  0.2316  |        4   |           0.9996 |     0.5057 |     0.00402  |     2704 |
| 21 | kalman           | log_return |         5 |        -0.2608 |        -0.03998 |       0.5913 |   0.2277 |         0.901  | -0.04437 |       27.2 |           0.9996 |     0.5043 |     0.02716  |     2704 |
| 22 | naive (baseline) | log_return |         5 |         1.26   |         0.1163  |       0.3    |   0.5139 |         0.4774 |  0.2437  |      558.4 |           0.9993 |     0.4937 |     0.5586   |     2704 |
| 23 | buy_and_hold     | log_return |         5 |        17.65   |         0.4843  |       0.6144 |   0.954  |         0.7663 |  0.6319  |        2   |           0.9996 |     0.5102 |     0.001989 |     2704 |
| 24 | garch            | log_return |        10 |         2.252  |         0.1724  |       0.6126 |   0.5643 |         0.7957 |  0.2166  |        4   |           0.9993 |     0.5046 |     0.004018 |     2707 |
| 25 | kalman           | log_return |        10 |        -0.2858 |        -0.04438 |       0.5916 |   0.2209 |         0.9029 | -0.04915 |       22.4 |           0.9959 |     0.5056 |     0.02235  |     2707 |
| 26 | naive (baseline) | log_return |        10 |         0.5702 |         0.06273 |       0.1965 |   0.4069 |         0.3965 |  0.1582  |      269.8 |           0.7348 |     0.4877 |     0.2698   |     2707 |
| 27 | buy_and_hold     | log_return |        10 |        17.66   |         0.4837  |       0.6141 |   0.9536 |         0.7663 |  0.6312  |        2   |           0.9996 |     0.51   |     0.001998 |     2707 |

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

BTC-USD · 2018-01-01..2026-05-31 · log_return · expanding scheme · walk-forward · no trading

|    | asset   |   horizon | model       |   n_folds |   n_scored |   variance_mae |   qlike |   qlike_diff |   variance_mae_ratio |   fold_win_share |
|---:|:--------|----------:|:------------|----------:|-----------:|---------------:|--------:|-------------:|---------------------:|-----------------:|
|  0 | BTC-USD |         1 | garch       |        90 |       2700 |       0.001412 |  -5.95  |     -0.0576  |                1.1   |           0.4889 |
|  1 | BTC-USD |         1 | rolling_var |        90 |       2700 |       0.001306 |  -5.714 |      0.1776  |                1.017 |           0.1889 |
|  2 | BTC-USD |         1 | ewma        |        90 |       2700 |       0.001284 |  -5.892 |      0       |                1     |           0.3222 |
|  3 | BTC-USD |         5 | garch       |        90 |       2700 |       0.001479 |  -5.89  |     -0.09876 |                1.135 |           0.4    |
|  4 | BTC-USD |         5 | rolling_var |        90 |       2700 |       0.001326 |  -5.624 |      0.1674  |                1.018 |           0.2333 |
|  5 | BTC-USD |         5 | ewma        |        90 |       2700 |       0.001303 |  -5.791 |      0       |                1     |           0.3667 |
|  6 | BTC-USD |        10 | garch       |        90 |       2698 |       0.00155  |  -5.847 |     -0.1143  |                1.172 |           0.4222 |
|  7 | BTC-USD |        10 | rolling_var |        90 |       2698 |       0.001341 |  -5.541 |      0.1919  |                1.014 |           0.2444 |
|  8 | BTC-USD |        10 | ewma        |        90 |       2698 |       0.001322 |  -5.733 |      0       |                1     |           0.3333 |

The same comparison for every coin in scope:

BTC-USD, ETH-USD, SOL-USD, BNB-USD, XRP-USD · 2018-01-01..2026-05-31 · log_return · expanding scheme · walk-forward · no trading

|    | asset   |   horizon | best_qlike   | best_variance_mae   |   garch_qlike_diff |   garch_mae_ratio |
|---:|:--------|----------:|:-------------|:--------------------|-------------------:|------------------:|
|  0 | BTC-USD |         1 | garch        | ewma                |          -0.0576   |             1.1   |
|  1 | BTC-USD |         5 | garch        | ewma                |          -0.09876  |             1.135 |
|  2 | BTC-USD |        10 | garch        | ewma                |          -0.1143   |             1.172 |
|  3 | ETH-USD |         1 | garch        | ewma                |          -0.01391  |             1.056 |
|  4 | ETH-USD |         5 | garch        | ewma                |          -0.02589  |             1.078 |
|  5 | ETH-USD |        10 | garch        | ewma                |          -0.01985  |             1.096 |
|  6 | SOL-USD |         1 | ewma         | ewma                |           0.002367 |             1.131 |
|  7 | SOL-USD |         5 | garch        | ewma                |          -0.04421  |             1.241 |
|  8 | SOL-USD |        10 | garch        | ewma                |          -0.05467  |             1.321 |
|  9 | BNB-USD |         1 | garch        | ewma                |          -0.03626  |             1.079 |
| 10 | BNB-USD |         5 | garch        | ewma                |          -0.03232  |             1.169 |
| 11 | BNB-USD |        10 | garch        | ewma                |          -0.05297  |             1.27  |
| 12 | XRP-USD |         1 | garch        | ewma                |          -0.2053   |             1.134 |
| 13 | XRP-USD |         5 | garch        | ewma                |          -0.2474   |             1.341 |
| 14 | XRP-USD |        10 | garch        | ewma                |          -0.2659   |             1.551 |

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

BTC-USD · 2018-01-01..2026-05-31 · expanding scheme · walk-forward · 0.1% per side, gross and net; vol target 0.2, cap 1

|    | model        | sizing     | vol_source   | basis   |   total_return |   annual_return |   annual_vol |   sharpe |   max_drawdown |   mean_abs_exposure |   turnover |   total_cost |   n_missing_vol_days |
|---:|:-------------|:-----------|:-------------|:--------|---------------:|----------------:|-------------:|---------:|---------------:|--------------------:|-----------:|-------------:|---------------------:|
|  0 | garch        | sign       |              | net     |        2.418   |        0.1808   |       0.6152 |  0.5761  |         0.7957 |              0.9996 |       4    |     0.004077 |                    0 |
|  1 | garch        | sign       |              | gross   |        2.432   |        0.1814   |       0.6152 |  0.577   |         0.7957 |              0.9996 |       4    |     0.004077 |                    0 |
|  2 | buy_and_hold | sign       |              | net     |       18.48    |        0.494    |       0.6147 |  0.9644  |         0.7663 |              0.9996 |       2    |     0.002004 |                    0 |
|  3 | buy_and_hold | sign       |              | gross   |       18.52    |        0.4944   |       0.6147 |  0.9649  |         0.7663 |              0.9996 |       2    |     0.002004 |                    0 |
|  4 | buy_and_hold | vol_target | ewma         | net     |        3.081   |        0.2094   |       0.2243 |  0.9599  |         0.3902 |              0.3938 |      38.77 |     0.0388   |                    0 |
|  5 | buy_and_hold | vol_target | ewma         | gross   |        3.242   |        0.2157   |       0.2243 |  0.9833  |         0.3875 |              0.3938 |      38.77 |     0.0388   |                    0 |
|  6 | garch        | vol_target | ewma         | net     |        1.047   |        0.1017   |       0.2245 |  0.5437  |         0.448  |              0.3938 |      38.99 |     0.03898  |                    0 |
|  7 | garch        | vol_target | ewma         | gross   |        1.128   |        0.1075   |       0.2245 |  0.5672  |         0.4468 |              0.3938 |      38.99 |     0.03898  |                    0 |
|  8 | garch        | vol_target | forecast     | net     |        0.9061  |        0.09112  |       0.1834 |  0.5671  |         0.3924 |              0.3211 |      34.78 |     0.03478  |                    0 |
|  9 | garch        | vol_target | forecast     | gross   |        0.9736  |        0.09626  |       0.1834 |  0.5927  |         0.391  |              0.3211 |      34.78 |     0.03478  |                    0 |
| 10 | kalman       | sign       |              | net     |       -0.3377  |       -0.05417  |       0.6156 |  0.2159  |         0.9105 |              0.9996 |      56    |     0.05563  |                    0 |
| 11 | kalman       | sign       |              | gross   |       -0.2995  |       -0.04698  |       0.6155 |  0.2282  |         0.9093 |              0.9996 |      56    |     0.05563  |                    0 |
| 12 | kalman       | vol_target | ewma         | net     |       -0.01699 |       -0.002314 |       0.2246 |  0.102   |         0.5546 |              0.3938 |      60.41 |     0.06035  |                    0 |
| 13 | kalman       | vol_target | ewma         | gross   |        0.04424 |        0.005869 |       0.2246 |  0.1384  |         0.5499 |              0.3938 |      60.41 |     0.06035  |                    0 |
| 14 | kalman       | vol_target | forecast     | net     |        0.2045  |        0.02547  |       0.1654 |  0.2345  |         0.4177 |              0.2728 |      15.31 |     0.01529  |                    0 |
| 15 | kalman       | vol_target | forecast     | gross   |        0.2231  |        0.0276   |       0.1654 |  0.2471  |         0.4155 |              0.2728 |      15.31 |     0.01529  |                    0 |
| 16 | rnn          | sign       |              | net     |       -0.9883  |       -0.4518   |       0.6158 | -0.6606  |         0.9908 |              0.9996 |    2108    |     2.105    |                    0 |
| 17 | rnn          | sign       |              | gross   |       -0.9033  |       -0.2708   |       0.6155 | -0.1985  |         0.9278 |              0.9996 |    2108    |     2.105    |                    0 |
| 18 | rnn          | vol_target | ewma         | net     |       -0.671   |       -0.1395   |       0.2246 | -0.5558  |         0.6955 |              0.3938 |     791.4  |     0.7914   |                    0 |
| 19 | rnn          | vol_target | ewma         | gross   |       -0.2739  |       -0.04234  |       0.2246 | -0.07961 |         0.4629 |              0.3938 |     791.4  |     0.7914   |                    0 |
| 20 | rnn          | vol_target | forecast     | net     |       -0.681   |       -0.1431   |       0.2105 | -0.6274  |         0.7134 |              0.3465 |     731.6  |     0.7313   |                    0 |
| 21 | rnn          | vol_target | forecast     | gross   |       -0.3367  |       -0.05399  |       0.2103 | -0.1579  |         0.508  |              0.3465 |     731.6  |     0.7313   |                    0 |
| 22 | lstm         | sign       |              | net     |       -0.9523  |       -0.3373   |       0.616  | -0.3609  |         0.9706 |              0.9996 |     552    |     0.5493   |                    0 |
| 23 | lstm         | sign       |              | gross   |       -0.9172  |       -0.2859   |       0.6155 | -0.2405  |         0.9595 |              0.9996 |     552    |     0.5493   |                    0 |
| 24 | lstm         | vol_target | ewma         | net     |       -0.4695  |       -0.08213  |       0.2248 | -0.2688  |         0.6241 |              0.3938 |     214.4  |     0.214    |                    0 |
| 25 | lstm         | vol_target | ewma         | gross   |       -0.3427  |       -0.05514  |       0.2246 | -0.1402  |         0.5844 |              0.3938 |     214.4  |     0.214    |                    0 |
| 26 | lstm         | vol_target | forecast     | net     |       -0.3936  |       -0.06538  |       0.211  | -0.2156  |         0.5348 |              0.3476 |     183.7  |     0.1834   |                    0 |
| 27 | lstm         | vol_target | forecast     | gross   |       -0.2712  |       -0.04187  |       0.2108 | -0.09811 |         0.491  |              0.3476 |     183.7  |     0.1834   |                    0 |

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

BTC-USD · 2018-01-01..2026-05-31 · expanding scheme · walk-forward · no trading

|    | model   | target     |   horizon | benchmark   |    n |   rmse_model |   rmse_benchmark |   rmse_ratio |   mean_loss_diff |   dm_stat |   p_value | significant   |
|---:|:--------|:-----------|----------:|:------------|-----:|-------------:|-----------------:|-------------:|-----------------:|----------:|----------:|:--------------|
|  0 | garch   | log_return |         1 | naive       | 2700 |      0.03254 |          0.04725 |       0.6887 |       -0.001174  |  -8.357   | 5.083e-17 | True          |
|  1 | garch   | log_return |         1 | zero        | 2700 |      0.03254 |          0.03253 |       1      |        8.831e-07 |   0.5326  | 0.7028    | False         |
|  2 | garch   | log_return |         5 | naive       | 2700 |      0.03254 |          0.04574 |       0.7114 |       -0.001033  |  -8.341   | 5.816e-17 | True          |
|  3 | garch   | log_return |         5 | zero        | 2700 |      0.03254 |          0.03253 |       1      |        1.044e-06 |   0.6334  | 0.7367    | False         |
|  4 | garch   | log_return |        10 | naive       | 2698 |      0.03249 |          0.04542 |       0.7153 |       -0.001008  | -10.14    | 4.774e-24 | True          |
|  5 | garch   | log_return |        10 | zero        | 2698 |      0.03249 |          0.03247 |       1.001  |        1.301e-06 |   0.7704  | 0.7794    | False         |
|  6 | garch   | price      |         1 | naive       | 2700 |   1422       |       1420       |       1.002  |     6250         |   1.06    | 0.8553    | False         |
|  7 | garch   | price      |         5 | naive       | 2700 |   3082       |       3057       |       1.008  |        1.55e+05  |   1.331   | 0.9083    | False         |
|  8 | garch   | price      |        10 | naive       | 2698 |   4404       |       4333       |       1.017  |        6.267e+05 |   1.365   | 0.9138    | False         |
|  9 | kalman  | log_return |         1 | naive       | 2700 |      0.03259 |          0.04725 |       0.6897 |       -0.001171  |  -8.349   | 5.432e-17 | True          |
| 10 | kalman  | log_return |         1 | zero        | 2700 |      0.03259 |          0.03253 |       1.002  |        4.051e-06 |   1.166   | 0.8782    | False         |
| 11 | kalman  | log_return |         5 | naive       | 2700 |      0.03258 |          0.04574 |       0.7124 |       -0.00103   |  -8.343   | 5.689e-17 | True          |
| 12 | kalman  | log_return |         5 | zero        | 2700 |      0.03258 |          0.03253 |       1.002  |        3.844e-06 |   1.155   | 0.8759    | False         |
| 13 | kalman  | log_return |        10 | naive       | 2698 |      0.03252 |          0.04542 |       0.716  |       -0.001005  | -10.13    | 5.351e-24 | True          |
| 14 | kalman  | log_return |        10 | zero        | 2698 |      0.03252 |          0.03247 |       1.002  |        3.567e-06 |   1.105   | 0.8653    | False         |
| 15 | kalman  | price      |         1 | naive       | 2700 |   1419       |       1420       |       0.9991 |    -3653         |  -0.6632  | 0.2536    | False         |
| 16 | kalman  | price      |         5 | naive       | 2700 |   3057       |       3057       |       1      |     1070         |   0.09903 | 0.5394    | False         |
| 17 | kalman  | price      |        10 | naive       | 2698 |   4333       |       4333       |       1      |     4750         |   0.3256  | 0.6276    | False         |
| 18 | lstm    | log_return |         1 | naive       | 2700 |      0.03262 |          0.04725 |       0.6904 |       -0.001169  |  -8.286   | 9.099e-17 | True          |
| 19 | lstm    | log_return |         1 | zero        | 2700 |      0.03262 |          0.03253 |       1.003  |        6.129e-06 |   1.415   | 0.9214    | False         |
| 20 | lstm    | price      |         1 | naive       | 2700 |   1422       |       1420       |       1.001  |     5469         |   0.799   | 0.7878    | False         |
| 21 | rnn     | log_return |         1 | naive       | 2700 |      0.03262 |          0.04725 |       0.6904 |       -0.001169  |  -8.25    | 1.22e-16  | True          |
| 22 | rnn     | log_return |         1 | zero        | 2700 |      0.03262 |          0.03253 |       1.003  |        6.273e-06 |   1.464   | 0.9284    | False         |
| 23 | rnn     | price      |         1 | naive       | 2700 |   1424       |       1420       |       1.003  |        1.179e+04 |   1.271   | 0.8981    | False         |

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

BTC-USD · 2018-01-01..2026-05-31 · expanding scheme · walk-forward · no trading

|    | model   | target     |   horizon |   level |    n |   coverage |   n_below |   n_above |   mean_width |   kupiec_lr |   p_value | calibrated   |
|---:|:--------|:-----------|----------:|--------:|-----:|-----------:|----------:|----------:|-------------:|------------:|----------:|:-------------|
|  0 | garch   | log_return |         1 |    0.95 | 2700 |     0.9589 |        54 |        57 |    0.1351    |      4.769  | 0.02898   | False        |
|  1 | garch   | log_return |         5 |    0.95 | 2700 |     0.9633 |        47 |        52 |    0.1416    |     11.09   | 0.0008669 | False        |
|  2 | garch   | log_return |        10 |    0.95 | 2698 |     0.9633 |        46 |        53 |    0.1474    |     11.04   | 0.0008933 | False        |
|  3 | garch   | price      |         1 |    0.95 | 2700 |     0.9589 |        54 |        57 | 5466         |      4.769  | 0.02898   | False        |
|  4 | garch   | price      |         5 |    0.95 | 2700 |     0.9581 |        58 |        55 |    1.268e+04 |      3.986  | 0.04589   | False        |
|  5 | garch   | price      |        10 |    0.95 | 2698 |     0.9522 |        58 |        71 |    1.864e+04 |      0.2755 | 0.5997    | True         |
|  6 | kalman  | log_return |         1 |    0.95 | 2700 |     0.9648 |        43 |        52 |    0.151     |     13.85   | 0.0001975 | False        |
|  7 | kalman  | log_return |         5 |    0.95 | 2700 |     0.9641 |        44 |        53 |    0.151     |     12.43   | 0.0004223 | False        |
|  8 | kalman  | log_return |        10 |    0.95 | 2698 |     0.9648 |        42 |        53 |    0.151     |     13.79   | 0.0002041 | False        |
|  9 | kalman  | price      |         1 |    0.95 | 2700 |     0.9652 |        43 |        51 | 6290         |     14.6    | 0.0001329 | False        |
| 10 | kalman  | price      |         5 |    0.95 | 2700 |     0.9663 |        41 |        50 |    1.361e+04 |     16.97   | 3.804e-05 | False        |
| 11 | kalman  | price      |        10 |    0.95 | 2698 |     0.9622 |        41 |        61 |    1.922e+04 |      9.19   | 0.002433  | False        |
| 12 | lstm    | log_return |         1 |    0.95 | 2700 |     0.9393 |        77 |        87 |    0.1266    |      6.155  | 0.0131    | False        |
| 13 | lstm    | price      |         1 |    0.95 | 2700 |     0.9393 |        77 |        87 | 4962         |      6.155  | 0.0131    | False        |
| 14 | rnn     | log_return |         1 |    0.95 | 2700 |     0.9385 |        79 |        87 |    0.1271    |      7.005  | 0.008129  | False        |
| 15 | rnn     | price      |         1 |    0.95 | 2700 |     0.9385 |        79 |        87 | 4978         |      7.005  | 0.008129  | False        |

GARCH and the Kalman filter cover slightly **more** than 95% of the walk-forward days (their
intervals are a little too wide), the RNN and LSTM slightly **less** (a little too narrow). The
deviations are at most about one and a half percentage points; with 2,700 days Kupiec's test detects
even that, so most rows are formally rejected while the intervals remain usable risk bands. Misses
fall on both sides of the interval (`n_below`, `n_above`), with slightly more above than below.

### How much cost can the strategies bear?

Every walk-forward strategy is re-traded on the saved forecasts at costs from 0% to 1% per side (no
model is refitted). The break-even cost is where the net Sharpe reaches zero.

BTC-USD · 2018-01-01..2026-05-31 · expanding scheme · walk-forward · costs 0%, 0.05%, 0.1%, 0.15%, 0.2%, 0.3%, 0.5%, 0.75%, 1% per side (default 0.1% per side, gross and net)

|    | model   | target     |   horizon |   sharpe_no_cost |   sharpe_default_cost |   buy_hold_sharpe | beats_buy_hold   |   turnover |   break_even_cost | status                            |
|---:|:--------|:-----------|----------:|-----------------:|----------------------:|------------------:|:-----------------|-----------:|------------------:|:----------------------------------|
|  0 | garch   | log_return |         1 |           0.577  |              0.5761   |            0.9644 | False            |        4   |                   | profitable at every cost up to 1% |
|  1 | garch   | log_return |         5 |           0.5808 |              0.58     |            0.9536 | False            |        4   |                   | profitable at every cost up to 1% |
|  2 | garch   | log_return |        10 |           0.5643 |              0.5634   |            0.9532 | False            |        4   |                   | profitable at every cost up to 1% |
|  3 | garch   | price      |         1 |           0.577  |              0.5761   |            0.9644 | False            |        4   |                   | profitable at every cost up to 1% |
|  4 | garch   | price      |         5 |           0.5808 |              0.58     |            0.9536 | False            |        4   |                   | profitable at every cost up to 1% |
|  5 | garch   | price      |        10 |           0.5643 |              0.5634   |            0.9532 | False            |        4   |                   | profitable at every cost up to 1% |
|  6 | kalman  | log_return |         1 |           0.2282 |              0.2159   |            0.9644 | False            |       56   |                   | profitable at every cost up to 1% |
|  7 | kalman  | log_return |         5 |           0.2277 |              0.2215   |            0.9536 | False            |       27.2 |                   | profitable at every cost up to 1% |
|  8 | kalman  | log_return |        10 |           0.2209 |              0.2158   |            0.9532 | False            |       22.4 |                   | profitable at every cost up to 1% |
|  9 | kalman  | price      |         1 |          -0.6563 |             -1.266    |            0.9644 | False            |     2776   |          0        | loses before costs                |
| 10 | kalman  | price      |         5 |          -0.5309 |             -0.7797   |            0.9536 | False            |      555.2 |          0        | loses before costs                |
| 11 | kalman  | price      |        10 |          -0.4525 |             -0.6338   |            0.9532 | False            |      266.2 |          0        | loses before costs                |
| 12 | lstm    | log_return |         1 |          -0.2405 |             -0.3609   |            0.9644 | False            |      552   |          0        | loses before costs                |
| 13 | lstm    | price      |         1 |          -0.2405 |             -0.3609   |            0.9644 | False            |      552   |          0        | loses before costs                |
| 14 | naive   | log_return |         1 |           0.6337 |              0.009615 |            0.9644 | False            |     2836   |          0.001015 | break-even                        |
| 15 | naive   | log_return |         5 |           0.5139 |              0.2626   |            0.9536 | False            |      558.4 |          0.002045 | break-even                        |
| 16 | naive   | log_return |        10 |           0.4069 |              0.2217   |            0.9532 | False            |      269.8 |          0.002198 | break-even                        |
| 17 | naive   | price      |         1 |                  |                       |            0.9644 | False            |        0   |                   | undefined                         |
| 18 | naive   | price      |         5 |                  |                       |            0.9536 | False            |        0   |                   | undefined                         |
| 19 | naive   | price      |        10 |                  |                       |            0.9532 | False            |        0   |                   | undefined                         |
| 20 | rnn     | log_return |         1 |          -0.1985 |             -0.6606   |            0.9644 | False            |     2108   |          0        | loses before costs                |
| 21 | rnn     | price      |         1 |          -0.1985 |             -0.6606   |            0.9644 | False            |     2108   |          0        | loses before costs                |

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

BTC-USD · 2018-01-01..2026-05-31 · log_return h=1 · in-sample diagnostics · no trading

|    | init_variance   | test         | series            |   lag |   statistic |   p_value |   alpha | reject   | verdict            | p_value_bounded   | note   | params                         |
|---:|:----------------|:-------------|:------------------|------:|------------:|----------:|--------:|:---------|:-------------------|:------------------|:-------|:-------------------------------|
|  0 | unconditional   | ljung_box    | garch_std_resid   |     5 |   7.676     |    0.175  |    0.05 | False    | no autocorrelation | False             |        | {"n_dropped": 0, "nobs": 3072} |
|  1 | unconditional   | ljung_box    | garch_std_resid   |    10 |  11.04      |    0.3546 |    0.05 | False    | no autocorrelation | False             |        | {"n_dropped": 0, "nobs": 3072} |
|  2 | unconditional   | ljung_box    | garch_std_resid   |    20 |  17.52      |    0.6192 |    0.05 | False    | no autocorrelation | False             |        | {"n_dropped": 0, "nobs": 3072} |
|  3 | unconditional   | ljung_box_sq | garch_std_resid^2 |     5 |   4.48      |    0.4825 |    0.05 | False    | no autocorrelation | False             |        | {"n_dropped": 0, "nobs": 3072} |
|  4 | unconditional   | ljung_box_sq | garch_std_resid^2 |    10 |   5.922     |    0.8218 |    0.05 | False    | no autocorrelation | False             |        | {"n_dropped": 0, "nobs": 3072} |
|  5 | unconditional   | ljung_box_sq | garch_std_resid^2 |    20 |   8.635     |    0.9868 |    0.05 | False    | no autocorrelation | False             |        | {"n_dropped": 0, "nobs": 3072} |
|  6 | unconditional   | jarque_bera  | garch_std_resid   |       |   2.345e+04 |    0      |    0.05 | True     | non-normal         | False             |        | {"n_dropped": 0, "nobs": 3072} |

BTC-USD · 2018-01-01..2026-05-31 · log_return h=1 · in-sample diagnostics · no trading

|    | test         | series              |   lag |   statistic |   p_value |   alpha | reject   | verdict            | p_value_bounded   | note   | params                         |
|---:|:-------------|:--------------------|------:|------------:|----------:|--------:|:---------|:-------------------|:------------------|:-------|:-------------------------------|
|  0 | ljung_box    | kalman_innovation   |     5 |  17.14      | 0.00424   |    0.05 | True     | autocorrelated     | False             |        | {"n_dropped": 2, "nobs": 3071} |
|  1 | ljung_box    | kalman_innovation   |    10 |  23.37      | 0.009462  |    0.05 | True     | autocorrelated     | False             |        | {"n_dropped": 2, "nobs": 3071} |
|  2 | ljung_box    | kalman_innovation   |    20 |  30.86      | 0.05706   |    0.05 | False    | no autocorrelation | False             |        | {"n_dropped": 2, "nobs": 3071} |
|  3 | ljung_box_sq | kalman_innovation^2 |     5 |  48.19      | 3.255e-09 |    0.05 | True     | autocorrelated     | False             |        | {"n_dropped": 2, "nobs": 3071} |
|  4 | ljung_box_sq | kalman_innovation^2 |    10 |  96.12      | 3.243e-16 |    0.05 | True     | autocorrelated     | False             |        | {"n_dropped": 2, "nobs": 3071} |
|  5 | ljung_box_sq | kalman_innovation^2 |    20 | 118.5       | 5.3e-16   |    0.05 | True     | autocorrelated     | False             |        | {"n_dropped": 2, "nobs": 3071} |
|  6 | jarque_bera  | kalman_innovation   |       |   2.742e+04 | 0         |    0.05 | True     | non-normal         | False             |        | {"n_dropped": 2, "nobs": 3071} |

## 6. Final holdout results

The configuration evaluated here was frozen before the holdout was read; its fingerprint and the
number of holdout runs are recorded below.

- **Frozen manifest:** `6474db8fa7f7` (full fingerprint `6474db8fa7f7cfad7205bb6732c7395fe586f51ec3debbce77fb678a256d27e4`), created 2026-12-01T23:26:10+00:00, code version `4594530d27bc7bd3257420c40bb6e699c93a9c16-dirty`.
- **Holdout runs for this manifest:** 1 completed, not forced; results shown are from `6474db8fa7f7/run-001`, holdout 2026-06-01 to 2026-11-30.
- **Completed holdout runs across all manifests:** 1.

BTC-USD · 2026-06-01..2026-11-30 · one fit on development data scheme · final holdout · no trading

|    | model   | target     |   horizon |   n_scored |       rmse |        mae |   mape |   dir_acc |
|---:|:--------|:-----------|----------:|-----------:|-----------:|-----------:|-------:|----------:|
|  0 | garch   | log_return |         1 |        183 |    0.02117 |    0.01484 |        |    0.4754 |
|  1 | garch   | log_return |         5 |        183 |    0.02118 |    0.01484 |        |    0.4754 |
|  2 | garch   | log_return |        10 |        183 |    0.02118 |    0.01484 |        |    0.4754 |
|  3 | garch   | price      |         1 |        183 | 1516       | 1051       |  1.487 |    0.4754 |
|  4 | garch   | price      |         5 |        183 | 3939       | 2745       |  3.908 |    0.388  |
|  5 | garch   | price      |        10 |        183 | 6195       | 4437       |  6.414 |    0.4153 |
|  6 | kalman  | log_return |         1 |        183 |    0.02112 |    0.01477 |        |    0.4754 |
|  7 | kalman  | log_return |         5 |        183 |    0.02112 |    0.01477 |        |    0.4754 |
|  8 | kalman  | log_return |        10 |        183 |    0.02112 |    0.01477 |        |    0.4754 |
|  9 | kalman  | price      |         1 |        183 | 1516       | 1043       |  1.475 |    0.5191 |
| 10 | kalman  | price      |         5 |        183 | 3876       | 2628       |  3.736 |    0.4699 |
| 11 | kalman  | price      |        10 |        183 | 5995       | 4174       |  6.018 |    0.5246 |
| 12 | lstm    | log_return |         1 |        183 |    0.02115 |    0.01489 |        |    0.4481 |
| 13 | lstm    | price      |         1 |        183 | 1514       | 1055       |  1.492 |    0.4481 |
| 14 | naive   | log_return |         1 |        183 |    0.02816 |    0.02142 |        |    0.4645 |
| 15 | naive   | log_return |         5 |        183 |    0.02992 |    0.02297 |        |    0.4699 |
| 16 | naive   | log_return |        10 |        183 |    0.03065 |    0.02317 |        |    0.4863 |
| 17 | naive   | price      |         1 |        183 | 1509       | 1043       |  1.475 |           |
| 18 | naive   | price      |         5 |        183 | 3867       | 2618       |  3.721 |           |
| 19 | naive   | price      |        10 |        183 | 5989       | 4170       |  6.013 |           |
| 20 | rnn     | log_return |         1 |        183 |    0.02133 |    0.0149  |        |    0.4863 |
| 21 | rnn     | price      |         1 |        183 | 1526       | 1055       |  1.494 |    0.4863 |

BTC-USD · 2026-06-01..2026-11-30 · one fit on development data scheme · final holdout · no trading

| model                |   n_scored_wf |   n_scored_holdout |    rmse_wf |   rmse_holdout |     mae_wf |   mae_holdout |   mape_wf |   mape_holdout |   dir_acc_wf |   dir_acc_holdout |
|:---------------------|--------------:|-------------------:|-----------:|---------------:|-----------:|--------------:|----------:|---------------:|-------------:|------------------:|
| garch/log_return/1   |          2700 |                183 |    0.03254 |        0.02117 |    0.02144 |       0.01484 |           |                |       0.5048 |            0.4754 |
| garch/log_return/5   |          2700 |                183 |    0.03254 |        0.02118 |    0.02144 |       0.01484 |           |                |       0.5052 |            0.4754 |
| garch/log_return/10  |          2698 |                183 |    0.03249 |        0.02118 |    0.0214  |       0.01484 |           |                |       0.5041 |            0.4754 |
| garch/price/1        |          2700 |                183 | 1422       |     1516       |  866.3     |    1051       |     2.148 |          1.487 |       0.5048 |            0.4754 |
| garch/price/5        |          2700 |                183 | 3082       |     3939       | 2003       |    2745       |     5.112 |          3.908 |       0.5259 |            0.388  |
| garch/price/10       |          2698 |                183 | 4404       |     6195       | 2917       |    4437       |     7.465 |          6.414 |       0.5315 |            0.4153 |
| kalman/log_return/1  |          2700 |                183 |    0.03259 |        0.02112 |    0.02147 |       0.01477 |           |                |       0.5015 |            0.4754 |
| kalman/log_return/5  |          2700 |                183 |    0.03258 |        0.02112 |    0.02145 |       0.01477 |           |                |       0.5056 |            0.4754 |
| kalman/log_return/10 |          2698 |                183 |    0.03252 |        0.02112 |    0.0214  |       0.01477 |           |                |       0.5044 |            0.4754 |
| kalman/price/1       |          2700 |                183 | 1419       |     1516       |  862.4     |    1043       |     2.137 |          1.475 |       0.5263 |            0.5191 |
| kalman/price/5       |          2700 |                183 | 3057       |     3876       | 1986       |    2628       |     5.065 |          3.736 |       0.5193 |            0.4699 |
| kalman/price/10      |          2698 |                183 | 4333       |     5995       | 2868       |    4174       |     7.33  |          6.018 |       0.5015 |            0.5246 |
| lstm/log_return/1    |          2700 |                183 |    0.03262 |        0.02115 |    0.02155 |       0.01489 |           |                |       0.4952 |            0.4481 |
| lstm/price/1         |          2700 |                183 | 1422       |     1514       |  866.3     |    1055       |     2.158 |          1.492 |       0.4952 |            0.4481 |
| naive/log_return/1   |          2700 |                183 |    0.04725 |        0.02816 |    0.03259 |       0.02142 |           |                |       0.4748 |            0.4645 |
| naive/log_return/5   |          2700 |                183 |    0.04574 |        0.02992 |    0.03206 |       0.02297 |           |                |       0.4833 |            0.4699 |
| naive/log_return/10  |          2698 |                183 |    0.04542 |        0.03065 |    0.03187 |       0.02317 |           |                |       0.5026 |            0.4863 |
| naive/price/1        |          2700 |                183 | 1420       |     1509       |  864.4     |    1043       |     2.142 |          1.475 |              |                   |
| naive/price/5        |          2700 |                183 | 3057       |     3867       | 1988       |    2618       |     5.069 |          3.721 |              |                   |
| naive/price/10       |          2698 |                183 | 4333       |     5989       | 2868       |    4170       |     7.331 |          6.013 |              |                   |
| rnn/log_return/1     |          2700 |                183 |    0.03262 |        0.02133 |    0.02148 |       0.0149  |           |                |       0.5063 |            0.4863 |
| rnn/price/1          |          2700 |                183 | 1424       |     1526       |  866.1     |    1055       |     2.152 |          1.494 |       0.5063 |            0.4863 |

![Walk-forward vs holdout RMSE](../reports/figures/holdout_vs_wf_rmse.png)

BTC-USD · 2026-06-01..2026-11-30 · one fit on development data scheme · final holdout · 0.1% per side, gross and net

|    | model   | target     |   horizon |   total_return_net |   total_return_gross |   sharpe_net |   sharpe_gross |   max_drawdown_net |   total_cost |   buy_hold_total_return_net |   buy_hold_sharpe_net |   n_days |
|---:|:--------|:-----------|----------:|-------------------:|---------------------:|-------------:|---------------:|-------------------:|-------------:|----------------------------:|----------------------:|---------:|
|  0 | garch   | log_return |         1 |           -0.1669  |           -0.1652    |     -0.707   |        -0.6972 |            0.3211  |     0.001993 |                     -0.1669 |               -0.707  |      183 |
|  1 | garch   | log_return |         5 |           -0.1857  |           -0.1841    |     -0.8083  |        -0.7986 |            0.3211  |     0.001992 |                     -0.192  |               -0.8425 |      187 |
|  2 | garch   | log_return |        10 |           -0.196   |           -0.1944    |     -0.8605  |        -0.8509 |            0.3211  |     0.001995 |                     -0.2251 |               -1.026  |      192 |
|  3 | garch   | price      |         1 |           -0.1669  |           -0.1652    |     -0.707   |        -0.6972 |            0.3211  |     0.001993 |                     -0.1669 |               -0.707  |      183 |
|  4 | garch   | price      |         5 |           -0.1857  |           -0.1841    |     -0.8083  |        -0.7986 |            0.3211  |     0.001992 |                     -0.192  |               -0.8425 |      187 |
|  5 | garch   | price      |        10 |           -0.196   |           -0.1944    |     -0.8605  |        -0.8509 |            0.3211  |     0.001995 |                     -0.2251 |               -1.026  |      192 |
|  6 | kalman  | log_return |         1 |           -0.1669  |           -0.1652    |     -0.707   |        -0.6972 |            0.3211  |     0.001993 |                     -0.1669 |               -0.707  |      183 |
|  7 | kalman  | log_return |         5 |           -0.1857  |           -0.1841    |     -0.8083  |        -0.7986 |            0.3211  |     0.001992 |                     -0.192  |               -0.8425 |      187 |
|  8 | kalman  | log_return |        10 |           -0.196   |           -0.1944    |     -0.8605  |        -0.8509 |            0.3211  |     0.001995 |                     -0.2251 |               -1.026  |      192 |
|  9 | kalman  | price      |         1 |           -0.3147  |           -0.1778    |     -1.674   |        -0.7696 |            0.3891  |     0.1819   |                     -0.1669 |               -0.707  |      183 |
| 10 | kalman  | price      |         5 |           -0.1339  |           -0.1011    |     -1.541   |        -1.119  |            0.1768  |     0.0372   |                     -0.192  |               -0.8425 |      187 |
| 11 | kalman  | price      |        10 |            0.06704 |            0.08926   |      1.052   |         1.367  |            0.06903 |     0.0206   |                     -0.2251 |               -1.026  |      192 |
| 12 | lstm    | log_return |         1 |           -0.04543 |           -0.0004481 |     -0.03241 |         0.197  |            0.2576  |     0.04622  |                     -0.1669 |               -0.707  |      183 |
| 13 | lstm    | price      |         1 |           -0.04543 |           -0.0004481 |     -0.03241 |         0.197  |            0.2576  |     0.04622  |                     -0.1669 |               -0.707  |      183 |
| 14 | naive   | log_return |         1 |           -0.1121  |            0.07822   |     -0.3918  |         0.5717 |            0.292   |     0.1941   |                     -0.1669 |               -0.707  |      183 |
| 15 | naive   | log_return |         5 |            0.02279 |            0.06326   |      0.3448  |         0.7966 |            0.1629  |     0.0388   |                     -0.192  |               -0.8425 |      187 |
| 16 | naive   | log_return |        10 |           -0.1285  |           -0.1111    |     -2.106   |        -1.793  |            0.1768  |     0.01979  |                     -0.2251 |               -1.026  |      192 |
| 17 | naive   | price      |         1 |            0       |            0         |              |                |            0       |     0        |                     -0.1669 |               -0.707  |      183 |
| 18 | naive   | price      |         5 |            0       |            0         |              |                |            0       |     0        |                     -0.192  |               -0.8425 |      187 |
| 19 | naive   | price      |        10 |            0       |            0         |              |                |            0       |     0        |                     -0.2251 |               -1.026  |      192 |
| 20 | rnn     | log_return |         1 |           -0.2086  |           -0.1812    |     -0.964   |        -0.7922 |            0.3236  |     0.03416  |                     -0.1669 |               -0.707  |      183 |
| 21 | rnn     | price      |         1 |           -0.2086  |           -0.1812    |     -0.964   |        -0.7922 |            0.3236  |     0.03416  |                     -0.1669 |               -0.707  |      183 |

![GARCH holdout equity](../reports/figures/holdout_equity_garch_log_return_h1.png)

### Significance and interval calibration on the holdout

Computed **after** the holdout was read, on the saved holdout forecasts of the frozen models: these
tests evaluate the frozen forecasts and informed no choice. Same methods as in section 5.

BTC-USD · 2026-06-01..2026-11-30 · one fit on development data scheme · final holdout · no trading

|    | model   | target     |   horizon | benchmark   |   n |   rmse_model |   rmse_benchmark |   rmse_ratio |   mean_loss_diff |   dm_stat |   p_value | significant   |
|---:|:--------|:-----------|----------:|:------------|----:|-------------:|-----------------:|-------------:|-----------------:|----------:|----------:|:--------------|
|  0 | garch   | log_return |         1 | naive       | 183 |      0.02117 |          0.02816 |       0.752  |       -0.0003445 |   -3.616  | 0.0001938 | True          |
|  1 | garch   | log_return |         1 | zero        | 183 |      0.02117 |          0.02108 |       1.004  |        3.996e-06 |    1.111  | 0.866     | False         |
|  2 | garch   | log_return |         5 | naive       | 183 |      0.02118 |          0.02992 |       0.7077 |       -0.000447  |   -4.578  | 4.344e-06 | True          |
|  3 | garch   | log_return |         5 | zero        | 183 |      0.02118 |          0.02108 |       1.005  |        4.108e-06 |    0.9397 | 0.8257    | False         |
|  4 | garch   | log_return |        10 | naive       | 183 |      0.02118 |          0.03065 |       0.6909 |       -0.000491  |   -5.049  | 5.375e-07 | True          |
|  5 | garch   | log_return |        10 | zero        | 183 |      0.02118 |          0.02108 |       1.005  |        4.204e-06 |    0.8556 | 0.8033    | False         |
|  6 | garch   | price      |         1 | naive       | 183 |   1516       |       1509       |       1.005  |        2.124e+04 |    1.127  | 0.8695    | False         |
|  7 | garch   | price      |         5 | naive       | 183 |   3939       |       3867       |       1.019  |        5.675e+05 |    1.215  | 0.887     | False         |
|  8 | garch   | price      |        10 | naive       | 183 |   6195       |       5989       |       1.035  |        2.52e+06  |    1.193  | 0.8827    | False         |
|  9 | kalman  | log_return |         1 | naive       | 183 |      0.02112 |          0.02816 |       0.7499 |       -0.000347  |   -3.642  | 0.000176  | True          |
| 10 | kalman  | log_return |         1 | zero        | 183 |      0.02112 |          0.02108 |       1.002  |        1.547e-06 |    0.9522 | 0.8289    | False         |
| 11 | kalman  | log_return |         5 | naive       | 183 |      0.02112 |          0.02992 |       0.7057 |       -0.0004494 |   -4.62   | 3.628e-06 | True          |
| 12 | kalman  | log_return |         5 | zero        | 183 |      0.02112 |          0.02108 |       1.002  |        1.654e-06 |    0.8621 | 0.8051    | False         |
| 13 | kalman  | log_return |        10 | naive       | 183 |      0.02112 |          0.03065 |       0.689  |       -0.0004936 |   -5.059  | 5.124e-07 | True          |
| 14 | kalman  | log_return |        10 | zero        | 183 |      0.02112 |          0.02108 |       1.002  |        1.678e-06 |    0.7757 | 0.7805    | False         |
| 15 | kalman  | price      |         1 | naive       | 183 |   1516       |       1509       |       1.005  |        2.175e+04 |    1.03   | 0.8478    | False         |
| 16 | kalman  | price      |         5 | naive       | 183 |   3876       |       3867       |       1.003  |        7.535e+04 |    1.43   | 0.9228    | False         |
| 17 | kalman  | price      |        10 | naive       | 183 |   5995       |       5989       |       1.001  |        8.183e+04 |    1.168  | 0.8779    | False         |
| 18 | lstm    | log_return |         1 | naive       | 183 |      0.02115 |          0.02816 |       0.7511 |       -0.0003455 |   -3.657  | 0.0001668 | True          |
| 19 | lstm    | log_return |         1 | zero        | 183 |      0.02115 |          0.02108 |       1.003  |        2.978e-06 |    0.35   | 0.6366    | False         |
| 20 | lstm    | price      |         1 | naive       | 183 |   1514       |       1509       |       1.003  |        1.491e+04 |    0.3838 | 0.6492    | False         |
| 21 | rnn     | log_return |         1 | naive       | 183 |      0.02133 |          0.02816 |       0.7575 |       -0.0003379 |   -3.462  | 0.0003336 | True          |
| 22 | rnn     | log_return |         1 | zero        | 183 |      0.02133 |          0.02108 |       1.012  |        1.062e-05 |    1.926  | 0.9722    | False         |
| 23 | rnn     | price      |         1 | naive       | 183 |   1526       |       1509       |       1.011  |        5.031e+04 |    1.833  | 0.9658    | False         |

BTC-USD · 2026-06-01..2026-11-30 · one fit on development data scheme · final holdout · no trading

|    | model   | target     |   horizon |   level |   n |   coverage |   n_below |   n_above |   mean_width |   kupiec_lr |   p_value | calibrated   |
|---:|:--------|:-----------|----------:|--------:|----:|-----------:|----------:|----------:|-------------:|------------:|----------:|:-------------|
|  0 | garch   | log_return |         1 |    0.95 | 183 |     0.9563 |         4 |         4 |    0.1021    |     0.1586  |  0.6905   | True         |
|  1 | garch   | log_return |         5 |    0.95 | 183 |     0.9563 |         3 |         5 |    0.11      |     0.1586  |  0.6905   | True         |
|  2 | garch   | log_return |        10 |    0.95 | 183 |     0.9672 |         3 |         3 |    0.1174    |     1.293   |  0.2555   | True         |
|  3 | garch   | price      |         1 |    0.95 | 183 |     0.9563 |         4 |         4 | 7276         |     0.1586  |  0.6905   | True         |
|  4 | garch   | price      |         5 |    0.95 | 183 |     0.929  |         7 |         6 |    1.709e+04 |     1.517   |  0.2181   | True         |
|  5 | garch   | price      |        10 |    0.95 | 183 |     0.8907 |        12 |         8 |    2.546e+04 |    10.27    |  0.001352 | False        |
|  6 | kalman  | log_return |         1 |    0.95 | 183 |     0.9836 |         1 |         2 |    0.133     |     5.824   |  0.01581  | False        |
|  7 | kalman  | log_return |         5 |    0.95 | 183 |     0.9836 |         1 |         2 |    0.133     |     5.824   |  0.01581  | False        |
|  8 | kalman  | log_return |        10 |    0.95 | 183 |     0.9836 |         1 |         2 |    0.1331    |     5.824   |  0.01581  | False        |
|  9 | kalman  | price      |         1 |    0.95 | 183 |     0.9836 |         1 |         2 | 9455         |     5.824   |  0.01581  | False        |
| 10 | kalman  | price      |         5 |    0.95 | 183 |     0.9563 |         4 |         4 |    2.053e+04 |     0.1586  |  0.6905   | True         |
| 11 | kalman  | price      |        10 |    0.95 | 183 |     0.9454 |         4 |         6 |    2.919e+04 |     0.08079 |  0.7762   | True         |
| 12 | lstm    | log_return |         1 |    0.95 | 183 |     0.9399 |         4 |         7 |    0.09155   |     0.3709  |  0.5425   | True         |
| 13 | lstm    | price      |         1 |    0.95 | 183 |     0.9399 |         4 |         7 | 6522         |     0.3709  |  0.5425   | True         |
| 14 | rnn     | log_return |         1 |    0.95 | 183 |     0.9344 |         6 |         6 |    0.09193   |     0.8546  |  0.3552   | True         |
| 15 | rnn     | price      |         1 |    0.95 | 183 |     0.9344 |         6 |         6 | 6553         |     0.8546  |  0.3552   | True         |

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
