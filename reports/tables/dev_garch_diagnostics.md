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
