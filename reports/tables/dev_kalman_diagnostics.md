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
