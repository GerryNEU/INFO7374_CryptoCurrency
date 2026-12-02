BTC-USD · 2014-09-17..2026-05-31 · descriptive · no trading

|    | test         | series       |   lag |   statistic |   p_value |   alpha | reject   | verdict            | p_value_bounded   | note   | params                         |
|---:|:-------------|:-------------|------:|------------:|----------:|--------:|:---------|:-------------------|:------------------|:-------|:-------------------------------|
|  0 | ljung_box    | log_return   |     5 |       4.236 | 0.516     |    0.05 | False    | no autocorrelation | False             |        | {"n_dropped": 1, "nobs": 4274} |
|  1 | ljung_box    | log_return   |    10 |      20.62  | 0.02392   |    0.05 | True     | autocorrelated     | False             |        | {"n_dropped": 1, "nobs": 4274} |
|  2 | ljung_box    | log_return   |    20 |      30.3   | 0.06506   |    0.05 | False    | no autocorrelation | False             |        | {"n_dropped": 1, "nobs": 4274} |
|  3 | ljung_box_sq | log_return^2 |     5 |     134.4   | 2.703e-27 |    0.05 | True     | autocorrelated     | False             |        | {"n_dropped": 1, "nobs": 4274} |
|  4 | ljung_box_sq | log_return^2 |    10 |     201.7   | 7.107e-38 |    0.05 | True     | autocorrelated     | False             |        | {"n_dropped": 1, "nobs": 4274} |
|  5 | ljung_box_sq | log_return^2 |    20 |     251.7   | 5.12e-42  |    0.05 | True     | autocorrelated     | False             |        | {"n_dropped": 1, "nobs": 4274} |
