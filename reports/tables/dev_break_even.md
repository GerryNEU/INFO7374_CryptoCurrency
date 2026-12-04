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
