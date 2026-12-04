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
