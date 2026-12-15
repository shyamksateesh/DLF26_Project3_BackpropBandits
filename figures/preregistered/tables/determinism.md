<!-- MPS non-determinism: same seed re-run vs different seeds -->
| comparison | n_runs | n_grokked | t_grok_values | t_grok_mean | t_grok_std | t_grok_range | first_95_values | first_95_std |
|---|---|---|---|---|---|---|---|---|
| same seed, 3 re-runs | 3 | 2 | 29900, 20000 | 24950.0 | 7000.357 | 9900.0 | 12400, 11300, 12250 | 596.518 |
| 3 different seeds | 3 | 3 | 29200, 29800, 29200 | 29400.0 | 346.41 | 600.0 | 12100, 11000, 15900 | 2570.992 |
