<!-- MPS non-determinism: same seed re-run vs different seeds -->
| comparison | n_runs | n_grokked | t_grok_values | t_grok_mean | t_grok_std | t_grok_range | first_95_values | first_95_std |
|---|---|---|---|---|---|---|---|---|
| same seed, 3 re-runs | 3 | 3 | 12400, 11300, 26700 | 16800.0 | 8591.275 | 15400.0 | 12400, 11300, 12250 | 596.518 |
| 3 different seeds | 3 | 3 | 12100, 11000, 15900 | 13000.0 | 2570.992 | 4900.0 | 12100, 11000, 15900 | 2570.992 |
