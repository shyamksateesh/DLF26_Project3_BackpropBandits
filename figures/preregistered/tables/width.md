<!-- Grokking vs width (weight decay 1.0, 50% data) -->
| d_model | n_runs | n_grokked | t_mem_median | t_grok_mean | t_grok_std | delay_mean | delay_std | delay_median | final_test_acc_mean | budget |
|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 3 | 0 | 29700.0 | – | – | – | – | – | 0.017 | 30000 |
| 64 | 3 | 3 | 29200.0 | 29400.0 | 346.41 | 0.0 | 0.0 | 0.0 | 1.0 | 30000 |
| 128 | 3 | 2 | 30000.0 | 30000.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.851 | 30000 |
