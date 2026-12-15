<!-- Grokking vs width (weight decay 1.0, 50% data) -->
| d_model | n_runs | n_grokked | t_mem_median | t_grok_mean | t_grok_std | delay_mean | delay_std | delay_median | final_test_acc_mean | budget |
|---|---|---|---|---|---|---|---|---|---|---|
| 32 | 3 | 0 | 2000.0 | – | – | – | – | – | 0.017 | 30000 |
| 64 | 3 | 3 | 150.0 | 13000.0 | 2570.992 | 12850.0 | 2570.992 | 11950.0 | 1.0 | 30000 |
| 128 | 3 | 2 | 25950.0 | 16650.0 | 13152.186 | -7000.0 | 9899.495 | -7000.0 | 0.851 | 30000 |
