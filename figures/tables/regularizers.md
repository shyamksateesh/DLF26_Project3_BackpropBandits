<!-- Grokking by regulariser and strength (delays over grokked seeds) -->
| reg_type | reg_strength | n_runs | n_grokked | t_mem_median | t_grok_mean | t_grok_std | delay_mean | delay_std | delay_median | final_test_acc_mean | budget |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dropout | 0.1 | 5 | 5 | 250.0 | 7440.0 | 1948.525 | 7200.0 | 1939.716 | 6400.0 | 0.999 | 30000 |
| dropout | 0.3 | 5 | 5 | 650.0 | 1910.0 | 243.413 | 1280.0 | 219.659 | 1200.0 | 1.0 | 30000 |
| dropout | 0.5 | 5 | 5 | 2300.0 | 2740.0 | 443.565 | 540.0 | 191.703 | 600.0 | 1.0 | 30000 |
| label_smoothing | 0.05 | 5 | 0 | 150.0 | – | – | – | – | – | 0.005 | 30000 |
| label_smoothing | 0.1 | 5 | 0 | 150.0 | – | – | – | – | – | 0.008 | 30000 |
| label_smoothing | 0.2 | 5 | 0 | 150.0 | – | – | – | – | – | 0.005 | 30000 |
| none | 0.0 | 5 | 0 | 150.0 | – | – | – | – | – | 0.007 | 30000 |
| norm_constraint | 0.3 | 5 | 0 | 150.0 | – | – | – | – | – | 0.005 | 30000 |
| norm_constraint | 0.5 | 5 | 0 | 150.0 | – | – | – | – | – | 0.003 | 30000 |
| norm_constraint | 0.8 | 5 | 0 | 150.0 | – | – | – | – | – | 0.004 | 30000 |
| weight_decay | 0.3 | 5 | 0 | 150.0 | – | – | – | – | – | 0.085 | 30000 |
| weight_decay | 1.0 | 5 | 5 | 150.0 | 12490.0 | 2789.803 | 12340.0 | 2789.803 | 11950.0 | 1.0 | 30000 |
| weight_decay | 3.0 | 5 | 0 | 200.0 | – | – | – | – | – | 0.007 | 30000 |
