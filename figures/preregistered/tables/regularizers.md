<!-- Grokking by regulariser and strength (delays over grokked seeds) -->
| reg_type | reg_strength | n_runs | n_grokked | t_mem_median | t_grok_mean | t_grok_std | delay_mean | delay_std | delay_median | final_test_acc_mean | budget |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dropout | 0.1 | 5 | 5 | 250.0 | 7470.0 | 1947.627 | 7230.0 | 1938.621 | 6400.0 | 0.999 | 30000 |
| dropout | 0.3 | 5 | 5 | 650.0 | 1910.0 | 243.413 | 1280.0 | 219.659 | 1200.0 | 1.0 | 30000 |
| dropout | 0.5 | 5 | 5 | 2300.0 | 2740.0 | 443.565 | 540.0 | 191.703 | 600.0 | 1.0 | 30000 |
| label_smoothing | 0.05 | 5 | 0 | 150.0 | – | – | – | – | – | 0.005 | 30000 |
| label_smoothing | 0.1 | 5 | 0 | 150.0 | – | – | – | – | – | 0.008 | 30000 |
| label_smoothing | 0.2 | 5 | 0 | 150.0 | – | – | – | – | – | 0.005 | 30000 |
| none | 0.0 | 5 | 0 | 2600.0 | – | – | – | – | – | 0.007 | 30000 |
| norm_constraint | 0.3 | 5 | 0 | 25850.0 | – | – | – | – | – | 0.005 | 30000 |
| norm_constraint | 0.5 | 5 | 0 | 23800.0 | – | – | – | – | – | 0.003 | 30000 |
| norm_constraint | 0.8 | 5 | 0 | 26150.0 | – | – | – | – | – | 0.004 | 30000 |
| weight_decay | 0.3 | 5 | 0 | 28225.0 | – | – | – | – | – | 0.085 | 30000 |
| weight_decay | 1.0 | 5 | 5 | 29200.0 | 28970.0 | 720.763 | 0.0 | 0.0 | 0.0 | 1.0 | 30000 |
| weight_decay | 3.0 | 5 | 0 | 250.0 | – | – | – | – | – | 0.007 | 30000 |
