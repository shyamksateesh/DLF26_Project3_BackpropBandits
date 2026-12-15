<!-- Lead of each progress measure's onset over the validation onset (steps) -->
| measure | reg_type | n_grokked_runs | n_onset_offline | median_lead_offline | ci_lo_offline | ci_hi_offline | frac_leading_offline | moves_first_offline | n_onset_online | median_lead_online | ci_lo_online | ci_hi_online | frac_leading_online | moves_first_online |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fourier_gini | dropout | 15 | 15 | -150.0 | -1000.0 | 1300.0 | 0.333 | False | 0 | – | – | – | – | False |
| fourier_gini | weight_decay | 5 | 5 | 3850.0 | 3350.0 | 8500.0 | 1.0 | True | 1 | 13200.0 | – | – | 1.0 | False |
| train_margin | dropout | 15 | 15 | -50.0 | -850.0 | 2750.0 | 0.4 | False | 0 | – | – | – | – | False |
| train_margin | weight_decay | 5 | 5 | 10450.0 | 7150.0 | 14250.0 | 1.0 | True | 0 | – | – | – | – | False |
| weight_norm | dropout | 15 | 15 | -350.0 | -1800.0 | 2650.0 | 0.333 | False | 0 | – | – | – | – | False |
| weight_norm | weight_decay | 5 | 5 | 10400.0 | 7100.0 | 14200.0 | 1.0 | True | 2 | -14200.0 | -17150.0 | -11250.0 | 0.0 | False |
