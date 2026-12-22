# Сводная таблица результатов

Генерируется автоматически: `python -m scripts.make_summary`. Руками не править.

| ID | Модель | Сидов | Устройство | Параметры (обуч.) | Метрика | Значение (±σ) | Время, с |
|---|---|---|---|---|---|---|---|
| E1.1 | single_neuron_linreg_baseline | 3 | cpu | 2 | train_loss | 324.4108 ± 43.1616 | 0.1 |
|  |  |  |  |  | train_rmse | 17.9704 ± 1.2147 |  |
| E1.2 | single_neuron_linreg_tuned | 3 | cpu | 2 | train_loss | 0.8752 ± 0.0001 | 2.0 |
|  |  |  |  |  | train_rmse | 0.9355 ± 0.0000 |  |
| E1.3 | plane | 3 | cpu | 39 | train_accuracy | 0.9054 ± 0.0709 | 0.5 |
|  |  |  |  |  | train_loss | 0.2726 ± 0.0893 |  |
|  |  |  |  |  | val_accuracy | 0.8833 ± 0.0464 |  |
|  |  |  |  |  | val_loss | 0.2909 ± 0.0771 |  |
| E1.4 | noisy_plane | 3 | cpu | 363 | train_accuracy | 0.9233 ± 0.0042 | 19.7 |
|  |  |  |  |  | train_loss | 0.1964 ± 0.0076 |  |
|  |  |  |  |  | val_accuracy | 0.8933 ± 0.0047 |  |
|  |  |  |  |  | val_loss | 0.7639 ± 0.0190 |  |
| E1.5 | pet_mlp_wide | 3 | cpu | 4 917 669 | train_accuracy | 0.3939 ± 0.1290 | 35.1 |
|  |  |  |  |  | train_loss | 2.3383 ± 0.5221 |  |
|  |  |  |  |  | val_accuracy | 0.0738 ± 0.0045 |  |
|  |  |  |  |  | val_loss | 4.5550 ± 0.2107 |  |
