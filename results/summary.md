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
| E2.1 | pet_mlp_matched | 3 | Tesla T4 | 1 229 445 | train_accuracy | 0.0625 ± 0.0070 | 90.9 |
|  |  |  |  |  | train_loss | 4.3031 ± 0.0073 |  |
|  |  |  |  |  | val_accuracy | 0.0530 ± 0.0022 |  |
|  |  |  |  |  | val_loss | 4.6129 ± 0.1550 |  |
| E2.2 | pet_cnn | 3 | Tesla T4 | 1 182 725 | train_accuracy | 0.3478 ± 0.0137 | 288.4 |
|  |  |  |  |  | train_loss | 2.2466 ± 0.0656 |  |
|  |  |  |  |  | val_accuracy | 0.2849 ± 0.0154 |  |
|  |  |  |  |  | val_loss | 2.6710 ± 0.0255 |  |
| E2.3 | pet_frozen | 3 | Tesla T4 | 47 397 | train_accuracy | 0.9410 ± 0.0151 | 85.9 |
|  |  |  |  |  | train_loss | 0.2194 ± 0.0509 |  |
|  |  |  |  |  | val_accuracy | 0.8628 ± 0.0029 |  |
|  |  |  |  |  | val_loss | 0.4584 ± 0.0074 |  |
| E2.4 | pet_finetune | 3 | Tesla T4 | 1 728 741 | train_accuracy | 0.9972 ± 0.0018 | 198.2 |
|  |  |  |  |  | train_loss | 0.0309 ± 0.0086 |  |
|  |  |  |  |  | val_accuracy | 0.8745 ± 0.0056 |  |
|  |  |  |  |  | val_loss | 0.4176 ± 0.0211 |  |
| E3.1 | reuters_bow (L1=0.0) | 3 | cpu | 2 627 333 | train_loss | 0.0069 ± 0.0002 | 6.5 |
|  |  |  |  |  | train_macro_f1 | 0.9974 ± 0.0000 |  |
|  |  |  |  |  | val_loss | 0.1501 ± 0.0092 |  |
|  |  |  |  |  | val_macro_f1 | 0.9556 ± 0.0018 |  |
| E3.1 | reuters_bow (L1=0.001) | 3 | cpu | 2 627 333 | train_loss | 0.2737 ± 0.0181 | 6.6 |
|  |  |  |  |  | train_macro_f1 | 0.8013 ± 0.0634 |  |
|  |  |  |  |  | val_loss | 0.3089 ± 0.0265 |  |
|  |  |  |  |  | val_macro_f1 | 0.7890 ± 0.0603 |  |
| E3.6 | fd001_mlp | 3 | cpu | 117 249 | train_loss | 0.0019 ± 0.0003 | 33.9 |
|  |  |  |  |  | train_mae | 5.2472 ± 0.3788 |  |
|  |  |  |  |  | train_rmse | 6.5026 ± 0.4428 |  |
|  |  |  |  |  | val_loss | 0.0120 ± 0.0004 |  |
|  |  |  |  |  | val_mae | 12.4784 ± 0.1709 |  |
|  |  |  |  |  | val_rmse | 16.4260 ± 0.2665 |  |
| E5.5a | pets_mlp (5%) | 3 | cpu | 84 389 | train_accuracy | 1.0000 ± 0.0000 | 0.5 |
|  |  |  |  |  | train_loss | 0.0090 ± 0.0017 |  |
|  |  |  |  |  | val_accuracy | 0.7812 ± 0.0115 |  |
|  |  |  |  |  | val_loss | 0.6832 ± 0.0057 |  |
| E5.5a | pets_mlp (100%) | 3 | cpu | 84 389 | train_accuracy | 0.9763 ± 0.0030 | 2.3 |
|  |  |  |  |  | train_loss | 0.1073 ± 0.0076 |  |
|  |  |  |  |  | val_accuracy | 0.8610 ± 0.0061 |  |
|  |  |  |  |  | val_loss | 0.4229 ± 0.0160 |  |
| E5.5a | pets_mlp (25%) | 3 | cpu | 84 389 | train_accuracy | 0.9995 ± 0.0006 | 0.8 |
|  |  |  |  |  | train_loss | 0.0474 ± 0.0009 |  |
|  |  |  |  |  | val_accuracy | 0.8424 ± 0.0115 |  |
|  |  |  |  |  | val_loss | 0.4964 ± 0.0230 |  |
| E5.5a | pets_mlp (10%) | 3 | cpu | 84 389 | train_accuracy | 1.0000 ± 0.0000 | 0.6 |
|  |  |  |  |  | train_loss | 0.0193 ± 0.0022 |  |
|  |  |  |  |  | val_accuracy | 0.8193 ± 0.0113 |  |
|  |  |  |  |  | val_loss | 0.5650 ± 0.0181 |  |
| E5.5b | pets_graph (100%) | 3 | cpu | 84 389 | train_accuracy | 0.9606 ± 0.0019 | 2.3 |
|  |  |  |  |  | train_loss | 0.1323 ± 0.0025 |  |
|  |  |  |  |  | val_accuracy | 0.8582 ± 0.0028 |  |
|  |  |  |  |  | val_loss | 0.4268 ± 0.0140 |  |
| E5.5b | pets_graph (25%) | 3 | cpu | 84 389 | train_accuracy | 0.9859 ± 0.0017 | 0.8 |
|  |  |  |  |  | train_loss | 0.0795 ± 0.0027 |  |
|  |  |  |  |  | val_accuracy | 0.8514 ± 0.0042 |  |
|  |  |  |  |  | val_loss | 0.4755 ± 0.0067 |  |
| E5.5b | pets_graph (5%) | 3 | cpu | 84 389 | train_accuracy | 1.0000 ± 0.0000 | 0.5 |
|  |  |  |  |  | train_loss | 0.0285 ± 0.0072 |  |
|  |  |  |  |  | val_accuracy | 0.8265 ± 0.0089 |  |
|  |  |  |  |  | val_loss | 0.5672 ± 0.0080 |  |
| E5.5b | pets_graph (10%) | 3 | cpu | 84 389 | train_accuracy | 0.9989 ± 0.0016 | 0.6 |
|  |  |  |  |  | train_loss | 0.0505 ± 0.0104 |  |
|  |  |  |  |  | val_accuracy | 0.8356 ± 0.0136 |  |
|  |  |  |  |  | val_loss | 0.4976 ± 0.0216 |  |
| E5.6a | plane_mlp (5%) | 3 | cpu | 387 | train_accuracy | 0.9833 ± 0.0118 | 0.3 |
|  |  |  |  |  | train_loss | 0.1481 ± 0.0088 |  |
|  |  |  |  |  | val_accuracy | 0.9100 ± 0.0163 |  |
|  |  |  |  |  | val_loss | 0.2711 ± 0.0402 |  |
| E5.6a | plane_mlp (25%) | 3 | cpu | 387 | train_accuracy | 0.9783 ± 0.0024 | 0.4 |
|  |  |  |  |  | train_loss | 0.1759 ± 0.0103 |  |
|  |  |  |  |  | val_accuracy | 0.9267 ± 0.0118 |  |
|  |  |  |  |  | val_loss | 0.2256 ± 0.0161 |  |
| E5.6a | plane_mlp (100%) | 3 | cpu | 387 | train_accuracy | 0.9679 ± 0.0065 | 0.9 |
|  |  |  |  |  | train_loss | 0.1796 ± 0.0142 |  |
|  |  |  |  |  | val_accuracy | 0.9267 ± 0.0062 |  |
|  |  |  |  |  | val_loss | 0.2214 ± 0.0155 |  |
| E5.6a | plane_mlp (10%) | 3 | cpu | 387 | train_accuracy | 0.9833 ± 0.0059 | 0.4 |
|  |  |  |  |  | train_loss | 0.1619 ± 0.0072 |  |
|  |  |  |  |  | val_accuracy | 0.9017 ± 0.0306 |  |
|  |  |  |  |  | val_loss | 0.2636 ± 0.0310 |  |
| E5.6b | plane_graph (5%) | 3 | cpu | 387 | train_accuracy | 0.9833 ± 0.0118 | 0.3 |
|  |  |  |  |  | train_loss | 0.1491 ± 0.0088 |  |
|  |  |  |  |  | val_accuracy | 0.9050 ± 0.0147 |  |
|  |  |  |  |  | val_loss | 0.2647 ± 0.0300 |  |
| E5.6b | plane_graph (25%) | 3 | cpu | 387 | train_accuracy | 0.9783 ± 0.0024 | 0.5 |
|  |  |  |  |  | train_loss | 0.1744 ± 0.0102 |  |
|  |  |  |  |  | val_accuracy | 0.9233 ± 0.0131 |  |
|  |  |  |  |  | val_loss | 0.2270 ± 0.0151 |  |
| E5.6b | plane_graph (10%) | 3 | cpu | 387 | train_accuracy | 0.9833 ± 0.0059 | 0.4 |
|  |  |  |  |  | train_loss | 0.1595 ± 0.0084 |  |
|  |  |  |  |  | val_accuracy | 0.8967 ± 0.0201 |  |
|  |  |  |  |  | val_loss | 0.2653 ± 0.0291 |  |
| E5.6b | plane_graph (100%) | 3 | cpu | 387 | train_accuracy | 0.9700 ± 0.0064 | 1.0 |
|  |  |  |  |  | train_loss | 0.1792 ± 0.0154 |  |
|  |  |  |  |  | val_accuracy | 0.9250 ± 0.0041 |  |
|  |  |  |  |  | val_loss | 0.2257 ± 0.0159 |  |
