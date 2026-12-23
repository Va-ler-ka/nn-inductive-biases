"""План запусков E3.6–E3.9. JSON Colab хранятся отдельно от CPU."""

from nnlab.core.config import load_config, run_id


def plan(full):
    variants = [
        ("MLP 50", "E3.6", []),
        ("LSTM 128 · окно 50", "E3.7", ["data.context=50"]),
        ("LSTM 128", "E3.7", []),
        ("LSTM 256", "E3.7", ["model.hidden=256"]),
        ("40 эпох", "E3.9", ["model.batch_norm=false", "train.early_stopping=null"]),
        ("Остановка", "E3.9", ["model.batch_norm=false"]),
        ("Остановка и BN", "E3.9", []),
    ]
    for name, exp, options in variants:
        for seed in range(3 if full else 1):
            yield name, load_config(exp, options + [f"seed={seed}", f"smoke={not full}"])
    for scheme in ("global", "batch", "bucket"):
        for size in [32, 64, 128] if full else [64]:
            yield (
                f"{scheme} {size}",
                load_config(
                    "E3.8",
                    [f"data.padding={scheme}", f"train.batch_size={size}", f"smoke={not full}"],
                ),
            )


def validate(cfg, r):
    if (
        r["config"] != cfg
        or run_id(cfg) != run_id(r["config"])
        or r["data"] != dict(name="fd001", n_train=6240, n_val=3289, n_test=100)
        or "test_rmse" in r["metrics"]
    ):
        raise ValueError(f"{run_id(cfg)}: несовместимый результат")
    n = r["train"]["epochs_run"]
    values = r["history"]["val_rmse"]
    expected = min(values) if cfg["train"]["early_stopping"] else values[-1]
    if (
        n != len(values)
        or (n != cfg["train"]["epochs"] and not r["train"]["early_stopped"])
        or abs(r["metrics"]["val_rmse"] - expected) > 1e-3
    ):
        raise ValueError(f"{run_id(cfg)}: проверьте историю эпох")
