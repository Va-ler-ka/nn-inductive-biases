"""M4. Два варианта глубины MNIST и парная абляция связей на Pet."""

import math
from nnlab.core.config import load_config, run_id


def plan(full):
    for exp, opts in [("E4.1", []), ("E4.2", []), ("E4.3", []), ("E4.3", ["model.skips=true"])]:
        for seed in range(3 if full else 1):
            cfg = load_config(
                exp,
                [
                    *opts,
                    f"seed={seed}",
                    f"smoke={not full}",
                    "save_weights=true",
                    "train.checkpoint_every=5",
                ],
            )
            yield cfg


def validate(cfg, r):
    pet = cfg["exp_id"] == "E4.3"
    split = "val" if pet else "test"
    expected = (
        dict(name="pet_noise", n_train=2944, n_val=736)
        if pet
        else dict(name="mnist_noise", n_train=60000, n_test=10000)
    )
    metrics = r["metrics"]
    epochs = cfg["train"]["epochs"]
    rmse = metrics[split + "_rmse"]
    if (
        cfg["smoke"]
        or r["config"] != cfg
        or r["data"] != expected
        or r["train"]["epochs_run"] != epochs
        or r["history"]["x"] != list(range(1, epochs + 1))
        or not math.isfinite(rmse)
        or not 0 < rmse <= 1
        or not math.isclose(metrics[split + "_psnr"], -20 * math.log10(rmse), abs_tol=1e-4)
        or (pet and not math.isclose(min(r["history"]["val_rmse"]), rmse, abs_tol=0.001))
    ):
        raise ValueError(f"{run_id(cfg)} — проверьте историю и итоговые ошибки")
