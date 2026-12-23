"""ЛР4. Шесть вариантов Pet и два варианта переноса на огонь."""

import math
from nnlab.core.config import load_config, run_id


def plan(full, fire=True):
    for suffix in ["4", "5", "6", "6b", "7a", "7c"] + (["9a", "9b"] if fire else []):
        for seed in range(3 if full else 1):
            yield load_config("E4." + suffix, [f"seed={seed}", f"smoke={not full}"])


def validate(cfg, r):
    key = "val_" + cfg["train"]["metric"]
    values = r["history"][key]
    metrics = r["metrics"]
    if (
        cfg["smoke"]
        or r["config"] != cfg
        or r["train"]["epochs_run"] != cfg["train"]["epochs"]
        or len(values) != cfg["train"]["epochs"]
        or any(k.startswith("test_") for k in metrics)
        or not all(0 <= v <= 1 for v in values)
        or not math.isclose(max(values), metrics[key], abs_tol=0.001)
        or not all(
            0 <= metrics["val_" + k] <= 1
            for k in ("boundary_miou", "inner_miou", "miou", "dice_c1")
        )
    ):
        raise ValueError(f"{run_id(cfg)} — проверьте параметры, историю и метрики")


if __name__ == "__main__":
    import nnlab.data
    import nnlab.models  # noqa: F401
    from nnlab.train.engine import run_experiment

    for cfg in plan(False):
        run_experiment(cfg)
