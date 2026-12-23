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
    import argparse
    import json
    import torch

    import nnlab.data
    import nnlab.models  # noqa: F401
    from nnlab.core import results
    from nnlab.train.engine import run_experiment

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fire-cpu", action="store_true", help="Дополнить только отсутствующие журналы огня на CPU"
    )
    args = parser.parse_args()
    if args.fire_cpu:
        torch.set_num_threads(4)
        results.RUNS_DIR = results.REPO_ROOT / "results/fire_cpu"
        for cfg in plan(True):
            if cfg["data"]["name"] != "fire_masks":
                continue
            path = results.RUNS_DIR / (run_id(cfg) + ".json")
            if path.exists():
                r = json.loads(path.read_text(encoding="utf8"))
                validate(cfg, r)
                print("Уже выполнен", path.name)
            else:
                if torch.cuda.is_available():
                    raise RuntimeError("Для повтора CPU задайте CUDA_VISIBLE_DEVICES=-1 до запуска")
                validate(cfg, run_experiment(cfg))
    else:
        for cfg in plan(False):
            run_experiment(cfg)
