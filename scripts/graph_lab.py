"""План повторов ЛР6 для общего движка. Тестовые метрики отключены."""

import json
import math
from nnlab.core import results
from nnlab.core.config import load_config, run_id


def plan(source, full=True):
    if source == "cora":
        variants = [
            ("MLP · dropout 0,5", "E5.1", []),
            ("MLP · dropout 0,2", "E5.1", ["model.dropout=0.2"]),
            ("GNN", "E5.2", []),
        ]
    elif source == "bbbp":
        variants = [
            ("Исходная", "E5.3", []),
            ("Маска и остановка", "E5.4", []),
            ("100 эпох", "E5.4", ["train.early_stopping.patience=100"]),
            (
                "100 эпох без пересечений",
                "E5.4",
                ["train.early_stopping.patience=100", "data.exclude_overlap=true"],
            ),
        ]
    else:
        raise ValueError(source)
    for name, exp, options in variants:
        for seed in range(3 if full else 1):
            yield name, load_config(exp, options + [f"seed={seed}", f"smoke={not full}"])


def validate(cfg, r):
    metric = "val_" + cfg["train"]["metric"]
    values = r["history"][metric]
    n = r["train"]["epochs_run"]
    sig = (
        "713f4dafaf7be776"
        if cfg["data"]["name"] == "cora"
        else ("137c15c4aca2ca44" if cfg["data"].get("exclude_overlap") else "05ca1223332bf345")
    )
    if (
        r["config"] != cfg
        or cfg["smoke"]
        or r["data"]["split_hash"] != sig
        or any(k.startswith("test_") for k in r["metrics"])
        or n != len(values)
        or (n != cfg["train"]["epochs"] and not r["train"]["early_stopped"])
        or not all(0 <= v <= 1 for v in values)
        or not math.isclose(max(values), r["metrics"][metric], abs_tol=1e-5)
        or r["train"]["best_epoch"] != values.index(max(values)) + 1
    ):
        raise ValueError(run_id(cfg))


def run(source, full):
    import nnlab.data
    import nnlab.models  # noqa: F401
    from nnlab.train.engine import run_experiment

    completed = []
    for name, cfg in plan(source, full):
        path = results.RUNS_DIR / (run_id(cfg) + ".json")
        print(name, cfg["seed"], flush=True)
        if full and path.exists():
            record = json.loads(path.read_text(encoding="utf8"))
        else:
            record = run_experiment(cfg)
        if full:
            validate(cfg, record)
            completed.append((name, path, record))
    return completed


if __name__ == "__main__":
    import torch

    torch.set_num_threads(2)
    if torch.cuda.is_available():
        raise RuntimeError("Для локального повтора Cora на CPU задайте CUDA_VISIBLE_DEVICES=-1")
    results.RUNS_DIR = results.REPO_ROOT / "results/cora_cpu"
    run("cora", True)
