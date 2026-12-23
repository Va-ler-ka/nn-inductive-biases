"""Повторная оценка сохранённых моделей ЛР4 без обучения."""

import json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from nnlab.core.segmentation import scores, update
from nnlab.data.segmentation import fire_masks, pet_masks
from nnlab.models.segmentation import load_lab4


@torch.inference_mode()
def evaluate(name, bundle):
    path = Path(f"data/unet_mobilenetv2_{name}.pt")
    model = load_lab4(path).eval().to(memory_format=torch.channels_last)
    matrices = None
    for x, y in DataLoader(bundle.test, batch_size=24):
        matrices = update(matrices, model(x.contiguous(memory_format=torch.channels_last)), y, True)
    return dict(
        weights=path.name,
        variant=torch.load(path, weights_only=True, map_location="cpu")["variant"],
        sizes=bundle.sizes(),
        test=scores(matrices),
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    report = {"device": "cpu", "precision": "fp32"}
    for name, dataset in [("fire", fire_masks), ("pets", pet_masks)]:
        report[name] = evaluate(name, dataset())
        print(report[name])
    Path("results/segmentation_check.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
