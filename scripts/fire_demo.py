"""Аудит масок и три внешние сцены ЛР4. Выводы по площади без эталонной IoU."""

import argparse
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
from PIL import Image
import torch
from torch.nn.functional import interpolate
from torchvision.transforms import functional as TF
from nnlab.core.config import run_id
from nnlab.data.segmentation import MEAN, STD
from nnlab.models.segmentation import build_unet
from scripts.segmentation_results import read_series


def audit(path):
    with ZipFile(path) as z:
        rows = list(
            csv.DictReader(StringIO(z.read("fire_seg/labeling_stats.csv").decode("utf-8-sig")))
        )
        ids = {r["stem"] for r in rows}
        if len(ids) != len(rows) or ids != {
            Path(k).stem
            for k in z.namelist()
            if k.startswith("fire_seg/masks/") and k.endswith(".png")
        }:
            raise ValueError("Список масок не совпадает с журналом")
        return {
            "pairs": len(rows),
            "without_fire": sum(float(r["fire_frac"]) == 0 for r in rows),
            "unchanged": sum(float(r["draft_vs_final_iou"]) == 1 for r in rows),
            "with_ignore": sum(float(r["ignore_frac"]) > 0 for r in rows),
        }


def predict(model, image):
    # Для внешних сцен ячейка 50 ЛР4 уменьшает исходник сразу до 128.
    x = TF.resize(TF.pil_to_tensor(image), [128, 128], antialias=True)
    x = TF.normalize(x.float() / 255, MEAN, STD)
    logits = interpolate(model(x[None]), image.size[::-1], mode="bilinear", align_corners=False)
    return logits.softmax(1)[0, 1]


@torch.inference_mode()
def demo(paths):
    torch.set_num_threads(2)
    groups, _ = read_series(False)
    labels = ["Пожар", "Лес", "Закат"]
    images = []
    with ZipFile("data/fire_seg.zip") as z:
        known = {hashlib.sha256(z.read(k)).digest() for k in z.namelist() if k.endswith(".jpg")}
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).digest()
        if digest in known:
            raise ValueError("Повтор файла")
        known.add(digest)
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    report = {"annotation": audit("data/fire_seg.zip"), "threshold": 0.5, "runs": []}
    fig, axes = plt.subplots(3, 7, figsize=(14, 7))
    for j, (label, image) in enumerate(zip(labels, images)):
        axes[j, 0].imshow(image)
        axes[j, 0].set_title(label)
    for col, r in enumerate(groups["E4.9a"] + groups["E4.9b"], 1):
        path = Path("checkpoints") / run_id(r["config"]) / r["train"]["weights"]
        model = build_unet(data_meta={"out_features": 2}, pretrained=False)
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        model.eval()
        row = {"id": r["exp_id"], "seed": r["seed"], "fraction": {}}
        for j, (label, image) in enumerate(zip(labels, images)):
            prob = predict(model, image)
            fraction = (prob >= 0.5).float().mean().item()
            row["fraction"][label] = fraction
            ax = axes[j, col]
            ax.imshow(prob, cmap="inferno", vmin=0, vmax=1)
            header = f"{row['id']} · {row['seed']}\n" if j == 0 else ""
            ax.set_title(header + f"{fraction:.2%}", fontsize=10)
        report["runs"].append(row)
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle("Огонь   /   Доля кадра с вероятностью ≥ 0,5   •   Три сида на вариант")
    fig.tight_layout()
    fig.savefig("data/fire-demo.png", dpi=120)
    plt.close(fig)
    Path("results/fire_cpu/external.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scenes", type=Path, nargs=3, help="Пожар, лес и закат в порядке ЛР4")
    demo(parser.parse_args().scenes)
