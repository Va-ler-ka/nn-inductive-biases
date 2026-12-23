"""Парный тест архивных генераторов ЛР5. Снимки читаются без распаковки архива данных."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchmetrics.functional.image import structural_similarity_index_measure

from nnlab.data.pix2pix import facades, Pets
from nnlab.models.pix2pix import Generator

SEED = 12345
SNAPSHOTS = {
    "facades-18000": "76629e21534c0a7f6956e3eebd7792805d1001e4c6923e21bbd367b2982470c8",
    "facades-30000": "c954275c778ca68358a420d66077324ea44b8bb2485f5b35edaa4ddc6eb1e4a0",
    "pets-1000": "2dc3d5d5943b79f02b598b000a8510294338eaa7d8d863a3f9550d2d61f38192",
    "pets-26000": "82def0b4cb66ed087651ca9d8401402bee0447a6d02982df535e04d107f1d7ee",
}


def verify_snapshot(path, key):
    # Два генератора имеют одинаковую архитектуру и одинаковые имена файлов в Drive.
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    sha = digest.hexdigest()
    if key in SNAPSHOTS and sha != SNAPSHOTS[key]:
        raise ValueError(f"{key}: другой снимок, проверьте набор и шаг")
    if key not in SNAPSHOTS and sha in SNAPSHOTS.values():
        raise ValueError(f"{key}: файл принадлежит другой задаче или шагу")
    return sha


def paired(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.ndim != 1 or a.shape != b.shape or not len(a) or not np.isfinite([a, b]).all():
        raise ValueError("Нужны конечные метрики на одних и тех же парах")
    diff = b - a
    rng = np.random.default_rng(0)
    means = np.concatenate([rng.choice(diff, (100, len(a))).mean(1) for _ in range(20)])
    return dict(
        first=float(a.mean()),
        second=float(b.mean()),
        delta=float(diff.mean()),
        ci95=np.quantile(means, [0.025, 0.975]).tolist(),
    )


def batch_scores(fake, target):
    mse = ((fake - target) / 2).square().mean((1, 2, 3))
    return dict(
        l1=(fake - target).abs().mean((1, 2, 3)),
        psnr=-10 * mse.clamp_min(1e-10).log10(),
        ssim=structural_similarity_index_measure(
            (fake + 1) / 2, (target + 1) / 2, data_range=1.0, reduction="none"
        ).reshape(-1),
    )


@torch.inference_mode()
def evaluate(dataset, paths, device, batch_size=16):
    models = []
    for path in paths:
        model = Generator()
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        models.append(model.train().to(device))
    per = [{k: [] for k in ("l1", "psnr", "ssim")} for _ in models]
    examples = []
    for i, (x, y) in enumerate(DataLoader(dataset, batch_size=batch_size, shuffle=False)):
        x, y = [t.to(device).float() / 127.5 - 1 for t in (x, y)]
        images = [x, y]
        for model, record in zip(models, per):
            # Сброс перед каждым генератором даёт одинаковые маски dropout в паре.
            with torch.random.fork_rng(devices=[0] if device.type == "cuda" else []):
                torch.manual_seed(SEED + i)
                fake = model(x)
            for k, v in batch_scores(fake, y).items():
                record[k].extend(v.cpu().tolist())
            images.append(fake)
        if i == 0:
            examples = [(t[:4].permute(0, 2, 3, 1).cpu() + 1) / 2 for t in images]
        if i % 20 == 0:
            print(min((i + 1) * batch_size, len(dataset)), "/", len(dataset), flush=True)
    if any(len(v) != len(dataset) for row in per for v in row.values()):
        raise ValueError("Неполный набор предсказаний")
    scores = {k: paired(per[0][k], per[1][k]) for k in per[0]}
    return dict(
        n=len(dataset),
        batch_size=batch_size,
        seed=SEED,
        dropout=True,
        precision="fp32",
        device=str(device),
        torch=str(torch.__version__),
        metrics=scores,
        per_image=per,
    ), examples


def gallery(examples, steps, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    for col, (batch, title) in enumerate(
        zip(examples, ["Вход", "Эталон", *[f"Шаг {s}" for s in steps]])
    ):
        axes[0, col].set_title(title)
        for ax, img in zip(axes[:, col], batch):
            ax.imshow(img.clamp(0, 1))
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run(name, root, out, second=30000):
    summary = json.loads(Path(f"results/pix2pix/{name}.json").read_text(encoding="utf8"))
    best = summary["metrics"]["best"]["G/l1"]["step"]
    if (
        second != summary["metrics"]["last"]["step"]
        and second != summary["metrics"]["best"]["G/lpips"]["step"]
    ):
        raise ValueError("Нужен финальный шаг или минимум LPIPS")
    steps = [best, second]
    paths = [root / f"{name}-{s}.pt" for s in steps]
    checksums = [verify_snapshot(path, path.stem) for path in paths]
    dataset = facades(root / "facades.tar.gz") if name == "facades" else Pets(root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(2)
    result, examples = evaluate(dataset, paths, device)
    result.update(
        name=name,
        steps=steps,
        sha256=checksums,
        comparison="last" if second == 30000 else "best_lpips",
    )
    out.mkdir(exist_ok=True, parents=True)
    stem = f"{name}-{best}-{second}"
    gallery(examples, steps, out / (stem + ".png"))
    (out / (stem + ".json")).write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(result["metrics"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", choices=["facades", "pets"], default="facades")
    parser.add_argument("--second", type=int, default=30000)
    args = parser.parse_args()
    run(args.name, Path("data"), Path("data/pix2pix_test"), args.second)
