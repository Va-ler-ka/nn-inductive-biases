"""Локальная иллюстрация ЛР2. Три первых изображения из официального test MNIST и val Pet."""

from pathlib import Path
import matplotlib.pyplot as plt
import torch

import nnlab.data
import nnlab.models  # noqa:F401
from nnlab.core.registry import build_dataset, build_model
from nnlab.core.config import run_id
from scripts.denoising_series import plan


@torch.inference_mode()
def draw():
    torch.set_num_threads(2)
    tasks = [c for c in plan(True) if c["seed"] == 0]
    for pet, source, configs in [(False, "mnist", tasks[:2]), (True, "pets", tasks[2:])]:
        bundle = build_dataset(configs[0])
        split = bundle.val if pet else bundle.test
        x, y = map(torch.stack, zip(*(split[i] for i in range(3))))
        panels = [("Вход", x[:, 0] * 0.229 + 0.485 if pet else x[:, 0]), ("Эталон", y[:, 0])]
        labels = ["Без связей", "Со связями"] if pet else ["Два слоя", "Три слоя"]
        for cfg, label in zip(configs, labels):
            path = Path("data") / (run_id(cfg) + ".pt")
            if pet:
                cfg["model"]["pretrained"] = False
            model = build_model(cfg, bundle.meta)
            model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            panels.append((label, model.eval()(x)[:, 0]))
        fig, axes = plt.subplots(3, 4, figsize=(8, 6))
        for column, (title, images) in enumerate(panels):
            axes[0, column].set_title(title)
            for ax, image in zip(axes[:, column], images):
                ax.imshow(image, cmap="gray", vmin=0, vmax=1)
                ax.axis("off")
        fig.tight_layout()
        fig.savefig(f"data/denoising-{source}.png", dpi=130)
        plt.close(fig)
        del split, bundle


if __name__ == "__main__":
    draw()
