"""Наглядное сравнение на общих примерах валидации. Изображения остаются в data."""

from pathlib import Path
import matplotlib.pyplot as plt
import torch

from nnlab.core.config import run_id
from nnlab.data.segmentation import MEAN, STD, pet_masks
from nnlab.models.segmentation import build_unet
from scripts.segmentation_series import plan


@torch.inference_mode()
def draw():
    torch.set_num_threads(2)
    bundle = pet_masks()
    configs = [cfg for cfg in plan(True, False) if cfg["seed"] == 0]
    x, y = map(torch.stack, zip(*(bundle.val[i] for i in [0, 1, 2])))
    images = (x.permute(0, 2, 3, 1) * torch.tensor(STD) + torch.tensor(MEAN)).clamp(0, 1)
    columns = [("Снимок", images), ("Разметка", y)]
    for cfg in configs:
        args = dict(cfg["model"])
        args.pop("name")
        model = build_unet(data_meta=bundle.meta, pretrained=False, **args)
        path = Path("data") / (run_id(cfg) + ".pt")
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        model.eval()
        columns.append((cfg["exp_id"], model(x).argmax(1)))
    fig, axes = plt.subplots(3, len(columns), figsize=(15, 6.1))
    colors = torch.tensor([[242, 177, 52], [47, 75, 124], [228, 87, 46]], dtype=torch.uint8)
    for j, (label, items) in enumerate(columns):
        axes[0, j].set_title(label, fontsize=12)
        for ax, item in zip(axes[:, j], items):
            ax.imshow(item if j == 0 else colors[item], interpolation="nearest")
            ax.set_axis_off()
    fig.suptitle(
        "Pet   /   Валидация, сид 0      •      животное — жёлтый, фон — синий, граница — красный",
        fontsize=14,
    )
    fig.tight_layout()
    fig.savefig("data/segmentation-demo.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    draw()
