# matplotlib does not type its keyword arguments
# pyright: reportUnknownMemberType=false

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

from crunch_broad_liver_1._constants import CONDITION_NAMES, INPUT_CHANNEL_NAMES, TARGET_CHANNEL_NAMES
from crunch_broad_liver_1._interface import BoolArray, Cell, CellDataset, Float32Array, TrainingCell


def is_full_crop(cell: Cell) -> bool:
    """False for a crop cut by the edge of the well image, which is padded with zeros."""
    return bool((cell.inputs[0] > 0).all())


def first_full_cell(dataset: CellDataset[TrainingCell], condition: int) -> TrainingCell:
    """The first training cell of a condition whose crop is complete."""
    for position in np.flatnonzero(dataset.metadata["condition"].to_numpy() == condition):
        cell = dataset[int(position)]
        if is_full_crop(cell):
            return cell

    raise ValueError(f"no complete crop for condition {condition}")


def brightness_limit(image: npt.NDArray[Any], mask: BoolArray) -> float:
    """The intensity drawn in white: the 99.9th percentile of the cell."""
    return max(float(np.quantile(image[mask] if mask.any() else image, 0.999)), 1e-6)


def show_cell(cell: Cell | TrainingCell, prediction: npt.NDArray[Any] | None = None) -> None:
    """The inputs, the target (training cells) and a prediction in counts / 65535, with the cell mask in yellow.

    A predicted channel is drawn on the same brightness scale as the real one, when there is one.
    """
    panels = [
        (name, image, brightness_limit(image, cell.cell_mask))
        for name, image in zip(INPUT_CHANNEL_NAMES, cell.inputs)
    ]

    target: Float32Array | None = getattr(cell, "target", None)
    limits: list[float | None] = [None] * len(TARGET_CHANNEL_NAMES)
    if target is not None:
        for index, (name, image) in enumerate(zip(TARGET_CHANNEL_NAMES, target)):
            limits[index] = limit = brightness_limit(image, cell.cell_mask)
            panels.append((name, image, limit))

    if prediction is not None:
        for name, image, limit in zip(TARGET_CHANNEL_NAMES, prediction, limits):
            panels.append((f"{name}\n(predicted)", image, limit or brightness_limit(image, cell.cell_mask)))

    figure = plt.figure(figsize=(2.6 * len(panels), 2.9))
    for position, (name, image, limit) in enumerate(panels, start=1):
        axis = figure.add_subplot(1, len(panels), position)
        axis.imshow(image, cmap="gray", vmin=0, vmax=limit)
        axis.contour(cell.cell_mask, levels=[0.5], colors="yellow", linewidths=0.7)
        axis.set_title(name, fontsize=9)
        axis.axis("off")

    figure.suptitle(f"{cell.cell_id} ({CONDITION_NAMES[cell.condition]})", fontsize=10)
    plt.tight_layout()
    plt.show()
