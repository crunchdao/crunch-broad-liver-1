import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

from crunch_broad_liver_1 import Cell, CellDataset, TrainingCell
from crunch_broad_liver_1.plots import first_full_cell, is_full_crop, show_cell

matplotlib.use("Agg")


def test_first_full_cell(train_dataset: CellDataset[TrainingCell]) -> None:
    cell = first_full_cell(train_dataset, 1)

    assert cell.condition == 1 and is_full_crop(cell)
    assert not is_full_crop(train_dataset[0])
    with pytest.raises(ValueError, match="condition 5"):
        first_full_cell(train_dataset, 5)


def test_show_cell_draws_every_channel(
    train_dataset: CellDataset[TrainingCell],
    infer_dataset: CellDataset[Cell],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prediction = np.zeros((2, 256, 256), np.float32)
    monkeypatch.setattr(plt, "show", lambda: None)

    for cell, predicted, count in (
        (train_dataset[0], None, 5), (train_dataset[0], prediction, 7), (infer_dataset[0], prediction, 5),
    ):
        show_cell(cell, predicted)
        assert len(plt.gcf().axes) == count
        plt.close("all")
