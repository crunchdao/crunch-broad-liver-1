"""Two small datasets in memory, and a DINOv2 model with random weights."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Generic, NamedTuple, cast

import numpy as np
import pandas as pd
import pytest
import torch
import transformers

from crunch_broad_liver_1 import (
    CROP_SIZE,
    EMBEDDING_SIZE,
    FEATURE_NAMES,
    INPUT_CHANNEL_NAMES,
    TARGET_CHANNEL_NAMES,
    Cell,
    CellDataset,
    TrainingCell,
)
from crunch_broad_liver_1._interface import BoolArray, CellType_co, Float32Array

TRAINING_CELLS_PER_CONDITION = 4
INFER_CELLS_PER_CONDITION = 1
CONDITIONS = (0, 1)


class _Cell(NamedTuple):
    cell_id: str
    condition: int
    inputs: Float32Array
    cell_mask: BoolArray
    nucleus_mask: BoolArray


class _TrainingCell(NamedTuple):
    cell_id: str
    condition: int
    inputs: Float32Array
    cell_mask: BoolArray
    nucleus_mask: BoolArray
    target: Float32Array
    visible: BoolArray


class MemoryDataset(CellDataset[CellType_co], Generic[CellType_co]):

    def __init__(
        self,
        cells: Sequence[CellType_co],
        embeddings: Mapping[str, Float32Array],
        features: pd.DataFrame | None = None,
    ) -> None:
        self._cells = cells
        self._embeddings = embeddings
        self._features = features

    @property
    def metadata(self) -> pd.DataFrame:
        return pd.DataFrame({"cell_id": self.cell_ids, "condition": [cell.condition for cell in self._cells]})

    @property
    def cell_ids(self) -> list[str]:
        return [cell.cell_id for cell in self._cells]

    @property
    def embeddings(self) -> Mapping[str, Float32Array]:
        return self._embeddings

    @property
    def features(self) -> pd.DataFrame:
        if self._features is None:
            raise AttributeError("the features are only given for the training cells")

        return self._features

    def __len__(self) -> int:
        return len(self._cells)

    def __getitem__(self, key: int | str) -> CellType_co:
        return self._cells[self.cell_ids.index(key) if isinstance(key, str) else key]

    def cell_mask(self, key: int | str) -> BoolArray:
        return self[key].cell_mask


def disk(shape: tuple[int, int], center: tuple[int, int], radius: float) -> BoolArray:
    rows, columns = np.ogrid[:shape[0], :shape[1]]
    return (rows - center[0]) ** 2 + (columns - center[1]) ** 2 <= radius ** 2


def _make_cell(rng: np.random.Generator, condition: int, label: int) -> _TrainingCell:
    """The first cell of a condition is cut by the edge of its well, and the pixels on the right are not released."""
    shape, center = (CROP_SIZE, CROP_SIZE), (CROP_SIZE // 2, CROP_SIZE // 2)
    image = rng.integers(100, 3000, (len(INPUT_CHANNEL_NAMES) + len(TARGET_CHANNEL_NAMES), *shape), np.uint16)
    if label == 1:
        image[:, :20] = 0

    visible = np.ones(shape, np.bool_)
    visible[:, 150:] = False

    counts = image.astype(np.float32) / np.float32(65535)
    inputs, target = np.split(counts, [len(INPUT_CHANNEL_NAMES)])
    return _TrainingCell(
        cell_id=f"normoxia-r01c{condition + 1:02}-{label}",
        condition=condition,
        inputs=inputs,
        cell_mask=disk(shape, center, 40 + label),
        nucleus_mask=disk(shape, center, 15),
        target=target * visible,
        visible=visible,
    )


def _make_embeddings(rng: np.random.Generator, channel_names: Sequence[str], cell_count: int) -> dict[str, Float32Array]:
    return {name: rng.normal(size=(cell_count, EMBEDDING_SIZE)).astype(np.float32) for name in channel_names}


@pytest.fixture(scope="session")
def train_dataset() -> CellDataset[TrainingCell]:
    rng = np.random.default_rng(0)
    cells = [
        _make_cell(rng, condition, label)
        for condition in CONDITIONS
        for label in range(1, TRAINING_CELLS_PER_CONDITION + 1)
    ]

    features = pd.DataFrame(
        rng.lognormal(size=(len(cells), len(FEATURE_NAMES))),
        index=pd.Index([cell.cell_id for cell in cells], name="cell_id"),
        columns=list(FEATURE_NAMES),
    )
    features.iloc[0, 3] = np.nan

    return MemoryDataset(cells, _make_embeddings(rng, (*INPUT_CHANNEL_NAMES[:2], *TARGET_CHANNEL_NAMES), len(cells)), features)


@pytest.fixture(scope="session")
def infer_dataset() -> CellDataset[Cell]:
    rng = np.random.default_rng(1)
    first_label = TRAINING_CELLS_PER_CONDITION + 1
    cells = [
        _Cell(*_make_cell(rng, condition, label)[:5])
        for condition in CONDITIONS
        for label in range(first_label, first_label + INFER_CELLS_PER_CONDITION)
    ]
    return MemoryDataset(cells, _make_embeddings(rng, INPUT_CHANNEL_NAMES[:2], len(cells)))


@pytest.fixture(scope="session")
def dino_directory_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    data_directory = tmp_path_factory.mktemp("data")
    cast(Any, torch).manual_seed(0)
    config = transformers.Dinov2Config(
        hidden_size=EMBEDDING_SIZE, num_hidden_layers=1, num_attention_heads=6, image_size=224, patch_size=14,
    )
    directory = data_directory / "dinov2-small"
    cast(Any, transformers.Dinov2Model(config)).save_pretrained(directory)
    with open(data_directory / "intensity_limits.json", "w") as file:
        json.dump({"limits": {"BODIPY": [100, 2000], "MitoTracker": [200, 3000]}}, file)

    return directory
