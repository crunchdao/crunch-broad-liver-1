"""What `train()` and `infer()` receive. The platform passes its own objects, which follow the same interface."""

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, Protocol, TypeAlias, TypeVar, Union

import numpy as np
import numpy.typing as npt
import pandas as pd

if TYPE_CHECKING:
    import torch
    from torch.utils.data import Dataset
else:
    Dataset = Generic  # so importing the package does not import torch: a DataLoader only needs the methods below

BoolArray: TypeAlias = npt.NDArray[np.bool_]
CountArray: TypeAlias = npt.NDArray[np.uint16]
Float32Array: TypeAlias = npt.NDArray[np.float32]
Float64Array: TypeAlias = npt.NDArray[np.float64]

IntArray: TypeAlias = npt.NDArray[np.integer[Any]]
FloatArray: TypeAlias = npt.NDArray[np.floating[Any]]
ArrayOrTensor: TypeAlias = Union[FloatArray, IntArray, "torch.Tensor"]


class Cell(Protocol):
    """A cell to predict."""

    @property
    def cell_id(self) -> str:
        """`<plate>-<well>-<label>`, for example `normoxia-r01c02-6`."""
        ...

    @property
    def condition(self) -> int:
        """0 to 5, the position in `CONDITION_NAMES`."""
        ...

    @property
    def inputs(self) -> Float32Array:
        """[3, 256, 256]: Hoechst, Phalloidin/WGA and brightfield, in counts / 65535."""
        ...

    @property
    def cell_mask(self) -> BoolArray:
        """[256, 256]: the pixels of this cell, without its neighbors."""
        ...

    @property
    def nucleus_mask(self) -> BoolArray:
        """[256, 256]: the pixels of the cell that belong to a nucleus."""
        ...


class TrainingCell(Cell, Protocol):
    """A cell with its real BODIPY and MitoTracker."""

    @property
    def target(self) -> Float32Array:
        """[2, 256, 256]: BODIPY and MitoTracker, in counts / 65535, 0 where not released."""
        ...

    @property
    def visible(self) -> BoolArray:
        """[256, 256]: the pixels where `target` is released."""
        ...


CellType_co = TypeVar("CellType_co", bound=Cell, covariant=True)


class CellDataset(Dataset[CellType_co], ABC):
    """The training cells (`CellDataset[TrainingCell]`) or the cells to infer (`CellDataset[Cell]`).

    The platform's datasets cut the crops from the wells files when a cell is read, so they hold no image in memory. They
    can be given to a PyTorch `DataLoader`, also with workers on Linux: the batches are the same objects, with stacked
    tensors. To read the data your own way, subclass this class: the rest of the package accepts it.
    """

    wells_directory: Path
    """The directory of the wells files, to read them yourself, also in the cloud. A dataset of your own can leave it out."""

    @property
    @abstractmethod
    def metadata(self) -> pd.DataFrame:
        """The rows of `cells.csv`, in dataset order: cell_id, plate, well, label, y, x, condition, file."""

    @property
    @abstractmethod
    def cell_ids(self) -> list[str]:
        """The cell_id of every cell, in dataset order."""

    @property
    @abstractmethod
    def embeddings(self) -> Mapping[str, Float32Array]:
        """Channel name -> [N, 384], the DINOv2 embeddings, in dataset order. Hoechst and Phalloidin_WGA for every cell,
        BODIPY and MitoTracker for the training cells only."""

    @property
    @abstractmethod
    def features(self) -> pd.DataFrame:
        """Training cells only: [N, 23], the handcrafted features of the real channels, indexed by cell_id, in dataset
        order. NaN when a feature cannot be measured."""

    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def __getitem__(self, key: int | str) -> CellType_co:
        """A cell, by position or by cell_id."""

    def __iter__(self) -> Iterator[CellType_co]:
        for position in range(len(self)):
            yield self[position]

    @abstractmethod
    def cell_mask(self, key: int | str) -> BoolArray:
        """The cell mask alone: faster than reading the whole cell."""


class CellMasks(Protocol):
    """The part of a dataset that writing a prediction needs. Every `CellDataset` has it."""

    @property
    def cell_ids(self) -> Sequence[str]:
        """The cell_id of every cell to write."""
        ...

    def cell_mask(self, key: str, /) -> BoolArray:
        """[256, 256]: the pixels of a cell, without its neighbors."""
        ...


class PredictionWriter(Protocol):

    def write(
        self,
        cell_id: str,
        image: ArrayOrTensor,
        embedding: ArrayOrTensor | Mapping[str, ArrayOrTensor],
        features: "ArrayOrTensor | Mapping[str, float] | pd.Series[float]",
    ) -> None:
        """Writes one cell to infer. Every cell must be written exactly once.

        - `image`: [2, 256, 256], BODIPY then MitoTracker, as floats in counts / 65535 (clipped to [0, 1]) or as uint16
          counts. The pixels outside the cell are set to 0: only the cell is scored.
        - `embedding`: [2, 384], the DINOv2 embeddings of the predicted channels, or {"BODIPY": [384], "MitoTracker":
          [384]}. Finite numbers only.
        - `features`: [23], in the order of `FEATURE_NAMES`, or {feature name: value} (a dictionary or a
          `Series`). NaN counts as 0 for the 6 features of `ZERO_IF_MISSING` (no droplet), and as the median for the
          others. Infinite values are refused.

        Raises `KeyError` for a cell that is not to infer, and `ValueError` or `TypeError` for a cell written twice, a wrong
        shape or a clearly wrong unit. An image that only looks like it is in the wrong unit gives a warning, and is written.
        """
        ...
