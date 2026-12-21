from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pandas as pd

from crunch_broad_liver_1._interface import BoolArray, CellDataset, CellType_co, Float32Array


class ThreadedCellDataset(CellDataset[CellType_co]):
    """A dataset whose cells are read by several threads, a batch at a time.

    Cutting the crops from the wells files is often slower than a training step on a GPU. A PyTorch `DataLoader` asks
    this dataset for a whole batch at once (`__getitems__`), and the threads read its cells in parallel. The batches,
    their order and anything drawn at random in the main process (shuffling, augmentations) stay the same, whatever the
    number of threads; DataLoader workers would draw the next epoch's order early instead.

    The wrapped dataset must allow its cells to be read from several threads: the platform's datasets do. Everything
    else (`metadata`, `embeddings`, `cell_mask()`, ...) comes from the wrapped dataset.

    The threads start with the first batch, and end when this object is garbage collected. `close()`, or a `with` block,
    ends them sooner, for one kept in a variable of a notebook; a batch read after it starts them again.
    """

    def __init__(self, dataset: CellDataset[CellType_co], threads: int = 4) -> None:
        if threads < 1:
            raise ValueError(f"threads must be at least 1, not {threads}")

        self.dataset = dataset
        self.threads = threads
        self._executor: ThreadPoolExecutor | None = None
        if hasattr(dataset, "wells_directory"):  # a dataset of your own can leave it out
            self.wells_directory = dataset.wells_directory

    @property
    def metadata(self) -> pd.DataFrame:
        return self.dataset.metadata

    @property
    def cell_ids(self) -> list[str]:
        return self.dataset.cell_ids

    @property
    def embeddings(self) -> Mapping[str, Float32Array]:
        return self.dataset.embeddings

    @property
    def features(self) -> pd.DataFrame:
        return self.dataset.features

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, key: int | str) -> CellType_co:
        return self.dataset[key]

    def __getitems__(self, keys: list[int]) -> list[CellType_co]:
        """The cells of a batch, read in parallel, in the order of `keys`."""
        if self._executor is None:
            self._executor = ThreadPoolExecutor(self.threads, thread_name_prefix="ThreadedCellDataset")

        return list(self._executor.map(self.dataset.__getitem__, keys))

    def cell_mask(self, key: int | str) -> BoolArray:
        return self.dataset.cell_mask(key)

    def close(self) -> None:
        """Ends the threads, once the batch being read is done."""
        executor, self._executor = self._executor, None
        if executor is not None:
            executor.shutdown(wait=True)

    def __enter__(self) -> "ThreadedCellDataset[CellType_co]":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def __getstate__(self) -> dict[str, Any]:
        """Without its threads, which cannot be pickled: a DataLoader worker or a copy starts its own."""
        return {**self.__dict__, "_executor": None}

    def __repr__(self) -> str:
        return f"ThreadedCellDataset({self.dataset!r}, threads={self.threads})"
