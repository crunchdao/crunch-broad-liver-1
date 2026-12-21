import pickle
import threading
from typing import Any, cast

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Subset

from crunch_broad_liver_1 import CellDataset, ThreadedCellDataset, TrainingCell


def batches(dataset: Any, seed: int) -> list[Any]:
    generator = torch.Generator().manual_seed(seed)
    return list(DataLoader(dataset, batch_size=3, shuffle=True, generator=generator))


def assert_same_batches(left: list[Any], right: list[Any]) -> None:
    assert len(left) == len(right)
    for a, b in zip(left, right):
        assert a.cell_id == b.cell_id
        for field in ("condition", "inputs", "cell_mask", "nucleus_mask", "target", "visible"):
            assert torch.equal(getattr(a, field), getattr(b, field)), field


@pytest.mark.parametrize("threads", [1, 4])
def test_the_batches_are_those_of_the_dataset(train_dataset: CellDataset[TrainingCell], threads: int) -> None:
    assert_same_batches(batches(ThreadedCellDataset(train_dataset, threads), 0), batches(train_dataset, 0))


def test_a_subset_reads_with_threads(train_dataset: CellDataset[TrainingCell], monkeypatch: pytest.MonkeyPatch) -> None:
    threaded = ThreadedCellDataset(train_dataset)
    names: set[str] = set()
    read = threaded.dataset.__getitem__

    def recording(key: int | str) -> TrainingCell:
        names.add(threading.current_thread().name)
        return read(key)

    monkeypatch.setattr(threaded.dataset, "__getitem__", recording)
    subset = Subset(threaded, [5, 1, 6, 2])
    assert_same_batches(batches(subset, 1), batches(Subset(train_dataset, [5, 1, 6, 2]), 1))
    assert names and all(name.startswith("ThreadedCellDataset") for name in names)


def test_everything_else_comes_from_the_dataset(train_dataset: CellDataset[TrainingCell]) -> None:
    threaded = ThreadedCellDataset(train_dataset)
    assert len(threaded) == len(train_dataset)
    assert threaded.cell_ids == train_dataset.cell_ids
    assert threaded.metadata.equals(train_dataset.metadata)
    assert threaded.embeddings is train_dataset.embeddings
    assert threaded.features is train_dataset.features
    cell_id = train_dataset.cell_ids[2]
    assert threaded[cell_id].cell_id == cell_id
    assert np.array_equal(threaded.cell_mask(cell_id), train_dataset.cell_mask(cell_id))
    assert not hasattr(threaded, "wells_directory")  # the memory dataset has none


def test_it_can_be_pickled_after_reading(train_dataset: CellDataset[TrainingCell]) -> None:
    threaded = ThreadedCellDataset(train_dataset, threads=2)
    threaded.__getitems__([0, 1])
    copy = pickle.loads(pickle.dumps(threaded))
    assert copy.threads == 2
    assert [cell.cell_id for cell in copy.__getitems__([3, 0])] == [train_dataset.cell_ids[3], train_dataset.cell_ids[0]]


def reading_threads(threaded: ThreadedCellDataset[TrainingCell], keys: list[int]) -> set[threading.Thread]:
    """The threads that read these cells."""
    threads: set[threading.Thread] = set()
    read = threaded.dataset.__getitem__

    def recording(key: int | str) -> TrainingCell:
        threads.add(threading.current_thread())
        return read(key)

    threaded.dataset = type("Recording", (), {"__getitem__": staticmethod(recording)})()  # type: ignore[assignment]
    try:
        threaded.__getitems__(keys)
    finally:
        threaded.dataset = cast(Any, read.__self__)
    return threads


def test_close_ends_the_threads(train_dataset: CellDataset[TrainingCell]) -> None:
    threaded = ThreadedCellDataset(train_dataset, threads=3)
    threads = reading_threads(threaded, [0, 1, 2, 3, 4, 5])
    assert threads and all(thread.is_alive() for thread in threads)
    threaded.close()
    assert not any(thread.is_alive() for thread in threads)
    threaded.close()  # twice is fine

    # a batch read after it starts them again
    assert [cell.cell_id for cell in threaded.__getitems__([1])] == [train_dataset.cell_ids[1]]
    threaded.close()


def test_a_with_block_ends_the_threads(train_dataset: CellDataset[TrainingCell]) -> None:
    with ThreadedCellDataset(train_dataset, threads=2) as threaded:
        threads = reading_threads(threaded, [0, 1, 2, 3])
        assert threads and all(thread.is_alive() for thread in threads)
    assert not any(thread.is_alive() for thread in threads)


def test_at_least_one_thread(train_dataset: CellDataset[TrainingCell]) -> None:
    with pytest.raises(ValueError):
        ThreadedCellDataset(train_dataset, threads=0)
