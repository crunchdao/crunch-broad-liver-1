import tarfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import pytest
import torch

from crunch_broad_liver_1 import (
    CROP_SIZE,
    EMBEDDING_SIZE,
    FEATURE_NAMES,
    TARGET_CHANNEL_NAMES,
    Cell,
    CellDataset,
    PredictionFiles,
    PredictionFilesWriter,
    PredictionWriter,
)
from crunch_broad_liver_1._interface import BoolArray, CountArray, Float32Array, Float64Array


class Prediction(NamedTuple):
    image: CountArray
    embedding: Float32Array
    features: Float64Array


@pytest.fixture
def prediction() -> Prediction:
    rng = np.random.default_rng(1)
    features = rng.normal(size=len(FEATURE_NAMES))
    features[4] = np.nan
    return Prediction(
        rng.integers(0, 65536, (2, CROP_SIZE, CROP_SIZE), np.uint16),
        rng.normal(size=(2, EMBEDDING_SIZE)).astype(np.float32),
        features,
    )


def test_the_files_hold_what_was_written(tmp_path: Path, infer_dataset: CellDataset[Cell], prediction: Prediction) -> None:
    with PredictionFilesWriter(tmp_path, infer_dataset) as files_writer:
        writer: PredictionWriter = files_writer  # it follows the interface
        for cell_id in infer_dataset.cell_ids:
            writer.write(cell_id, *prediction)

    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "prediction_embedding.parquet", "prediction_features.parquet", "prediction_images.tar",
    ]

    files = PredictionFiles(tmp_path)
    assert len(files) == 2 and files.cell_ids == sorted(infer_dataset.cell_ids)
    for cell_id, image in zip(files.cell_ids, files.read_images(files.cell_ids)):
        np.testing.assert_array_equal(image, prediction.image * infer_dataset.cell_mask(cell_id))
        np.testing.assert_array_equal(files.embeddings.loc[cell_id].to_numpy(), prediction.embedding.ravel())
        np.testing.assert_array_equal(files.features.loc[cell_id].to_numpy(), prediction.features)


def as_floats(p: Prediction) -> tuple[Any, Any, Any]:
    return (p.image / 65535).astype(np.float32), p.embedding, p.features


def as_tensors(p: Prediction) -> tuple[Any, Any, Any]:
    return torch.tensor(p.image / 65535), torch.tensor(p.embedding), torch.tensor(p.features)


def as_mappings(p: Prediction) -> tuple[Any, Any, Any]:
    return p.image, dict(zip(TARGET_CHANNEL_NAMES, p.embedding)), dict(zip(FEATURE_NAMES, p.features))


def as_shuffled_series(p: Prediction) -> tuple[Any, Any, Any]:
    return p.image, p.embedding, pd.Series(p.features, list(FEATURE_NAMES)).iloc[::-1]


@pytest.mark.parametrize("convert", [as_floats, as_tensors, as_mappings, as_shuffled_series])
def test_every_form_gives_the_same_prediction(
    tmp_path: Path,
    infer_dataset: CellDataset[Cell],
    prediction: Prediction,
    convert: Callable[[Prediction], tuple[Any, Any, Any]],
) -> None:
    for name, arguments in (("expected", prediction), ("converted", convert(prediction))):
        with PredictionFilesWriter(tmp_path / name, infer_dataset) as writer:
            for cell_id in infer_dataset.cell_ids:
                writer.write(cell_id, *arguments)

    expected, converted = PredictionFiles(tmp_path / "expected"), PredictionFiles(tmp_path / "converted")
    np.testing.assert_array_equal(converted.read_images(converted.cell_ids), expected.read_images(expected.cell_ids))
    pd.testing.assert_frame_equal(converted.embeddings, expected.embeddings)
    np.testing.assert_allclose(converted.features.to_numpy(), expected.features.to_numpy(), rtol=1e-6)


@pytest.mark.parametrize(("change", "error", "message"), [
    ({"image": np.zeros((2, 128, 128))}, ValueError, "image of shape"),
    ({"image": np.zeros((2, CROP_SIZE, CROP_SIZE), np.int32)}, TypeError, "image of type int32"),
    ({"image": np.full((2, CROP_SIZE, CROP_SIZE), np.nan)}, ValueError, "image contains NaN"),
    ({"embedding": np.zeros(768)}, ValueError, "embedding of shape"),
    ({"embedding": np.full((2, EMBEDDING_SIZE), np.nan)}, ValueError, "embedding contains NaN"),
    ({"embedding": {"BODIPY": np.zeros(EMBEDDING_SIZE)}}, ValueError, "embedding keys"),
    ({"features": np.zeros(22)}, ValueError, "features of shape"),
    ({"features": np.full(23, np.inf)}, ValueError, "infinite"),
    ({"features": {"unknown": 1.0}}, ValueError, "unexpected \\['unknown'\\]"),
    ({"cell_id": "nope"}, KeyError, "not one of the cells to infer"),
])
def test_an_invalid_cell_is_refused_and_can_be_written_again(
    tmp_path: Path,
    infer_dataset: CellDataset[Cell],
    prediction: Prediction,
    change: dict[str, Any],
    error: type[Exception],
    message: str,
) -> None:
    with PredictionFilesWriter(tmp_path, infer_dataset) as writer:
        valid: dict[str, Any] = {"cell_id": infer_dataset.cell_ids[0], **prediction._asdict()}
        with pytest.raises(error, match=message):
            writer.write(**{**valid, **change})

        writer.write(**valid)
        with pytest.raises(ValueError, match="already written"):
            writer.write(**valid)

        writer.write(infer_dataset.cell_ids[1], *prediction)


def test_nothing_is_kept_when_cells_are_missing(tmp_path: Path, infer_dataset: CellDataset[Cell], prediction: Prediction) -> None:
    with pytest.raises(ValueError, match="1 cells were not written"), PredictionFilesWriter(tmp_path, infer_dataset) as writer:
        writer.write(infer_dataset.cell_ids[0], *prediction)

    assert not list(tmp_path.iterdir())


def test_nothing_is_kept_after_an_error(tmp_path: Path, infer_dataset: CellDataset[Cell]) -> None:
    with pytest.raises(RuntimeError, match="stop"), PredictionFilesWriter(tmp_path, infer_dataset):
        raise RuntimeError("stop")

    assert not list(tmp_path.iterdir())


def test_the_images_are_in_the_expected_tar(tmp_path: Path, infer_dataset: CellDataset[Cell], prediction: Prediction) -> None:
    with PredictionFilesWriter(tmp_path, infer_dataset) as writer:
        for cell_id in reversed(infer_dataset.cell_ids):
            writer.write(cell_id, *prediction)

    with tarfile.open(tmp_path / "prediction_images.tar") as tar:
        assert tar.getnames() == [f"{cell_id}.tif.gz" for cell_id in sorted(infer_dataset.cell_ids)]


def test_the_cell_ids_and_the_masks_are_enough(tmp_path: Path, prediction: Prediction) -> None:
    class Masks:
        cell_ids = ("b", "a")

        def cell_mask(self, key: str) -> BoolArray:
            return np.full((CROP_SIZE, CROP_SIZE), key == "a")

    with PredictionFilesWriter(tmp_path, Masks()) as writer:
        for cell_id in ("a", "b"):
            writer.write(cell_id, *prediction)

    inside, outside = PredictionFiles(tmp_path).read_images(["a", "b"])
    np.testing.assert_array_equal(inside, prediction.image)
    assert not outside.any()


def test_the_temporary_files_are_compressed(tmp_path: Path, infer_dataset: CellDataset[Cell], prediction: Prediction) -> None:
    with PredictionFilesWriter(tmp_path, infer_dataset) as writer:
        for cell_id in infer_dataset.cell_ids:
            writer.write(cell_id, *prediction)

        sizes = [path.stat().st_size for path in tmp_path.rglob("*.tif.gz")]
        assert len(sizes) == len(infer_dataset) and max(sizes) < prediction.image.nbytes / 4
