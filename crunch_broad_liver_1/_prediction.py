import gzip
import io
import os
import shutil
import tarfile
import tempfile
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import tifffile

from crunch_broad_liver_1._units import check_counts, check_decimals
from crunch_broad_liver_1._constants import CROP_SIZE, EMBEDDING_SIZE, FEATURE_NAMES, MAXIMUM_COUNT, TARGET_CHANNEL_NAMES
from crunch_broad_liver_1._interface import ArrayOrTensor, BoolArray, CellMasks, CountArray, Float32Array, Float64Array

if TYPE_CHECKING:
    import torch

IMAGES_FILE_NAME = "prediction_images.tar"
EMBEDDING_FILE_NAME = "prediction_embedding.parquet"
FEATURES_FILE_NAME = "prediction_features.parquet"

EMBEDDING_COLUMNS = tuple(f"{name}_{index}" for name in TARGET_CHANNEL_NAMES for index in range(EMBEDDING_SIZE))

_IMAGE_SHAPE = (len(TARGET_CHANNEL_NAMES), CROP_SIZE, CROP_SIZE)
_EMBEDDING_SHAPE = (len(TARGET_CHANNEL_NAMES), EMBEDDING_SIZE)
_IMAGE_SUFFIX = ".tif.gz"


class PredictionFilesWriter:
    """Writes the three files of a prediction, as the platform does after `infer()`.

        with PredictionFilesWriter("prediction", infer_dataset) as prediction_writer:
            for cell in infer_dataset:
                prediction_writer.write(cell.cell_id, image, embedding, features)

    The cells are stored in a temporary directory next to the files, which appear when the block ends. A cell that was
    not written is reported then, and the files are written without it: the platform refuses them, but nothing written
    is lost. If the block fails, nothing is kept. `write()` can be called from several processes.

    `dataset` is the dataset of the cells to infer, or any object with its `cell_ids` and `cell_mask(cell_id)`.
    """

    def __init__(self, directory: str | os.PathLike[str], dataset: CellMasks) -> None:
        self.directory = Path(directory)
        self._dataset = dataset
        self._cell_ids = sorted(dataset.cell_ids)
        self._expected = frozenset(self._cell_ids)

        self.directory.mkdir(parents=True, exist_ok=True)
        self._spool = Path(tempfile.mkdtemp(prefix=f"{IMAGES_FILE_NAME}.spool-", dir=self.directory))

    def __enter__(self) -> "PredictionFilesWriter":
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            if exception_type is None:
                self._pack()
        finally:
            shutil.rmtree(self._spool, ignore_errors=True)

    def write(
        self,
        cell_id: str,
        image: ArrayOrTensor,
        embedding: ArrayOrTensor | Mapping[str, ArrayOrTensor],
        features: "ArrayOrTensor | Mapping[str, float] | pd.Series[float]",
    ) -> None:
        """See `PredictionWriter.write()`."""
        if cell_id not in self._expected:
            raise KeyError(f"cell {cell_id!r} is not one of the cells to infer")

        # everything is checked before the first file is created, so an invalid call leaves nothing behind
        counts = _to_counts(image, self._dataset.cell_mask(cell_id))
        numbers = np.concatenate([_to_embedding(embedding).ravel(), _to_features(features)])

        try:
            with open(self._spool / f"{cell_id}{_IMAGE_SUFFIX}", "xb") as file:
                file.write(_to_tiff_gz(counts))
        except FileExistsError:
            raise ValueError(f"cell {cell_id!r} was already written") from None

        with open(self._spool / f"{cell_id}.bin", "xb") as file:
            file.write(numbers.astype("<f8").tobytes())

    def _pack(self) -> None:
        written = {path.stem for path in self._spool.glob("*.bin")}
        cell_ids = [cell_id for cell_id in self._cell_ids if cell_id in written]
        if missing := sorted(self._expected - written):
            warnings.warn(
                f"{len(missing)} of {len(self._cell_ids)} cells were not written, for example {missing[:3]}: "
                "the files are written without them, and the platform will refuse them",
                stacklevel=3,
            )

        numbers = np.zeros((len(cell_ids), len(EMBEDDING_COLUMNS) + len(FEATURE_NAMES)))
        for row, cell_id in enumerate(cell_ids):
            numbers[row] = np.fromfile(self._spool / f"{cell_id}.bin", dtype="<f8")
        embedding, features = np.split(numbers, [len(EMBEDDING_COLUMNS)], axis=1)
        self._write_table(EMBEDDING_FILE_NAME, cell_ids, embedding.astype(np.float32), EMBEDDING_COLUMNS)
        self._write_table(FEATURES_FILE_NAME, cell_ids, features, FEATURE_NAMES)

        empty = _to_tiff_gz(np.zeros(_IMAGE_SHAPE, np.uint16))
        empty_count = 0
        with tarfile.open(self.directory / IMAGES_FILE_NAME, "w") as tar:
            for cell_id in cell_ids:
                path = self._spool / f"{cell_id}{_IMAGE_SUFFIX}"
                data = path.read_bytes()
                empty_count += data == empty

                info = tarfile.TarInfo(path.name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
                path.unlink()  # so the images never take twice their size

        if empty_count and empty_count == len(cell_ids):
            warnings.warn("every image is 0: were decimal numbers converted to uint16 without multiplying them by 65535?", stacklevel=3)

    def _write_table(self, file_name: str, cell_ids: Sequence[str], values: Float32Array | Float64Array, columns: Sequence[str]) -> None:
        table = pd.DataFrame(values, columns=list(columns))
        table.insert(0, "cell_id", list(cell_ids))
        table.to_parquet(self.directory / file_name, index=False)


class PredictionFiles:
    """Reads the three files of a prediction. The images stay in the TAR until they are asked for."""

    def __init__(self, directory: str | os.PathLike[str] = "prediction") -> None:
        path = Path(directory)
        self.embeddings = pd.read_parquet(path / EMBEDDING_FILE_NAME).set_index("cell_id")
        self.features = pd.read_parquet(path / FEATURES_FILE_NAME).set_index("cell_id")

        self._tar = tarfile.open(path / IMAGES_FILE_NAME)
        self._members = {member.name.removesuffix(_IMAGE_SUFFIX): member for member in self._tar.getmembers()}

    @property
    def cell_ids(self) -> list[str]:
        return list(self._members)

    def read_images(self, cell_ids: Sequence[str]) -> CountArray:
        """[N, 2, 256, 256] counts"""
        return np.stack([self._read_image(cell_id) for cell_id in cell_ids])

    def _read_image(self, cell_id: str) -> CountArray:
        file = self._tar.extractfile(self._members[cell_id])
        assert file is not None, f"not a file: {cell_id}"
        return cast(CountArray, tifffile.imread(io.BytesIO(gzip.decompress(file.read()))))

    def __len__(self) -> int:
        return len(self._members)

    def __repr__(self) -> str:
        return f"PredictionFiles(cells={len(self)})"


def _to_tiff_gz(counts: CountArray) -> bytes:
    buffer = io.BytesIO()
    tifffile.imwrite(buffer, counts)
    return gzip.compress(buffer.getvalue(), compresslevel=6, mtime=0)


def _to_numpy(value: ArrayOrTensor | Sequence[float]) -> npt.NDArray[Any]:
    if hasattr(value, "detach"):  # a tensor, without importing torch
        tensor = cast("torch.Tensor", value).detach()
        if tensor.is_floating_point():
            tensor = tensor.float()  # numpy has no bfloat16

        return cast(npt.NDArray[Any], np.asarray(tensor.cpu()))

    return np.asarray(value)


def _to_counts(image: ArrayOrTensor, cell_mask: BoolArray) -> CountArray:
    """The counts inside the cell, 0 outside. Only the cell is checked: the rest is not scored."""
    array = _to_numpy(image)
    if array.shape != _IMAGE_SHAPE:
        raise ValueError(f"image of shape {array.shape}, expected {_IMAGE_SHAPE}")
    if array.dtype == np.uint16:
        check_counts(array[:, cell_mask])
        return cast(CountArray, array * cell_mask)
    if not np.issubdtype(array.dtype, np.floating):
        raise TypeError(f"image of type {array.dtype}: expected floats (counts / 65535) or uint16 counts")
    if not np.isfinite(array[:, cell_mask]).all():
        raise ValueError("image contains NaN or infinite values inside the cell")

    check_decimals(array[:, cell_mask])
    return np.round(np.clip(np.where(cell_mask, array, 0), 0, 1) * MAXIMUM_COUNT).astype(np.uint16)


def _to_embedding(embedding: ArrayOrTensor | Mapping[str, ArrayOrTensor]) -> Float64Array:
    if isinstance(embedding, Mapping):
        if set(embedding) != set(TARGET_CHANNEL_NAMES):
            raise ValueError(f"embedding keys {sorted(embedding)}, expected {list(TARGET_CHANNEL_NAMES)}")

        array = np.stack([_to_numpy(embedding[name]) for name in TARGET_CHANNEL_NAMES]).astype(np.float64)
    else:
        array = _to_numpy(embedding).astype(np.float64)

    if array.shape != _EMBEDDING_SHAPE:
        raise ValueError(f"embedding of shape {array.shape}, expected {_EMBEDDING_SHAPE}")
    if not np.isfinite(array).all():
        raise ValueError("embedding contains NaN or infinite values")

    return array


def _to_features(features: "ArrayOrTensor | Mapping[str, float] | pd.Series[float]") -> Float64Array:
    if isinstance(features, pd.Series):
        features = {str(name): value for name, value in features.items()}
    if isinstance(features, Mapping):
        if set(features) != set(FEATURE_NAMES):
            missing, unexpected = set(FEATURE_NAMES) - set(features), set(features) - set(FEATURE_NAMES)
            raise ValueError(f"features: missing {sorted(missing)}, unexpected {sorted(unexpected)}")

        array = np.array([features[name] for name in FEATURE_NAMES], np.float64)
    else:
        array = _to_numpy(features).astype(np.float64)

    if array.shape != (len(FEATURE_NAMES),):
        raise ValueError(f"features of shape {array.shape}, expected {(len(FEATURE_NAMES),)}")
    if np.isinf(array).any():
        raise ValueError("features contain infinite values")

    return array
