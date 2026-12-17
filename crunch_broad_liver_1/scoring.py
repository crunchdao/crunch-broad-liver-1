"""The scores of the two leaderboards, computed on training cells kept aside by a local test.

The scorer's fixed references (the typical pixel values, the mean embeddings, the feature standardization) are estimated
on the other training cells, so the local scores are close to the leaderboard's, not identical.
"""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import NamedTuple, TypeAlias

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from crunch_broad_liver_1._constants import (
    CONDITION_NAMES,
    CROP_SIZE,
    FEATURE_NAMES,
    FEATURE_NAMES_PER_CHANNEL,
    MAXIMUM_COUNT,
    TARGET_CHANNEL_NAMES,
    ZERO_IF_MISSING,
    TargetChannelName,
)
from crunch_broad_liver_1.embedding import DinoEmbedder
from crunch_broad_liver_1._interface import (
    BoolArray,
    CellDataset,
    CountArray,
    Float32Array,
    Float64Array,
    FloatArray,
    IntArray,
    TrainingCell,
)
from crunch_broad_liver_1._prediction import PredictionFiles

_CHUNK_SIZE = 128  # cells read and scored at a time

ReadImages: TypeAlias = Callable[[slice], CountArray]


@dataclass(frozen=True)
class Scores:
    """From -1 to 1, higher is better. The first three make the pixel score, the last two the embedding score."""

    mae_score: float
    rmse_score: float
    cosine_score: float
    dino_centred: float
    feature_cosine: float

    @property
    def pixel_score(self) -> float:
        return float(np.mean([self.mae_score, self.rmse_score, self.cosine_score]))

    @property
    def embedding_score(self) -> float:
        return float(np.mean([self.dino_centred, self.feature_cosine]))

    def to_series(self) -> "pd.Series[float]":
        return pd.Series({
            "mae_score": self.mae_score,
            "rmse_score": self.rmse_score,
            "cosine_score": self.cosine_score,
            "PIXEL": self.pixel_score,
            "dino_centred": self.dino_centred,
            "feature_cosine": self.feature_cosine,
            "EMBEDDING": self.embedding_score,
        })


class PixelScores(NamedTuple):
    """[N] each"""

    mae_score: Float64Array
    rmse_score: Float64Array
    cosine_score: Float64Array


class PixelReference(NamedTuple):
    """The typical intensities of a channel inside the cells, in counts / 65535."""

    median: float
    mean: float


def pixel_scores_per_cell(predicted: CountArray, real: CountArray, masks: BoolArray, reference: PixelReference) -> PixelScores:
    """The three pixel scores of one channel, [N, 256, 256], over the pixels of each mask.

    Each is 1 for an exact prediction, 0 for a trivial one (a constant), and down to -1 for a worse one. The cosine score
    is NaN when the real cell is flat: any constant is then exact.
    """
    m = masks.astype(np.float64)
    pixel_counts = m.sum((1, 2))
    p, t = predicted.astype(np.float64) / MAXIMUM_COUNT * m, real.astype(np.float64) / MAXIMUM_COUNT * m

    def mean(x: Float64Array) -> Float64Array:
        return (x * m).sum((1, 2)) / pixel_counts

    def norm(x: Float64Array) -> Float64Array:
        return np.sqrt((x ** 2).sum((1, 2)))

    with np.errstate(divide="ignore", invalid="ignore"):
        mae, rmse = mean(np.abs(p - t)), np.sqrt(mean((p - t) ** 2))
        cosine = (p * t).sum((1, 2)) / np.maximum(norm(p) * norm(t), 1e-12)
        constant_cosine = t.sum((1, 2)) / np.maximum(np.sqrt(pixel_counts) * norm(t), 1e-12)
        flat = np.where(masks, real, 0).max((1, 2)) == np.where(masks, real, MAXIMUM_COUNT).min((1, 2))

        return PixelScores(
            mae_score=np.clip(1 - mae / mean(np.abs(t - reference.median * m)), -1, 1),
            rmse_score=np.clip(1 - rmse / np.sqrt(mean((t - reference.mean * m) ** 2)), -1, 1),
            cosine_score=np.where(flat, np.nan, np.clip((cosine - constant_cosine) / (1 - constant_cosine), -1, 1)),
        )


def cosine_per_cell(
    predicted: FloatArray,
    real: FloatArray,
    center: FloatArray | None = None,
) -> FloatArray:
    """[N, D] and [N, D] -> [N], after subtracting `center` if it is given"""
    if center is not None:
        predicted, real = predicted - center, real - center

    norms = np.linalg.norm(predicted, axis=1) * np.linalg.norm(real, axis=1)
    return (predicted * real).sum(axis=1) / np.maximum(norms, 1e-12)


class Standardizer:
    """The scorer's feature transform, fitted on reference cells: a skewed feature is taken as log(x + offset), then
    every feature becomes a robust z-score (median, 1.4826 x MAD) clipped to [-8, 8]. A missing value counts as 0
    for the features of `ZERO_IF_MISSING`, as the median for the others. So does a value too negative for the logarithm."""

    def __init__(self, features: Float64Array, names: Sequence[str]) -> None:
        self._is_zero_if_missing = np.array([name in ZERO_IF_MISSING for name in names])

        filled = self._fill(features)
        self._offsets = [_log_offset(column[np.isfinite(column)]) for column in filled.T]

        logged = self._log(filled)
        self._median = np.nanmedian(logged, axis=0)
        mad = np.nanmedian(np.abs(logged - self._median), axis=0) * 1.4826
        upper, lower = np.nanquantile(logged, [0.75, 0.25], axis=0)
        iqr = (upper - lower) / 1.349
        scale = np.where(mad > 0, mad, np.where(iqr > 0, iqr, np.nanstd(logged, axis=0)))
        self._scale = np.where(scale > 0, scale, 1.0)

    def __call__(self, features: Float64Array) -> Float64Array:
        z = (self._log(self._fill(np.asarray(features, np.float64))) - self._median) / self._scale
        return np.nan_to_num(np.clip(z, -8, 8), nan=0.0)

    def _fill(self, features: Float64Array) -> Float64Array:
        filled = np.where(np.isfinite(features), features, np.nan)
        filled[:, self._is_zero_if_missing] = np.nan_to_num(filled[:, self._is_zero_if_missing], nan=0.0)
        return filled

    def _log(self, features: Float64Array) -> Float64Array:
        with np.errstate(invalid="ignore"):
            return np.stack([
                column if offset is None else np.log(column + offset)
                for column, offset in zip(features.T, self._offsets)
            ], axis=1)


def _log_offset(values: Float64Array) -> float | None:
    """The offset of the logarithm of a skewed feature, None for the others."""
    if len(values) <= 2 or values.min() < 0 or values.std() <= 0:
        return None

    skewness = ((values - values.mean()) ** 3).mean() / values.std() ** 3
    return max(float(np.quantile(values[values > 0], 0.01)), 1e-6) if skewness > 1 else None


class LocalScorer:
    """Scores predictions of training cells, `cell_ids`, that the model did not see.

        prediction = PredictionFiles("prediction")
        scorer = LocalScorer(train_dataset, prediction.cell_ids)
        scorer.score_files(prediction).to_series()

    The images are read a few cells at a time, so the memory stays around 1 GB whatever the number of cells.
    """

    def __init__(
        self,
        train_dataset: CellDataset[TrainingCell],
        cell_ids: Sequence[str],
        reference_cell_count: int = 2000,
        seed: int = 42,
    ) -> None:
        self._dataset = train_dataset
        is_scored = train_dataset.metadata["cell_id"].isin(list(cell_ids)).to_numpy(np.bool_)
        if not len(cell_ids) or is_scored.sum() != len(cell_ids):
            raise ValueError("only training cells can be scored: set LOCAL_TEST_PERCENT above 0 and run the local test again")

        self._positions = np.flatnonzero(is_scored)
        self._other_positions = np.flatnonzero(~is_scored)
        all_cell_ids = train_dataset.cell_ids
        self.cell_ids: list[str] = [all_cell_ids[position] for position in self._positions]

        rng = np.random.default_rng(seed)
        reference_cell_count = min(reference_cell_count, len(self._other_positions))
        self._reference_positions = rng.choice(self._other_positions, reference_cell_count, replace=False)
        self._pixel_references = self._compute_pixel_references()
        self._mean_embeddings = {
            name: train_dataset.embeddings[name][~is_scored].mean(axis=0)
            for name in TARGET_CHANNEL_NAMES
        }

        features = train_dataset.features.to_numpy(np.float64)
        self._features = features[self._positions]
        self._standardizers = {
            name: Standardizer(features[self._reference_positions][:, _feature_indices(name)], FEATURE_NAMES_PER_CHANNEL[name])
            for name in TARGET_CHANNEL_NAMES
        }

    def score_files(self, files: PredictionFiles) -> Scores:
        """The scores of the files written by a local test."""
        return self.score(
            lambda rows: files.read_images(self.cell_ids[rows]),
            files.embeddings.loc[self.cell_ids].to_numpy(np.float32).reshape(len(self.cell_ids), len(TARGET_CHANNEL_NAMES), -1),
            files.features.loc[self.cell_ids, list(FEATURE_NAMES)].to_numpy(np.float64),
        )

    def score_condition_means(self, embedder: DinoEmbedder) -> Scores:
        """The scores of the simplest prediction, the average training cell of each condition: its mean crop, the
        embeddings of that crop, and the median features."""
        condition_images = self._compute_condition_images()
        conditions = self._dataset.metadata["condition"].to_numpy(np.int64)
        scored_conditions = conditions[self._positions]

        embeddings = np.concatenate([
            embedder.embed_targets(
                condition_images[scored_conditions[rows]],
                np.stack([self._dataset.cell_mask(cell_id) for cell_id in self.cell_ids[rows]]),
            )
            for rows in self._chunks("mean embeddings")
        ])

        others = self._dataset.features.iloc[self._other_positions]
        medians = others.groupby(pd.Series(conditions[self._other_positions], index=others.index)).median()

        return self.score(
            lambda rows: condition_images[scored_conditions[rows]],
            embeddings,
            medians.reindex(scored_conditions).to_numpy(np.float64),
        )

    def score(self, read_images: ReadImages, embeddings: Float32Array, features: Float64Array) -> Scores:
        """Scores any prediction of `self.cell_ids`, in that order.

        `read_images(rows)`: the [n, 2, 256, 256] predicted counts of a slice of the cells; `embeddings`: [N, 2, 384];
        `features`: [N, 23].
        """
        chunks: dict[TargetChannelName, list[PixelScores]] = {name: [] for name in TARGET_CHANNEL_NAMES}
        for rows in self._chunks("pixels"):
            real, masks = self._read_real(self.cell_ids[rows])
            predicted = read_images(rows)
            for index, name in enumerate(TARGET_CHANNEL_NAMES):
                chunks[name].append(pixel_scores_per_cell(predicted[:, index], real[:, index], masks, self._pixel_references[name]))

        per_channel = np.array([
            self._score_channel(name, chunks[name], embeddings[:, index], features)
            for index, name in enumerate(TARGET_CHANNEL_NAMES)
        ])
        return Scores(*per_channel.mean(axis=0).tolist())

    def _score_channel(
        self,
        name: TargetChannelName,
        pixel_scores: Sequence[PixelScores],
        embeddings: Float32Array,
        features: Float64Array,
    ) -> list[float]:
        """The mean over the cells of the five scores of `Scores`, in the same order."""
        indices, standardize = _feature_indices(name), self._standardizers[name]
        real_features = standardize(self._features[:, indices])
        feature_scores = cosine_per_cell(standardize(features[:, indices]), real_features)
        feature_scores[~real_features.any(axis=1)] = np.nan  # none could be measured on the real cell: left out, as the platform does

        per_cell = [
            *(np.concatenate(parts) for parts in zip(*pixel_scores)),
            cosine_per_cell(embeddings, self._dataset.embeddings[name][self._positions], self._mean_embeddings[name]),
            feature_scores,
        ]
        return [float(np.nanmean(values)) for values in per_cell]

    def _read_real(self, cell_ids: Sequence[str]) -> tuple[CountArray, BoolArray]:
        """The real counts, [N, 2, 256, 256], and the scored pixels: inside the cell, where the target is released."""
        cells = [self._dataset[cell_id] for cell_id in cell_ids]
        return (
            np.stack([np.round(cell.target * MAXIMUM_COUNT).astype(np.uint16) for cell in cells]),
            np.stack([cell.cell_mask & cell.visible for cell in cells]),
        )

    def _compute_pixel_references(self) -> dict[TargetChannelName, PixelReference]:
        values: list[Float32Array] = []
        for position in tqdm(self._reference_positions, desc="references", leave=False):
            cell = self._dataset[int(position)]
            values.append(cell.target[:, cell.cell_mask & cell.visible])

        pixels = np.concatenate(values, axis=1)
        references: dict[TargetChannelName, PixelReference] = {}
        for index, name in enumerate(TARGET_CHANNEL_NAMES):
            channel: Float32Array = pixels[index]
            # millions of values: a float32 sum would lose digits
            references[name] = PixelReference(float(np.median(channel)), float(np.mean(channel, dtype=np.float64)))

        return references

    def _compute_condition_images(self) -> CountArray:
        """[6, 2, 256, 256] counts: the mean crop of each condition, over the visible pixels."""
        total = np.zeros((len(CONDITION_NAMES), len(TARGET_CHANNEL_NAMES), CROP_SIZE, CROP_SIZE))
        count = np.zeros((len(CONDITION_NAMES), 1, CROP_SIZE, CROP_SIZE))
        for position in tqdm(self._reference_positions, desc="mean", leave=False):
            cell = self._dataset[int(position)]
            total[cell.condition] += cell.target * cell.visible
            count[cell.condition] += cell.visible

        return np.round(total / np.maximum(count, 1) * MAXIMUM_COUNT).astype(np.uint16)

    def _chunks(self, description: str) -> Iterator[slice]:
        for start in tqdm(range(0, len(self.cell_ids), _CHUNK_SIZE), desc=description, leave=False):
            yield slice(start, start + _CHUNK_SIZE)


def _feature_indices(name: TargetChannelName) -> IntArray:
    return np.array([FEATURE_NAMES.index(feature) for feature in FEATURE_NAMES_PER_CHANNEL[name]])
