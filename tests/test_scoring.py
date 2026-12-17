from pathlib import Path

import numpy as np
import pytest

from crunch_broad_liver_1 import (
    FEATURE_NAMES,
    FEATURE_NAMES_PER_CHANNEL,
    TARGET_CHANNEL_NAMES,
    ZERO_IF_MISSING,
    Cell,
    CellDataset,
    TrainingCell,
)
from crunch_broad_liver_1.embedding import DinoEmbedder
from crunch_broad_liver_1._interface import CountArray
from crunch_broad_liver_1.scoring import (
    LocalScorer,
    PixelReference,
    Scores,
    Standardizer,
    cosine_per_cell,
    pixel_scores_per_cell,
)

REFERENCE = PixelReference(median=1000 / 65535, mean=1200 / 65535)


@pytest.fixture
def scorer(train_dataset: CellDataset[TrainingCell]) -> LocalScorer:
    return LocalScorer(train_dataset, train_dataset.cell_ids[::2])


def test_an_exact_prediction_scores_1(train_dataset: CellDataset[TrainingCell], scorer: LocalScorer) -> None:
    def read_images(rows: slice) -> CountArray:
        targets = np.stack([train_dataset[cell_id].target for cell_id in scorer.cell_ids[rows]])
        return np.round(targets * 65535).astype(np.uint16)

    scores = scorer.score(
        read_images,
        np.stack([train_dataset.embeddings[name][::2] for name in TARGET_CHANNEL_NAMES], axis=1),
        train_dataset.features.to_numpy(np.float64)[::2],
    )
    np.testing.assert_allclose(scores.to_series().to_numpy(), 1, atol=1e-6)


def test_the_average_cell_can_be_scored(scorer: LocalScorer, dino_directory_path: Path) -> None:
    scores = scorer.score_condition_means(DinoEmbedder(dino_directory_path))
    assert -1 <= scores.pixel_score < 1 and -1 <= scores.embedding_score < 1


def test_only_training_cells_can_be_scored(train_dataset: CellDataset[TrainingCell], infer_dataset: CellDataset[Cell]) -> None:
    for cell_ids in ([], infer_dataset.cell_ids):
        with pytest.raises(ValueError, match="only training cells"):
            LocalScorer(train_dataset, cell_ids)


def test_pixel_scores_against_a_direct_computation() -> None:
    rng = np.random.default_rng(3)
    predicted, real = rng.integers(500, 2500, (2, 1, 20, 20), np.uint16)
    mask = rng.random((1, 20, 20)) > 0.4
    p, t = predicted[mask] / 65535, real[mask] / 65535

    cosine = p @ t / np.linalg.norm(p) / np.linalg.norm(t)
    constant_cosine = t.sum() / np.sqrt(len(t)) / np.linalg.norm(t)
    expected = (
        1 - np.abs(p - t).mean() / np.abs(t - REFERENCE.median).mean(),
        1 - np.sqrt(((p - t) ** 2).mean()) / np.sqrt(((t - REFERENCE.mean) ** 2).mean()),
        (cosine - constant_cosine) / (1 - constant_cosine),
    )

    scores = pixel_scores_per_cell(predicted, real, mask, REFERENCE)
    np.testing.assert_allclose([values[0] for values in scores], np.clip(expected, -1, 1), rtol=1e-9)


def test_pixel_scores_of_trivial_and_flat_cells() -> None:
    mask = np.ones((1, 10, 10), np.bool_)
    real = np.random.default_rng(4).integers(500, 2500, (1, 10, 10), np.uint16)

    constant = pixel_scores_per_cell(np.full_like(real, 1000), real, mask, REFERENCE)
    np.testing.assert_allclose([constant.mae_score[0], constant.cosine_score[0]], 0, atol=1e-9)

    flat = pixel_scores_per_cell(real, np.full_like(real, 700), mask, REFERENCE)
    assert np.isnan(flat.cosine_score[0])


def test_the_cosine_is_taken_around_the_center() -> None:
    predicted, real = np.array([[2.0, 1.0]]), np.array([[1.0, 2.0]])
    np.testing.assert_allclose(cosine_per_cell(predicted, real), 0.8)
    np.testing.assert_allclose(cosine_per_cell(predicted, real, center=np.array([1.0, 1.0])), 0)


def test_the_features_are_standardized() -> None:
    rng = np.random.default_rng(5)
    features = np.stack([rng.normal(size=500), rng.lognormal(sigma=2, size=500)], axis=1)
    standardize = Standardizer(features, ["Mito_CV_cyto", "Thr_LD_Count"])

    z = standardize(features)
    np.testing.assert_allclose(np.median(z, axis=0), 0, atol=1e-9)
    assert abs(((z[:, 1] - z[:, 1].mean()) ** 3).mean() / z[:, 1].std() ** 3) < 0.5  # no longer skewed

    missing = standardize(np.array([[np.nan, np.nan], [0.0, 0.0], [1e9, 1e30]]))
    assert missing[0, 0] == 0  # the median
    assert missing[0, 1] == missing[1, 1]  # no droplet
    assert missing[2, 0] == 8


def test_the_two_scores_are_means() -> None:
    scores = Scores(mae_score=0.1, rmse_score=0.2, cosine_score=0.6, dino_centred=0.5, feature_cosine=0.1)
    assert scores.pixel_score == pytest.approx(0.3) and scores.embedding_score == pytest.approx(0.3)
    assert len(FEATURE_NAMES) == 23


def test_the_features_that_count_as_0_when_missing() -> None:
    # the rule of the scorer: any name that starts so
    prefixes = ("Thr_LD_", "LD_Area", "Unmix_LD_", "NucLipid")
    assert ZERO_IF_MISSING == {name for name in FEATURE_NAMES if name.startswith(prefixes)}


def test_a_real_cell_without_any_feature_is_left_out(train_dataset: CellDataset[TrainingCell], scorer: LocalScorer) -> None:
    def read_images(rows: slice) -> CountArray:
        return np.full((len(scorer.cell_ids[rows]), 2, 256, 256), 1000, np.uint16)

    embeddings = np.stack([train_dataset.embeddings[name][::2] for name in TARGET_CHANNEL_NAMES], axis=1)
    features = train_dataset.features.to_numpy(np.float64)[::2]
    complete = scorer.score(read_images, embeddings, features)
    scorer._features = scorer._features.copy()
    scorer._features[0, len(FEATURE_NAMES_PER_CHANNEL["BODIPY"]):] = np.nan

    assert complete.feature_cosine == pytest.approx(1)
    assert scorer.score(read_images, embeddings, features).feature_cosine == pytest.approx(1)
