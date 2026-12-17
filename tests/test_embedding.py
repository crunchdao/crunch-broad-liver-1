from pathlib import Path
from typing import Any

import numpy as np
import pytest

from crunch_broad_liver_1 import CROP_SIZE, EMBEDDING_SIZE
from crunch_broad_liver_1.embedding import DinoEmbedder

RNG = np.random.default_rng(2)
IMAGES = RNG.integers(0, 4000, (3, 2, CROP_SIZE, CROP_SIZE), np.uint16)
MASKS = np.zeros((3, CROP_SIZE, CROP_SIZE), np.bool_)
MASKS[:, 60:200, 60:200] = True


def test_one_embedding_per_crop(dino_directory_path: Path) -> None:
    embedder = DinoEmbedder(dino_directory_path)
    embeddings = embedder.embed_targets(IMAGES, MASKS)

    assert embeddings.shape == (3, 2, EMBEDDING_SIZE) and embeddings.dtype == np.float32
    np.testing.assert_allclose(embeddings[:, 1], embedder.embed(IMAGES[:, 1], MASKS, "MitoTracker", batch_size=2), atol=1e-4)
    assert not np.allclose(embeddings[0], embeddings[1], atol=1e-4)


def test_only_the_cell_counts(dino_directory_path: Path) -> None:
    embedder = DinoEmbedder(dino_directory_path)
    np.testing.assert_array_equal(
        embedder.embed(IMAGES[:, 0], MASKS, "BODIPY"),
        embedder.embed(IMAGES[:, 0] * MASKS, MASKS, "BODIPY"),
    )


def test_decimal_images_are_refused(dino_directory_path: Path) -> None:
    decimals: Any = IMAGES / 65535
    with pytest.raises(TypeError, match="expected raw counts"):
        DinoEmbedder(dino_directory_path).embed_targets(decimals, MASKS)
