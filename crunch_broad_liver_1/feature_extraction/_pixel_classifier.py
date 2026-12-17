import math
from collections.abc import Callable
from pathlib import Path

import fastfilters
import h5py
import numpy as np
import vigra

from crunch_broad_liver_1._interface import BoolArray, Float32Array

_FORESTS = "PixelClassification/ClassifierForests"
_WINDOW_SIZE = 3.5  # the filters are cut at that many standard deviations
_EXTRA_BLUR = 0.58  # the smoothing that came with the larger training pixels, in pixels of our images


class PixelClassifier:
    """Finds the pixels of an organelle: 37 image filters (smoothing, edges, blobs, at several sizes), then random
    forests that turn them into a probability per pixel.

    It reads a classifier trained with ilastik (an `.ilp` file) and computes the same filters, without ilastik.
    `factor`: how many times finer the images are than those it was trained on. Every filter is enlarged by it.
    """

    def __init__(self, path: Path, factor: int = 1) -> None:
        with h5py.File(path, "r") as file:
            names = [name.decode() for name in file["FeatureSelections/FeatureIds"][()]]
            scales = [float(scale) for scale in file["FeatureSelections/Scales"][()]]
            selected = file["FeatureSelections/SelectionMatrix"][()]
            forest_names = sorted(name for name in file[_FORESTS] if name.startswith("Forest"))

        self._filters = [
            (name, scale)
            for i, name in enumerate(names)
            for j, scale in enumerate(scales)
            if selected[i, j]
        ]
        self._forests = [vigra.learning.RandomForest(str(path), f"{_FORESTS}/{name}") for name in forest_names]
        self._factor = factor
        self.halo = _halo(max(scale for _, scale in self._filters), factor)

    def probability(self, image: Float32Array, mask: BoolArray) -> Float32Array:
        """[H, W] -> [H, W]: the probability that each pixel of the mask belongs to the organelle, 0 outside the mask."""
        halo = self.halo
        padded = np.ascontiguousarray(np.pad(image.astype(np.float32), halo, mode="reflect"))
        pixels = np.stack([filtered[halo:-halo, halo:-halo][mask] for filtered in self._filter(padded)], axis=-1)

        tree_counts = [forest.treeCount() for forest in self._forests]
        votes = [count * forest.predictProbabilities(pixels) for forest, count in zip(self._forests, tree_counts)]
        probabilities = np.sum(votes, axis=0) / sum(tree_counts)

        output = np.zeros(mask.shape, np.float32)
        output[mask] = np.rint(probabilities[:, 0] * 255) / 255
        return output

    def _filter(self, image: Float32Array) -> list[Float32Array]:
        """[H, W] -> one [H, W] per filter"""
        outputs: list[Float32Array] = []
        smoothed: dict[float, Float32Array] = {}

        for name, scale in self._filters:
            if self._factor == 1:
                # as ilastik: smooth first, then apply a small filter
                if scale not in smoothed:
                    sigma = math.sqrt(scale * scale - 1) if scale > 1 else scale
                    smoothed[scale] = fastfilters.gaussianSmoothing(image, sigma, window_size=_WINDOW_SIZE)

                outputs += self._apply(name, smoothed[scale], _small_sigma(scale), window_size=2.0)
            else:
                outputs += self._apply(name, image, _enlarged_sigma(scale, self._factor), window_size=_WINDOW_SIZE)

        return outputs

    def _apply(
        self,
        name: str,
        image: Float32Array,
        sigma: Callable[[float], float],
        window_size: float,
    ) -> list[Float32Array]:
        """One filter. `sigma(ratio)`: its size times `ratio`. Derivatives are brought back to the training pixels."""
        f = self._factor

        if name == "GaussianSmoothing":
            return [fastfilters.gaussianSmoothing(image, sigma(1), window_size=window_size)]
        if name == "LaplacianOfGaussian":
            return [fastfilters.laplacianOfGaussian(image, sigma(1), window_size=window_size) * f * f]
        if name == "GaussianGradientMagnitude":
            return [fastfilters.gaussianGradientMagnitude(image, sigma(1), window_size=window_size) * f]
        if name == "DifferenceOfGaussians":
            return [
                fastfilters.gaussianSmoothing(image, sigma(1), window_size=window_size)
                - fastfilters.gaussianSmoothing(image, sigma(0.66), window_size=window_size)
            ]
        if name == "StructureTensorEigenvalues":
            values = fastfilters.structureTensorEigenvalues(image, sigma(1), sigma(0.5), window_size=window_size) * f * f
            return [values[..., 0], values[..., 1]]
        if name == "HessianOfGaussianEigenvalues":
            values = fastfilters.hessianOfGaussianEigenvalues(image, sigma(1), window_size=window_size) * f * f
            return [values[..., 0], values[..., 1]]

        raise ValueError(f"unknown filter: {name}")


def _halo(largest_scale: float, factor: int) -> int:
    """How far from a pixel the filters look."""
    if factor == 1:
        return math.ceil(_WINDOW_SIZE * math.sqrt(max(largest_scale ** 2 - 1, 0.09)) + 6) + 4

    return math.ceil(_WINDOW_SIZE * factor * largest_scale + 8) + 4


def _small_sigma(scale: float) -> Callable[[float], float]:
    return lambda ratio: min(scale, 1.0) * ratio


def _enlarged_sigma(scale: float, factor: int) -> Callable[[float], float]:
    return lambda ratio: math.sqrt((factor * (scale * ratio)) ** 2 + _EXTRA_BLUR ** 2)
