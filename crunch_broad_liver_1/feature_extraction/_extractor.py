import os
from pathlib import Path
from typing import cast

import numpy as np
from scipy import ndimage
from skimage import measure, morphology
from skimage.filters import gaussian

from crunch_broad_liver_1._units import check_counts
from crunch_broad_liver_1._constants import FEATURE_NAMES, MAXIMUM_COUNT
from crunch_broad_liver_1.feature_extraction._granularity import granularity
from crunch_broad_liver_1.feature_extraction._pixel_classifier import PixelClassifier
from crunch_broad_liver_1.feature_extraction._shapes import (
    bright_spot_areas,
    label_droplets,
    object_areas,
    without_small_objects,
)
from crunch_broad_liver_1._interface import BoolArray, CountArray, Float32Array, Float64Array, IntArray

_PIXEL_SIZE = 0.29668813  # µm per pixel
_PIXEL_AREA = _PIXEL_SIZE ** 2  # µm²
_BRIGHT_LIPID = 493.0  # counts: a smoothed BODIPY pixel above it is lipid


class FeatureExtractor:
    """Measures the 23 handcrafted features of a cell on its BODIPY and MitoTracker crops, as they were measured on the
    real crops. Only the pixels inside the cell are used. One cell takes about a quarter of a second.

    `feature_models_directory_path` is the `feature-models` directory of the data, given to `infer()`.
    """

    def __init__(self, feature_models_directory_path: str | os.PathLike[str]) -> None:
        directory = Path(feature_models_directory_path)
        self._droplet_classifier = PixelClassifier(directory / "lipid-droplets.ilp", factor=2)
        self._mitochondria_classifier = PixelClassifier(directory / "mitochondria.ilp")

    def measure(self, image: CountArray, cell_mask: BoolArray, nucleus_mask: BoolArray) -> Float64Array:
        """image: [2, 256, 256] raw counts (uint16; BODIPY, MitoTracker), masks: [256, 256] -> [23], in the order of
        `FEATURE_NAMES`; NaN for a feature that cannot be measured."""
        bodipy, mitotracker = _fill_outside(image, cell_mask)
        nucleus = nucleus_mask & cell_mask

        features = self._measure_lipid(bodipy, cell_mask, nucleus) | self._measure_mitochondria(mitotracker, cell_mask, nucleus)
        return np.array([features.get(name, np.nan) for name in FEATURE_NAMES], np.float64)

    def find_organelles(
        self,
        image: CountArray,
        cell_mask: BoolArray,
        nucleus_mask: BoolArray,
    ) -> tuple[IntArray, BoolArray]:
        """The lipid droplets ([256, 256], 0 outside, then a number per droplet) and the pixels of the mitochondria."""
        bodipy, mitotracker = _fill_outside(image, cell_mask)
        return (
            self._find_droplets(bodipy, cell_mask),
            self._find_mitochondria(mitotracker, cell_mask, cell_mask & ~nucleus_mask),
        )

    def _find_droplets(self, bodipy: Float32Array, cell: BoolArray) -> IntArray:
        scaled = (bodipy + 99.0) / 1.08 * 4.252323 + 87.1183  # to the intensities the classifier was trained on
        return label_droplets(_classify(self._droplet_classifier, scaled, cell), cell)

    def _find_mitochondria(self, mitotracker: Float32Array, cell: BoolArray, cytoplasm: BoolArray) -> BoolArray:
        brightness = max(np.median(mitotracker[cytoplasm]), 1) / 1940.0  # of this cell, against a typical one
        scaled = mitotracker / brightness * 0.450898 + 638.5981
        mask = without_small_objects((_classify(self._mitochondria_classifier, scaled, cell) > 0.5) & cell, 16)
        return ~without_small_objects(~mask, 13)  # without the holes of 12 pixels or fewer

    def _measure_lipid(self, bodipy: Float32Array, cell: BoolArray, nucleus: BoolArray) -> dict[str, float]:
        features: dict[str, float] = {}
        cytoplasm = cell & ~nucleus

        smooth = gaussian(bodipy, 2, preserve_range=True)
        if nucleus.sum() >= 100:
            features["NucLipid_AreaFrac"] = float((smooth[nucleus] > _BRIGHT_LIPID).mean())
        if not cytoplasm.any():
            return features

        features["Unmix_BODIPY_Cyto_Mean"] = float(bodipy[cytoplasm].mean())

        # a first count of the droplets: the bright pixels
        bright = (smooth > _BRIGHT_LIPID) & cell
        areas = bright_spot_areas(bright)
        features["Thr_BODIPY_BrightAreaFrac_Cyto"] = float((bright & cytoplasm).sum() / cytoplasm.sum())
        features["Thr_LD_Count"] = len(areas)
        if len(areas):
            features["Thr_LD_MeanArea_um2"] = float(areas.mean() * _PIXEL_AREA)

        # a second one: the droplets found by the classifier
        droplets = self._find_droplets(bodipy, cell)
        areas = object_areas(droplets)
        features["LD_CountPer100um2Cyto"] = float(len(areas) / (cytoplasm.sum() * _PIXEL_AREA) * 100)
        features["Unmix_LD_AreaFractionCyto"] = float(((droplets > 0) & cytoplasm).sum() / cytoplasm.sum())
        if len(areas):
            features["LD_Area_um2_p90"] = float(np.percentile(areas * _PIXEL_AREA, 90))
            features["Unmix_LD_LargeAreaFraction"] = float(areas[areas >= 48].sum() / areas.sum())

        return features

    def _measure_mitochondria(self, mitotracker: Float32Array, cell: BoolArray, nucleus: BoolArray) -> dict[str, float]:
        features: dict[str, float] = {}
        cytoplasm = cell & ~nucleus
        if cytoplasm.sum() < 5:
            return features

        # the brightness, its spread and its texture in the cytoplasm
        intensity = mitotracker / MAXIMUM_COUNT
        mean = intensity[cytoplasm].mean()
        features["Cytoplasm_MitoTracker_Intensity_MeanIntensity"] = float(mean)
        if mean > 0:
            features["Mito_CV_cyto"] = float(intensity[cytoplasm].std() / mean)

        ys, xs = np.nonzero(cell)
        box = slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1)
        for scale, value in enumerate(granularity(intensity[box].astype(np.float64), cytoplasm[box]), start=1):
            features[f"Cytoplasm_MitoTracker_Granularity_{scale}"] = value

        # how far the center of the signal is from the center of the cell
        weights = intensity[cell]
        if weights.sum() > 0:
            features["Cell_MitoTracker_Intensity_MassDisplacement"] = float(np.hypot(
                (ys * weights).sum() / weights.sum() - ys.mean(),
                (xs * weights).sum() / weights.sum() - xs.mean(),
            ))

        # the shape of the mitochondria: their fragments, and their skeleton (lines one pixel wide)
        mitochondria = self._find_mitochondria(mitotracker, cell, cytoplasm)
        features["v2_Mito_AreaFractionCyto"] = float((mitochondria & cytoplasm).sum() / cytoplasm.sum())
        if not mitochondria.any():
            return features

        fragments = measure.regionprops(measure.label(mitochondria, connectivity=2))
        areas = np.array([fragment.area for fragment in fragments]) * _PIXEL_AREA
        features["v2_Mito_FragmentCountPer100um2Cyto"] = float(len(fragments) / (cytoplasm.sum() * _PIXEL_AREA) * 100)
        features["v2_Mito_FragmentArea_um2_mean"] = float(areas.mean())
        features["v2_Mito_LargestFragmentShare"] = float(areas.max() / areas.sum())

        skeleton = morphology.skeletonize(mitochondria)
        neighbors = ndimage.convolve(skeleton.astype(int), np.ones((3, 3), int), mode="constant") - 1
        features["v2_Mito_SkeletonLengthPerFragment_um"] = float(skeleton.sum() * _PIXEL_SIZE / len(fragments))
        features["v2_Mito_BranchPerFragment"] = float((skeleton & (neighbors >= 3)).sum() / len(fragments))

        elongations = [
            fragment.axis_major_length / max(fragment.axis_minor_length, 1e-6)
            for fragment in fragments
            if fragment.area >= 24
        ]
        if elongations:
            features["v2_Mito_Elongation_mean"] = float(np.mean(elongations))

        return features


def _fill_outside(image: CountArray, cell: BoolArray) -> Float32Array:
    """Gives every pixel outside the cell the value of the nearest pixel inside, so the filters see no edge there."""
    check_counts(image)
    nearest = cast(IntArray, ndimage.distance_transform_edt(~cell, return_distances=False, return_indices=True))
    rows, columns = nearest
    return image.astype(np.float32)[:, rows, columns]


def _classify(classifier: PixelClassifier, image: Float32Array, cell: BoolArray) -> Float32Array:
    """The probability of each pixel of the cell, 0 elsewhere. The filters only need the surroundings of the cell."""
    ys, xs = np.nonzero(cell)
    box = (
        slice(max(ys.min() - classifier.halo, 0), ys.max() + 1 + classifier.halo),
        slice(max(xs.min() - classifier.halo, 0), xs.max() + 1 + classifier.halo),
    )
    output = np.zeros(image.shape, np.float32)
    output[box] = classifier.probability(np.clip(image[box], 0, MAXIMUM_COUNT), cell[box])
    return output
