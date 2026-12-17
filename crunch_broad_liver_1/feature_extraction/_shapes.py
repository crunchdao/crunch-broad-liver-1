from typing import Protocol, cast

import numpy as np
from scipy import ndimage
from skimage import measure
from skimage.feature import peak_local_max
from skimage.filters import gaussian
from skimage.segmentation import watershed

from crunch_broad_liver_1._interface import BoolArray, Float32Array, Float64Array, IntArray


class _Region(Protocol):
    """What is used of scikit-image's `RegionProperties`, which is not public."""

    @property
    def area(self) -> float: ...

    @property
    def solidity(self) -> float: ...

    @property
    def axis_major_length(self) -> float: ...

    @property
    def axis_minor_length(self) -> float: ...


def without_small_objects(mask: BoolArray, min_size: int) -> BoolArray:
    """The mask without its connected groups of fewer than `min_size` pixels."""
    labels = connected_groups(mask)
    keep = np.bincount(labels.ravel()) >= min_size
    keep[0] = False  # the background
    return keep[labels]


def connected_groups(mask: BoolArray) -> IntArray:
    """[H, W]: 0 outside the mask, then a number per group of touching pixels."""
    labels, _ = cast(tuple[IntArray, int], ndimage.label(mask))
    return labels


def distance_to_edge(mask: BoolArray) -> Float64Array:
    """The distance from each pixel of the mask to the nearest pixel outside, in pixels."""
    return np.asarray(ndimage.distance_transform_edt(mask), np.float64)


def object_areas(labels: IntArray) -> IntArray:
    """The area of each numbered object, in pixels."""
    areas = np.bincount(labels.ravel())[1:]
    return areas[areas > 0]


def bright_spot_areas(bright: BoolArray) -> IntArray:
    """The area of each bright spot, in pixels, touching spots being cut at their narrow points."""
    distance = distance_to_edge(bright)
    centers = peak_local_max(distance, min_distance=6, labels=connected_groups(bright), exclude_border=False)
    return object_areas(watershed(-distance, _markers(centers, bright.shape), mask=bright))


def label_droplets(probability: Float32Array, cell: BoolArray) -> IntArray:
    """[H, W]: 0 outside the lipid droplets, then a number per droplet."""
    labels = measure.label(without_small_objects((probability > 0.5) & cell, 6), connectivity=1)
    output, next_label = labels.copy(), int(labels.max()) + 1

    for region in measure.regionprops(labels):
        if region.area < 48 or _roundness(region) >= 0.8:
            continue  # small or round: a single droplet

        top, left, bottom, right = region.bbox
        inside = labels[top:bottom, left:right] == region.label
        for piece in _split_droplet(np.pad(inside, 2))[1:]:  # the first piece keeps the label
            output[top:bottom, left:right][piece[2:-2, 2:-2] & inside] = next_label
            next_label += 1

    return output


def _split_droplet(shape: BoolArray) -> list[BoolArray]:
    """Cuts a group of touching droplets at its narrow points, if the pieces are rounder than the whole."""
    distance = gaussian(distance_to_edge(shape), 0.7, preserve_range=True)
    centers = peak_local_max(distance, min_distance=4, threshold_abs=2.0, labels=shape.astype(int), exclude_border=False)
    if len(centers) < 2:
        return []

    labels = watershed(-distance, _markers(centers, shape.shape), mask=shape)
    pieces = [labels == label for label in range(1, len(centers) + 1) if (labels == label).any()]
    if len(pieces) < 2 or min(int(piece.sum()) for piece in pieces) < 12:
        return []

    areas = np.array([piece.sum() for piece in pieces], np.float64)
    pieces_roundness = np.array([_mask_roundness(piece) for piece in pieces]) @ areas / areas.sum()
    return pieces if pieces_roundness >= _mask_roundness(shape) + 0.05 else []


def _roundness(region: _Region) -> float:
    """1 for a disk, less for an elongated or a hollow shape."""
    if region.area < 3 or region.axis_major_length <= 0:
        return 1.0

    return float(region.solidity * min(region.axis_minor_length / region.axis_major_length, 1.0))


def _mask_roundness(mask: BoolArray) -> float:
    return _roundness(measure.regionprops(mask.astype(np.uint8))[0])


def _markers(centers: IntArray, shape: tuple[int, ...]) -> IntArray:
    markers = np.zeros(shape, np.int64)
    markers[tuple(centers.T)] = np.arange(1, len(centers) + 1)
    return markers
