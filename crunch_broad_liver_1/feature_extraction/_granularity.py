import numpy as np
from scipy import ndimage
from skimage import morphology

from crunch_broad_liver_1._interface import BoolArray, Float64Array, IntArray

_SUBSAMPLING = 0.25
_BACKGROUND_RADIUS = 10


def granularity(image: Float64Array, mask: BoolArray, scales: int = 4) -> list[float]:
    """How much of the signal disappears when the bright details smaller than 1, 2, 3, then 4 steps are erased, in % of
    the mean intensity in the mask. A fine texture loses most of its signal in the first steps (as CellProfiler)."""
    shape = np.array(image.shape)
    small_shape = (shape * _SUBSAMPLING).astype(int)
    if not mask.any() or small_shape.min() < 2:
        return [np.nan] * scales

    # on an image 4 times smaller, minus its background
    rows, columns = _grid(small_shape)
    small = _interpolate(image, rows / _SUBSAMPLING, columns / _SUBSAMPLING)
    background_rows, background_columns = _grid(small_shape * _SUBSAMPLING)
    background = _interpolate(small, background_rows / _SUBSAMPLING, background_columns / _SUBSAMPLING)
    background = _opening(background, morphology.disk(_BACKGROUND_RADIUS))
    small -= _interpolate(
        background,
        rows * (background.shape[0] - 1) / (small_shape[0] - 1),
        columns * (background.shape[1] - 1) / (small_shape[1] - 1),
    )
    small[small < 0] = 0

    full_rows, full_columns = _grid(shape)
    full_rows = full_rows * (small_shape[0] - 1) / (shape[0] - 1)
    full_columns = full_columns * (small_shape[1] - 1) / (shape[1] - 1)

    current = float(image[mask].mean())
    start, eroded = max(current, float(np.finfo(np.float64).eps)), small.copy()
    output: list[float] = []
    for _ in range(scales):
        eroded = morphology.erosion(eroded, morphology.disk(1))
        rebuilt = morphology.reconstruction(eroded, small, footprint=morphology.disk(1))
        previous, current = current, float(_interpolate(rebuilt, full_rows, full_columns)[mask].mean())
        output.append(100 * (previous - current) / start)

    return output


def _grid(size: IntArray | Float64Array) -> tuple[Float64Array, Float64Array]:
    rows, columns = np.mgrid[0:size[0], 0:size[1]].astype(np.float64)
    return rows, columns


def _interpolate(image: Float64Array, rows: Float64Array, columns: Float64Array) -> Float64Array:
    return np.asarray(ndimage.map_coordinates(image, (rows, columns), order=1), np.float64)


def _opening(image: Float64Array, footprint: IntArray) -> Float64Array:
    radius = footprint.shape[0] // 2
    for operation in (morphology.erosion, morphology.dilation):
        image = operation(np.pad(image, radius, mode="symmetric"), footprint)[radius:-radius, radius:-radius]

    return image
