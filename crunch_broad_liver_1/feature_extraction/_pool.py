import multiprocessing
import os
from functools import lru_cache
from itertools import repeat
from types import TracebackType

import numpy as np

from crunch_broad_liver_1.feature_extraction._extractor import FeatureExtractor
from crunch_broad_liver_1._interface import BoolArray, CountArray, Float64Array


class FeatureExtractorPool:
    """Measures the features of many cells with several processes, half the logical cores by default: more of them slow
    each other down.

        with FeatureExtractorPool(feature_models_directory_path) as feature_extractor:
            features = feature_extractor.measure(images, cell_masks, nucleus_masks)

    Create it before loading a model on the GPU: its processes start as copies of the current one.
    """

    def __init__(self, feature_models_directory_path: str | os.PathLike[str], processes: int | None = None) -> None:
        self._path = os.fspath(feature_models_directory_path)
        _load_extractor(self._path)  # before the processes start, so they share it and a wrong path fails here

        self._pool = multiprocessing.get_context("fork").Pool(processes or max(1, (os.cpu_count() or 1) // 2))

    def __enter__(self) -> "FeatureExtractorPool":
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._pool.terminate()
        self._pool.join()

    def measure(self, images: CountArray, cell_masks: BoolArray, nucleus_masks: BoolArray) -> Float64Array:
        """[N, 2, 256, 256] counts and [N, 256, 256] masks -> [N, 23]: see `FeatureExtractor.measure()`"""
        arguments = zip(repeat(self._path), images, cell_masks, nucleus_masks)
        return np.stack(self._pool.starmap(_measure, arguments, chunksize=1))


@lru_cache(maxsize=1)
def _load_extractor(feature_models_directory_path: str) -> FeatureExtractor:
    return FeatureExtractor(feature_models_directory_path)


def _measure(
    feature_models_directory_path: str,
    image: CountArray,
    cell_mask: BoolArray,
    nucleus_mask: BoolArray,
) -> Float64Array:
    return _load_extractor(feature_models_directory_path).measure(image, cell_mask, nucleus_mask)
