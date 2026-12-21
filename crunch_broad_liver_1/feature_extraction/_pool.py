import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from functools import lru_cache
from itertools import repeat
from types import TracebackType

import numpy as np

from crunch_broad_liver_1.feature_extraction._extractor import FeatureExtractor
from crunch_broad_liver_1._interface import BoolArray, CountArray, Float64Array


# the memory is shared with "fork", but only Linux supports it well
_START_METHOD = "fork" if sys.platform == "linux" else "spawn"


class FeatureExtractorPool:
    """Measures the features of many cells with several processes, half the logical cores by default: more of them slow
    each other down.

        with FeatureExtractorPool(feature_models_directory_path) as feature_extractor:
            features = feature_extractor.measure(images, cell_masks, nucleus_masks)

    Create it before loading a model on the GPU: on Linux, its processes start as copies of the current one. On Mac and
    Windows, a script must create it under `if __name__ == "__main__":` (a notebook does not need to).

    If a process is killed, for example when the machine runs out of memory, `measure()` raises `BrokenProcessPool`
    instead of waiting forever.
    """

    def __init__(self, feature_models_directory_path: str | os.PathLike[str], processes: int | None = None) -> None:
        self._path = os.fspath(feature_models_directory_path)
        _load_extractor(self._path)  # before the processes start, so that a wrong path fails here, and that they share it on Linux

        self._pool = ProcessPoolExecutor(
            processes or max(1, (os.cpu_count() or 1) // 2),
            mp_context=multiprocessing.get_context(_START_METHOD),
        )
        self._pool.submit(os.getpid).result()  # starts the processes now (with "fork", all of them), not at the first batch

    def __enter__(self) -> "FeatureExtractorPool":
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)

    def measure(self, images: CountArray, cell_masks: BoolArray, nucleus_masks: BoolArray) -> Float64Array:
        """[N, 2, 256, 256] counts and [N, 256, 256] masks -> [N, 23]: see `FeatureExtractor.measure()`"""
        try:
            return np.stack(list(self._pool.map(_measure, repeat(self._path), images, cell_masks, nucleus_masks)))
        except BrokenProcessPool as error:
            raise BrokenProcessPool(
                "a feature process was killed, most likely because the machine ran out of memory: use fewer processes"
                " (FeatureExtractorPool(..., processes=...)) or smaller batches"
            ) from error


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
