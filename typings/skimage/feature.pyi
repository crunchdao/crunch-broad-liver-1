from typing import Any

import numpy as np
import numpy.typing as npt

def peak_local_max(
    image: npt.NDArray[np.floating[Any]],
    min_distance: int = ...,
    threshold_abs: float | None = ...,
    *,
    exclude_border: bool = ...,
    labels: npt.NDArray[np.integer[Any]] | None = ...,
) -> npt.NDArray[np.int64]: ...
