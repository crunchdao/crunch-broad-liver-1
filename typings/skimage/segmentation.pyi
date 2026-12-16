from typing import Any

import numpy as np
import numpy.typing as npt

def watershed(
    image: npt.NDArray[np.floating[Any]],
    markers: npt.NDArray[np.integer[Any]],
    *,
    mask: npt.NDArray[np.bool_] | None = ...,
) -> npt.NDArray[np.int64]: ...
