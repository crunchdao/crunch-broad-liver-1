from typing import TypeVar

import numpy as np
import numpy.typing as npt

_Float = TypeVar("_Float", np.float32, np.float64)

def gaussian(image: npt.NDArray[_Float], sigma: float = ..., *, preserve_range: bool = ...) -> npt.NDArray[_Float]: ...
