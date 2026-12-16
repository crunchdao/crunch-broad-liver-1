from typing import Any

import numpy as np
import numpy.typing as npt

class _RegionProperties:
    label: int
    area: float
    bbox: tuple[int, int, int, int]
    solidity: float
    axis_major_length: float
    axis_minor_length: float

def label(label_image: npt.NDArray[Any], *, connectivity: int | None = ...) -> npt.NDArray[np.int64]: ...
def regionprops(label_image: npt.NDArray[np.integer[Any]]) -> list[_RegionProperties]: ...
