"""Catches images in the wrong unit, which would be scored without any other sign than a bad score."""

from typing import Any

import numpy as np
import numpy.typing as npt

from crunch_broad_liver_1._constants import MAXIMUM_COUNT

# a model can go a little out of [0, 1], or far out for a few pixels: such values are clipped. When more than 1% of the
# pixels are beyond these limits, the unit is wrong
_LOWEST, _HIGHEST = -1.0, 2.0
_ALLOWED_SHARE = 0.01


def check_decimals(values: npt.NDArray[Any]) -> None:
    """Decimal numbers must be in counts / 65535."""
    if not values.size:
        return

    low, high = float(values.min()), float(values.max())
    if ((values < _LOWEST) | (values > _HIGHEST)).mean() > _ALLOWED_SHARE:
        raise ValueError(
            f"image with values from {low:.6g} to {high:.6g}: decimal numbers must be in counts / {MAXIMUM_COUNT}, from 0 to 1. "
            f"If these are raw counts, divide them by {MAXIMUM_COUNT}, or round them and convert them to uint16"
        )

    if 0 < max(-low, high) < 0.5 / MAXIMUM_COUNT:
        raise ValueError(
            f"image with values up to {high:.3g}, which all round to 0: decimal numbers must be in counts / {MAXIMUM_COUNT}. "
            f"Were they divided by {MAXIMUM_COUNT} twice?"
        )


def check_counts(values: npt.NDArray[Any]) -> None:
    """Raw counts must be uint16, from 0 to 65535."""
    if values.dtype != np.uint16:
        raise TypeError(
            f"images of type {values.dtype}: expected raw counts (uint16). "
            f"From counts / {MAXIMUM_COUNT}: np.round(images * {MAXIMUM_COUNT}).astype(np.uint16)"
        )

    if values.size and values.max() == 1:
        raise ValueError(f"images with only 0 and 1: raw counts go up to {MAXIMUM_COUNT}. Multiply by {MAXIMUM_COUNT} before converting to uint16")
