import os
from collections.abc import Iterator
from types import EllipsisType, TracebackType
from typing import Any

import numpy.typing as npt

class _Item:
    """A dataset, read with `[()]`, or a group, iterated for its names."""

    def __getitem__(self, key: tuple[()] | EllipsisType) -> npt.NDArray[Any]: ...
    def __iter__(self) -> Iterator[str]: ...

class File:
    def __init__(self, name: str | os.PathLike[str], mode: str = ...) -> None: ...
    def __enter__(self) -> File: ...
    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None: ...
    def __getitem__(self, name: str) -> _Item: ...
    def __setitem__(self, name: str, value: npt.ArrayLike) -> None: ...
