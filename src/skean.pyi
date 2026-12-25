from collections.abc import Callable
from types import TracebackType
from typing import Any, Self

class Node:
    value: Any
    valid: bool
    callers: set[Node]
    def __init__(self, *args: Any) -> None: ...
    def invalidate(self) -> None: ...

class sheath[**P, R]:
    def __init__(self, func: Callable[P, R]) -> None: ...
    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R: ...
    def __getitem__(self, args: Any) -> Node: ...

class tracing:
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        type: type[BaseException] | None,
        value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None: ...
