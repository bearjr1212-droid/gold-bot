"""Retry with exponential backoff for flaky external calls."""

import time
from typing import Callable, TypeVar

T = TypeVar("T")


def retry(
    func: Callable[[], T],
    attempts: int = 3,
    base_delay: float = 0.5,
    max_delay: float = 10.0,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
) -> T:
    if attempts < 1:
        raise ValueError("attempts must be at least 1")
    delay = base_delay
    last_error: BaseException | None = None
    for attempt in range(1, attempts + 1):
        try:
            return func()
        except exceptions as error:
            last_error = error
            if attempt == attempts:
                break
            time.sleep(delay)
            delay = min(delay * 2, max_delay)
    assert last_error is not None
    raise last_error