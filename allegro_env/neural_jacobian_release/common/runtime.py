"""
Small utilities for logging runtime.

This module provides the `log_runtime` decorator, which logs the elapsed wall
time of a function call.
"""

import logging
import time
from collections.abc import Callable
from functools import wraps
from inspect import iscoroutinefunction
from typing import ParamSpec, TypeVar, overload

P = ParamSpec("P")
R = TypeVar("R")


@overload
def log_runtime(func: Callable[P, R], /) -> Callable[P, R]: ...


@overload
def log_runtime(
    *,
    logger: logging.Logger | None = None,
    level: int = logging.INFO,
    message: str | None = None,
    time_fn: Callable[[], float] = time.perf_counter,
) -> Callable[[Callable[P, R]], Callable[P, R]]: ...


def log_runtime(
    func: Callable[P, R] | None = None,
    /,
    *,
    logger: logging.Logger | None = None,
    level: int = logging.INFO,
    message: str | None = None,
    time_fn: Callable[[], float] = time.perf_counter,
) -> Callable[[Callable[P, R]], Callable[P, R]] | Callable[P, R]:
    """
    Decorator that logs a function's runtime.

    By default, logs to `logging.getLogger(func.__module__)` at INFO level with a
    message like: `module.qualname took 12.3ms`.

    Usage:
        @log_runtime
        def f(...): ...

        @log_runtime(level=logging.DEBUG, message="{func} in {elapsed_ms:.1f}ms")
        def g(...): ...

    Args:
    ----
        func: Function to decorate (when used without arguments).
        logger: Logger to use. Defaults to `logging.getLogger(func.__module__)`.
        level: Logging level (e.g., `logging.INFO`).
        message: Optional format string. Available fields:
            - `func`: fully-qualified function name
            - `elapsed_s`: elapsed seconds (float)
            - `elapsed_ms`: elapsed milliseconds (float)
        time_fn: Timer function returning seconds (defaults to `time.perf_counter`).
    """

    def decorator(inner: Callable[P, R]) -> Callable[P, R]:
        log = logger or logging.getLogger(inner.__module__)
        func_name = f"{inner.__module__}.{inner.__qualname__}"
        fmt = message or "{func} took {elapsed_ms:.1f}ms"

        if iscoroutinefunction(inner):

            @wraps(inner)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
                start = time_fn()
                try:
                    return await inner(*args, **kwargs)  # type: ignore[misc]
                finally:
                    elapsed_s = time_fn() - start
                    log.log(
                        level,
                        fmt.format(
                            func=func_name,
                            elapsed_s=elapsed_s,
                            elapsed_ms=elapsed_s * 1e3,
                        ),
                    )

            return async_wrapper  # type: ignore[return-value]

        @wraps(inner)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            start = time_fn()
            try:
                return inner(*args, **kwargs)
            finally:
                elapsed_s = time_fn() - start
                log.log(
                    level,
                    fmt.format(
                        func=func_name,
                        elapsed_s=elapsed_s,
                        elapsed_ms=elapsed_s * 1e3,
                    ),
                )

        return wrapper

    return decorator(func) if func is not None else decorator
