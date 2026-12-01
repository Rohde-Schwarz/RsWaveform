"""Shared worker core of the bulk functions (``write_many``, ``read_many``)."""

from __future__ import annotations

import typing
from concurrent.futures import ThreadPoolExecutor
from functools import partial

Job = typing.TypeVar("Job")
Failure = typing.Tuple[int, Exception]


def _check_workers(workers: int) -> None:
    """Reject a worker count below one before any work starts."""
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")


def _run_many(
    jobs: typing.Iterable[Job],
    run: typing.Callable[[Job], typing.Any],
    workers: int,
) -> typing.Tuple[typing.List[typing.Any], typing.List[Failure]]:
    """Run ``run`` on every job, serially or on a thread pool.

    Every job is attempted, also after a failure. The result of job ``i`` is at
    index ``i`` of the returned values, or ``None`` if it raised.

    Args:
        jobs: The inputs, processed in order when ``workers`` is 1.
        run: Function applied to one job.
        workers: Number of threads, at least 1.

    Returns:
        ``(values, failures)``; ``failures`` holds ``(index, exception)`` in input
        order.

    Raises:
        ValueError: ``workers`` is below 1. Nothing runs in this case.
    """
    _check_workers(workers)
    job_list = list(jobs)
    if workers == 1:
        outcomes = [_attempt(run, job) for job in job_list]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            outcomes = list(pool.map(partial(_attempt, run), job_list))
    values = [value for value, _ in outcomes]
    failures: typing.List[Failure] = [
        (index, error) for index, (_, error) in enumerate(outcomes) if error is not None
    ]
    return values, failures


def _attempt(
    run: typing.Callable[[Job], typing.Any], job: Job
) -> typing.Tuple[typing.Any, typing.Optional[Exception]]:
    """Run one job and return its value, or the error it raised."""
    try:
        return run(job), None
    except Exception as error:  # collected and raised once by the caller
        return None, error
