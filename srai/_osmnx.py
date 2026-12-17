"""Helpers for requests sent with `osmnx`."""

import time
import warnings
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")

OSMNX_RETRIES = 6
OSMNX_RETRY_DELAY_SECONDS = 10


def retry_osmnx_request(function: Callable[[], T]) -> T:
    """
    Call a function sending requests with `osmnx` (Overpass, Nominatim), retried on network errors.

    Connection errors, timeouts and error responses without data are retried with an exponential
    backoff (10, 20, 40, 80 and 160 seconds). `osmnx` already retries 429 and 504 responses.
    Responses saved in the `osmnx` cache aren't sent again.

    Args:
        function (Callable[[], T]): Function to call.

    Returns:
        T: Result of the function.
    """
    import requests
    from osmnx import _errors

    # Not available in osmnx < 1.6.0
    status_code_error: type[Exception] = getattr(
        _errors, "ResponseStatusCodeError", requests.HTTPError
    )
    for attempt in range(OSMNX_RETRIES - 1):
        try:
            return function()
        except (requests.RequestException, status_code_error) as ex:
            delay = OSMNX_RETRY_DELAY_SECONDS * 2**attempt
            warnings.warn(
                f"Request sent with osmnx failed ({ex}), retrying in {delay} seconds.",
                RuntimeWarning,
                stacklevel=2,
            )
            time.sleep(delay)
    return function()
