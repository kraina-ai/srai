"""Overpass retry tests."""

import pytest
import requests
from osmnx._errors import ResponseStatusCodeError
from shapely.geometry import box

from srai.loaders import OSMNetworkType, OSMWayLoader, _base


def test_retry_overpass_request(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test if network errors are retried with a backoff, until the last attempt."""
    delays: list[float] = []
    monkeypatch.setattr("time.sleep", delays.append)
    calls: list[None] = []

    def flaky() -> str:
        calls.append(None)
        if len(calls) < 3:
            raise requests.ConnectionError("refused")
        return "ok"

    with pytest.warns(RuntimeWarning, match="retrying in 20 seconds"):
        assert _base.retry_overpass_request(flaky) == "ok"
    assert delays == [10, 20]

    def failing() -> str:
        raise requests.Timeout("timeout")

    delays.clear()
    with pytest.warns(RuntimeWarning), pytest.raises(requests.Timeout):
        _base.retry_overpass_request(failing)
    assert delays == [10, 20, 40, 80, 160]

    def empty() -> str:
        raise ValueError("no data")

    with pytest.raises(ValueError, match="no data"):
        _base.retry_overpass_request(empty)


def test_way_loader_raises_error_responses(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test if error responses aren't returned as empty data after the last attempt."""
    monkeypatch.setattr("time.sleep", lambda _: None)

    def error_response(*_: object) -> None:
        raise ResponseStatusCodeError("406 Not Acceptable")

    monkeypatch.setattr(OSMWayLoader, "_graph_from_polygon", error_response)
    with pytest.warns(RuntimeWarning), pytest.raises(ResponseStatusCodeError):
        OSMWayLoader(OSMNetworkType.DRIVE)._try_graph_from_polygon(box(0, 0, 1, 1))
