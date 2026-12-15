"""Retry tests of requests sent with osmnx."""

import geopandas as gpd
import pytest
import requests
from osmnx._errors import ResponseStatusCodeError
from shapely.geometry import box

from srai import _osmnx
from srai.loaders import OSMNetworkType, OSMWayLoader


def test_retry_osmnx_request(monkeypatch: pytest.MonkeyPatch) -> None:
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
        assert _osmnx.retry_osmnx_request(flaky) == "ok"
    assert delays == [10, 20]

    def failing() -> str:
        raise requests.Timeout("timeout")

    delays.clear()
    with pytest.warns(RuntimeWarning), pytest.raises(requests.Timeout):
        _osmnx.retry_osmnx_request(failing)
    assert delays == [10, 20, 40, 80, 160]

    def empty() -> str:
        raise ValueError("no data")

    with pytest.raises(ValueError, match="no data"):
        _osmnx.retry_osmnx_request(empty)


def test_way_loader_raises_error_responses(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test if error responses aren't returned as empty data after the last attempt."""
    monkeypatch.setattr("time.sleep", lambda _: None)

    def error_response(*_: object) -> None:
        raise ResponseStatusCodeError("406 Not Acceptable")

    monkeypatch.setattr(OSMWayLoader, "_graph_from_polygon", error_response)
    with pytest.warns(RuntimeWarning), pytest.raises(ResponseStatusCodeError):
        OSMWayLoader(OSMNetworkType.DRIVE)._try_graph_from_polygon(box(0, 0, 1, 1))


def test_geocode_retries_error_responses(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test if error responses of Nominatim are retried."""
    import osmnx as ox

    from srai.regionalizers import geocode_to_region_gdf

    monkeypatch.setattr("time.sleep", lambda _: None)
    responses = iter([ResponseStatusCodeError("503 first byte timeout")])

    def geocode_to_gdf(**_: object) -> gpd.GeoDataFrame:
        for error in responses:
            raise error
        return gpd.GeoDataFrame({"display_name": ["Wrocław"]}, geometry=[box(0, 0, 1, 1)])

    monkeypatch.setattr(ox, "geocode_to_gdf", geocode_to_gdf)
    with pytest.warns(RuntimeWarning, match="503 first byte timeout"):
        assert geocode_to_region_gdf("Wrocław").index.tolist() == ["Wrocław"]
