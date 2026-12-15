"""Base class for loaders."""

import abc
import time
import warnings
from collections.abc import Callable, Iterable
from typing import Any, TypeVar, Union

import geopandas as gpd
from shapely.geometry.base import BaseGeometry

from srai.constants import WGS84_CRS

T = TypeVar("T")

OVERPASS_RETRIES = 6
OVERPASS_RETRY_DELAY_SECONDS = 10


def prepare_area_gdf_for_loader(
    area: Union[BaseGeometry, Iterable[BaseGeometry], gpd.GeoSeries, gpd.GeoDataFrame],
) -> gpd.GeoDataFrame:
    """
    Prepare an area for the loader.

    Loader expects a GeoDataFrame input, but users shouldn't be limited by this requirement.
    All Shapely geometries will by transformed into GeoDataFrame with proper CRS.

    Args:
        area (Union[BaseGeometry, Iterable[BaseGeometry], gpd.GeoSeries, gpd.GeoDataFrame]):
            Area to be parsed into GeoDataFrame.

    Returns:
        gpd.GeoDataFrame: Sanitized GeoDataFrame.
    """
    if isinstance(area, gpd.GeoDataFrame):
        # Return a GeoDataFrame with changed CRS
        return area.to_crs(WGS84_CRS)
    elif isinstance(area, gpd.GeoSeries):
        # Create a GeoDataFrame with GeoSeries
        return gpd.GeoDataFrame(geometry=area, crs=WGS84_CRS)
    elif isinstance(area, Iterable):
        # Create a GeoSeries with a list of geometries
        return prepare_area_gdf_for_loader(gpd.GeoSeries(area, crs=WGS84_CRS))
    # Wrap a single geometry with a list
    return prepare_area_gdf_for_loader([area])


def retry_overpass_request(function: Callable[[], T]) -> T:
    """
    Call a function sending requests to Overpass with `osmnx`, retried on network errors.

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
    for attempt in range(OVERPASS_RETRIES - 1):
        try:
            return function()
        except (requests.RequestException, status_code_error) as ex:
            delay = OVERPASS_RETRY_DELAY_SECONDS * 2**attempt
            warnings.warn(
                f"Overpass request failed ({ex}), retrying in {delay} seconds.",
                RuntimeWarning,
                stacklevel=2,
            )
            time.sleep(delay)
    return function()


class Loader(abc.ABC):
    """Abstract class for loaders."""

    @abc.abstractmethod
    def load(self, *args: Any, **kwargs: Any) -> gpd.GeoDataFrame:  # pragma: no cover
        """
        Load data for a given area.

        Args:
            *args: Positional arguments dependating on a specific loader.
            **kwargs: Keyword arguments dependating on a specific loader.

        Returns:
            GeoDataFrame with the downloaded data.
        """
        raise NotImplementedError

    def _prepare_area_gdf(
        self,
        area: Union[BaseGeometry, Iterable[BaseGeometry], gpd.GeoSeries, gpd.GeoDataFrame],
    ) -> gpd.GeoDataFrame:
        return prepare_area_gdf_for_loader(area)
