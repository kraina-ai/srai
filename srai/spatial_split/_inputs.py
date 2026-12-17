"""Parsing of the points, target and regions to the positional values."""

from collections.abc import Iterable, Sequence
from typing import Any, Optional, Union

import geopandas as gpd
import h3
import numpy as np
import numpy.typing as npt
import pandas as pd
import shapely
from shapely import Point, STRtree
from shapely.geometry.base import BaseGeometry

from srai.constants import WGS84_CRS

PointsInput = Union[gpd.GeoDataFrame, gpd.GeoSeries, Iterable[Union[Point, Sequence[float]]]]
TargetInput = Union[str, Sequence[Any], npt.NDArray[Any], pd.Series]
RegionsInput = Union[gpd.GeoSeries, gpd.GeoDataFrame]

# Neighbouring geometries can overlap a bit because of the limited precision of the coordinates
MAX_OVERLAP = 1e-6


def to_geopandas(points: PointsInput) -> Union[gpd.GeoDataFrame, gpd.GeoSeries]:
    """Change an iterable of points or pairs of coordinates to the GeoSeries."""
    if isinstance(points, (gpd.GeoDataFrame, gpd.GeoSeries)):
        return points

    values = list(points)
    if not values or values[0] is None or isinstance(values[0], BaseGeometry):
        return gpd.GeoSeries(values, crs=getattr(points, "crs", None))

    try:
        longitudes, latitudes = np.asarray(values, dtype="float64").reshape(len(values), 2).T
    except (TypeError, ValueError) as ex:
        raise ValueError(
            "Points must be either Shapely points or (longitude, latitude) pairs."
        ) from ex
    return gpd.GeoSeries(gpd.points_from_xy(longitudes, latitudes, crs=WGS84_CRS))


def parse_points(points: gpd.GeoSeries) -> gpd.GeoSeries:
    """
    Validate points and reset their index.

    Args:
        points (gpd.GeoSeries): Points to be validated.

    Returns:
        gpd.GeoSeries: Points with a positional index and defined CRS (WGS84 if it was missing).
    """
    points = points.reset_index(drop=True)

    if points.empty:
        raise ValueError("Cannot split empty input.")

    missing_points = int((points.isna() | points.is_empty).sum())
    if missing_points:
        raise ValueError(f"Found {missing_points} missing or empty geometries in the input.")

    if not (points.geom_type == "Point").all():
        raise ValueError(
            "Only point geometries can be parsed."
            " Use centroids if you want to split other types of geometries."
        )

    return _ensure_crs(points)


def parse_target(
    points: Union[gpd.GeoDataFrame, gpd.GeoSeries],
    target: Optional[TargetInput],
    categorical: bool,
) -> Optional[pd.Series]:
    """
    Get validated target values in the order of the points.

    Args:
        points (Union[gpd.GeoDataFrame, gpd.GeoSeries]): Points being split.
        target (Optional[TargetInput]): Column name or values of the target.
        categorical (bool): Whether the target is categorical.

    Returns:
        Optional[pd.Series]: Target values with a positional index.
    """
    if target is None:
        if categorical:
            raise ValueError(
                "If categorical is True, target must be specified."
                " It should contain categorical values to stratify the data."
            )
        return None

    if isinstance(target, str):
        if not isinstance(points, gpd.GeoDataFrame):
            raise ValueError(
                "Target can be a name of the column only if points are a GeoDataFrame."
            )
        target = points[target]

    values = pd.Series(target).reset_index(drop=True)
    if not categorical:
        values = values.infer_objects()
    if pd.api.types.is_extension_array_dtype(values) and pd.api.types.is_float_dtype(values):
        # Nullable types can have NaN values that are not reported as missing
        values = values.astype("float64")

    if len(values) != len(points):
        raise ValueError(
            f"Target has a different length ({len(values)}) than the points ({len(points)})."
        )

    missing_values = int(values.isna().sum())
    if missing_values:
        raise ValueError(f"Found {missing_values} missing values in the target.")

    if not categorical and not pd.api.types.is_numeric_dtype(values):
        raise ValueError(
            "Target isn't numerical. Set categorical to True to stratify by categories."
        )

    # Cast - Arrow data types don't support values of other types
    if values.astype(object).isin([np.inf, -np.inf]).any():
        raise ValueError("Found infinite values in the target.")

    return values


def get_groups(
    points: gpd.GeoSeries, regions: Optional[RegionsInput], h3_resolution: Optional[int]
) -> npt.NDArray[Any]:
    """
    Get a label of the region for each point.

    Args:
        points (gpd.GeoSeries): Parsed points.
        regions (Optional[RegionsInput]): Geometries used to group points.
        h3_resolution (Optional[int]): H3 resolution used to group points.

    Returns:
        npt.NDArray[Any]: H3 cells or positions of the geometries.
    """
    if (regions is None) == (h3_resolution is None):
        raise ValueError("Exactly one of regions and h3_resolution must be provided.")

    if h3_resolution is not None:
        if (
            isinstance(h3_resolution, bool)
            or not isinstance(h3_resolution, (int, np.integer))
            or not 0 <= h3_resolution <= 15
        ):
            raise ValueError(
                f"h3_resolution must be an integer from 0 to 15, not {h3_resolution!r}."
            )
        return _get_h3_cells(points, int(h3_resolution))

    if isinstance(regions, (gpd.GeoSeries, gpd.GeoDataFrame)):
        geometries = _ensure_crs(regions.geometry)
        _check_overlaps(geometries)
        return _get_first_matching_regions(points, geometries)

    raise TypeError(
        f"Parameter regions must be a GeoSeries or GeoDataFrame, not {type(regions).__name__}."
        " Use h3_resolution to group points by H3 cells."
    )


def _get_h3_cells(points: gpd.GeoSeries, resolution: int) -> npt.NDArray[Any]:
    points = points.to_crs(WGS84_CRS)
    # Some datasets use longitudes from 0 to 360 instead of from -180 to 180. H3 returns the same
    # cell for both notations (for example, 190 and -170 are the same meridian).
    if not (points.y.abs().le(90) & points.x.abs().le(360)).all():
        raise ValueError(
            "Coordinates of the points are outside of the WGS84 bounds."
            " Make sure that the CRS of the points is defined."
        )
    return np.array([h3.latlng_to_cell(y, x, resolution) for x, y in zip(points.x, points.y)])


def _check_overlaps(regions: gpd.GeoSeries) -> None:
    geometries = shapely.make_valid(regions.to_numpy())
    areas = shapely.area(geometries)

    left, right = STRtree(geometries).query(geometries, predicate="intersects")
    pairs = left < right
    left, right = left[pairs], right[pairs]

    overlaps = shapely.area(shapely.intersection(geometries[left], geometries[right]))
    overlapping = overlaps > MAX_OVERLAP * np.minimum(areas[left], areas[right])
    if overlapping.any():
        raise ValueError(
            "Regions cannot overlap. Found overlapping regions at positions:"
            f" {left[overlapping][0]} and {right[overlapping][0]}."
        )


def _get_first_matching_regions(
    points: gpd.GeoSeries, regions: gpd.GeoSeries
) -> npt.NDArray[np.int_]:
    points_positions, regions_positions = STRtree(regions.to_numpy()).query(
        points.to_crs(regions.crs).to_numpy(), predicate="intersects"
    )
    matches = np.full(len(points), len(regions))
    np.minimum.at(matches, points_positions, regions_positions)

    points_outside = int((matches == len(regions)).sum())
    if points_outside:
        raise ValueError(f"Found {points_outside} points outside of the provided regions.")

    return matches


def _ensure_crs(geometries: gpd.GeoSeries) -> gpd.GeoSeries:
    return geometries.set_crs(WGS84_CRS) if geometries.crs is None else geometries
