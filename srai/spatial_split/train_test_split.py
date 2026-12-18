"""Spatial split into train and test datasets."""

from typing import Optional, Union

import geopandas as gpd
import numpy as np

from srai.constants import GEOMETRY_COLUMN
from srai.spatial_split._engine import split_groups
from srai.spatial_split._inputs import (
    PointsInput,
    RegionsInput,
    TargetInput,
    get_groups,
    parse_points,
    parse_target,
    to_geopandas,
)

COUNT_COLUMN_NAME = "count"


def train_test_spatial_split(
    input_gdf: PointsInput,
    regions: Optional[RegionsInput] = None,
    geometry_column: str = GEOMETRY_COLUMN,
    target_column: Optional[TargetInput] = None,
    n_bins: int = 7,
    categorical: bool = False,
    test_size: Union[float, int] = 0.2,
    random_state: Optional[int] = None,
    verbose: bool = True,
    *,
    h3_resolution: Optional[int] = None,
    keep_clusters: bool = True,
    cluster_distance: Optional[float] = None,
    cluster_neighbours: Optional[int] = None,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """
    Split points into train and test datasets, without sharing regions between them.

    Works like the `train_test_split` function from the scikit-learn. Use `spatial_split` for more
    splits and `spatial_kfold` for the cross-validation.

    Args:
        input_gdf (PointsInput): Points to be split - GeoDataFrame, GeoSeries or an iterable
            of Shapely points or (longitude, latitude) pairs. If CRS is not defined, WGS84 is
            assumed.
        regions (Optional[RegionsInput], optional): Regions used to group the points - H3
            resolution or geometries (for example, result of any regionalizer). All points must be
            covered by the geometries. Geometries cannot overlap, but can share borders - points
            lying on them are assigned to the first geometry. Use either `regions` or
            `h3_resolution`. Defaults to None.
        geometry_column (str, optional): Name of the geometry column. If GeoDataFrame doesn't have
            the default column, active geometry is used. Defaults to "geometry".
        target_column (Optional[TargetInput], optional): Target column name, or values in the same
            order as points, used to stratify the data distribution. If None, split is generated
            based on number of points within a region. Defaults to None.
        n_bins (int, optional): Bucket number used to stratify target data.
            Only used when categorical is False. Defaults to 7.
        categorical (bool, optional): If True, target column is treated as categorical.
            Target column must be specified in this case. Defaults to False.
        test_size (Union[float, int], optional): Size of the test dataset.
            Can be a fraction (0-1 range) or a total number of rows. Defaults to 0.2.
        random_state (Optional[int], optional): Random state for reproducibility. Defaults to None.
        verbose (bool, optional): Print the progress and report output. Defaults to True.
        h3_resolution (Optional[int], optional): H3 resolution used to group the points, the same
            as passing it as `regions`. Use either `regions` or `h3_resolution`. Defaults to None.
        keep_clusters (bool, optional): Keep clusters of close points in a single split. Borders
            of the regions can cut a cluster of points (for example, flats in one building), so its
            parts can end up in different splits and test points get very close train points. With
            this option, points closer than a distance, and each point with its nearest
            neighbours, form a cluster, and the whole cluster is moved to the region with most of
            its points. The neighbours join points that are further apart, but still belong
            together, like a building in the courtyard of a housing estate. The distance and the
            number of neighbours (up to 3) are selected automatically: the largest distance, and
            then the largest number of neighbours, for which no cluster is larger than the largest
            region or 10% of the smallest split. If nothing fits, the regions are used as they
            are. Moved points leave their region, so to keep the regions intact, set it to False
            and leave `cluster_distance` and `cluster_neighbours` empty. Defaults to True.
        cluster_distance (Optional[float], optional): Distance used to form the clusters instead of
            the automatic one, in meters (or in the units of the projected CRS of the points).
            Points from different splits are always further apart. 0 turns off joining by
            distance, so only the nearest neighbours are joined. Keeps clusters together even if
            `keep_clusters` is False. Defaults to None.
        cluster_neighbours (Optional[int], optional): Number of nearest neighbours joined with
            each point instead of the automatic one. Neighbours further than twice the distance to
            the nearest neighbour of 90% of the points aren't joined. 0 turns off joining by
            neighbours, so only the points closer than the distance are joined. Keeps clusters
            together even if `keep_clusters` is False. Defaults to None.

    Returns:
        tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]: Train and test GeoDataFrames (or GeoSeries, if
            input isn't a GeoDataFrame).

    Raises:
        ValueError: If input is empty or has geometries other than points, target has missing or
            infinite values, regions overlap, points are outside of the regions, test size is wrong,
            both or none of `regions` and `h3_resolution` are provided or there is only one region.
    """
    input_gdf = to_geopandas(input_gdf)
    points = parse_points(_get_geometry(input_gdf, geometry_column))

    if not test_size > 0:  # also NaN
        raise ValueError("test_size must be greater than 0.")
    if test_size >= 1:
        if not isinstance(test_size, (int, np.integer)):
            raise ValueError(
                "test_size must be a fraction lower than 1 or an integer number of rows."
            )
        test_size = test_size / len(points)
        if test_size >= 1:
            raise ValueError("test_size must be lower than the number of points.")

    if (
        isinstance(target_column, str)
        and target_column == COUNT_COLUMN_NAME
        and isinstance(input_gdf, gpd.GeoDataFrame)
        and COUNT_COLUMN_NAME not in input_gdf.columns
    ):
        target_column = None

    positions, _ = split_groups(
        groups=get_groups(
            points,
            regions,
            h3_resolution,
            keep_clusters=keep_clusters,
            cluster_distance=cluster_distance,
            cluster_neighbours=cluster_neighbours,
            ratios=[1 - test_size, test_size],
            verbose=verbose,
        ),
        target=parse_target(input_gdf, target_column, categorical),
        ratios={"train": 1 - test_size, "test": test_size},
        n_bins=n_bins,
        categorical=categorical,
        random_state=random_state,
        verbose=verbose,
    )
    return input_gdf.iloc[positions["train"]].copy(), input_gdf.iloc[positions["test"]].copy()


def _get_geometry(
    points: Union[gpd.GeoDataFrame, gpd.GeoSeries], geometry_column: str
) -> gpd.GeoSeries:
    if isinstance(points, gpd.GeoSeries):
        return points
    if geometry_column == GEOMETRY_COLUMN and GEOMETRY_COLUMN not in points.columns:
        return points.geometry
    return gpd.GeoSeries(points[geometry_column])
