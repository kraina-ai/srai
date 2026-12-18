"""Spatial split into any number of splits."""

from collections.abc import Sequence
from typing import Literal, Optional, Union, overload

import geopandas as gpd
import numpy as np
import numpy.typing as npt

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

GeoData = Union[gpd.GeoDataFrame, gpd.GeoSeries]


@overload
def spatial_split(
    points: PointsInput,
    ratios: Sequence[float],
    regions: Optional[RegionsInput] = None,
    *,
    h3_resolution: Optional[int] = None,
    target: Optional[TargetInput] = None,
    n_bins: int = 7,
    categorical: bool = False,
    random_state: Optional[int] = None,
    verbose: bool = True,
    keep_clusters: bool = True,
    cluster_distance: Optional[float] = None,
    cluster_neighbours: Optional[int] = None,
    return_points: Literal[False] = False,
) -> list[npt.NDArray[np.intp]]: ...


@overload
def spatial_split(
    points: PointsInput,
    ratios: Sequence[float],
    regions: Optional[RegionsInput] = None,
    *,
    h3_resolution: Optional[int] = None,
    target: Optional[TargetInput] = None,
    n_bins: int = 7,
    categorical: bool = False,
    random_state: Optional[int] = None,
    verbose: bool = True,
    keep_clusters: bool = True,
    cluster_distance: Optional[float] = None,
    cluster_neighbours: Optional[int] = None,
    return_points: Literal[True],
) -> list[GeoData]: ...


@overload
def spatial_split(
    points: PointsInput,
    ratios: Sequence[float],
    regions: Optional[RegionsInput] = None,
    *,
    h3_resolution: Optional[int] = None,
    target: Optional[TargetInput] = None,
    n_bins: int = 7,
    categorical: bool = False,
    random_state: Optional[int] = None,
    verbose: bool = True,
    keep_clusters: bool = True,
    cluster_distance: Optional[float] = None,
    cluster_neighbours: Optional[int] = None,
    return_points: bool,
) -> Union[list[npt.NDArray[np.intp]], list[GeoData]]: ...


def spatial_split(
    points: PointsInput,
    ratios: Sequence[float],
    regions: Optional[RegionsInput] = None,
    *,
    h3_resolution: Optional[int] = None,
    target: Optional[TargetInput] = None,
    n_bins: int = 7,
    categorical: bool = False,
    random_state: Optional[int] = None,
    verbose: bool = True,
    keep_clusters: bool = True,
    cluster_distance: Optional[float] = None,
    cluster_neighbours: Optional[int] = None,
    return_points: bool = False,
) -> Union[list[npt.NDArray[np.intp]], list[GeoData]]:
    """
    Split points into any number of splits, without sharing regions between them.

    Args:
        points (PointsInput): Points to be split - GeoDataFrame (active geometry is used), GeoSeries
            or an iterable of Shapely points or (longitude, latitude) pairs. If CRS is not defined,
            WGS84 is assumed.
        ratios (Sequence[float]): Expected sizes of the splits. Must sum up to 1.
        regions (Optional[RegionsInput], optional): Regions used to group the points - H3
            resolution or geometries (for example, result of any regionalizer). All points must be
            covered by the geometries. Geometries cannot overlap, but can share borders - points
            lying on them are assigned to the first geometry. Use either `regions` or
            `h3_resolution`. Defaults to None.
        h3_resolution (Optional[int], optional): H3 resolution used to group the points, the same
            as passing it as `regions`. Use either `regions` or `h3_resolution`. Defaults to None.
        target (Optional[TargetInput], optional): Target used to stratify the data distribution.
            Name of the column if points are a GeoDataFrame, or values in the same order as points
            (index is ignored). If None, split is generated based on the number of points within
            a region. Defaults to None.
        n_bins (int, optional): Bucket number used to stratify target data.
            Only used when categorical is False. Defaults to 7.
        categorical (bool, optional): If True, target is treated as categorical.
            Target must be specified in this case. Defaults to False.
        random_state (Optional[int], optional): Random state for reproducibility. Defaults to None.
        verbose (bool, optional): Print the progress and report output. Defaults to True.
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
        return_points (bool, optional): Return the points in each split instead of their positions.
            Defaults to False.

    Returns:
        Union[list[npt.NDArray[np.intp]], list[Union[gpd.GeoDataFrame, gpd.GeoSeries]]]: Sorted
            positions of the points in each split or, with `return_points`, the points
            (GeoDataFrame, or GeoSeries if the input isn't a GeoDataFrame).

    Raises:
        ValueError: If input is empty or has geometries other than points, target has missing or
            infinite values, regions overlap, points are outside of the regions, ratios are wrong,
            both or none of `regions` and `h3_resolution` are provided or there are fewer regions
            than splits.

    Examples:
        Split into train, validation and test datasets using H3 cells:

        >>> import geopandas as gpd
        >>> from srai.spatial_split import spatial_split
        >>> gdf = gpd.GeoDataFrame(
        ...     {"price": range(100)},
        ...     geometry=gpd.points_from_xy(range(100), [0] * 100, crs=4326),
        ... )
        >>> train, validation, test = spatial_split(
        ...     gdf, [0.7, 0.1, 0.2], h3_resolution=3, target="price", random_state=0, verbose=False
        ... )
        >>> train_gdf = gdf.iloc[train]

        Get the points instead of their positions:

        >>> train_gdf, test_gdf = spatial_split(
        ...     gdf, [0.8, 0.2], 3, random_state=0, verbose=False, return_points=True
        ... )
    """
    if len(ratios) < 2 or not all(ratio > 0 for ratio in ratios) or not np.isclose(sum(ratios), 1):
        raise ValueError("At least two ratios greater than 0 that sum up to 1 must be provided.")

    points = to_geopandas(points)

    splits, _ = split_groups(
        groups=get_groups(
            parse_points(points.geometry),
            regions,
            h3_resolution,
            keep_clusters=keep_clusters,
            cluster_distance=cluster_distance,
            cluster_neighbours=cluster_neighbours,
            ratios=ratios,
            verbose=verbose,
        ),
        target=parse_target(points, target, categorical),
        ratios={f"split_{i}": ratio for i, ratio in enumerate(ratios)},
        n_bins=n_bins,
        categorical=categorical,
        random_state=random_state,
        verbose=verbose,
    )
    if return_points:
        return [points.iloc[positions].copy() for positions in splits.values()]
    return list(splits.values())
