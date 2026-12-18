"""Spatial K-Fold split."""

from typing import Optional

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


def spatial_kfold(
    points: PointsInput,
    n_splits: int = 5,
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
) -> list[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]]:
    """
    Split points into K folds, without sharing regions between train and test datasets.

    Points are split into K parts of similar size. Parts are not equal, because regions are never
    divided. Each part is used once as a test dataset, while remaining ones form a train dataset.
    Returned folds can be used as a `cv` parameter in the scikit-learn.

    Args:
        points (PointsInput): Points to be split - GeoDataFrame (active geometry is used), GeoSeries
            or an iterable of Shapely points or (longitude, latitude) pairs. If CRS is not defined,
            WGS84 is assumed.
        n_splits (int, optional): Number of folds. Defaults to 5.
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

    Returns:
        list[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]]: Sorted positions of the points in
            the train and test datasets for each fold.

    Raises:
        ValueError: If input is empty or has geometries other than points, target has missing or
            infinite values, regions overlap, points are outside of the regions, both or none of
            `regions` and `h3_resolution` are provided or there are fewer regions than folds.
    """
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")

    points = to_geopandas(points)

    splits, _ = split_groups(
        groups=get_groups(
            parse_points(points.geometry),
            regions,
            h3_resolution,
            keep_clusters=keep_clusters,
            cluster_distance=cluster_distance,
            cluster_neighbours=cluster_neighbours,
            ratios=[1 / n_splits] * n_splits,
            verbose=verbose,
        ),
        target=parse_target(points, target, categorical),
        ratios={f"fold_{i}": 1 / n_splits for i in range(n_splits)},
        n_bins=n_bins,
        categorical=categorical,
        random_state=random_state,
        verbose=verbose,
        # Each region is tested exactly once, so there is no need for a random order.
        largest_first=True,
    )
    all_positions = np.arange(len(points))
    return [(np.setdiff1d(all_positions, test), test) for test in splits.values()]
