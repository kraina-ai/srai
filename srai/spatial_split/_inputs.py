"""Parsing of the points, target and regions to the positional values."""

import warnings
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

from srai.constants import EARTH_RADIUS_METERS, WGS84_CRS
from srai.geometry import get_haversine_distances

PointsInput = Union[gpd.GeoDataFrame, gpd.GeoSeries, Iterable[Union[Point, Sequence[float]]]]
TargetInput = Union[str, Sequence[Any], npt.NDArray[Any], pd.Series]
RegionsInput = Union[int, gpd.GeoSeries, gpd.GeoDataFrame]

# Neighbouring geometries can overlap a bit because of the limited precision of the coordinates
MAX_OVERLAP = 1e-6
# Automatic cluster distance: twice the quantile of the distances to the nearest neighbour.
# The quantile is lowered until no cluster is larger than the largest region or than the share
# of the smallest split, so that the clusters don't change the sizes of the splits much.
CLUSTER_DISTANCE_MULTIPLIER = 2
CLUSTER_DISTANCE_QUANTILES = (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1)
MAX_CLUSTER_SHARE_OF_SPLIT = 0.1
# Number of points used to estimate the distances to the nearest neighbour
NEAREST_NEIGHBOUR_SAMPLE = 100_000
# At most this many pairs of close points are kept in memory, also within a batch of the query
MAX_CLOSE_PAIRS = 50_000_000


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
    points: gpd.GeoSeries,
    regions: Optional[RegionsInput],
    h3_resolution: Optional[int],
    *,
    keep_clusters: bool,
    cluster_distance: Optional[float],
    cluster_neighbours: Optional[int] = None,
    ratios: Sequence[float],
    verbose: bool,
) -> npt.NDArray[Any]:
    """
    Get a label of the region for each point.

    Args:
        points (gpd.GeoSeries): Parsed points.
        regions (Optional[RegionsInput]): H3 resolution or geometries used to group points.
        h3_resolution (Optional[int]): H3 resolution used to group points.
        keep_clusters (bool): Move clusters of close points to the region with most of their points.
        cluster_distance (Optional[float]): Maximal distance in meters between points of a cluster.
            If None, it is selected automatically. If set, clusters are kept together even if
            keep_clusters is False. 0 turns off joining by distance.
        cluster_neighbours (Optional[int]): Number of nearest neighbours joined with each point.
            If None, it is selected automatically. If set, clusters are kept together even if
            keep_clusters is False. 0 turns off joining by neighbours.
        ratios (Sequence[float]): Expected ratios of the splits. The smallest one limits the size of
            the clusters and automatic clustering keeps at least one region for each split.
        verbose (bool): Print the selected distance and the number of moved points.

    Returns:
        npt.NDArray[Any]: H3 cells or positions of the geometries.
    """
    if (regions is None) == (h3_resolution is None):
        raise ValueError("Exactly one of regions and h3_resolution must be provided.")
    if cluster_distance is not None and not cluster_distance >= 0:
        raise ValueError(f"cluster_distance must be 0 or greater, not {cluster_distance!r}.")
    if cluster_neighbours is not None and (
        isinstance(cluster_neighbours, bool)
        or not isinstance(cluster_neighbours, (int, np.integer))
        or cluster_neighbours < 0
    ):
        raise ValueError(
            f"cluster_neighbours must be an integer not lower than 0, not {cluster_neighbours!r}."
        )

    groups = _get_regions(points, regions, h3_resolution)
    # 0 turns off joining by distance or by neighbours, None is automatic with keep_clusters
    distance_off = cluster_distance == 0 or (cluster_distance is None and not keep_clusters)
    neighbours_off = cluster_neighbours == 0 or (cluster_neighbours is None and not keep_clusters)
    if not (distance_off and neighbours_off):
        max_cluster_size = max(
            pd.Series(groups).value_counts().iloc[0],
            MAX_CLUSTER_SHARE_OF_SPLIT * min(ratios) * len(groups),
        )
        groups = _keep_clusters_together(
            points,
            groups,
            cluster_distance,
            cluster_neighbours,
            keep_clusters,
            max_cluster_size,
            len(ratios),
            verbose,
        )
    return groups


def _get_regions(
    points: gpd.GeoSeries, regions: Optional[RegionsInput], h3_resolution: Optional[int]
) -> npt.NDArray[Any]:
    if isinstance(regions, (gpd.GeoSeries, gpd.GeoDataFrame)):
        geometries = _ensure_crs(regions.geometry)
        _check_overlaps(geometries)
        return _get_first_matching_regions(points, geometries)

    resolution = regions if h3_resolution is None else h3_resolution
    if (
        isinstance(resolution, bool)
        or not isinstance(resolution, (int, np.integer))
        or not 0 <= resolution <= 15
    ):
        raise ValueError(
            "Expected geometries (GeoSeries or GeoDataFrame) in regions or an H3 resolution"
            f" (integer from 0 to 15) in regions or h3_resolution, not {resolution!r}."
        )
    return _get_h3_cells(points, int(resolution))


def _keep_clusters_together(
    points: gpd.GeoSeries,
    groups: npt.NDArray[Any],
    distance: Optional[float],
    neighbours: Optional[int],
    automatic: bool,
    max_cluster_size: float,
    min_groups: int,
    verbose: bool,
) -> npt.NDArray[Any]:
    """
    Move each cluster of close points to the region with most of its points.

    Points closer than the distance and each point with its nearest neighbours are in the same
    cluster (single linkage), so after the move points from different regions are always further
    apart than the distance and each point is in the region of its nearest neighbours. Distances
    are great-circle distances in meters. Missing values are selected automatically (if
    `automatic`) or not used: the largest distance, and then the largest number of neighbours, for
    which no cluster is larger than `max_cluster_size` and at least `min_groups` regions are left.
    Given values are never changed.
    """
    coordinates = shapely.get_coordinates(points.to_crs(WGS84_CRS).to_numpy())
    # Longitudes from 0 to 360 are also used
    coordinates[:, 0] = (coordinates[:, 0] + 180) % 360 - 180
    coordinates, inverse = np.unique(coordinates, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)  # numpy 2 keeps the dimensions of the input
    if len(coordinates) < 2:
        # All points are in one place, so they are one cluster. Automatic values fit only if they
        # are already in one region, given positive values move them to one region anyway.
        if not ((distance or 0) > 0 or (neighbours or 0) > 0):
            if verbose and len(pd.unique(groups)) > 1:
                print(
                    "Clusters not kept together: all points are in one place, so they would be"
                    " in one region.\n"
                )
            return groups
        clusters = np.zeros(len(groups), dtype=np.intp)
        _warn_if_too_large(len(groups), max_cluster_size)
        return _get_majority_groups(clusters, groups)

    tree = STRtree(shapely.points(coordinates))
    automatic_distances = list(
        np.unique(
            CLUSTER_DISTANCE_MULTIPLIER
            * np.quantile(_get_nearest_distances(tree, coordinates), CLUSTER_DISTANCE_QUANTILES)
        )[::-1]
    )
    if distance is not None:
        distances = [float(distance)]
    elif automatic:
        distances = automatic_distances + ([0.0] if neighbours is not None else [])
    else:
        distances = [0.0]
    automatic_neighbours = neighbours is None and automatic

    # Neighbours are searched only up to the largest automatic distance
    query_distances = sorted(
        {*distances, *(automatic_distances if neighbours or automatic_neighbours else [])} - {0.0},
        reverse=True,
    )
    left = right = np.array([], dtype=np.intp)
    pair_distances = np.array([], dtype=np.float64)
    for query_distance in query_distances:
        pairs = _get_close_pairs(tree, coordinates, np.full(len(coordinates), query_distance))
        if pairs is not None:
            left, right, pair_distances = pairs
            break
    else:
        query_distance = 0.0
    if neighbours and query_distance < automatic_distances[0]:
        raise ValueError(
            f"More than {MAX_CLOSE_PAIRS} pairs of points are closer than"
            f" {automatic_distances[0]:.1f} m, the largest distance to the joined neighbours."
            " Use cluster_neighbours=0, or keep_clusters=False without cluster_neighbours."
        )
    if distance is not None and distance > query_distance:
        raise ValueError(
            f"More than {MAX_CLOSE_PAIRS} pairs of points are closer than {distance} m."
            " Use a smaller cluster_distance, or keep_clusters=False without cluster_distance."
        )
    distances = [selected for selected in distances if selected <= query_distance]
    neighbour_left, neighbour_right, neighbour_rank = _get_neighbour_ranks(
        left, right, pair_distances
    )
    if neighbours is not None:
        neighbours_options = [neighbours]
    elif automatic_neighbours:
        # Up to all neighbours closer than the largest automatic distance
        neighbours_options = list(range(int(neighbour_rank.max(initial=-1)) + 2))
    else:
        neighbours_options = [0]

    def get_clusters(selected_distance: float, selected_neighbours: int) -> npt.NDArray[np.intp]:
        close = pair_distances <= selected_distance
        near = neighbour_rank < selected_neighbours
        return _get_connected_components(
            len(coordinates),
            np.concatenate([left[close], neighbour_left[near]]),
            np.concatenate([right[close], neighbour_right[near]]),
        )[inverse]

    def fits(selected_distance: float, selected_neighbours: int) -> bool:
        clusters = get_clusters(selected_distance, selected_neighbours)
        return bool(np.bincount(clusters).max() <= max_cluster_size)

    selected: Optional[tuple[float, int, npt.NDArray[Any]]] = None
    for selected_distance in distances:
        if not fits(selected_distance, neighbours_options[0]):
            continue
        # Clusters only grow with more neighbours: find the largest number that fits
        low, high = 0, len(neighbours_options) - 1
        while low < high:
            middle = (low + high + 1) // 2
            if fits(selected_distance, neighbours_options[middle]):
                low = middle
            else:
                high = middle - 1
        # The smallest number of neighbours giving the same clusters, more of them change nothing
        clusters_count = len(np.unique(get_clusters(selected_distance, neighbours_options[low])))
        first, last = 0, low
        while first < last:
            middle = (first + last) // 2
            clusters = get_clusters(selected_distance, neighbours_options[middle])
            if len(np.unique(clusters)) == clusters_count:
                last = middle
            else:
                first = middle + 1
        # Fewer regions can be left with more neighbours, but also with fewer of them
        for selected_neighbours in reversed(neighbours_options[: first + 1]):
            new_groups = _get_majority_groups(
                get_clusters(selected_distance, selected_neighbours), groups
            )
            if len(pd.unique(new_groups)) >= min_groups:
                selected = (selected_distance, selected_neighbours, new_groups)
                break
        if selected is not None:
            break

    if selected is None:
        if distance is neighbours is None:
            if verbose:
                print(
                    "Clusters not kept together: at every tried distance, the largest cluster is"
                    f" larger than the largest region and {MAX_CLUSTER_SHARE_OF_SPLIT:.0%} of the"
                    " smallest split, or there are fewer regions than splits.\n"
                )
            return groups
        # Given values are kept, the automatic ones are not used
        selected_distance, selected_neighbours = distances[-1], neighbours_options[0]
        clusters = get_clusters(selected_distance, selected_neighbours)
        _warn_if_too_large(int(np.bincount(clusters).max()), max_cluster_size)
        selected = (selected_distance, selected_neighbours, _get_majority_groups(clusters, groups))

    selected_distance, selected_neighbours, new_groups = selected
    if verbose:
        moved = int((new_groups != groups).sum())
        joined = [f"points closer than {selected_distance:.1f} m"] if selected_distance else []
        if selected_neighbours:
            joined.append(f"{selected_neighbours} nearest neighbours of each point")
        print(
            f"Clusters of {' and '.join(joined)} kept together:"
            f" {moved} points ({moved / len(groups):.1%}) moved to another region.\n"
        )
    return new_groups


def _warn_if_too_large(largest_cluster: int, max_cluster_size: float) -> None:
    if largest_cluster > max_cluster_size:
        warnings.warn(
            f"The largest cluster has {largest_cluster} points, more than the largest region"
            f" and {MAX_CLUSTER_SHARE_OF_SPLIT:.0%} of the smallest split. Splits can be far"
            " from the expected ratios. Use a smaller cluster_distance or cluster_neighbours.",
            stacklevel=5,
        )


def _get_neighbour_ranks(
    left: npt.NDArray[np.intp], right: npt.NDArray[np.intp], distances: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """Get both directions of the pairs and the rank of each neighbour, 0 for the nearest one."""
    source = np.concatenate([left, right])
    target = np.concatenate([right, left])
    order = np.lexsort((np.concatenate([distances, distances]), source))
    source, target = source[order], target[order]
    rank = np.arange(len(source)) - np.searchsorted(source, source)
    return source, target, rank


def _get_search_boxes(
    coordinates: npt.NDArray[np.float64], distances: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[Any], npt.NDArray[np.intp]]:
    """
    Get boxes in degrees containing all points closer than the distance, with their points.

    A box crossing the antimeridian is split into two, a box reaching a pole covers all longitudes.
    """
    lon, lat = np.radians(coordinates).T
    angle = distances / EARTH_RADIUS_METERS
    with np.errstate(divide="ignore", invalid="ignore"):
        lon_delta = np.arcsin(np.minimum(1, np.sin(angle) / np.cos(lat)))
    lon_delta[np.abs(lat) + angle >= np.pi / 2] = np.pi
    lat_min = np.degrees(np.maximum(lat - angle, -np.pi / 2))
    lat_max = np.degrees(np.minimum(lat + angle, np.pi / 2))
    lon_min, lon_max = np.degrees(lon - lon_delta), np.degrees(lon + lon_delta)

    whole = lon_delta >= np.pi
    lon_min[whole], lon_max[whole] = -180, 180
    west, east = lon_min < -180, lon_max > 180
    positions = np.arange(len(coordinates))
    boxes = shapely.box(
        np.concatenate([np.maximum(lon_min, -180), lon_min[west] + 360, np.full(east.sum(), -180)]),
        np.concatenate([lat_min, lat_min[west], lat_min[east]]),
        np.concatenate([np.minimum(lon_max, 180), np.full(west.sum(), 180), lon_max[east] - 360]),
        np.concatenate([lat_max, lat_max[west], lat_max[east]]),
    )
    return boxes, np.concatenate([positions, positions[west], positions[east]])


def _get_close_pairs(
    tree: STRtree, coordinates: npt.NDArray[np.float64], distances: npt.NDArray[np.float64]
) -> Optional[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], npt.NDArray[np.float64]]]:
    """
    Find pairs of points closer than the distance of the first one, with their distances.

    Pairs are found in boxes around the points and filtered by the great-circle distance. Returns
    None if there are too many of them.
    """
    # A point can be close to all points, so a batch can't return more than MAX_CLOSE_PAIRS pairs
    # ponytail: tiny batches for millions of points, Python loop overhead grows with their number
    if len(coordinates) > MAX_CLOSE_PAIRS:  # even a single point could exceed the limit
        return None
    batch_size = MAX_CLOSE_PAIRS // len(coordinates)
    lefts, rights, pair_distances, total = [], [], [], 0
    for start in range(0, len(coordinates), batch_size):
        batch = slice(start, start + batch_size)
        boxes, box_points = _get_search_boxes(coordinates[batch], distances[batch])
        box_positions, right = tree.query(boxes, predicate="intersects")
        left = box_points[box_positions] + start
        # Halves of a box split by the antimeridian can both touch it
        left, right = np.unique(np.stack([left, right]), axis=1)
        keep = left < right
        left, right = left[keep], right[keep]
        pair_distance = get_haversine_distances(coordinates[left], coordinates[right])
        close = pair_distance <= distances[left]
        lefts.append(left[close])
        rights.append(right[close])
        pair_distances.append(pair_distance[close])
        total += int(close.sum())
        if total > MAX_CLOSE_PAIRS:
            return None
    return np.concatenate(lefts), np.concatenate(rights), np.concatenate(pair_distances)


def _get_nearest_distances(
    tree: STRtree, coordinates: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Get great-circle distances to the nearest neighbour for a sample of the points."""
    sample = np.arange(0, len(coordinates), max(1, len(coordinates) // NEAREST_NEIGHBOUR_SAMPLE))
    # The nearest point in degrees is not always the nearest one on the sphere, but it is close
    # enough to limit the search for the nearest one
    # Geometries of the tree itself, so that exclusive skips the same point
    sample_positions, nearest = tree.query_nearest(
        tree.geometries.take(sample), exclusive=True, all_matches=False
    )
    upper = np.full(len(sample), np.inf)
    upper[sample_positions] = get_haversine_distances(
        coordinates[sample[sample_positions]], coordinates[nearest]
    )

    # Each point has up to 2 boxes (split by the antimeridian) and a box can contain all points
    batch_size = max(1, MAX_CLOSE_PAIRS // (2 * len(coordinates)))
    for start in range(0, len(sample), batch_size):
        batch = slice(start, start + batch_size)
        boxes, box_points = _get_search_boxes(coordinates[sample[batch]], upper[batch])
        box_positions, candidates = tree.query(boxes, predicate="intersects")
        sources = box_points[box_positions] + start
        other = sample[sources] != candidates
        sources, candidates = sources[other], candidates[other]
        candidate_distances = get_haversine_distances(
            coordinates[sample[sources]], coordinates[candidates]
        )
        np.minimum.at(upper, sources, candidate_distances)
    return upper


def _get_majority_groups(
    clusters: npt.NDArray[np.intp], groups: npt.NDArray[Any]
) -> npt.NDArray[Any]:
    """Get the most common region in each cluster, the first one in case of a tie."""
    counts = pd.DataFrame({"cluster": clusters, "group": groups}).value_counts(sort=False)
    majority = counts.sort_values(ascending=False, kind="stable").reset_index()
    majority = majority.drop_duplicates("cluster").set_index("cluster")["group"]
    return majority.reindex(clusters).to_numpy()


def _get_connected_components(
    size: int, left: npt.NDArray[np.intp], right: npt.NDArray[np.intp]
) -> npt.NDArray[np.intp]:
    """Label connected components of an undirected graph with the lowest node in each of them."""
    parents = np.arange(size)
    while len(left):
        # Each node points to the root of its tree, roots are the lowest nodes in their trees
        left_roots, right_roots = parents[left], parents[right]
        lower, higher = np.minimum(left_roots, right_roots), np.maximum(left_roots, right_roots)
        separate = lower != higher
        np.minimum.at(parents, higher[separate], lower[separate])
        while not np.array_equal(grandparents := parents[parents], parents):
            parents = grandparents
        left, right = left[separate], right[separate]
    return parents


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
    if regions.empty:
        return
    geometries = shapely.make_valid(regions.to_numpy())
    areas = shapely.area(geometries)

    tree = STRtree(geometries)
    # A region can intersect all regions, so a batch can't return more than MAX_CLOSE_PAIRS pairs
    batch_size = max(1, MAX_CLOSE_PAIRS // len(geometries))
    for start in range(0, len(geometries), batch_size):
        left, right = tree.query(geometries[start : start + batch_size], predicate="intersects")
        left += start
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
