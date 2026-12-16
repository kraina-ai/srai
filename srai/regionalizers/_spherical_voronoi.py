"""
Spherical Voronoi tessellation.

Voronoi cells are computed on a unit sphere with the `SphericalVoronoi` class from the scipy
library and mapped to WGS84 polygons:

- every Voronoi edge is densified once along its great circle, so neighbouring regions share
  exactly the same boundary coordinates,
- a region touching or containing a pole runs along the pole line (lat = +-90),
- a region crossing the antimeridian is split into a MultiPolygon at -180 and 180 degrees.
"""

from collections.abc import Hashable, Sequence
from typing import Optional, TypeAlias, Union

import geopandas as gpd
import numpy as np
import numpy.typing as npt
import pandas as pd
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree, SphericalVoronoi
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.geometry.base import BaseGeometry

from srai.constants import WGS84_CRS

FloatArray: TypeAlias = npt.NDArray[np.float64]
IntArray: TypeAlias = npt.NDArray[np.int64]

EARTH_RADIUS_METERS = 6_371_008.8
# Seeds closer than that on a unit sphere (~6 cm on Earth) are duplicates.
DUPLICATED_SEEDS_THRESHOLD = 1e-8
# Tolerance of the scipy degeneracy (matrix rank) check, low enough for tight clusters of seeds.
SCIPY_THRESHOLD = 1e-12
# Voronoi vertices closer than that (~0.6 mm on Earth) are merged: scipy repeats the circumcentre
# for every Delaunay triangle of cocircular seeds (e.g. seeds on a regular grid).
VERTEX_MERGE_THRESHOLD = 1e-10
# Points closer than that to the Earth's axis lie on a pole, where longitude is undefined.
POLE_THRESHOLD = 1e-12
# Limit of halving segments of edges (each halving cuts their drift about 4 times).
MAX_REFINEMENTS = 64
POLES = (np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]))


def generate_voronoi_regions(
    seeds: list[Point],
    max_meters_between_points: int = 10_000,
    region_ids: Optional[Sequence[Hashable]] = None,
) -> list[Union[Polygon, MultiPolygon]]:
    """
    Generate Thiessen polygons for a given list of seeds.

    Function generates Thiessen polygons on a sphere using SphericalVoronoi algorithm from scipy
    library.

    Args:
        seeds (List[Point]): Seeds used for generating regions, in WGS84 coordinates (lon, lat).
            A GeoDataFrame can be turned into them with `_parse_geodataframe_seeds`.
        max_meters_between_points (int, optional): Maximal distance in meters between two
            consecutive points on an edge of a resulting polygon. Higher number results in lower
            resolution of a polygon. Edges between close seeds get more points where needed, so
            that every seed lies inside its own region. Defaults to 10_000 (10 kilometers).
        region_ids (Sequence[Hashable], optional): Ids of seeds used in error messages.
            Defaults to positions of seeds in the list.

    Returns:
        List[Union[Polygon, MultiPolygon]]: Regions in the order of seeds. Regions crossing
            the antimeridian are split into a MultiPolygon.

    Raises:
        TypeError: If seeds are a GeoDataFrame instead of a list of points.
        ValueError: If less than 4 seeds are provided.
        ValueError: If any seed isn't a non-empty point.
        ValueError: If any seed is duplicated (closer than ~6 cm to another one).
        ValueError: If any seed is outside WGS84 coordinates domain.
        ValueError: If seeds lie on a single circle or are clustered too tightly.
        ValueError: If max_meters_between_points isn't positive.
    """
    if isinstance(seeds, gpd.GeoDataFrame):
        raise TypeError(
            "Seeds have to be a list of points. Use the VoronoiRegionalizer for a GeoDataFrame or"
            " turn it into a list with `_parse_geodataframe_seeds`."
        )
    if region_ids is None:
        region_ids = list(range(len(seeds)))
    if max_meters_between_points <= 0:
        raise ValueError("max_meters_between_points must be positive.")

    sphere_points = _validate_seeds(seeds, region_ids)
    sv = _calculate_spherical_voronoi(sphere_points, region_ids)

    vertices = _recompute_vertices(sv, *shapely.get_coordinates(seeds).T)
    vertices, regions = _merge_duplicated_vertices(vertices, sv.regions)
    vertices, regions = _split_edges_at_poles(vertices, regions)
    if min(len(region) for region in regions) < 3:
        raise RuntimeError("Spherical Voronoi produced a region with less than 3 vertices.")

    # densify every undirected edge once
    region_sizes = np.array([len(region) for region in regions])
    starts = np.concatenate(regions)
    ends = np.concatenate([np.roll(region, -1) for region in regions])
    edge_keys = np.minimum(starts, ends) * len(vertices) + np.maximum(starts, ends)
    unique_edge_keys, edge_of_directed = np.unique(edge_keys, return_inverse=True)
    edge_starts, edge_ends = np.divmod(unique_edge_keys, len(vertices))
    # seeds of the two regions separated by each edge
    directed_region = np.repeat(np.arange(len(regions)), region_sizes)
    first_directed = np.unique(edge_of_directed, return_index=True)[1]
    last_directed = len(starts) - 1 - np.unique(edge_of_directed[::-1], return_index=True)[1]
    edge_seeds = sv.points[directed_region[np.column_stack([first_directed, last_directed])]]
    lon, lat, offsets, segments = _densify_edges(
        vertices,
        edge_starts,
        edge_ends,
        edge_seeds,
        max_meters_between_points / EARTH_RADIUS_METERS,
    )

    # ring of every region: points of its edges in order, without the last point of each edge
    directed_segments = segments[edge_of_directed]
    point_owner = np.repeat(np.arange(len(starts)), directed_segments)
    step = np.arange(directed_segments.sum()) - np.repeat(
        np.cumsum(directed_segments) - directed_segments, directed_segments
    )
    edge_offsets = offsets[edge_of_directed][point_owner]
    ring_points = np.where(
        (starts < ends)[point_owner],
        edge_offsets + step,
        edge_offsets + directed_segments[point_owner] - step,
    )
    ring_lon, ring_lat = lon[ring_points], lat[ring_points]
    ring_sizes = np.add.reduceat(directed_segments, np.cumsum(region_sizes) - region_sizes)
    ring_starts = np.cumsum(ring_sizes) - ring_sizes
    point_region = np.repeat(np.arange(len(regions)), ring_sizes)

    # regions touching a pole or crossing the antimeridian need special handling
    next_point = np.arange(len(ring_points)) + 1
    next_point[ring_starts + ring_sizes - 1] = ring_starts
    crosses_antimeridian = np.abs(ring_lon[next_point] - ring_lon) > 180
    on_pole = np.abs(ring_lat) == 90
    is_special = np.logical_or.reduceat(crosses_antimeridian | on_pole, ring_starts)

    geometries = np.empty(len(regions), dtype=object)
    is_simple = ~is_special
    simple_points = is_simple[point_region]
    geometries[is_simple] = shapely.polygons(
        shapely.linearrings(
            np.column_stack([ring_lon[simple_points], ring_lat[simple_points]]),
            indices=(np.cumsum(is_simple) - 1)[point_region[simple_points]],
        )
    )
    for region_id in np.flatnonzero(is_special):
        ring = slice(ring_starts[region_id], ring_starts[region_id] + ring_sizes[region_id])
        region_vertices = vertices[regions[region_id]]
        normals = np.cross(region_vertices, np.roll(region_vertices, -1, axis=0))
        orientation = float(np.sign(normals.sum(axis=0) @ sv.points[region_id]))
        geometries[region_id] = _special_ring_to_geometry(
            ring_lon[ring], ring_lat[ring], orientation
        )

    for region_id in np.flatnonzero(~shapely.is_valid(geometries)):
        geometries[region_id] = _merge_polygons(_polygonal_parts(geometries[region_id]))

    return list(geometries)


def _parse_geodataframe_seeds(
    gdf: gpd.GeoDataFrame,
) -> tuple[list[Point], pd.Index]:
    """Transform GeoDataFrame into a list of centroids in WGS84 and their index values."""
    if gdf.empty:
        return [], gdf.index

    seeds_wgs84 = gdf.to_crs(crs=WGS84_CRS)
    centroids = shapely.centroid(np.asarray(seeds_wgs84.geometry.values))
    has_seed = ~(shapely.is_missing(centroids) | shapely.is_empty(centroids))
    # the index itself keeps its labels as they are (a list of labels can be read differently),
    # a MultiIndex is flattened to tuples to give regions a single index level
    return list(centroids[has_seed]), seeds_wgs84.index[has_seed].to_flat_index()


def _validate_seeds(seeds: list[Point], region_ids: Sequence[Hashable]) -> FloatArray:
    """Check seeds and return their positions on a unit sphere."""
    if len(seeds) < 4:
        raise ValueError("Minimum 4 seeds are required.")

    is_point = (shapely.get_type_id(seeds) == shapely.GeometryType.POINT) & ~shapely.is_empty(seeds)
    if not is_point.all():
        not_points = [region_ids[i] for i in np.flatnonzero(~is_point)]
        raise ValueError(f"Seeds have to be non-empty points: {not_points}.")

    # labels compared as in their index, other ones as they are (None isn't NaN, tuples stay flat)
    ids = (
        region_ids
        if isinstance(region_ids, pd.Index)
        else pd.Index(region_ids, dtype=object, tupleize_cols=False)
    )
    if ids.has_duplicates:
        repeated_ids = ids[ids.duplicated()].unique().to_list()
        raise ValueError(f"Seeds index has repeated values: {repeated_ids}.")

    lon, lat = shapely.get_coordinates(seeds).T
    if not np.all((np.abs(lon) <= 180) & (np.abs(lat) <= 90)):
        raise ValueError("Seeds outside Earth WGS84 bounding box.")

    sphere_points = _lonlat_to_xyz(lon, lat)
    # also catches the same point written twice, like (180, y) and (-180, y) or two at a pole
    nearest_distances, _ = KDTree(sphere_points).query(sphere_points, k=2)
    is_duplicated = nearest_distances[:, 1] <= DUPLICATED_SEEDS_THRESHOLD
    if is_duplicated.any():
        duplicated_seeds_ids = [region_ids[i] for i in np.flatnonzero(is_duplicated)]
        raise ValueError(f"Duplicate seeds present: {duplicated_seeds_ids}.")

    return sphere_points


def _calculate_spherical_voronoi(
    sphere_points: FloatArray, region_ids: Sequence[Hashable]
) -> SphericalVoronoi:
    try:
        sv = SphericalVoronoi(
            sphere_points, radius=1, center=np.zeros(3), threshold=SCIPY_THRESHOLD
        )
    except ValueError as ex:
        if "Rank" not in str(ex):
            raise
        raise ValueError(
            "Seeds lie on a single circle (like a great circle or a parallel) or are clustered"
            " too tightly (within tens of meters) to build a tessellation on a sphere."
        ) from ex
    # qhull leaves out a seed lying almost on the plane of its neighbours (closer than a few meters)
    lost_seeds_ids = [
        region_ids[i]
        for i in range(len(sphere_points))
        if i >= len(sv.regions) or not sv.regions[i]
    ]
    if lost_seeds_ids:
        raise ValueError(
            "Seeds clustered too tightly (within a few meters) to get their own regions:"
            f" {lost_seeds_ids}."
        )
    sv.sort_vertices_of_regions()
    return sv


def _recompute_vertices(sv: SphericalVoronoi, lon: FloatArray, lat: FloatArray) -> FloatArray:
    """
    Compute Voronoi vertices again from differences between seeds.

    scipy gets every vertex from seeds rounded to unit vectors. That rounding (~1e-16) tilts the
    bisector of two seeds a few centimetres apart enough to move it by centimetres, so a seed can
    end up outside its own region. Differences computed from angles keep full relative precision,
    which puts each vertex exactly on the bisectors of its three seeds.
    """
    vertex_ids = np.concatenate(sv.regions)
    if not np.all(np.bincount(vertex_ids, minlength=len(sv.vertices)) == 3):
        return np.asarray(sv.vertices)

    # scipy creates one vertex per Delaunay triangle, so every vertex belongs to three regions
    region_of = np.repeat(np.arange(len(sv.regions)), [len(region) for region in sv.regions])
    i, j, k = region_of[np.argsort(vertex_ids, kind="stable")].reshape(-1, 3).T
    vertices = np.cross(_seed_differences(lon, lat, j, i), _seed_differences(lon, lat, k, i))
    norms = np.linalg.norm(vertices, axis=1, keepdims=True)
    vertices /= np.where(norms > 0, norms, 1)
    # scipy picks the right one of the two antipodal points and covers degenerate triangles
    vertices *= np.sign(np.einsum("ij,ij->i", vertices, sv.vertices))[:, None]
    is_degenerate = (norms[:, 0] == 0) | (np.einsum("ij,ij->i", vertices, sv.vertices) < 0.5)
    # A vertex moved by more than a quarter of its shortest edge could change the order of vertices
    # around a region and fold its ring. It happens where vertices are ill-conditioned, like the
    # same vertex given by qhull to every triangle of a merged, almost flat facet.
    starts = np.concatenate(sv.regions)
    ends = np.concatenate([np.roll(region, -1) for region in sv.regions])
    edge_lengths = np.linalg.norm(sv.vertices[ends] - sv.vertices[starts], axis=1)
    shortest_edge = np.full(len(vertices), np.inf)
    np.minimum.at(shortest_edge, starts, edge_lengths)
    np.minimum.at(shortest_edge, ends, edge_lengths)
    is_moved_too_far = np.linalg.norm(vertices - sv.vertices, axis=1) > shortest_edge / 4
    keep_scipy = is_degenerate | is_moved_too_far
    vertices[keep_scipy] = sv.vertices[keep_scipy]
    return vertices


def _seed_differences(lon: FloatArray, lat: FloatArray, a: IntArray, b: IntArray) -> FloatArray:
    """Differences between seeds `a` and `b` on a unit sphere, precise however close they are."""
    d_lon = lon[a] - lon[b]
    d_lon = np.radians(d_lon - 360 * np.round(d_lon / 360))
    lon_a, lon_b, lat_a, lat_b = map(np.radians, (lon[a], lon[b], lat[a], lat[b]))
    mean_lon, half_d_lon = lon_b + d_lon / 2, d_lon / 2
    mean_lat, half_d_lat = (lat_a + lat_b) / 2, (lat_a - lat_b) / 2
    # differences of sines and cosines as products, without cancellation
    d_cos_lat = -2 * np.sin(mean_lat) * np.sin(half_d_lat)
    d_cos_lon = -2 * np.sin(mean_lon) * np.sin(half_d_lon)
    d_sin_lon = 2 * np.cos(mean_lon) * np.sin(half_d_lon)
    sum_cos_lat = np.cos(lat_a) + np.cos(lat_b)
    # a1 * b1 - a2 * b2 = ((a1 - a2) * (b1 + b2) + (a1 + a2) * (b1 - b2)) / 2
    return np.column_stack(
        [
            (d_cos_lat * (np.cos(lon_a) + np.cos(lon_b)) + sum_cos_lat * d_cos_lon) / 2,
            (d_cos_lat * (np.sin(lon_a) + np.sin(lon_b)) + sum_cos_lat * d_sin_lon) / 2,
            2 * np.cos(mean_lat) * np.sin(half_d_lat),
        ]
    )


def _merge_duplicated_vertices(
    vertices: FloatArray, regions: list[list[int]]
) -> tuple[FloatArray, list[IntArray]]:
    """Merge (almost) identical vertices and drop their repetitions from regions."""
    # exact copies first: a flat facet of many cocircular seeds gives all its triangles one vertex,
    # and pairs of all of them would take quadratic memory
    unique_vertices, inverse = np.unique(vertices, axis=0, return_inverse=True)
    pairs = KDTree(unique_vertices).query_pairs(VERTEX_MERGE_THRESHOLD, output_type="ndarray")
    graph = coo_matrix(
        (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
        shape=(len(unique_vertices), len(unique_vertices)),
    )
    _, labels = connected_components(graph, directed=False)
    labels = labels.astype(np.int64)[inverse.reshape(-1)]
    _, representatives = np.unique(labels, return_index=True)

    merged_regions = []
    for region in regions:
        ring = labels[region]
        merged_regions.append(ring[ring != np.roll(ring, 1)])

    return vertices[representatives], merged_regions


def _split_edges_at_poles(
    vertices: FloatArray, regions: list[IntArray]
) -> tuple[FloatArray, list[IntArray]]:
    """
    Add a pole vertex to edges running through it.

    It happens for seeds mirrored across a meridian plane. Longitude is undefined on a pole, so a
    ring has to have a point there to follow the pole line.
    """
    for pole in POLES:
        region_sizes = np.array([len(region) for region in regions])
        a = vertices[np.concatenate(regions)]
        b = vertices[np.concatenate([np.roll(region, -1) for region in regions])]
        normals = np.cross(a, b)
        tolerance = POLE_THRESHOLD * np.linalg.norm(normals, axis=1)
        through_pole = (
            (np.abs(normals @ pole) <= tolerance)
            & (np.einsum("ij,ij->i", np.cross(a, pole), normals) > tolerance)
            & (np.einsum("ij,ij->i", np.cross(pole, b), normals) > tolerance)
        )
        if not through_pole.any():
            continue

        pole_index = len(vertices)
        vertices = np.vstack([vertices, pole])
        edge_region = np.repeat(np.arange(len(regions)), region_sizes)
        edge_position = np.arange(len(a)) - np.repeat(
            np.cumsum(region_sizes) - region_sizes, region_sizes
        )
        # backwards, so earlier positions in the same region stay valid
        for edge_id in np.flatnonzero(through_pole)[::-1]:
            region_id = edge_region[edge_id]
            regions[region_id] = np.insert(
                regions[region_id], edge_position[edge_id] + 1, pole_index
            )

    return vertices, regions


def _densify_edges(
    vertices: FloatArray,
    edge_starts: IntArray,
    edge_ends: IntArray,
    edge_seeds: FloatArray,
    max_angle: float,
) -> tuple[FloatArray, FloatArray, IntArray, IntArray]:
    """
    Interpolate edges along great circles.

    Points are placed at most `max_angle` apart and added where needed to keep seeds inside their
    own regions (see `_refine_segments`).

    Returns longitudes and latitudes of all points and, per edge, the offset of its first point and
    the number of its segments (an edge has `segments + 1` points).
    """
    a, b = vertices[edge_starts], vertices[edge_ends]
    angles = _angle(a, b)
    segments = np.maximum(np.ceil(angles / max_angle), 1).astype(np.int64)
    counts = segments + 1
    offsets = np.cumsum(counts) - counts

    point_edge = np.repeat(np.arange(len(segments)), counts)
    t = (np.arange(counts.sum()) - offsets[point_edge]) / segments[point_edge]
    theta = angles[point_edge]
    sin_theta = np.sin(theta)
    is_short = sin_theta < 1e-12
    sin_theta[is_short] = 1.0
    weight_a = np.where(is_short, 1 - t, np.sin((1 - t) * theta) / sin_theta)
    weight_b = np.where(is_short, t, np.sin(t * theta) / sin_theta)
    points = a[point_edge] * weight_a[:, None] + b[point_edge] * weight_b[:, None]
    points /= np.linalg.norm(points, axis=1, keepdims=True)

    lon, lat, point_edge = _refine_segments(points, point_edge, edge_seeds)
    counts = np.bincount(point_edge, minlength=len(segments))
    segments = counts - 1
    offsets = np.cumsum(counts) - counts

    # every edge ending at a vertex uses the same coordinates of it
    vertex_lon, vertex_lat = _xyz_to_lonlat(vertices)
    lon[offsets], lat[offsets] = vertex_lon[edge_starts], vertex_lat[edge_starts]
    lon[offsets + segments], lat[offsets + segments] = vertex_lon[edge_ends], vertex_lat[edge_ends]

    return lon, lat, offsets, segments


def _refine_segments(
    points: FloatArray, point_edge: IntArray, edge_seeds: FloatArray
) -> tuple[FloatArray, FloatArray, IntArray]:
    """
    Split segments that drift too far from their great circle in WGS84 coordinates.

    Consecutive points are joined with straight lines in longitude and latitude, which bend away
    from the great circle of an edge. A segment is halved until that drift (measured at its middle
    and quarters, as a line can cross the arc at its middle) is under an eighth of the distance
    between the seeds separated by the edge. Every seed is at least half of that distance from the
    edge, so all seeds stay inside their own regions, however close they are to each other. Regions
    next to the edge are usually not narrower than that distance either, also far from the seeds,
    so they don't cross each other (like the long, thin regions at the border of a dense grid of
    seeds, next to a pole). Edges between distant seeds keep their original resolution.

    Args:
        points (FloatArray): Points on a unit sphere, grouped by edge and ordered along it.
        point_edge (IntArray): Edge of each point.
        edge_seeds (FloatArray): The two seeds separated by each edge, shape (edges, 2, 3).

    Returns:
        Tuple[FloatArray, FloatArray, IntArray]: Longitudes, latitudes and edges of the points,
            with the added ones.
    """
    # in degrees also a lower bound of the distance in WGS84 coordinates
    half_seed_distance = np.degrees(_angle(edge_seeds[:, 0], edge_seeds[:, 1])) / 2
    lon, lat = _xyz_to_lonlat(points)
    to_check = np.flatnonzero(point_edge[:-1] == point_edge[1:])
    for _ in range(MAX_REFINEMENTS):
        start, end = to_check, to_check + 1
        edge = point_edge[start]
        middle = points[start] + points[end]
        middle /= np.linalg.norm(middle, axis=1, keepdims=True)
        middle_lon, middle_lat = _xyz_to_lonlat(middle)

        lon_step = (lon[end] - lon[start] + 180) % 360 - 180
        lat_step = lat[end] - lat[start]
        drift = np.zeros(len(start))
        for fraction, arc_point in (
            (0.25, points[start] + middle),
            (0.5, middle),
            (0.75, middle + points[end]),
        ):
            arc_lon, arc_lat = _xyz_to_lonlat(
                arc_point / np.linalg.norm(arc_point, axis=1)[:, None]
            )
            drift_lon = (arc_lon - lon[start] - lon_step * fraction + 180) % 360 - 180
            drift = np.maximum(
                drift, np.hypot(drift_lon, arc_lat - lat[start] - lat_step * fraction)
            )
        # a segment ending on a pole runs along a meridian: straight in WGS84 coordinates
        on_pole = (np.abs(lat[start]) == 90) | (np.abs(lat[end]) == 90)
        too_far = (drift > half_seed_distance[edge] / 4) & ~on_pole
        if not too_far.any():
            break

        # split segments start at the same points, moved by the points inserted before them
        split_start = start[too_far] + np.arange(too_far.sum())
        points = np.insert(points, end[too_far], middle[too_far], axis=0)
        lon = np.insert(lon, end[too_far], middle_lon[too_far])
        lat = np.insert(lat, end[too_far], middle_lat[too_far])
        point_edge = np.insert(point_edge, end[too_far], edge[too_far])
        to_check = np.column_stack([split_start, split_start + 1]).ravel()

    return lon, lat, point_edge


def _angle(a: FloatArray, b: FloatArray) -> FloatArray:
    """Angles between unit vectors, row by row."""
    angles: FloatArray = np.arctan2(
        np.linalg.norm(np.cross(a, b), axis=-1), np.einsum("...i,...i->...", a, b)
    )
    return angles


def _special_ring_to_geometry(
    lon: FloatArray, lat: FloatArray, orientation: float
) -> Union[Polygon, MultiPolygon]:
    """
    Map a ring touching a pole or crossing the antimeridian to a (multi)polygon.

    Args:
        lon (FloatArray): Longitudes of an open ring.
        lat (FloatArray): Latitudes of an open ring.
        orientation (float): 1 if the ring is counter-clockwise when looking at the sphere from
            outside, -1 otherwise.

    Returns:
        Union[Polygon, MultiPolygon]: Region split at the antimeridian.
    """
    on_pole = np.abs(lat) == 90
    first = int(np.argmin(on_pole))  # start the ring away from a pole
    lon, lat, on_pole = np.roll(lon, -first), np.roll(lat, -first), np.roll(on_pole, -first)

    # A point on a pole becomes a segment on the pole line, between the meridians the ring
    # arrives and leaves by, on the side of the region (on the left for counter-clockwise ring).
    points: list[tuple[float, float]] = []
    forced_steps: list[Optional[float]] = []
    for i in range(len(lon)):
        if not on_pole[i]:
            points.append((lon[i], lat[i]))
            forced_steps.append(None)
            continue
        lon_in, lon_out = lon[i - 1], lon[(i + 1) % len(lon)]
        pole_step = (lon_out - lon_in) % 360
        if pole_step and (orientation > 0) == (lat[i] > 0):
            pole_step -= 360
        points.extend([(lon_in, lat[i]), (lon_out, lat[i])])
        forced_steps.extend([None, pole_step])
    points.append(points[0])
    forced_steps.append(None)

    # walk the ring and cut it where it crosses the antimeridian
    pieces = [[points[0]]]
    total_wraps = 0
    for (lon_a, lat_a), (lon_b, lat_b), forced_step in zip(
        points[:-1], points[1:], forced_steps[1:]
    ):
        lon_step = (lon_b - lon_a + 180) % 360 - 180 if forced_step is None else forced_step
        wraps = round((lon_a + lon_step - lon_b) / 360)
        if wraps:
            crossing_lon = 180.0 * wraps
            crossing_lat = _antimeridian_crossing_latitude(lon_a, lat_a, lon_b, lat_b)
            pieces[-1].append((crossing_lon, crossing_lat))
            pieces.append([(-crossing_lon, crossing_lat)])
            total_wraps += wraps
        pieces[-1].append((lon_b, lat_b))

    if len(pieces) > 1:
        # the ring ends where it started: join the last piece with the first one
        pieces[0] = pieces.pop()[:-1] + pieces[0]

    pole_lat = 90.0 if total_wraps * orientation > 0 else -90.0
    polygons: list[Polygon] = []
    for piece in pieces:
        # a piece going from one side of the antimeridian to the other goes around a pole
        around_pole = piece[0][0] != piece[-1][0]
        shell = (
            [*piece, (piece[-1][0], pole_lat), (piece[0][0], pole_lat)] if around_pole else piece
        )
        if len(shell) >= 3:
            polygons.extend(_polygonal_parts(Polygon(shell)))

    return _merge_polygons(polygons)


def _antimeridian_crossing_latitude(
    lon_a: float, lat_a: float, lon_b: float, lat_b: float
) -> float:
    """Latitude where a segment crosses the antimeridian, the same for both of its directions."""
    (lon_east, lat_east), (lon_west, lat_west) = sorted(
        ((lon_a, lat_a), (lon_b, lat_b)), reverse=True
    )
    distance_east, distance_west = 180 - lon_east, lon_west + 180
    if distance_east + distance_west == 0:
        return lat_east
    return lat_east + (lat_west - lat_east) * distance_east / (distance_east + distance_west)


def _polygonal_parts(geometry: BaseGeometry) -> list[Polygon]:
    if not geometry.is_valid:
        geometry = shapely.make_valid(geometry)
    return [
        part
        for part in shapely.get_parts(shapely.get_parts(geometry))
        if isinstance(part, Polygon) and not part.is_empty
    ]


def _merge_polygons(polygons: list[Polygon]) -> Union[Polygon, MultiPolygon]:
    if not polygons:
        raise RuntimeError("Spherical Voronoi region has no area.")
    if len(polygons) == 1:
        return polygons[0]
    merged = shapely.union_all(polygons)
    return merged if isinstance(merged, (Polygon, MultiPolygon)) else MultiPolygon(polygons)


def _lonlat_to_xyz(lon: FloatArray, lat: FloatArray) -> FloatArray:
    lon, lat = np.radians(lon), np.radians(lat)
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def _xyz_to_lonlat(xyz: FloatArray) -> tuple[FloatArray, FloatArray]:
    horizontal = np.hypot(xyz[:, 0], xyz[:, 1])
    lon = np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))
    lat = np.degrees(np.arctan2(xyz[:, 2], horizontal))
    on_pole = horizontal < POLE_THRESHOLD
    lon[on_pole] = 0.0
    lat[on_pole] = np.copysign(90.0, xyz[on_pole, 2])
    return lon, lat
