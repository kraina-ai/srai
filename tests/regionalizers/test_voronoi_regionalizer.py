"""Voronoi regionalizer tests."""

from typing import Any, Union

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from scipy.spatial import ConvexHull
from shapely.geometry import Point, Polygon

from srai.constants import GEOMETRY_COLUMN, WGS84_CRS
from srai.geometry import merge_disjointed_gdf_geometries
from srai.neighbourhoods import AdjacencyNeighbourhood
from srai.regionalizers import VoronoiRegionalizer
from srai.regionalizers._spherical_voronoi import (
    EARTH_RADIUS_METERS,
    _antimeridian_crossing_latitude,
    _lonlat_to_xyz,
    _merge_duplicated_vertices,
    _xyz_to_lonlat,
    generate_voronoi_regions,
)


def _to_points(sphere_points: Any) -> list[Point]:
    lons, lats = _xyz_to_lonlat(sphere_points)
    return list(map(Point, lons, lats))


def get_random_points(number_of_points: int, seed: int) -> list[Point]:
    """Get random points sampled uniformly on a sphere."""
    vec = np.random.default_rng(seed=seed).standard_normal((number_of_points, 3))
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    return _to_points(vec)


def get_random_points_with_close_pairs(
    number_of_points: int, seed: int, distance_meters: float
) -> list[Point]:
    """Get random points and 20 more, each `distance_meters` away from one of them."""
    rng = np.random.default_rng(seed=seed)
    vec = rng.standard_normal((number_of_points, 3))
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    paired = vec[rng.choice(number_of_points, 20, replace=False)]
    direction = rng.standard_normal((20, 3))
    direction -= np.einsum("ij,ij->i", direction, paired)[:, None] * paired
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    angle = distance_meters / EARTH_RADIUS_METERS
    return _to_points(np.vstack([vec, paired * np.cos(angle) + direction * np.sin(angle)]))


def get_grid_points(lons: Any, lats: Any) -> list[Point]:
    """Get points on a regular grid."""
    return [Point(lon, lat) for lon in lons for lat in lats]


def assert_valid_tessellation(
    regions: gpd.GeoDataFrame, seeds: Union[gpd.GeoSeries, list[Point]], area: Polygon
) -> None:
    """Check that regions are valid, contain their seeds and cover the area without overlaps."""
    seeds = gpd.GeoSeries(seeds)
    assert sorted(regions.index) == sorted(seeds.index)
    assert regions.is_valid.all(), "Invalid geometries"
    covered = shapely.covers(regions.geometry.loc[seeds.index].values, seeds.values)
    assert covered.all(), f"Seeds outside of their regions: {seeds.index[~covered].to_list()}"
    union = regions.union_all()
    assert area.difference(union).area < 1e-6, "Result doesn't cover the area"
    # exactly shared boundaries are checked in test_neighbours_share_boundaries
    assert abs(shapely.area(regions.geometry.values).sum() - union.area) < 1e-6, "Regions overlap"


def test_empty_gdf_value_error(gdf_empty: gpd.GeoDataFrame) -> None:
    """Test checks if empty GeoDataFrames are disallowed."""
    with pytest.raises(ValueError):
        VoronoiRegionalizer(seeds=gdf_empty)


def test_no_crs_gdf_value_error(
    gdf_earth_poles: gpd.GeoDataFrame, gdf_no_crs: gpd.GeoDataFrame
) -> None:
    """Test checks if GeoDataFrames without crs are disallowed."""
    with pytest.raises(ValueError):
        vr = VoronoiRegionalizer(seeds=gdf_earth_poles)
        vr.transform(gdf=gdf_no_crs)


@pytest.mark.parametrize(  # type: ignore
    "duplicated_points",
    [
        [Point(0, 0), Point(0, 0)],
        [Point(0, 0), Point(0, 1e-7)],  # ~1 cm apart
        [Point(180, 10), Point(-180, 10)],  # the same point on the antimeridian
        [Point(0, 90), Point(45, 90)],  # the same point on the pole
    ],
)
def test_duplicate_seeds_value_error(duplicated_points: list[Point]) -> None:
    """Test checks if duplicate points are disallowed."""
    seeds_gdf = gpd.GeoDataFrame(
        {GEOMETRY_COLUMN: [*duplicated_points, Point(-1, -1), Point(2, 2), Point(30, -50)]},
        index=[1, 2, 3, 4, 5],
        crs=WGS84_CRS,
    )
    with pytest.raises(ValueError, match=r"Duplicate seeds present: \[1, 2\]"):
        VoronoiRegionalizer(seeds=seeds_gdf)


def test_seed_outside_earth_bounding_box_value_error() -> None:
    """Test checks if points outside Earth bounding box are disallowed."""
    with pytest.raises(ValueError):
        seeds = [Point(0, 0), Point(-1, -1), Point(2, 2), Point(200, 200)]
        VoronoiRegionalizer(seeds=seeds)


def test_single_seed_region() -> None:
    """Test checks if single seed is disallowed."""
    with pytest.raises(ValueError):
        seeds_gdf = gpd.GeoDataFrame(
            {GEOMETRY_COLUMN: [Point(0, 0)]},
            index=[1],
            crs=WGS84_CRS,
        )
        VoronoiRegionalizer(seeds=seeds_gdf)


def test_single_seed_algorithm_error() -> None:
    """Test checks if single seed is disallowed."""
    with pytest.raises(ValueError):
        generate_voronoi_regions(seeds=[Point(0, 0)], max_meters_between_points=10_000)


def test_seeds_on_great_circle_value_error() -> None:
    """Test checks if seeds lying on a single great circle are disallowed."""
    with pytest.raises(ValueError, match="single circle"):
        generate_voronoi_regions(seeds=[Point(lon, 0) for lon in (0, 10, 20, 30, 40)])


@pytest.mark.parametrize("center_first", [True, False])  # type: ignore
def test_seed_left_out_by_scipy_value_error(center_first: bool) -> None:
    """Test checks if a seed in a tight cluster, left out by scipy, is reported."""
    # the center of a 10 cm hexagon lies ~1e-16 off its plane, below the precision of scipy
    center = _lonlat_to_xyz(np.array([17.0]), np.array([51.0]))[0]
    east = np.cross([0.0, 0.0, 1.0], center)
    east /= np.linalg.norm(east)
    north = np.cross(center, east)
    angles = np.radians(np.arange(0, 360, 60))
    offsets = np.outer(np.cos(angles), east) + np.outer(np.sin(angles), north)
    hexagon = center + offsets * 0.1 / EARTH_RADIUS_METERS
    hexagon /= np.linalg.norm(hexagon, axis=1, keepdims=True)
    far_seeds = [Point(-100, 30), Point(60, -40), Point(150, 20), Point(-30, -70)]
    cluster = _to_points(hexagon)
    seeds = [*far_seeds, *cluster, *_to_points(center[None])]
    if center_first:
        seeds = seeds[-1:] + seeds[:-1]
    center_id = 0 if center_first else len(seeds) - 1
    with pytest.raises(ValueError, match=rf"own regions: \[{center_id}\]"):
        generate_voronoi_regions(seeds=seeds)


def test_non_positive_max_meters_between_points_value_error() -> None:
    """Test checks if the resolution has to be positive."""
    with pytest.raises(ValueError):
        generate_voronoi_regions(seeds=get_random_points(10, 0), max_meters_between_points=0)
    with pytest.raises(ValueError, match="must be positive"):
        VoronoiRegionalizer(seeds=get_random_points(10, 0), max_meters_between_points=-1)


def test_deprecated_multiprocessing_parameters(gdf_earth_poles: gpd.GeoDataFrame) -> None:
    """Test checks if multiprocessing parameters are deprecated."""
    with pytest.warns(FutureWarning):
        vr = VoronoiRegionalizer(seeds=gdf_earth_poles, num_of_multiprocessing_workers=2)
    assert vr.num_of_multiprocessing_workers == 2
    assert vr.multiprocessing_activation_threshold is None


def test_missing_and_empty_seeds_removed(earth_bbox: Polygon) -> None:
    """Test checks if missing and empty geometries are dropped from seeds."""
    points = get_random_points(6, 0)
    seeds_gdf = gpd.GeoDataFrame(
        {GEOMETRY_COLUMN: [None, *points, Point()]}, index=list("abcdefgh"), crs=WGS84_CRS
    )
    result_gdf = VoronoiRegionalizer(seeds=seeds_gdf).transform()
    assert_valid_tessellation(result_gdf, gpd.GeoSeries(points, index=list("bcdefg")), earth_bbox)


def test_list_seeds_parsed_like_gdf(earth_bbox: Polygon) -> None:
    """Test checks if a list of seeds drops missing ones and keeps positions as region ids."""
    points = get_random_points(6, 0)
    multi_point = shapely.MultiPoint([(10, 10), (12, 12)])
    seeds = [None, *points[:3], Point(), multi_point, *points[3:]]
    result_gdf = VoronoiRegionalizer(seeds=seeds).transform()
    expected_seeds = gpd.GeoSeries(
        [*points[:3], multi_point.centroid, *points[3:]], index=[1, 2, 3, 5, 6, 7, 8]
    )
    assert_valid_tessellation(result_gdf, expected_seeds, earth_bbox)


@pytest.mark.parametrize(  # type: ignore
    "index,repeated",
    [([0, 0, 1, 2, 3], "0"), ([np.nan, np.nan, 1.0, 2.0, 3.0], "nan")],
)
def test_repeated_index_value_error(index: list[float], repeated: str) -> None:
    """Test checks if seeds with a repeated index value are disallowed."""
    seeds_gdf = gpd.GeoDataFrame(
        {GEOMETRY_COLUMN: get_random_points(5, 0)}, index=index, crs=WGS84_CRS
    )
    with pytest.raises(ValueError, match=rf"repeated values: \[{repeated}\]"):
        VoronoiRegionalizer(seeds=seeds_gdf)


@pytest.mark.parametrize(  # type: ignore
    "index",
    [
        pd.Index([None, np.nan, 1.0, 2.0, 3.0], dtype=object),
        pd.Index([(None, "a"), (np.nan, "a"), (1, "b"), (2, "c"), (3, "d")], tupleize_cols=False),
        pd.MultiIndex.from_tuples([("a", 1), ("a", 2), ("b", 1), ("b", 2), ("c", 1)]),
    ],
)
def test_distinct_index_labels_kept(index: pd.Index) -> None:
    """Test checks if index labels stay distinct (None and NaN, tuples, MultiIndex as tuples)."""
    seeds_gdf = gpd.GeoDataFrame(
        {GEOMETRY_COLUMN: get_random_points(5, 0)}, index=index, crs=WGS84_CRS
    )
    result_gdf = VoronoiRegionalizer(seeds=seeds_gdf).transform()
    assert result_gdf.index.is_unique
    assert sorted(map(repr, result_gdf.index)) == sorted(map(repr, index))


def test_many_copies_of_a_vertex_merged() -> None:
    """Test checks if copies of a vertex from a flat qhull facet merge in linear memory."""
    copies = 20_000  # all their pairs would take over 3 GB
    vertices = np.vstack([np.tile([0.0, 0.0, -1.0], (copies, 1)), np.eye(3)[:2]])
    regions = [[copies, copies + 1, i, (i + 1) % copies] for i in range(copies)]
    merged_vertices, merged_regions = _merge_duplicated_vertices(vertices, regions)
    assert len(merged_vertices) == 3
    assert all(len(region) == 3 for region in merged_regions)


def test_gdf_seeds_type_error() -> None:
    """Test checks if a GeoDataFrame passed directly to the algorithm is disallowed."""
    seeds_gdf = gpd.GeoDataFrame(geometry=get_random_points(5, 0), crs=WGS84_CRS)
    with pytest.raises(TypeError, match="list of points"):
        generate_voronoi_regions(seeds=seeds_gdf)


def test_non_point_seeds_value_error() -> None:
    """Test checks if seeds passed directly to the algorithm have to be points."""
    seeds = [*get_random_points(5, 0), Point(), shapely.MultiPoint([(1, 1), (2, 2)])]
    with pytest.raises(ValueError, match=r"non-empty points: \[5, 6\]"):
        generate_voronoi_regions(seeds=seeds)


@pytest.mark.parametrize(  # type: ignore
    "max_meters_between_points",
    [100_000, 10_000, 1_000, 500],
)
def test_regions_edge_resolution(
    max_meters_between_points: int,
    gdf_earth_poles: gpd.GeoDataFrame,
    earth_bbox: Polygon,
) -> None:
    """Test checks if regions with different resolution are generated correctly."""
    vr = VoronoiRegionalizer(
        seeds=gdf_earth_poles, max_meters_between_points=max_meters_between_points
    )
    result_gdf = vr.transform()
    assert_valid_tessellation(result_gdf, gdf_earth_poles.geometry, earth_bbox)


@pytest.mark.parametrize(  # type: ignore
    "random_points,seed",
    [(10, 0), (1_000, 0), (10_000, 0), *((100, seed) for seed in range(10))],
)
def test_multiple_seeds_regions(random_points: int, seed: int, earth_bbox: Polygon) -> None:
    """Test checks if regions are generated correctly, also around the poles."""
    seeds = get_random_points(random_points, seed)
    result_gdf = VoronoiRegionalizer(seeds=seeds).transform()
    assert_valid_tessellation(result_gdf, seeds, earth_bbox)


@pytest.mark.parametrize(  # type: ignore
    "seeds",
    [
        get_grid_points(np.arange(14, 24.01, 0.5), np.arange(49, 55.01, 0.5)),
        get_grid_points(np.arange(-3, 3.01, 0.5), np.arange(-3, 3.01, 0.5)),
        get_grid_points(
            [*np.arange(177, 180.01, 0.5), *np.arange(-179.5, -176.9, 0.5)],
            np.arange(-2, 2.01, 0.5),
        ),
        get_grid_points(np.arange(-180, 180, 10), np.arange(-80, 80.01, 10)),
    ],
    ids=["poland", "null_island", "antimeridian", "global"],
)
def test_regular_grid_seeds(seeds: list[Point], earth_bbox: Polygon) -> None:
    """Test checks if cocircular seeds are evaluated correctly."""
    result_gdf = VoronoiRegionalizer(seeds=seeds).transform()
    assert_valid_tessellation(result_gdf, seeds, earth_bbox)


@pytest.mark.parametrize("step_meters", [1, 10, 100])  # type: ignore
def test_dense_projected_grid(step_meters: float, earth_bbox: Polygon) -> None:
    """Test checks a dense grid: long, thin regions at its border can't cross next to the pole."""
    xs, ys = np.meshgrid(
        500_000 + step_meters * np.arange(20), 400_000 + step_meters * np.arange(20)
    )
    seeds = gpd.GeoSeries(gpd.points_from_xy(xs.ravel(), ys.ravel()), crs=2180).to_crs(WGS84_CRS)
    result_gdf = VoronoiRegionalizer(seeds=list(seeds)).transform()
    assert_valid_tessellation(result_gdf, list(seeds), earth_bbox)
    # only regions crossing the antimeridian are split, without folded parts
    parts = shapely.get_parts(result_gdf.geometry[result_gdf.geom_type == "MultiPolygon"].values)
    bounds = shapely.bounds(parts)
    assert ((np.abs(bounds[:, 0]) == 180) | (np.abs(bounds[:, 2]) == 180)).all()


def test_line_crossing_edge_at_its_middle(earth_bbox: Polygon) -> None:
    """Test checks a segment matching its great circle in the middle, but not between."""
    seeds = [
        Point(-22.214652491779, -20.697251623840),
        Point(-22.200655407427, -20.712370202714),
        Point(-90, -44.99),
        Point(157.799344592573, 20.712370202714),
    ]
    result_gdf = VoronoiRegionalizer(seeds=seeds, max_meters_between_points=20_000_000).transform()
    assert_valid_tessellation(result_gdf, seeds, earth_bbox)


def test_edge_through_pole(earth_bbox: Polygon) -> None:
    """Test checks if a region boundary going exactly through a pole is evaluated correctly."""
    seeds = [Point(0, 50), Point(180, 50), Point(90, -30), Point(-90, -30)]
    result_gdf = VoronoiRegionalizer(seeds=seeds).transform()
    assert_valid_tessellation(result_gdf, seeds, earth_bbox)


@pytest.mark.parametrize("span_degrees", [0.1, 0.01, 0.001])  # type: ignore
def test_tight_cluster_of_seeds(span_degrees: float, earth_bbox: Polygon) -> None:
    """Test checks if seeds clustered in a small area are evaluated correctly."""
    offsets = np.random.default_rng(seed=0).uniform(0, span_degrees, (6, 2))
    seeds = [Point(17 + x, 51 + y) for x, y in offsets]
    result_gdf = VoronoiRegionalizer(seeds=seeds).transform()
    assert_valid_tessellation(result_gdf, seeds, earth_bbox)


@pytest.mark.parametrize(  # type: ignore
    "distance_meters,seed",
    [(100, 0), (10, 0), (1, 0), (0.07, 0), *((0.1, seed) for seed in range(1, 6))],
)
def test_close_seeds(distance_meters: float, seed: int, earth_bbox: Polygon) -> None:
    """Test checks if seeds from 100 m to 7 cm apart lie in their own regions."""
    seeds = get_random_points_with_close_pairs(200, seed, distance_meters)
    result_gdf = VoronoiRegionalizer(seeds=seeds).transform()
    assert_valid_tessellation(result_gdf, seeds, earth_bbox)


SEVEN_CM_IN_DEGREES = np.degrees(0.07 / EARTH_RADIUS_METERS)


@pytest.mark.parametrize(  # type: ignore
    "close_seeds",
    [
        [Point(18.0, 54.0), Point(18.000001, 54.000001)],
        [Point(180 - SEVEN_CM_IN_DEGREES / 2, 10), Point(-180 + SEVEN_CM_IN_DEGREES / 2, 10)],
        [Point(10, 90 - SEVEN_CM_IN_DEGREES), Point(130, 90 - SEVEN_CM_IN_DEGREES)],
        [Point(10, 90), Point(10, 90 - 2 * SEVEN_CM_IN_DEGREES)],
        [Point(-45, -90 + SEVEN_CM_IN_DEGREES), Point(-45, -90 + 2.2 * SEVEN_CM_IN_DEGREES)],
    ],
)
def test_close_seeds_special_positions(close_seeds: list[Point], earth_bbox: Polygon) -> None:
    """Test checks close seeds next to very long edges, on the antimeridian and at the poles."""
    seeds = [*close_seeds, Point(-60, -30), Point(100, -20), Point(160, 70)]
    result_gdf = VoronoiRegionalizer(seeds=seeds).transform()
    assert_valid_tessellation(result_gdf, seeds, earth_bbox)


@pytest.mark.parametrize(  # type: ignore
    "segment,expected_latitude",
    [
        ((179.0, 10.0, -179.0, 20.0), 15.0),
        ((179.5, -40.0, -178.5, -80.0), -50.0),
        ((180.0, 10.0, -180.0, 20.0), 10.0),
    ],
)
def test_antimeridian_crossing_latitude(
    segment: tuple[float, float, float, float], expected_latitude: float
) -> None:
    """Test checks if neighbouring regions cut their shared edge at the same latitude."""
    lon_a, lat_a, lon_b, lat_b = segment
    forward = _antimeridian_crossing_latitude(lon_a, lat_a, lon_b, lat_b)
    assert forward == _antimeridian_crossing_latitude(lon_b, lat_b, lon_a, lat_a)
    assert forward == pytest.approx(expected_latitude)


def test_neighbours_share_boundaries() -> None:
    """Test checks if neighbouring regions touch, as in the Delaunay triangulation of seeds."""
    seeds = get_random_points(200, 0)
    result_gdf = VoronoiRegionalizer(seeds=seeds).transform()

    sphere_points = _lonlat_to_xyz(*shapely.get_coordinates(seeds).T)
    expected_neighbours: dict[int, set[int]] = {idx: set() for idx in range(len(seeds))}
    for simplex in ConvexHull(sphere_points).simplices:
        for idx in simplex:
            expected_neighbours[idx].update(simplex[simplex != idx].tolist())

    neighbourhood = AdjacencyNeighbourhood(result_gdf)
    for idx, neighbours in expected_neighbours.items():
        assert neighbourhood.get_neighbours(idx) == neighbours, f"Wrong neighbours of {idx}"


def test_four_close_seed_region(gdf_earth_bbox: gpd.GeoDataFrame, earth_bbox: Polygon) -> None:
    """Test checks if four close seeds are properly evaluated."""
    seeds_gdf = gpd.GeoDataFrame(
        {
            GEOMETRY_COLUMN: [
                Point(17.014997869227177, 51.09919872601259),
                Point(16.935542631959215, 51.09380600286582),
                Point(16.900425, 51.1162552343),
                Point(16.932700, 51.166251),
            ]
        },
        index=[1, 2, 3, 4],
        crs=WGS84_CRS,
    )
    vr = VoronoiRegionalizer(seeds=seeds_gdf)
    result_gdf = vr.transform(gdf=gdf_earth_bbox)
    assert_valid_tessellation(result_gdf, seeds_gdf.geometry, earth_bbox)


def test_default_parameter(gdf_earth_poles: gpd.GeoDataFrame, earth_bbox: Polygon) -> None:
    """Test checks if regions are generated correctly with a default mask."""
    vr = VoronoiRegionalizer(seeds=gdf_earth_poles)
    result_gdf = vr.transform(gdf=None)
    assert_valid_tessellation(result_gdf, gdf_earth_poles.geometry, earth_bbox)


@pytest.mark.parametrize(  # type: ignore
    "gdf_fixture",
    [
        "gdf_multipolygon",
        "gdf_poland",
        "gdf_earth_bbox",
    ],
)
def test_clipping_parameter(
    gdf_fixture: str,
    request: Any,
) -> None:
    """Test checks if regions are clipped correctly with a provided mask."""
    gdf: gpd.GeoDataFrame = request.getfixturevalue(gdf_fixture)
    gdf_earth_poles: gpd.GeoDataFrame = request.getfixturevalue("gdf_earth_poles")
    vr = VoronoiRegionalizer(seeds=gdf_earth_poles)
    result_gdf = vr.transform(gdf=gdf)
    assert merge_disjointed_gdf_geometries(result_gdf).difference(gdf.iloc[0].geometry).is_empty
