"""Spatial splitting tests."""

import re
import warnings
from enum import Enum
from itertools import starmap
from typing import Any, Optional, Union

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
import pytest
import shapely
from pyproj import Geod
from shapely import GeometryCollection, LineString, MultiPolygon, Point, Polygon, STRtree, box
from shapely.geometry.base import BaseGeometry
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score

from srai.constants import WGS84_CRS
from srai.spatial_split import _inputs, spatial_kfold, spatial_split, train_test_spatial_split
from srai.spatial_split._engine import split_groups
from srai.spatial_split._inputs import get_groups, parse_points, parse_target

H3_RESOLUTION = 6


def get_clustered_points_gdf(number_of_points: int = 2000, seed: int = 42) -> gpd.GeoDataFrame:
    """Get random points grouped in clusters of different sizes."""
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-0.5, 0.5, size=(40, 2))
    weights = 1 / np.arange(1, 41)
    weights /= weights.sum()
    cluster = rng.choice(40, size=number_of_points, p=weights)
    xy = centers[cluster] + rng.normal(0, 0.02, size=(number_of_points, 2))
    target = rng.lognormal(size=number_of_points) * (1 + cluster / 40)

    return gpd.GeoDataFrame(
        {"target": target, "target_cat": np.where(target > 2, "high", "low")},
        geometry=gpd.points_from_xy(xy[:, 0], xy[:, 1], crs=WGS84_CRS),
    )


def get_grid_regions(cells_per_side: int = 10) -> gpd.GeoSeries:
    """Get square grid covering all clustered points."""
    edges = np.linspace(-1, 1, cells_per_side + 1)
    return gpd.GeoSeries(
        [
            box(x_min, y_min, x_max, y_max)
            for x_min, x_max in zip(edges[:-1], edges[1:])
            for y_min, y_max in zip(edges[:-1], edges[1:])
        ],
        crs=WGS84_CRS,
    )


def get_h3_cells(points: gpd.GeoDataFrame, resolution: int = H3_RESOLUTION) -> np.ndarray:
    """Get H3 cell for each point."""
    return np.array([h3.latlng_to_cell(pt.y, pt.x, resolution) for pt in points.geometry])


def assert_partition(splits: list[np.ndarray], length: int) -> None:
    """Assert that each position is in exactly one split."""
    assert np.array_equal(np.sort(np.concatenate(splits)), np.arange(length))
    for split in splits:
        assert np.array_equal(split, np.sort(split))


def assert_disjoint_groups(splits: list[np.ndarray], groups: np.ndarray) -> None:
    """Assert that no group is shared between the splits."""
    groups_per_split = [set(groups[split]) for split in splits]
    assert sum(map(len, groups_per_split)) == len(set(groups))


def get_folds_or_splits(function_name: str, points: Any, **params: Any) -> list[np.ndarray]:
    """Get 4 equal splits from the selected function."""
    # Regions are checked directly, clusters are tested separately
    params = {"random_state": 0, "verbose": False, "keep_clusters": False} | params
    if "regions" not in params:
        params["h3_resolution"] = 7
    if function_name == "spatial_split":
        return spatial_split(points, [0.25] * 4, **params)
    return [test for _, test in spatial_kfold(points, 4, **params)]


def get_summary(
    points: gpd.GeoDataFrame,
    ratios: list[float],
    target: Any = None,
    categorical: bool = False,
    n_bins: int = 7,
    verbose: bool = False,
) -> tuple[list[np.ndarray], pd.DataFrame]:
    """Get splits by H3 cells and the summary per bucket from the engine."""
    splits, summary = split_groups(
        groups=get_groups(
            parse_points(points.geometry),
            None,
            H3_RESOLUTION,
            keep_clusters=False,
            cluster_distance=None,
            ratios=ratios,
            verbose=False,
        ),
        target=parse_target(points, target, categorical),
        ratios={f"split_{i}": ratio for i, ratio in enumerate(ratios)},
        n_bins=n_bins,
        categorical=categorical,
        random_state=0,
        verbose=verbose,
    )
    return list(splits.values()), summary


def are_equal(first: list[np.ndarray], second: list[np.ndarray]) -> bool:
    """Check if all splits are the same."""
    return len(first) == len(second) and all(starmap(np.array_equal, zip(first, second)))


class Level(Enum):
    """Categories that cannot be compared."""

    LOW = 1
    HIGH = 2


@pytest.fixture  # type: ignore
def points() -> gpd.GeoDataFrame:
    """Get points GeoDataFrame."""
    return get_clustered_points_gdf()


# Splits into named datasets


@pytest.mark.parametrize("n_bins", [3, 7, 10])  # type: ignore
@pytest.mark.parametrize("target", [None, "target", "target_cat"])  # type: ignore
@pytest.mark.parametrize("ratios", [[0.8, 0.2], [0.5, 0.5], [0.6, 0.2, 0.2]])  # type: ignore
def test_spatial_splits(n_bins: int, target: Optional[str], ratios: list[float]) -> None:
    """Test if points are split with expected ratios in each bucket."""
    if target == "target_cat" and n_bins > 3:
        pytest.skip("No need to test categorical target for different n_bins.")

    rng = np.random.default_rng(0)
    uniform_points = gpd.GeoDataFrame(
        {
            "target": rng.standard_normal(100_000),
            "target_cat": rng.choice(["A", "B", "C", "D"], size=100_000),
        },
        geometry=gpd.points_from_xy(*rng.uniform(-1, 1, size=(2, 100_000)), crs=WGS84_CRS),
    )

    splits, summary = get_summary(
        uniform_points, ratios, target=target, categorical=target == "target_cat", n_bins=n_bins
    )

    assert len(splits) == len(ratios)
    assert_partition(splits, 100_000)
    assert_disjoint_groups(splits, get_h3_cells(uniform_points))

    names = [f"split_{i}" for i in range(len(ratios))]
    assert summary.columns.to_list() == [
        "bucket",
        *(f"{name}_ratio" for name in names),
        *(f"{name}_ratio_difference" for name in names),
        *(f"{name}_points" for name in names),
    ]
    assert summary.filter(like="_points").to_numpy().sum() == 100_000
    assert (summary.filter(like="_ratio_difference").abs() < 0.01).all(axis=None)


@pytest.mark.parametrize("input_type", ["series", "list", "coordinates"])  # type: ignore
def test_named_splits_accept_any_points_and_target(
    points: gpd.GeoDataFrame, input_type: str
) -> None:
    """Test if the output doesn't depend on the type of the input."""
    params: dict[str, Any] = dict(h3_resolution=6, random_state=42, verbose=False)
    expected_train, expected_test = train_test_spatial_split(
        points, target_column="target", **params
    )

    points_input: Any = {
        "series": points.geometry,
        "list": points.geometry.to_list(),
        "coordinates": list(zip(points.geometry.x, points.geometry.y)),
    }[input_type]
    target: Any = points["target"].to_numpy()
    if input_type != "series":
        target = target.tolist()
    train, test = train_test_spatial_split(points_input, target_column=target, **params)

    assert isinstance(train, gpd.GeoSeries)
    assert train.to_list() == expected_train.geometry.to_list()
    if input_type == "coordinates":
        assert train.crs == WGS84_CRS
    assert train.index.equals(expected_train.index)
    assert test.index.equals(expected_test.index)


# Splits into N datasets


@pytest.mark.parametrize(
    "input_type", ["gdf", "series", "list", "generator", "tuples", "lists", "array", "zip"]
)  # type: ignore
@pytest.mark.parametrize("target_type", [None, "list", "numpy", "series"])  # type: ignore
@pytest.mark.parametrize("ratios", [[0.8, 0.2], [0.7, 0.1, 0.2], [0.25] * 4])  # type: ignore
def test_spatial_split(
    points: gpd.GeoDataFrame, input_type: str, target_type: Optional[str], ratios: list[float]
) -> None:
    """Test splitting into N splits for different inputs."""
    points_input: Any = {
        "gdf": points,
        "series": points.geometry,
        "list": points.geometry.to_list(),
        "generator": iter(points.geometry),
        "tuples": list(zip(points.geometry.x, points.geometry.y)),
        "lists": points.get_coordinates().to_numpy().tolist(),
        "array": points.get_coordinates().to_numpy(),
        "zip": zip(points.geometry.x, points.geometry.y),
    }[input_type]
    target: Any = {
        None: None,
        "list": points["target"].to_list(),
        "numpy": points["target"].to_numpy(),
        # index not related to the points
        "series": points["target"].set_axis(points.index[::-1]),
    }[target_type]

    params: dict[str, Any] = dict(
        h3_resolution=H3_RESOLUTION, random_state=42, verbose=False, keep_clusters=False
    )
    splits = spatial_split(points_input, ratios, target=target, **params)

    assert len(splits) == len(ratios)
    assert_partition(splits, len(points))
    assert_disjoint_groups(splits, get_h3_cells(points))
    for split, ratio in zip(splits, ratios):
        assert len(split) / len(points) == pytest.approx(ratio, abs=0.03)

    expected = spatial_split(points, ratios, target="target" if target_type else None, **params)
    for split, expected_split in zip(splits, expected):
        assert np.array_equal(split, expected_split)


def test_random_state(points: gpd.GeoDataFrame) -> None:
    """Test if random state controls the output."""
    first, second, other = (
        spatial_split(
            points, [0.5, 0.5], h3_resolution=H3_RESOLUTION, random_state=seed, verbose=False
        )
        for seed in (1, 1, 2)
    )
    assert np.array_equal(first[0], second[0])
    assert not np.array_equal(first[0], other[0])


@pytest.mark.parametrize("function_name", ["spatial_split", "spatial_kfold"])  # type: ignore
@pytest.mark.parametrize("categorical", [True, False])  # type: ignore
def test_stratification(points: gpd.GeoDataFrame, function_name: str, categorical: bool) -> None:
    """Test if target has the same distribution in all splits."""
    # Target depends on the location
    target = (points.geometry.x * 100).round().to_numpy()
    if categorical:
        target = np.where(target > 0, "east", "west")
    buckets = pd.Series(target) if categorical else pd.qcut(pd.Series(target), 5, labels=False)

    def _get_max_difference(splits: list[np.ndarray]) -> float:
        expected = buckets.value_counts(normalize=True)
        differences = [
            buckets[split].value_counts(normalize=True).sub(expected, fill_value=0).abs().max()
            for split in splits
        ]
        return float(max(differences))

    stratified = get_folds_or_splits(
        function_name, points, target=target, categorical=categorical, n_bins=5
    )
    not_stratified = get_folds_or_splits(function_name, points)

    assert _get_max_difference(stratified) < 0.03
    assert _get_max_difference(not_stratified) > 2 * _get_max_difference(stratified)


@pytest.mark.parametrize("function_name", ["spatial_split", "spatial_kfold"])  # type: ignore
def test_parameters_are_used(points: gpd.GeoDataFrame, function_name: str) -> None:
    """Test if parameters change the result."""
    results = [
        get_folds_or_splits(function_name, points, target="target", **params)
        for params in (
            {},
            {"n_bins": 2},
            {"random_state": 1},
            # each value is a separate category
            {"categorical": True},
        )
    ]
    for i, result in enumerate(results):
        for other in results[i + 1 :]:
            assert not are_equal(result, other)

    assert are_equal(results[0], get_folds_or_splits(function_name, points, target="target"))


def test_summary(points: gpd.GeoDataFrame, capsys: pytest.CaptureFixture[str]) -> None:
    """Test if returned and printed statistics are correct."""
    splits, table = get_summary(
        points, [0.7, 0.3], target="target_cat", categorical=True, verbose=True
    )

    assert table["bucket"].to_list() == ["high", "low"]
    for i, (split, ratio) in enumerate(zip(splits, (0.7, 0.3))):
        name = f"split_{i}"
        bucket_points = table["bucket"].map(points["target_cat"].iloc[split].value_counts())
        bucket_ratios = bucket_points / table["bucket"].map(points["target_cat"].value_counts())
        assert table[f"{name}_points"].to_list() == bucket_points.to_list()
        assert table[f"{name}_ratio"].to_list() == pytest.approx(bucket_ratios, abs=1e-5)
        assert table[f"{name}_ratio_difference"].to_list() == pytest.approx(
            ratio - bucket_ratios, abs=2e-5
        )

    output = capsys.readouterr().out
    assert f"split_0: {len(set(get_h3_cells(points.iloc[splits[0]])))} regions" in output
    assert f"({len(splits[1])} points)" in output
    actual_ratios = {
        f"split_{i}": round(len(split) / len(points), 3) for i, split in enumerate(splits)
    }
    assert f"Actual ratios: {actual_ratios}" in output


@pytest.mark.parametrize("as_gdf", [True, False])  # type: ignore
def test_return_points(points: gpd.GeoDataFrame, as_gdf: bool) -> None:
    """Test if points are returned instead of positions."""
    points_input = points if as_gdf else points.geometry
    params: dict[str, Any] = dict(h3_resolution=H3_RESOLUTION, random_state=0, verbose=False)
    positions = spatial_split(points_input, [0.7, 0.1, 0.2], **params)
    splits = spatial_split(points_input, [0.7, 0.1, 0.2], return_points=True, **params)

    assert len(splits) == 3
    for split, split_positions in zip(splits, positions):
        assert type(split) is type(points_input)
        assert split.equals(points_input.iloc[split_positions])


# Custom regions


@pytest.mark.parametrize("as_gdf", [True, False])  # type: ignore
@pytest.mark.parametrize("crs", [WGS84_CRS, 3857, None])  # type: ignore
def test_custom_regions(
    points: gpd.GeoDataFrame, as_gdf: bool, crs: Optional[Union[str, int]]
) -> None:
    """Test splitting by custom geometries."""
    grid = get_grid_regions()
    groups = np.array(
        [next(i for i, g in enumerate(grid) if g.intersects(p)) for p in points.geometry]
    )

    regions = gpd.GeoSeries(grid.to_numpy()) if crs is None else grid.to_crs(crs)
    regions.index = [f"region_{i % 3}" for i in range(len(regions))]
    if as_gdf:
        regions = gpd.GeoDataFrame({"name": "x"}, index=regions.index, geometry=regions)

    splits = spatial_split(
        points,
        [0.5, 0.3, 0.2],
        regions=regions,
        target="target",
        random_state=0,
        verbose=False,
        keep_clusters=False,
    )

    assert_partition(splits, len(points))
    assert_disjoint_groups(splits, groups)

    expected = spatial_split(
        points,
        [0.5, 0.3, 0.2],
        regions=grid,
        target="target",
        random_state=0,
        verbose=False,
        keep_clusters=False,
    )
    assert are_equal(splits, expected)

    train, test = train_test_spatial_split(
        points,
        regions=regions,
        target_column="target",
        random_state=0,
        verbose=False,
        keep_clusters=False,
    )
    assert_disjoint_groups([train.index.to_numpy(), test.index.to_numpy()], groups)


def test_points_on_shared_border() -> None:
    """Test if points intersecting multiple regions are assigned to the first one."""
    points = [Point(0.5, 0.5), Point(1, 0.5), Point(1.5, 0.5), Point(1, 1)]
    regions = gpd.GeoSeries([box(0, 0, 1, 1), box(1, 0, 2, 1)], crs=WGS84_CRS)
    splits = spatial_split(points, [0.5, 0.5], regions=regions, random_state=0, verbose=False)
    assert sorted(split.tolist() for split in splits) == [[0, 1, 3], [2]]


@pytest.mark.parametrize(
    "other_region",
    [
        pytest.param(box(0, 0, 1, 1), id="duplicate"),
        pytest.param(box(0.2, 0.2, 0.4, 0.4), id="contained"),
        pytest.param(box(0.2, 0.2, 0.2005, 0.2005), id="small"),
        pytest.param(box(-5, -5, 5, 5), id="containing"),
        pytest.param(box(0.9, 0.9, 5, 5), id="overlapping"),
        pytest.param(MultiPolygon([box(8, 8, 9, 9), box(0.9, 0, 2, 1)]), id="multipolygon"),
        pytest.param(
            GeometryCollection([Point(8, 8), LineString([(5, 5), (6, 6)]), box(0.9, 0, 2, 1)]),
            id="collection",
        ),
        pytest.param(Polygon([(0.5, 0), (3, 2), (3, 0), (0.5, 2)]), id="invalid"),
    ],
)  # type: ignore
@pytest.mark.parametrize("function_name", ["spatial_split", "spatial_kfold"])  # type: ignore
def test_overlapping_regions(other_region: BaseGeometry, function_name: str) -> None:
    """Test if overlapping regions raise an error, even if there are no points in common."""
    regions = gpd.GeoSeries([box(6, 6, 7, 7), box(0, 0, 1, 1), other_region], crs=WGS84_CRS)
    points = [region.representative_point() for region in regions]
    with pytest.raises(ValueError, match="overlapping regions at positions: 1 and 2"):
        get_folds_or_splits(function_name, points, regions=regions)


@pytest.mark.parametrize(
    "other_region",
    [
        pytest.param(box(1, 0, 2, 1), id="border"),
        pytest.param(box(1, 1, 2, 2), id="corner"),
        pytest.param(box(1 - 1e-9, 0, 2, 1), id="limited precision"),
        pytest.param(box(-1, -1, 2, 2) - box(0, 0, 1, 1), id="hole"),
        pytest.param(Polygon([(1, 0), (2, 1), (2, 0), (1, 1)]), id="invalid"),
        pytest.param(
            GeometryCollection([LineString([(0, 0), (1, 1)]), box(1, 0, 2, 1)]), id="collection"
        ),
        pytest.param(None, id="missing"),
        pytest.param(Polygon(), id="empty"),
    ],
)  # type: ignore
def test_disjoint_regions(other_region: Optional[BaseGeometry]) -> None:
    """Test if regions that only share borders can be used."""
    regions = gpd.GeoSeries([box(0, 0, 1, 1), other_region, box(6, 6, 7, 7)], crs=WGS84_CRS)
    points = [Point(0.5, 0.2), Point(6.5, 6.5)]
    splits = spatial_split(points, [0.5, 0.5], regions=regions, random_state=0, verbose=False)
    assert sorted(split.tolist() for split in splits) == [[0], [1]]


def test_points_outside_regions(points: gpd.GeoDataFrame) -> None:
    """Test if points outside of the regions raise an error."""
    with pytest.raises(ValueError, match="outside of the provided regions"):
        spatial_split(points, [0.5, 0.5], regions=get_grid_regions().iloc[:50], verbose=False)


def test_h3_resolution_as_regions(points: gpd.GeoDataFrame) -> None:
    """Test if H3 resolution can be passed positionally as regions."""
    params: dict[str, Any] = dict(random_state=0, verbose=False)
    assert are_equal(
        spatial_split(points, [0.8, 0.2], 6, **params),
        spatial_split(points, [0.8, 0.2], h3_resolution=6, **params),
    )
    assert are_equal(
        [test for _, test in spatial_kfold(points, 3, 6, **params)],
        [test for _, test in spatial_kfold(points, 3, h3_resolution=6, **params)],
    )
    train, _ = train_test_spatial_split(points, 6, **params)
    expected, _ = train_test_spatial_split(points, h3_resolution=6, **params)
    assert train.index.equals(expected.index)


@pytest.mark.parametrize(
    "grouping",
    [
        {},
        {"regions": get_grid_regions(), "h3_resolution": 6},
        {"regions": 6, "h3_resolution": 6},
        {"regions": "8"},
        {"regions": True},
        {"h3_resolution": True},
        {"h3_resolution": 16},
        {"h3_resolution": 6.0},
    ],
)  # type: ignore
def test_wrong_grouping(points: gpd.GeoDataFrame, grouping: dict[str, Any]) -> None:
    """Test if exactly one valid way of grouping the points is required."""
    with pytest.raises(ValueError, match="h3_resolution"):
        train_test_spatial_split(points, verbose=False, **grouping)


# K-Folds


@pytest.mark.parametrize("n_splits", [2, 5, 10])  # type: ignore
@pytest.mark.parametrize("target", [None, "target", "target_cat"])  # type: ignore
@pytest.mark.parametrize("custom_regions", [True, False])  # type: ignore
def test_kfold(
    points: gpd.GeoDataFrame, n_splits: int, target: Optional[str], custom_regions: bool
) -> None:
    """Test if each point is tested exactly once."""
    grouping: dict[str, Any] = (
        {"regions": get_grid_regions(100)} if custom_regions else {"h3_resolution": 7}
    )
    folds = spatial_kfold(
        points,
        n_splits,
        **grouping,
        target=target,
        categorical=target == "target_cat",
        random_state=0,
        verbose=False,
        keep_clusters=False,
    )

    assert len(folds) == n_splits
    assert_partition([test for _, test in folds], len(points))
    for train, test in folds:
        assert_partition([train, test], len(points))
        assert len(test) / len(points) == pytest.approx(1 / n_splits, abs=0.02)
        if not custom_regions:
            assert_disjoint_groups([train, test], get_h3_cells(points, 7))


def test_kfold_with_few_regions() -> None:
    """Test if folds are balanced when there are only a few regions per bucket."""
    sizes = [300, 280, 260, 240, 220, 100, 90, 80, 70, 60]
    points = [Point(i, 0) for i, size in enumerate(sizes) for _ in range(size)]
    regions = gpd.GeoSeries([Point(i, 0).buffer(0.4) for i in range(len(sizes))], crs=WGS84_CRS)

    folds = spatial_kfold(points, 5, regions=regions, random_state=0, verbose=False)
    for _, test in folds:
        assert len(test) / len(points) == pytest.approx(0.2, abs=0.05)

    # leave one region out
    folds = spatial_kfold(points, 10, regions=regions, random_state=0, verbose=False)
    assert sorted(len(test) for _, test in folds) == sorted(sizes)


@pytest.mark.parametrize("target", [None, "constant", "rare"])  # type: ignore
def test_kfold_with_different_region_sizes(target: Optional[str]) -> None:
    """Test if the last folds aren't smaller than the other ones."""
    sizes = [2000 // i + 1 for i in range(1, 41)]
    points = [Point(i, 0) for i, size in enumerate(sizes) for _ in range(size)]
    regions = gpd.GeoSeries([Point(i, 0).buffer(0.4) for i in range(len(sizes))], crs=WGS84_CRS)
    values = None
    if target is not None:
        values = [int(target == "rare" and i % 10 == 0) for i in range(len(points))]

    folds = spatial_kfold(
        points,
        10,
        regions=regions,
        target=values,
        categorical=target is not None,
        random_state=0,
        verbose=False,
    )
    # Two largest regions have more points than the expected size of the fold (865)
    assert sorted(len(test) for _, test in folds)[-2:] == [1001, 2001]
    assert min(len(test) for _, test in folds) > 600


def test_kfold_in_scikit_learn(points: gpd.GeoDataFrame) -> None:
    """Test if folds can be used in the scikit-learn."""
    folds = spatial_kfold(points, 4, h3_resolution=H3_RESOLUTION, target="target", verbose=False)
    features = np.column_stack([points.geometry.x, points.geometry.y])
    scores = cross_val_score(LinearRegression(), features, points["target"], cv=folds)
    assert len(scores) == 4
    assert np.isfinite(scores).all()


# Input data problems


def test_duplicated_index(points: gpd.GeoDataFrame) -> None:
    """Test if rows with the same index are not duplicated."""
    points["row"] = range(len(points))
    points.index = points.index % 1000
    train, test = train_test_spatial_split(
        points, H3_RESOLUTION, target_column="target", random_state=0, verbose=False
    )
    assert_partition([train["row"].to_numpy(), test["row"].to_numpy()], len(points))


@pytest.mark.parametrize("target", ["target", "target_cat"])  # type: ignore
def test_missing_target_values(points: gpd.GeoDataFrame, target: str) -> None:
    """Test if missing target values raise an error."""
    points.loc[:9, target] = None
    with pytest.raises(ValueError, match="10 missing values"):
        spatial_split(
            points,
            [0.5, 0.5],
            h3_resolution=6,
            target=target,
            categorical=target == "target_cat",
            verbose=False,
        )


@pytest.mark.parametrize("value", [np.inf, -np.inf])  # type: ignore
@pytest.mark.parametrize("dtype", ["float64", "object", "Float64"])  # type: ignore
def test_infinite_target_values(points: gpd.GeoDataFrame, value: float, dtype: str) -> None:
    """Test if infinite target values raise an error."""
    points.loc[0, "target"] = value
    with pytest.raises(ValueError, match="infinite"):
        spatial_split(
            points,
            [0.5, 0.5],
            h3_resolution=6,
            target=points["target"].astype(dtype),
            verbose=False,
        )


@pytest.mark.parametrize("dtype", ["float64", "object", "Float64", "category"])  # type: ignore
@pytest.mark.parametrize("value", [np.inf, -np.inf])  # type: ignore
def test_infinite_categories(points: gpd.GeoDataFrame, dtype: str, value: float) -> None:
    """Test if infinite values raise an error also for the categorical target."""
    target = pd.Series(np.where(points["target"] > 2, 1.0, value)).astype(dtype)
    with pytest.raises(ValueError, match="infinite"):
        spatial_split(
            points, [0.5, 0.5], h3_resolution=6, target=target, categorical=True, verbose=False
        )


@pytest.mark.parametrize("dtype", ["bool", "string"])  # type: ignore
def test_arrow_categories(points: gpd.GeoDataFrame, dtype: str) -> None:
    """Test if finite categories of the Arrow types can be used."""
    pytest.importorskip("pyarrow")
    target = points["target_cat"] == "high"
    if dtype == "string":
        target = target.map({True: "inf", False: "low"})
    target = target.astype(f"{dtype}[pyarrow]")
    splits = spatial_split(
        points,
        [0.5, 0.5],
        h3_resolution=6,
        target=target,
        categorical=True,
        random_state=0,
        verbose=False,
    )
    assert_partition(splits, len(points))


def test_invalid_values_in_nullable_types(points: gpd.GeoDataFrame) -> None:
    """Test if NaN values not reported as missing raise an error."""
    zeros = pd.Series([0.0] * 10 + [1.0] * (len(points) - 10), dtype="Float64")
    targets = [zeros / zeros]

    pyarrow = pytest.importorskip("pyarrow")
    values = pyarrow.array(points["target"].where(zeros == 1).to_numpy(), from_pandas=False)
    targets.append(pd.Series(values, dtype=pd.ArrowDtype(pyarrow.float64())))

    for target in targets:
        with pytest.raises(ValueError, match="10 missing"):
            spatial_split(
                points, [0.5, 0.5], h3_resolution=6, target=target, n_bins=3, verbose=False
            )

    with pytest.raises(ValueError, match="10 missing"):
        spatial_split(
            points, [0.5, 0.5], h3_resolution=6, target=targets[1], categorical=True, verbose=False
        )


def test_bucket_in_single_split() -> None:
    """Test if splits without any points from the bucket are properly counted in the summary."""
    target = pd.Series(["x", "x", "y"])
    _, summary = split_groups(
        np.array([0, 0, 1]), target, {"a": 0.6, "b": 0.4}, 7, True, random_state=0, verbose=False
    )
    assert sorted(summary[["a_points", "b_points"]].to_numpy().tolist()) in (
        [[0, 1], [2, 0]],
        [[0, 2], [1, 0]],
    )


def test_rows_are_never_lost() -> None:
    """Test if rows without a bucket raise an error."""
    with pytest.raises(ValueError, match="1 missing"):
        split_groups(
            groups=np.array([0, 0, 1, 1]),
            target=pd.Series([1.0, 2.0, 3.0, np.nan]),
            ratios={"a": 0.5, "b": 0.5},
            n_bins=2,
            categorical=False,
            random_state=0,
            verbose=False,
        )


def test_projected_points(points: gpd.GeoDataFrame) -> None:
    """Test if points are transformed to WGS84 before assigning H3 cells."""
    params: dict[str, Any] = dict(target="target", random_state=0, verbose=False)
    expected = spatial_split(points, [0.8, 0.2], h3_resolution=H3_RESOLUTION, **params)
    splits = spatial_split(points.to_crs(3857), [0.8, 0.2], h3_resolution=H3_RESOLUTION, **params)
    assert np.array_equal(splits[0], expected[0])


def test_geometry_array_crs(points: gpd.GeoDataFrame) -> None:
    """Test if CRS is read from the array of geometries."""
    params: dict[str, Any] = dict(
        h3_resolution=H3_RESOLUTION, keep_clusters=False, random_state=0, verbose=False
    )
    expected = spatial_split(points, [0.8, 0.2], **params)
    assert are_equal(
        spatial_split(points.to_crs(3857).geometry.array, [0.8, 0.2], **params), expected
    )


def test_returned_data_can_be_modified(points: gpd.GeoDataFrame) -> None:
    """Test if returned data isn't a view of the input."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        train, _ = train_test_spatial_split(points, H3_RESOLUTION, verbose=False)
        train["new"] = 1
    assert "new" not in points.columns


def test_longitudes_above_180() -> None:
    """Test if longitudes from the 0-360 range are in the same regions as the negative ones."""
    points = [(190.0, 0.0), (-170.0, 0.0), (10.0, 0.0)]
    splits = spatial_split(points, [0.5, 0.5], h3_resolution=6, random_state=0, verbose=False)
    assert sorted(split.tolist() for split in splits) == [[0, 1], [2]]


def test_projected_points_without_crs(points: gpd.GeoDataFrame) -> None:
    """Test if coordinates outside of the WGS84 bounds raise an error."""
    coordinates = points.to_crs(3857).geometry.to_list()
    with pytest.raises(ValueError, match="WGS84"):
        spatial_split(coordinates, [0.8, 0.2], h3_resolution=H3_RESOLUTION, verbose=False)


def test_constant_target(points: gpd.GeoDataFrame) -> None:
    """Test if constant target doesn't break the split."""
    splits = spatial_split(
        points, [0.8, 0.2], h3_resolution=6, target=[1.0] * len(points), verbose=False
    )
    assert_partition(splits, len(points))


def test_single_point_per_cell() -> None:
    """Test if the same number of points per cell doesn't break the split."""
    train, test = train_test_spatial_split(
        [Point(i, 0) for i in range(100)], h3_resolution=6, verbose=False
    )
    assert (len(train), len(test)) == (80, 20)


def test_categorical_dtype(points: gpd.GeoDataFrame) -> None:
    """Test if categorical dtype with unused categories doesn't break the split."""
    params: dict[str, Any] = dict(categorical=True, random_state=0, verbose=False)
    expected = spatial_split(points, [0.8, 0.2], h3_resolution=6, target="target_cat", **params)
    target = pd.Categorical(points["target_cat"], categories=["high", "low", "unused"])
    splits = spatial_split(points, [0.8, 0.2], h3_resolution=6, target=target, **params)
    assert np.array_equal(splits[0], expected[0])


def test_unorderable_categories(points: gpd.GeoDataFrame) -> None:
    """Test if order of the categories is used if values cannot be compared."""
    levels = points["target_cat"].map({"high": Level.HIGH, "low": Level.LOW})
    target = pd.Categorical(levels, categories=[Level.LOW, Level.HIGH], ordered=True)
    _, table = get_summary(points, [0.8, 0.2], target=target, categorical=True)
    assert table["bucket"].to_list() == [Level.LOW, Level.HIGH]


def test_mixed_categories(points: gpd.GeoDataFrame) -> None:
    """Test if categories of different types can be used together."""
    target = [1 if value == "high" else value for value in points["target_cat"]]
    _, table = get_summary(points, [0.8, 0.2], target=target, categorical=True)
    assert set(table["bucket"]) == {1, "low"}


@pytest.mark.parametrize("column", ["count", "h3", "bucket", "points", "split", "group"])  # type: ignore
@pytest.mark.parametrize("target", ["target", "target_cat"])  # type: ignore
def test_column_names_are_not_reserved(points: gpd.GeoDataFrame, column: str, target: str) -> None:
    """Test if any column name can be used for the target."""
    params: dict[str, Any] = dict(
        h3_resolution=6, categorical=target == "target_cat", random_state=0, verbose=False
    )
    expected, _ = train_test_spatial_split(points, target_column=target, **params)
    train, _ = train_test_spatial_split(
        points.rename(columns={target: column}), target_column=column, **params
    )
    assert train.index.equals(expected.index)


def test_dominating_target_value(points: gpd.GeoDataFrame) -> None:
    """Test if a target with one dominating value is still stratified."""
    target = np.where(np.arange(len(points)) % 10 == 0, points["target"], 0)
    _, table = get_summary(points, [0.8, 0.2], target=target)
    assert len(table) > 1
    assert table.filter(like="_points").sum(axis=1).min() >= 10


def test_other_geometry_columns(points: gpd.GeoDataFrame) -> None:
    """Test if active and additional geometry columns can be used."""
    params: dict[str, Any] = dict(h3_resolution=6, random_state=0, verbose=False)
    expected, _ = train_test_spatial_split(points, **params)

    renamed = points.rename_geometry("geom")
    train, _ = train_test_spatial_split(renamed, **params)
    assert train.index.equals(expected.index)
    assert train.geometry.name == "geom"

    additional = points.assign(centroid=points.geometry)
    additional.geometry = additional.buffer(0.001)
    train, _ = train_test_spatial_split(additional, geometry_column="centroid", **params)
    assert train.index.equals(expected.index)

    with pytest.raises(KeyError):
        train_test_spatial_split(points, geometry_column="other", **params)


@pytest.mark.parametrize(
    "wrong_points,match",
    [
        ([], "empty"),
        ([Point(0, 0), None], "missing or empty"),
        ([None, Point(0, 0)], "missing or empty"),
        ([Point(0, 0), Point()], "missing or empty"),
        ([Point(0, 0), box(0, 0, 1, 1)], "Only point geometries"),
        ([0.0, 1.0], "pairs"),
        ([(0.0,), (1.0,)], "pairs"),
        ([(0.0, 1.0, 2.0)] * 2, "pairs"),
        ([(0.0, 1.0, 2.0)] * 3, "pairs"),
        ([(0.0, 1.0), (0.0,)], "pairs"),
        ([(0.0, 1.0), Point(0, 0)], "pairs"),
        (["first", "second"], "pairs"),
        ([{"lon": 0.0, "lat": 1.0}] * 2, "pairs"),
        ([(0.0, 1.0), (np.nan, 0.0)], "WGS84 bounds|missing or empty"),
        # swapped coordinates
        ([(0.0, 1.0), (52.2, 121.0)], "WGS84 bounds"),
    ],
)  # type: ignore
def test_wrong_points(wrong_points: list[Any], match: str) -> None:
    """Test if wrong points raise an error."""
    with pytest.raises(ValueError, match=match):
        spatial_split(wrong_points, [0.5, 0.5], h3_resolution=6, verbose=False)


def test_wrong_target(points: gpd.GeoDataFrame) -> None:
    """Test if wrong target raises an error."""
    params: dict[str, Any] = dict(ratios=[0.5, 0.5], h3_resolution=6, verbose=False)
    with pytest.raises(ValueError, match="length"):
        spatial_split(points, target=[1, 2, 3], **params)
    with pytest.raises(ValueError, match="GeoDataFrame"):
        spatial_split(points.geometry, target="target", **params)
    with pytest.raises(ValueError, match="categorical"):
        spatial_split(points, categorical=True, **params)
    with pytest.raises(ValueError, match="numerical"):
        spatial_split(points, target="target_cat", **params)
    with pytest.raises(ValueError, match="numerical"):
        spatial_split(points, target=[1, "a"] * (len(points) // 2), **params)
    with pytest.raises(ValueError, match="n_bins"):
        spatial_split(points, target="target", n_bins=0, **params)
    with pytest.raises(KeyError):
        spatial_split(points, target="other", **params)
    # Alias of the number of points works only for the GeoDataFrame
    for other_points in (points.geometry, points.geometry.to_list()):
        with pytest.raises(ValueError, match="GeoDataFrame"):
            train_test_spatial_split(other_points, 6, target_column="count", verbose=False)


@pytest.mark.parametrize(
    "ratios", [[], [1.0], [0.5, 0.4], [0.5, 0.6], [1.0, 0.0], [1.5, -0.5], [0.5, float("nan")]]
)  # type: ignore
def test_wrong_ratios(points: gpd.GeoDataFrame, ratios: list[float]) -> None:
    """Test if wrong ratios raise an error."""
    with pytest.raises(ValueError, match="ratios"):
        spatial_split(points, ratios, h3_resolution=6, verbose=False)


@pytest.mark.parametrize("n_splits", [0, 1])  # type: ignore
def test_wrong_number_of_folds(points: gpd.GeoDataFrame, n_splits: int) -> None:
    """Test if wrong number of folds raises an error."""
    with pytest.raises(ValueError, match="n_splits"):
        spatial_kfold(points, n_splits, h3_resolution=6, verbose=False)


@pytest.mark.parametrize(
    "test_size,match",
    [
        (-0.1, "greater than 0"),
        (0, "greater than 0"),
        (float("nan"), "greater than 0"),
        (1.0, "fraction"),
        (2000, "lower than"),
    ],
)  # type: ignore
def test_wrong_test_size(points: gpd.GeoDataFrame, test_size: float, match: str) -> None:
    """Test if wrong test size raises an error."""
    with pytest.raises(ValueError, match=match):
        train_test_spatial_split(points, 6, test_size=test_size, verbose=False)


def test_not_enough_regions() -> None:
    """Test if a split without any region raises an error."""
    points = [Point(0, 0), Point(0.0001, 0)]
    with pytest.raises(ValueError, match="2 splits from 1 region"):
        train_test_spatial_split(points, h3_resolution=3, verbose=False)
    with pytest.raises(ValueError, match="5 splits from 2 region"):
        spatial_kfold([*points, Point(10, 10)], 5, h3_resolution=3, verbose=False)


def test_splits_are_never_empty() -> None:
    """Test if small split gets a region when there are enough of them."""
    for seed in range(20):
        train, test = train_test_spatial_split(
            [Point(i, 0) for i in range(3)],
            h3_resolution=6,
            test_size=0.01,
            random_state=seed,
            verbose=False,
        )
        assert (len(train), len(test)) == (2, 1)


def test_verbose_report(points: gpd.GeoDataFrame, capsys: pytest.CaptureFixture[str]) -> None:
    """Test if report is printed only when requested."""
    spatial_kfold(points, 3, h3_resolution=6, verbose=False)
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "")

    spatial_kfold(points, 3, h3_resolution=6)
    assert "Summary of the split" in capsys.readouterr().out


# Clusters of close points


def get_cluster_on_border() -> tuple[gpd.GeoSeries, gpd.GeoSeries, np.ndarray]:
    """Get 4 square regions and points: a cluster cut by a border and one cluster per region."""
    regions = gpd.GeoSeries(
        [box(x, y, x + 1000, y + 1000) for x in (-1000, 0) for y in (-1000, 0)], crs=3857
    )
    rng = np.random.default_rng(0)
    on_border = np.column_stack([rng.uniform(-10, 4, 20), rng.uniform(100, 110, 20)])
    inside = np.concatenate(
        [rng.normal(center, 5, (30, 2)) for center in ((-500, -500), (500, -500), (500, 500))]
    )
    xy = np.concatenate([on_border, inside])
    points = gpd.GeoSeries(gpd.points_from_xy(xy[:, 0], xy[:, 1]), crs=3857)
    return points, regions, np.arange(len(xy)) < len(on_border)


@pytest.mark.parametrize("keep_clusters", [True, False])  # type: ignore
def test_keep_clusters(keep_clusters: bool) -> None:
    """Test if a cluster cut by a border of the regions is kept in a single fold."""
    points, regions, on_border = get_cluster_on_border()
    folds = spatial_kfold(
        points, 4, regions, keep_clusters=keep_clusters, random_state=0, verbose=False
    )

    folds_with_cluster = sum(
        bool(np.isin(test, np.flatnonzero(on_border)).any()) for _, test in folds
    )
    assert folds_with_cluster == (1 if keep_clusters else 2)


def test_cluster_distance(points: gpd.GeoDataFrame) -> None:
    """Test if points from different splits are further apart than the cluster distance."""
    for distance in (50, 100):
        train, test = spatial_split(
            points, [0.8, 0.2], 7, cluster_distance=distance, random_state=0, verbose=False
        )
        lonlat = points.to_crs(WGS84_CRS).get_coordinates().to_numpy()
        first, second = np.array(np.meshgrid(train, test)).reshape(2, -1)
        _, _, distances = Geod(ellps="WGS84").inv(*lonlat[first].T, *lonlat[second].T)
        assert distances.min() > 0.99 * distance  # clusters use a sphere instead of an ellipsoid
        assert len(test) / len(points) == pytest.approx(0.2, abs=0.02)


def test_chained_clusters_warning(points: gpd.GeoDataFrame) -> None:
    """Test if too large cluster distance raises a warning and the automatic one doesn't."""
    with pytest.warns(UserWarning, match="The largest cluster"):
        train_test_spatial_split(points, 7, cluster_distance=1000, verbose=False)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        train_test_spatial_split(points, 7, verbose=False)


@pytest.mark.parametrize(  # type: ignore
    "lonlat",
    [(-70.65, -33.45), (151.2, -33.87), (179.9999, 0), (0, 89.9999), (0, -89.9999)],
)
def test_cluster_distance_anywhere(lonlat: tuple[float, float]) -> None:
    """Test if the distance is in meters in cities around the world, at the antimeridian, poles."""
    geod = Geod(ellps="WGS84")
    cities = [(17.03, 51.11), (139.69, 35.69), (-74.0, 40.71), lonlat]
    # In each city: a point, one 20 m to the east and one 40 m further to the east
    xy = []
    for lon, lat in cities:
        lon2, lat2, _ = geod.fwd(lon, lat, 90, 20)
        lon3, lat3, _ = geod.fwd(lon2, lat2, 90, 40)
        xy += [(lon, lat), (lon2, lat2), (lon3, lat3)]
    points = gpd.GeoSeries(gpd.points_from_xy(*zip(*xy)), crs=WGS84_CRS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # each region has one point, so every cluster is too large
        groups = get_groups(
            points,
            points.buffer(1e-9),  # a region for each point
            None,
            keep_clusters=False,
            cluster_distance=30,
            cluster_neighbours=0,
            ratios=[0.5, 0.5],
            verbose=False,
        )
    for city in range(len(cities)):
        first, second, third = groups[3 * city : 3 * city + 3]
        assert first == second != third


def test_clusters_near_pole() -> None:
    """Test if clusters are found for points close to the pole."""
    points = gpd.GeoSeries([Point(x, 85) for x in (-1, -0.9, 1, 1.1)], crs=WGS84_CRS)
    regions = gpd.GeoSeries([box(-2, 84, 0, 86), box(0, 84, 2, 86)], crs=WGS84_CRS)
    train, test = spatial_split(points, [0.5, 0.5], regions, random_state=0, verbose=False)
    assert sorted(map(sorted, (train, test))) == [[0, 1], [2, 3]]


def test_automatic_distance_keeps_regions_for_splits() -> None:
    """Test if the automatic distance doesn't merge regions below the number of splits."""
    points = gpd.GeoSeries([Point(x, 0) for x in (-0.1, 0.1, 0.3, 100)], crs=3857)
    regions = gpd.GeoSeries([box(-1, -1, 0, 1), box(0, -1, 200, 1)], crs=3857)
    splits = spatial_split(points, [0.5, 0.5], regions, random_state=0, verbose=False)
    assert all(len(split) for split in splits)


@pytest.mark.parametrize(  # type: ignore
    "params,joined",
    [
        ({"keep_clusters": False}, False),
        ({}, True),
        ({"cluster_distance": 0}, True),
        ({"cluster_distance": 0, "cluster_neighbours": 1}, True),
        ({"cluster_distance": 15, "cluster_neighbours": 0}, True),
        ({"cluster_distance": 5, "cluster_neighbours": 0}, False),
        ({"cluster_distance": 0, "cluster_neighbours": 0}, False),
        ({"keep_clusters": False, "cluster_neighbours": 1}, True),
    ],
)
def test_cluster_neighbours(params: dict[str, Any], joined: bool) -> None:
    """Test if a point is joined with its nearest neighbour from another region, and 0 turns off."""
    xy = [(-10, 0), (-12, 0), (1, 0), *((200 + 10 * i, 0) for i in range(5))]
    points = gpd.GeoSeries.from_xy(*np.array(xy).T, crs=3857)
    regions = gpd.GeoSeries([box(-50, -10, 0, 10), box(0, -10, 300, 10)], crs=3857)
    first, second = spatial_split(
        points, [0.5, 0.5], regions, random_state=0, verbose=False, **params
    )
    split_of = {position: i for i, split in enumerate((first, second)) for position in split}
    assert (split_of[2] == split_of[0]) == joined


def test_neighbours_bring_regions_back() -> None:
    """Test if more neighbours are tried after too few regions are left."""
    xs = [0, 1, 2, 3, 4, 5.5, 6.5, 7.5, 8.5, 9.5, *range(100, 110), *range(200, 210)]
    labels = list("AAACCBBBCC") + ["A"] * 10 + ["B"] * 10
    points = gpd.GeoSeries.from_xy(xs, np.zeros(len(xs)), crs=3857)
    regions = gpd.GeoSeries(
        [
            MultiPolygon(
                [
                    box(x - 0.25, -1, x + 0.25, 1)
                    for x, point_label in zip(xs, labels)
                    if point_label == label
                ]
            )
            for label in "ABC"
        ],
        crs=3857,
    )
    splits = spatial_split(
        points, [1 / 3] * 3, regions, cluster_distance=1, random_state=0, verbose=False
    )
    assert all(len(split) == 10 for split in splits)


def test_overlaps_checked_in_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test if overlaps are found when regions are checked one by one."""
    monkeypatch.setattr(_inputs, "MAX_CLOSE_PAIRS", 2)
    touching = gpd.GeoSeries([box(6, 6, 7, 7), box(0, 0, 1, 1), box(1, 0, 2, 1)], crs=WGS84_CRS)
    _inputs._check_overlaps(touching)
    overlapping = gpd.GeoSeries(
        [box(6, 6, 7, 7), box(0, 0, 1, 1), box(0.9, 0, 2, 1)], crs=WGS84_CRS
    )
    with pytest.raises(ValueError, match="overlapping regions at positions: 1 and 2"):
        _inputs._check_overlaps(overlapping)


def test_empty_regions() -> None:
    """Test if empty regions raise the error about points outside of them."""
    points = [Point(0.5, 0.5), Point(1.5, 0.5)]
    with pytest.raises(ValueError, match="points outside of the provided regions"):
        spatial_split(points, [0.5, 0.5], gpd.GeoSeries([], crs=WGS84_CRS), verbose=False)


def test_nearest_distances_in_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test if nearest distances don't depend on the size of the batches."""
    rng = np.random.default_rng(0)
    coordinates = np.column_stack([rng.uniform(-180, 180, 300), rng.uniform(-89, 89, 300)])
    coordinates[:20, 0] = rng.uniform(179.9, 180, 20)  # next to the antimeridian
    tree = STRtree(shapely.points(coordinates))
    expected = _inputs._get_nearest_distances(tree, coordinates)
    monkeypatch.setattr(_inputs, "MAX_CLOSE_PAIRS", 700)  # batches of 1 point
    np.testing.assert_array_equal(_inputs._get_nearest_distances(tree, coordinates), expected)
    # Every third point is sampled, so batches must map sampled positions back to points
    monkeypatch.setattr(_inputs, "NEAREST_NEIGHBOUR_SAMPLE", 100)
    np.testing.assert_array_equal(_inputs._get_nearest_distances(tree, coordinates), expected[::3])


@pytest.mark.parametrize(  # type: ignore
    "params,expected_regions",
    [
        ({"keep_clusters": True, "cluster_distance": None}, 2),
        ({"keep_clusters": True, "cluster_distance": 1}, 1),
        ({"keep_clusters": False, "cluster_distance": None, "cluster_neighbours": 1}, 1),
        ({"keep_clusters": True, "cluster_distance": 0}, 2),
        ({"keep_clusters": True, "cluster_distance": None, "cluster_neighbours": 0}, 2),
    ],
)
def test_points_in_one_place(
    params: dict[str, Any], expected_regions: int, capsys: pytest.CaptureFixture[str]
) -> None:
    """Test if points in one place are moved to one region only by the given values."""
    # The same place as longitudes 190 and -170, in regions on both sides of the antimeridian
    points = gpd.GeoSeries([Point(190, 0), Point(190, 0), Point(-170, 0)], crs=WGS84_CRS)
    regions = gpd.GeoSeries([box(185, -1, 195, 1), box(-175, -1, -165, 1)], crs=WGS84_CRS)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        groups = get_groups(points, regions, None, ratios=[0.5, 0.5], verbose=True, **params)
    assert len(np.unique(groups)) == expected_regions
    assert (expected_regions == 1) == any("largest cluster" in str(w.message) for w in caught)
    # Automatic values that don't fit are reported like at other points
    assert (expected_regions == 2) == ("not kept together" in capsys.readouterr().out)


@pytest.mark.parametrize("neighbours", [-1, 1.5, True])  # type: ignore
def test_wrong_cluster_neighbours(points: gpd.GeoDataFrame, neighbours: Any) -> None:
    """Test if cluster neighbours must be a non-negative integer."""
    with pytest.raises(ValueError, match="cluster_neighbours must be an integer"):
        spatial_split(points, [0.8, 0.2], 7, cluster_neighbours=neighbours, verbose=False)


def test_too_many_close_pairs(points: gpd.GeoDataFrame, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test if too many close pairs skip the automatic values and reject the given ones."""
    monkeypatch.setattr(_inputs, "MAX_CLOSE_PAIRS", 10)
    with pytest.raises(ValueError, match="pairs of points are closer"):
        spatial_split(points, [0.8, 0.2], 7, cluster_distance=1000, verbose=False)
    with pytest.raises(ValueError, match="largest distance to the joined neighbours"):
        spatial_split(
            points, [0.8, 0.2], 7, cluster_distance=0, cluster_neighbours=1, verbose=False
        )
    automatic = spatial_split(points, [0.8, 0.2], 7, random_state=0, verbose=False)
    plain = spatial_split(points, [0.8, 0.2], 7, keep_clusters=False, random_state=0, verbose=False)
    assert are_equal(automatic, plain)


@pytest.mark.parametrize("distance", [-1, float("nan")])  # type: ignore
def test_wrong_cluster_distance(points: gpd.GeoDataFrame, distance: float) -> None:
    """Test if cluster distance can't be negative."""
    with pytest.raises(ValueError, match="cluster_distance must be 0 or greater"):
        spatial_split(points, [0.8, 0.2], 7, cluster_distance=distance, verbose=False)


def test_cluster_distance_report(
    points: gpd.GeoDataFrame, capsys: pytest.CaptureFixture[str]
) -> None:
    """Test if the selected distance is reported."""
    spatial_kfold(points, 3, h3_resolution=7)
    assert re.search(
        r"Clusters of points closer than \d+\.\d m( and \d nearest neighbours of each point)?"
        " kept together",
        capsys.readouterr().out,
    )
