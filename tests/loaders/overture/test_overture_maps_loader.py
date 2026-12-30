"""Tests for OvertureMapsLoader."""

from itertools import chain
from typing import Any, Literal, Optional, Union, cast

import geopandas as gpd
import pandas as pd
import pytest
from overturemaestro.advanced_functions.wide_form import get_all_possible_column_names
from overturemaestro.release_index import get_newest_release_version
from shapely import Point, box

from srai.constants import FEATURES_INDEX, REGIONS_INDEX, WGS84_CRS
from srai.embedders import CountEmbedder
from srai.joiners import IntersectionJoiner
from srai.loaders import OvertureMapsLoader
from srai.loaders.overture.filters import (
    OVERTURE_MAPS_LAYERS,
    OVERTURE_MAPS_LAYERS_DETAILED_DEPTH,
)

MULTIPLE_TYPES_FUNCTION = "convert_geometry_to_wide_form_geodataframe_for_multiple_types"
ALL_TYPES_FUNCTION = "convert_geometry_to_wide_form_geodataframe_for_all_types"
PYARROW_FILTER = [("class", "!=", "bicycle_rental")]
HIERARCHY_FILTER = {"base": {"infrastructure": {"transit": "bicycle_rental"}}}


@pytest.mark.parametrize(  # type: ignore
    "loader_kwargs,function_name,expected_kwargs",
    [
        ({}, ALL_TYPES_FUNCTION, {"hierarchy_depth": "auto", "pyarrow_filters": None}),
        (
            {"pyarrow_filters": [PYARROW_FILTER, None]},
            ALL_TYPES_FUNCTION,
            {"pyarrow_filters": [PYARROW_FILTER, None]},
        ),
        (
            {
                "theme_type_pairs": [("base", "infrastructure"), ("base", "water")],
                "pyarrow_filters": [PYARROW_FILTER, None],
            },
            MULTIPLE_TYPES_FUNCTION,
            {"hierarchy_depth": "auto", "pyarrow_filters": [PYARROW_FILTER, None]},
        ),
        (
            {
                "hierarchy_filter": HIERARCHY_FILTER,
                "pyarrow_filters": {("base", "infrastructure"): PYARROW_FILTER},
            },
            MULTIPLE_TYPES_FUNCTION,
            {
                "theme_type_pairs": None,
                "pyarrow_filters": {("base", "infrastructure"): PYARROW_FILTER},
            },
        ),
        (
            {"hierarchy_filter": HIERARCHY_FILTER},
            MULTIPLE_TYPES_FUNCTION,
            {
                "theme_type_pairs": None,
                "hierarchy_filter": HIERARCHY_FILTER,
                "hierarchy_depth": "auto",
            },
        ),
        (
            {"hierarchy_filter": HIERARCHY_FILTER, "hierarchy_depth": 1},
            MULTIPLE_TYPES_FUNCTION,
            {"hierarchy_filter": HIERARCHY_FILTER, "hierarchy_depth": 1},
        ),
    ],
)
def test_filters_are_passed(
    loader_kwargs: dict[str, Any],
    function_name: str,
    expected_kwargs: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test if filters and depth are passed to the right OvertureMaestro function."""
    passed_kwargs: dict[str, Any] = {}

    def mock_convert(**kwargs: Any) -> gpd.GeoDataFrame:
        passed_kwargs.update(kwargs)
        return gpd.GeoDataFrame({"feature": [True]}, geometry=[box(0, 0, 1, 1)], crs=WGS84_CRS)

    monkeypatch.setattr(f"overturemaestro.advanced_functions.{function_name}", mock_convert)

    OvertureMapsLoader(**loader_kwargs).load(box(0, 0, 1, 1))

    assert {key: passed_kwargs[key] for key in expected_kwargs} == expected_kwargs


def test_newest_release_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test if expected and loaded features come from one release, even if a new one appears."""
    release = get_newest_release_version()
    newest_releases = iter([release, "newer release"])
    monkeypatch.setattr(
        "overturemaestro.release_index.get_newest_release_version", lambda: next(newest_releases)
    )
    loaded_releases = []

    def mock_convert(**kwargs: Any) -> gpd.GeoDataFrame:
        loaded_releases.append(kwargs["release"])
        return gpd.GeoDataFrame({"feature": [True]}, geometry=[box(0, 0, 1, 1)], crs=WGS84_CRS)

    monkeypatch.setattr(
        f"overturemaestro.advanced_functions.{MULTIPLE_TYPES_FUNCTION}", mock_convert
    )

    loader = OvertureMapsLoader(hierarchy_filter=HIERARCHY_FILTER)
    loader.get_expected_output_features()
    loader.load(box(0, 0, 1, 1))

    assert loaded_releases == [release]
    assert loader.release == release


@pytest.mark.parametrize("depth", ["auto", 0, 1, 2, None])  # type: ignore
def test_expected_features_without_filter(depth: Optional[Union[int, Literal["auto"]]]) -> None:
    """Test if expected features are all columns of the wide form with a given depth."""
    loader = OvertureMapsLoader(hierarchy_depth=depth)

    assert loader.get_expected_output_features() == sorted(
        set(get_all_possible_column_names(hierarchy_depth=None if depth == "auto" else depth))
    )


@pytest.mark.parametrize(  # type: ignore
    "loader_kwargs,expected_features",
    [
        (
            {"hierarchy_filter": {"base": {"water": ["river", "lake"]}, "buildings": True}},
            ["base|water|lake", "base|water|river", "buildings|building"],
        ),
        (
            {"hierarchy_filter": {"places": {"place": ["restaurant", "pub"]}}},
            [
                "places|place|food_and_drink|alcoholic_beverage_venue|bar|pub",
                "places|place|food_and_drink|restaurant",
            ],
        ),
        (
            {
                "hierarchy_filter": {"places": {"place": ["restaurant", "museum"]}},
                "hierarchy_depth": 1,
            },
            ["places|place|arts_and_entertainment", "places|place|food_and_drink"],
        ),
        (
            {
                "theme_type_pairs": [("base", "water"), ("transportation", "segment")],
                "hierarchy_filter": {"base": {"water": "river"}},
                "hierarchy_depth": ["auto", 1],
            },
            [
                "base|water|river",
                "transportation|segment|rail",
                "transportation|segment|road",
                "transportation|segment|water",
            ],
        ),
        (
            {
                "hierarchy_filter": {
                    "food": {"places": {"place": ["restaurant"]}},
                    "homes": {"buildings": {"building": "residential"}, "base": "land_cover"},
                }
            },
            {
                "food": ["places|place|food_and_drink|restaurant"],
                "homes": ["base|land_cover", "buildings|building|residential"],
            },
        ),
        (
            {
                "hierarchy_filter": {
                    "traffic": {"base": {"infrastructure": {"pedestrian": True, "pier": True}}},
                    "water": {"base": {"infrastructure": "pier", "water": "river"}},
                },
                "hierarchy_depth": {"water": {("base", "infrastructure"): 2}},
            },
            {
                "traffic": ["base|infrastructure|pedestrian", "base|infrastructure|pier"],
                "water": ["base|infrastructure|pier|pier", "base|water|river"],
            },
        ),
    ],
)
def test_expected_features(
    loader_kwargs: dict[str, Any], expected_features: Union[list[str], dict[str, list[str]]]
) -> None:
    """Test if expected features follow the filter and the depth."""
    assert OvertureMapsLoader(**loader_kwargs).get_expected_output_features() == expected_features


@pytest.mark.parametrize("count_subcategories", [True, False])  # type: ignore
def test_expected_features_in_count_embedder(count_subcategories: bool) -> None:
    """Test if the embedder keeps features of the loader and adds missing ones."""
    loader = OvertureMapsLoader(
        hierarchy_filter={
            "food": {"places": {"place": ["restaurant", "bar"]}},
            "nature": {"base": {"water": "river"}},
        }
    )
    features_gdf = gpd.GeoDataFrame(
        {"food": ["places|place|food_and_drink|restaurant"]},
        geometry=[Point(0.5, 0.5)],
        index=pd.Index(["feature"], name=FEATURES_INDEX),
        crs=WGS84_CRS,
    )
    regions_gdf = gpd.GeoDataFrame(
        geometry=[box(0, 0, 1, 1)], index=pd.Index(["region"], name=REGIONS_INDEX), crs=WGS84_CRS
    )
    joint_gdf = IntersectionJoiner().transform(regions_gdf, features_gdf)

    result = CountEmbedder(
        expected_output_features=loader.get_expected_output_features(),
        count_subcategories=count_subcategories,
    ).transform(regions_gdf, features_gdf, joint_gdf)
    existing_result = CountEmbedder(count_subcategories=count_subcategories).transform(
        regions_gdf, features_gdf, joint_gdf
    )

    assert result.shape[1] == (3 if count_subcategories else 2)
    assert result.loc["region"].sum() == 1
    pd.testing.assert_frame_equal(result[existing_result.columns], existing_result)


def test_overture_maps_layers() -> None:
    """Test if the filter is valid in the newest release and names are in a single group."""
    features = OvertureMapsLoader(
        hierarchy_filter=OVERTURE_MAPS_LAYERS
    ).get_expected_output_features()

    assert isinstance(features, dict)
    assert features.keys() == OVERTURE_MAPS_LAYERS.keys()

    names = [name for group_names in features.values() for name in cast("list[str]", group_names)]
    assert len(names) == len(set(names))
    # only buildings with a known type are in two groups
    parents = {parent for parent in names for name in names if name.startswith(f"{parent}|")}
    assert parents == {"buildings|building"}


def test_overture_maps_layers_detailed_depth() -> None:
    """Test if detailed names are valid, below names of the same group and only in one group."""
    names, detailed_names = (
        cast(
            "dict[str, list[str]]",
            OvertureMapsLoader(
                hierarchy_filter=OVERTURE_MAPS_LAYERS, hierarchy_depth=depth
            ).get_expected_output_features(),
        )
        for depth in ("auto", OVERTURE_MAPS_LAYERS_DETAILED_DEPTH)
    )

    assert detailed_names.keys() == names.keys()
    for group, group_names in detailed_names.items():
        assert all(
            any(f"{detailed_name}|".startswith(f"{name}|") for name in names[group])
            for detailed_name in group_names
        )
        assert len(group_names) >= len(names[group])

    all_names = list(chain.from_iterable(detailed_names.values()))
    assert len(all_names) == len(set(all_names))
    assert detailed_names["building"] == ["buildings|building"]


# TODO: decide what to do with OvertureMaps test after 60 day retention rule
# NOTE: maybe download cached file locally and add to the test files from a current release version
# from typing import Optional
# from unittest import TestCase

# import pytest
# from shapely import box
# from shapely.geometry import Polygon
# from shapely.geometry.base import BaseGeometry

# from srai.loaders.overture import OvertureMapsLoader

# ut = TestCase()
# TEST_OVERTUREMAPS_RELEASE_VERSION = "2024-08-20.0"


# @pytest.mark.parametrize(  # type: ignore
#     "test_geometries,theme_type_pairs,hierarchy_depth,places_confidence_score,"
#     "include_all_columns,expected_result_length,expected_features_columns_length",
#     [
#         (
#             [
#                 Polygon(
#                     [
#                         (7.416769421059001, 43.7346112362936),
#                         (7.416769421059001, 43.730681304758946),
#                         (7.4218262821731, 43.730681304758946),
#                         (7.4218262821731, 43.7346112362936),
#                     ]
#                 )
#             ],
#             None,
#             0,
#             0.75,
#             True,
#             895,
#             8,
#         ),
#         (
#             [
#                 Polygon(
#                     [
#                         (7.416769421059001, 43.7346112362936),
#                         (7.416769421059001, 43.730681304758946),
#                         (7.4218262821731, 43.730681304758946),
#                         (7.4218262821731, 43.7346112362936),
#                     ]
#                 ),
#                 box(0, 0, 1, 1),
#             ],
#             [("base", "water"), ("base", "land_use"), ("base", "land")],
#             None,
#             0,
#             False,
#             93,
#             20,
#         ),
#         (
#             [
#                 Polygon(
#                     [
#                         (7.416769421059001, 43.7346112362936),
#                         (7.416769421059001, 43.730681304758946),
#                         (7.4218262821731, 43.730681304758946),
#                         (7.4218262821731, 43.7346112362936),
#                     ]
#                 ),
#                 Polygon(
#                     [
#                         (16.8073393, 51.1389477),
#                         (17.0278673, 51.0426754),
#                         (17.1762192, 51.1063195),
#                         (16.9580276, 51.2093551),
#                         (16.8073393, 51.1389477),
#                     ]
#                 ),
#             ],
#             [("places", "place")],
#             99,
#             0.9,
#             False,
#             327,
#             205,
#         ),
#     ],
# )
# def test_overture_maps_loader(
#     test_geometries: list[BaseGeometry],
#     theme_type_pairs: Optional[list[tuple[str, str]]],
#     hierarchy_depth: Optional[int],
#     places_confidence_score: float,
#     include_all_columns: bool,
#     expected_result_length: int,
#     expected_features_columns_length: int,
# ) -> None:
#     """Test `OvertureMapsLoader.load()`."""
#     loader = OvertureMapsLoader(
#         release=TEST_OVERTUREMAPS_RELEASE_VERSION,
#         theme_type_pairs=theme_type_pairs,
#         include_all_possible_columns=include_all_columns,
#         hierarchy_depth=hierarchy_depth,
#         places_minimal_confidence=places_confidence_score,
#     )
#     result = loader.load(area=test_geometries, ignore_cache=True)

#     assert len(result) == expected_result_length, (
#         f"Mismatched result length ({len(result)}, {expected_result_length})"
#     )
#     assert len(result.columns) == expected_features_columns_length + 1, (
#         f"Mismatched columns length ({len(result.columns)},"
#         f" {expected_features_columns_length + 1})"
#     )
