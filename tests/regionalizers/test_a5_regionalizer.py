"""Tests for A5Regionalizer."""

from contextlib import nullcontext as does_not_raise
from typing import Any
from unittest import TestCase

import a5
import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point

from srai.constants import GEOMETRY_COLUMN, WGS84_CRS
from srai.regionalizers import A5Regionalizer

ut = TestCase()
A5_RESOLUTION = 6


@pytest.fixture  # type: ignore
def expected_a5_indexes() -> list[str]:
    """Get expected a5 indexes."""
    return [
        "4f01800000000000",
        "4f02800000000000",
        "4f04800000000000",
        "4f08800000000000",
        "4f09800000000000",
        "4f0a800000000000",
        "4f0b800000000000",
        "4f0c800000000000",
        "4f0d800000000000",
    ]


@pytest.fixture  # type: ignore
def expected_unbuffered_a5_indexes() -> list[str]:
    """Get expected a5 index for the unbuffered case."""
    return ["4f0d800000000000"]


@pytest.mark.parametrize(  # type: ignore
    "gdf_fixture,expected_a5_indexes_fixture,resolution,buffer,expectation",
    [
        ("gdf_polygons", "expected_a5_indexes", A5_RESOLUTION, True, does_not_raise()),
        ("gdf_polygons", "expected_unbuffered_a5_indexes", A5_RESOLUTION, False, does_not_raise()),
        ("gdf_multipolygon", "expected_a5_indexes", A5_RESOLUTION, True, does_not_raise()),
        ("gdf_empty", "expected_a5_indexes", A5_RESOLUTION, True, pytest.raises(AttributeError)),
        ("gdf_polygons", "expected_a5_indexes", -1, True, pytest.raises(ValueError)),
        ("gdf_polygons", "expected_a5_indexes", 31, True, pytest.raises(ValueError)),
        ("gdf_no_crs", "expected_a5_indexes", A5_RESOLUTION, True, pytest.raises(ValueError)),
    ],
)
def test_transform(
    gdf_fixture: str,
    expected_a5_indexes_fixture: str,
    resolution: int,
    buffer: bool,
    expectation: Any,
    request: Any,
) -> None:
    """Test transform of A5Regionalizer."""
    gdf: gpd.GeoDataFrame = request.getfixturevalue(gdf_fixture)
    a5_indexes: list[str] = request.getfixturevalue(expected_a5_indexes_fixture)
    with expectation:
        gdf_a5 = A5Regionalizer(resolution, buffer=buffer).transform(gdf)

        ut.assertCountEqual(first=gdf_a5.index.to_list(), second=a5_indexes)
        assert GEOMETRY_COLUMN in gdf_a5


def test_requires_rust_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that A5Regionalizer refuses the pure-Python backend of pya5."""
    monkeypatch.setattr("a5.BACKEND", "python")
    with pytest.raises(ImportError):
        A5Regionalizer(A5_RESOLUTION)


def test_points_and_lines() -> None:
    """Test that points and lines are covered with the cells they touch."""
    point, line = Point(17.0, 51.0), LineString([(17.0, 51.0), (17.2, 51.1)])
    gdf = gpd.GeoDataFrame(geometry=[point, line], crs=WGS84_CRS)

    regions = A5Regionalizer(12).transform(gdf)

    assert a5.u64_to_hex(a5.lonlat_to_cell((17.0, 51.0), 12)) in regions.index
    assert len(regions) == len(a5.line_string_to_cells(list(line.coords), 12))
    assert regions.intersects(line).all()
