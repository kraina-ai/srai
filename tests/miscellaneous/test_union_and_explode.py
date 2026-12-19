"""Tests for union_and_explode."""

from typing import Optional

import pytest
from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Point, Polygon, box
from shapely.geometry.base import BaseGeometry

from srai.geometry import union_and_explode


@pytest.mark.parametrize(  # type: ignore
    "geometries,expected_areas,expected_others",
    [
        ([box(0, 0, 1, 1), box(1, 0, 2, 1)], [2.0], []),  # valid coverage
        ([box(0, 0, 1, 1), box(0.5, 0, 1.5, 1)], [1.5], []),  # overlap, coverage union is invalid
        ([box(0, 0, 1, 2), box(1, 0, 2, 1), box(1, 1, 2, 2)], [4.0], []),  # mismatched edges
        ([box(0, 0, 2, 2), box(0.5, 0.5, 1, 1)], [4.0], []),  # contained
        ([box(0, 0, 1, 1), box(3, 3, 4, 4)], [1.0, 1.0], []),  # disjoint
        (
            [
                GeometryCollection(
                    [box(0, 0, 1, 1), Point(9, 9), MultiPolygon([box(5, 5, 6, 6), box(7, 7, 8, 8)])]
                ),
                LineString([(20, 20), (21, 21)]),
                None,
                Point(),
            ],
            [1.0, 1.0, 1.0],
            ["POINT (9 9)", "LINESTRING (20 20, 21 21)"],
        ),  # collections are split, points and lines are kept, empty geometries are dropped
        ([Point(0, 0), Point(1, 1)], [], ["POINT (0 0)", "POINT (1 1)"]),
        (
            [Polygon([(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]), Point(5, 5, 1)],
            [1.0],
            ["POINT (5 5)"],
        ),  # Z coordinates are removed
        ([], [], []),
    ],
)
def test_union_and_explode(
    geometries: list[Optional[BaseGeometry]],
    expected_areas: list[float],
    expected_others: list[str],
) -> None:
    """Test that polygons are merged and all geometries are split into single parts."""
    result = union_and_explode(geometries)
    polygons = [geometry for geometry in result if geometry.geom_type == "Polygon"]
    others = [geometry.wkt for geometry in result if geometry.geom_type != "Polygon"]

    assert sorted(polygon.area for polygon in polygons) == pytest.approx(expected_areas)
    assert all(polygon.is_valid and not polygon.has_z for polygon in polygons)
    assert others == expected_others
