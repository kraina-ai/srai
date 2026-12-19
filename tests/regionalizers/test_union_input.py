"""Tests that spatial index regionalizers merge the input geometries first."""

import geopandas as gpd
import pytest
from shapely.geometry import Polygon, box

from srai.constants import WGS84_CRS
from srai.regionalizers import A5Regionalizer, H3Regionalizer, Regionalizer, S2Regionalizer


@pytest.mark.parametrize(  # type: ignore
    "regionalizer",
    [
        H3Regionalizer(5),
        H3Regionalizer(5, buffer=False),
        S2Regionalizer(9),
        S2Regionalizer(9, buffer=False),
        A5Regionalizer(8),
        A5Regionalizer(8, buffer=False),
    ],
)
def test_split_input_gives_same_regions(regionalizer: Regionalizer) -> None:
    """Test that a tiled area gives the same regions as the area as a single polygon."""
    whole = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs=WGS84_CRS)
    tiles = gpd.GeoDataFrame(
        geometry=[
            box(x / 10, y / 10, (x + 1) / 10, (y + 1) / 10) for x in range(10) for y in range(10)
        ],
        crs=WGS84_CRS,
    )

    expected = regionalizer.transform(whole)
    result = regionalizer.transform(tiles)

    assert not expected.empty
    assert sorted(result.index) == sorted(expected.index)


@pytest.mark.parametrize(  # type: ignore
    "regionalizer", [H3Regionalizer(5), S2Regionalizer(9), A5Regionalizer(8)]
)
def test_z_coordinates_are_ignored(regionalizer: Regionalizer) -> None:
    """Test that 3D geometries give the same regions as 2D ones."""
    flat = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs=WGS84_CRS)
    with_z = gpd.GeoDataFrame(
        geometry=[Polygon([(0, 0, 10), (1, 0, 10), (1, 1, 10), (0, 1, 10)])], crs=WGS84_CRS
    )

    assert sorted(regionalizer.transform(with_z).index) == sorted(
        regionalizer.transform(flat).index
    )
