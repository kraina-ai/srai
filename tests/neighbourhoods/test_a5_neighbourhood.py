"""Tests for A5Neighbourhood."""

import geopandas as gpd
import pytest

from srai.neighbourhoods import A5Neighbourhood

CENTER = "639726e600000000"  # A5 cell at resolution 13 in London
EDGE_NEIGHBOURS = {
    "639726de00000000",
    "639726e200000000",
    "639726ea00000000",
    "639726f200000000",
    "639726f600000000",
}
VERTEX_ONLY_NEIGHBOURS = {"639726da00000000", "639726fa00000000"}
SECOND_RING = {
    "6397269e00000000",
    "639726a200000000",
    "639726ba00000000",
    "639726be00000000",
    "639726c200000000",
    "639726d600000000",
    "639726da00000000",
    "639726ee00000000",
    "639726fa00000000",
    "639726fe00000000",
    "6397270600000000",
}


def test_neighbours() -> None:
    """Test direct neighbours sharing an edge or a vertex."""
    assert A5Neighbourhood().get_neighbours(CENTER) == EDGE_NEIGHBOURS
    assert A5Neighbourhood(include_center=True).get_neighbours(CENTER) == EDGE_NEIGHBOURS | {CENTER}
    assert (
        A5Neighbourhood(vertex_neighbours=True).get_neighbours(CENTER)
        == EDGE_NEIGHBOURS | VERTEX_ONLY_NEIGHBOURS
    )


def test_neighbours_at_distance() -> None:
    """Test rings of neighbours."""
    neighbourhood = A5Neighbourhood()

    assert neighbourhood.get_neighbours_at_distance(CENTER, 0) == set()
    assert neighbourhood.get_neighbours_at_distance(CENTER, 0, include_center=True) == {CENTER}
    assert neighbourhood.get_neighbours_at_distance(CENTER, 1) == EDGE_NEIGHBOURS
    assert neighbourhood.get_neighbours_at_distance(CENTER, 2) == SECOND_RING
    assert neighbourhood.get_neighbours_at_distance(CENTER, -1) == set()


def test_neighbours_up_to_distance() -> None:
    """Test disks of neighbours."""
    neighbourhood = A5Neighbourhood()

    assert neighbourhood.get_neighbours_up_to_distance(CENTER, 2) == EDGE_NEIGHBOURS | SECOND_RING
    assert neighbourhood.get_neighbours_up_to_distance(CENTER, 0) == set()
    assert neighbourhood.get_neighbours_up_to_distance(CENTER, -1) == set()


def test_neighbours_are_symmetric() -> None:
    """Test that a cell is a neighbour of each of its neighbours."""
    for vertex_neighbours in (False, True):
        neighbourhood = A5Neighbourhood(vertex_neighbours=vertex_neighbours)
        for neighbour in neighbourhood.get_neighbours(CENTER):
            assert CENTER in neighbourhood.get_neighbours(neighbour)


def test_neighbours_with_regions() -> None:
    """Test that only the available regions are returned."""
    available = {"639726de00000000", "639726e200000000", "6397269e00000000"}
    regions_gdf = gpd.GeoDataFrame(index=[CENTER, *available])
    neighbourhood = A5Neighbourhood(regions_gdf)

    assert neighbourhood.get_neighbours(CENTER) == {"639726de00000000", "639726e200000000"}
    assert neighbourhood.get_neighbours_at_distance(CENTER, 2) == {"6397269e00000000"}
    assert (
        neighbourhood.get_neighbours_up_to_distance(CENTER, 2, unchecked=True)
        == EDGE_NEIGHBOURS | SECOND_RING
    )


def test_requires_rust_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that A5Neighbourhood refuses the pure-Python backend of pya5."""
    monkeypatch.setattr("a5.BACKEND", "python")
    with pytest.raises(ImportError):
        A5Neighbourhood()
