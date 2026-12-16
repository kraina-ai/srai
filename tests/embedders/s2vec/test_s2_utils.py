"""Tests for S2 utils."""

from contextlib import nullcontext as does_not_raise
from typing import Any

import numpy as np
import pytest
from s2sphere import CellId, LatLng

from srai.embedders.s2vec import s2_utils


@pytest.mark.parametrize(  # type: ignore
    "token,target_level,expectation",
    [
        ("invalid_token", 18, pytest.raises(ValueError)),
        ("470fc275", 1, pytest.raises(ValueError)),
        ("470fc275", 18, does_not_raise()),
    ],
)
def test_get_children_from_token_incorrect_params(
    token: str, target_level: int, expectation: Any
) -> None:
    """Test that incorrect tokens or target_level raise ValueError."""
    with expectation:
        s2_utils.get_children_from_token(token, target_level)


def test_get_children_from_token() -> None:
    """Test that S2 children cells are properly returned (correct amount of cells and level)."""
    token = "470fc275"
    parent_level = CellId.from_token(token).level()
    target_level = 18

    children = s2_utils.get_children_from_token(token, target_level)
    assert len(children) == 4 ** (target_level - parent_level)
    for child_token in children.index:
        child_level = CellId.from_token(child_token).level()
        assert child_level == target_level


@pytest.mark.parametrize(  # type: ignore
    "lat,lon",
    [
        (51.5074, -0.1278),  # London: S2 grid aligned with lat/lon
        (52.23, 21.01),  # Warsaw: S2 grid rotated against lat/lon
        (40.71, -74.0),  # New York: different S2 face
    ],
)
def test_sort_patches(lat: float, lon: float) -> None:
    """Test that sorted patches form a grid where grid neighbours are S2 edge neighbours."""
    parent = CellId.from_lat_lng(LatLng.from_degrees(lat, lon)).parent(11)
    gdf = s2_utils.get_children_from_token(parent.to_token(), target_level=14)
    shuffled = gdf.sample(frac=1, random_state=42)

    cells = [CellId.from_token(token) for token in s2_utils.sort_patches(shuffled).index]
    n = 8
    for position, cell in enumerate(cells):
        row, col = divmod(position, n)
        neighbours = {neighbour.id() for neighbour in cell.get_edge_neighbors()}
        if col + 1 < n:
            assert cells[position + 1].id() in neighbours
        if row + 1 < n:
            assert cells[position + n].id() in neighbours


@pytest.mark.parametrize("level_difference", [0, 1, 2, 3])  # type: ignore
def test_get_window_rows(level_difference: int) -> None:
    """Stride img_size gives the images; at half of it every patch lies in exactly four windows."""
    first = CellId.from_lat_lng(LatLng.from_degrees(52.23, 21.01)).parent(11)
    images = [first, first.get_edge_neighbors()[0]]
    level = 11 + level_difference
    ids = [t for c in images for t in s2_utils.get_children_from_token(c.to_token(), level).index]
    n = 2**level_difference  # image side in patches, as S2VecEmbedder.img_size

    tiles = s2_utils.get_window_rows(ids, n, n)
    assert sorted(map(tuple, tiles.tolist())) == [tuple(range(k, k + n * n)) for k in (0, n * n)]

    # the stride S2VecEmbedder uses; equal patch and image levels leave one window per patch
    half = s2_utils.get_window_rows(ids, n, max(1, n // 2))
    hits = 4 if n > 1 else 1
    assert np.bincount(half[half >= 0], minlength=len(ids)).tolist() == [hits] * len(ids)
