"""Tests of Loc2VecTileRenderer, on a vector tile of Monaco and made-up features."""

from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import Point

from srai.constants import REGIONS_INDEX, WGS84_CRS
from srai.embedders.loc2vec import Loc2VecTileRenderer
from srai.embedders.loc2vec.rendering import build_vector_tiles, decode_tile, feature_channels
from srai.loaders import VectorTiles
from srai.loaders.osm_loaders.filters import LOC2VEC_CHANNEL_GEOMETRY
from srai.regionalizers import SlippyMapRegionalizer
from tests.embedders.loc2vec.conftest import (
    MONACO_SHORTBREAD,
    SEA,
    TOWN,
    requires_renderer,
    square,
)

CHANNELS = list(LOC2VEC_CHANNEL_GEOMETRY)


def _regions(*points: tuple[float, float]) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        geometry=[Point(point).buffer(0.0005) for point in points],
        index=pd.Index([f"r{i}" for i in range(len(points))], name=REGIONS_INDEX),
        crs=WGS84_CRS,
    )


@requires_renderer  # type: ignore
def test_tiles_of_monaco(tmp_path: Path) -> None:
    """Test if tiles and positives of regions come as compressed bytes with their squares."""
    regions = _regions(TOWN, SEA, (7.40, 43.70))
    renderer = Loc2VecTileRenderer(MONACO_SHORTBREAD, positives_per_location=4)
    tiles = renderer.transform(regions, seed=0, processes=1)

    assert tiles.index.equals(regions.index)
    assert tiles.crs == WGS84_CRS
    assert list(tiles.columns) == ["tile", "occupancy", "geometry", "positives"]
    town, sea, outside = (decode_tile(tile) for tile in tiles["tile"])
    assert town.shape == (12, 128, 128)
    assert town.any(axis=(1, 2)).sum() >= 6
    assert sea[5].all()  # the water channel
    assert not outside.any()  # beyond the one vector tile of the file
    assert tiles["occupancy"].iloc[1] == pytest.approx(1 / 12)
    assert tiles["occupancy"].iloc[2] == 0

    # The square of a tile is 200 m a side, around the centroid of its region.
    area = gpd.GeoSeries(tiles.geometry, crs=WGS84_CRS).to_crs(32632).area
    np.testing.assert_allclose(area, 200**2, rtol=0.01)
    assert shapely.equals_exact(
        tiles.geometry.centroid.iloc[0], regions.geometry.centroid.iloc[0], 1e-9
    )

    # Positives: other views of the same place, repeatable with a seed.
    assert all(len(positives) == 4 for positives in tiles["positives"])
    positives = np.stack([decode_tile(tile) for tile in tiles["positives"].iloc[0]])
    assert positives.any(axis=(1, 2, 3)).all()
    assert not any(np.array_equal(positive, town) for positive in positives)
    again = renderer.transform(regions, seed=0, processes=1)
    assert list(again["positives"].iloc[0]) == list(tiles["positives"].iloc[0])

    # The frame is kept in GeoParquet.
    tiles.to_parquet(tmp_path / "tiles.parquet")
    read = gpd.read_parquet(tmp_path / "tiles.parquet")
    assert decode_tile(read["tile"].iloc[0]).tolist() == town.tolist()
    assert list(read["positives"].iloc[0]) == list(tiles["positives"].iloc[0])

    anchors = Loc2VecTileRenderer(
        VectorTiles(MONACO_SHORTBREAD), positives_per_location=0, pixel_encoding="uint8"
    ).transform(regions, processes=1)
    assert "positives" not in anchors.columns
    np.testing.assert_array_equal(decode_tile(anchors["tile"].iloc[0]) >= 0.5, town)


@requires_renderer  # type: ignore
def test_nothing_drawn() -> None:
    """Test if tiles with nothing drawn at all warn."""
    with pytest.warns(UserWarning, match="Nothing is drawn"):
        Loc2VecTileRenderer(MONACO_SHORTBREAD).transform(_regions((7.40, 43.70)), processes=1)


@requires_renderer  # type: ignore
def test_tiles_of_slippy_map_regions(
    features_path: Path, mbtiles_path: Path, tmp_path: Path
) -> None:
    """Test if a tile without a fixed extent is the square of its region."""
    area = gpd.GeoDataFrame(geometry=[square(0, 0, 500)], crs=WGS84_CRS)
    regions = SlippyMapRegionalizer(zoom=16).transform(area)
    arguments: dict[str, Any] = {
        "channels": feature_channels(),
        "tile_extent_meters": None,
        "positives_per_location": 0,
        "pixel_encoding": "uint8",
    }

    # A tile of zoom 16 is 384 m wide here, 3 m per pixel: vector tiles of zoom 13 are needed.
    with pytest.raises(ValueError, match="too coarse"):
        Loc2VecTileRenderer(mbtiles_path, **arguments).transform(regions, processes=1)
    coarse = build_vector_tiles(features_path, tmp_path / "coarse.mbtiles", zoom=13)
    tiles = Loc2VecTileRenderer(coarse, **arguments).transform(regions, processes=1)

    np.testing.assert_allclose(tiles.area, regions.area, rtol=0.02)
    anchors = np.stack([decode_tile(tile) for tile in tiles["tile"]])
    assert anchors.shape == (len(regions), 12, 128, 128)
    # The building of 40 m is a square of 13 pixels in the tile of the region it lies in.
    buildings = anchors[:, CHANNELS.index("buildings")].sum(axis=(1, 2))
    assert buildings.sum() == pytest.approx((40 / 3.0) ** 2, rel=0.15)
    home = regions.index.get_loc(regions.index[regions.contains(square(0, 0, 1).centroid)][0])
    assert buildings[home] > 0.2 * buildings.sum()
    # The road crosses the whole area: every tile it passes shows a band from edge to edge.
    roads = anchors[:, CHANNELS.index("roads_major")].sum(axis=(1, 2))
    assert roads.max() == pytest.approx(4 * 128, rel=0.1)
