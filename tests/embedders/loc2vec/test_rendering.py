"""Tests of vector tiles and rendered tiles of Loc2Vec."""

import gzip
import json
import sqlite3
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest

from srai.embedders.loc2vec.rendering import build_vector_tiles
from srai.loaders.osm_loaders.filters import LOC2VEC_CHANNEL_GEOMETRY

CHANNELS = list(LOC2VEC_CHANNEL_GEOMETRY)
PIXEL = 200 / 128


def _lit(tile: np.ndarray) -> float:
    """Return the area of a channel that is drawn, in pixels."""
    return float(tile.sum()) / 255


def test_build_vector_tiles(monaco_mbtiles_path: Path) -> None:
    """Test if tiles of Monaco have one zoom and a layer per channel and geometry type."""
    with sqlite3.connect(monaco_mbtiles_path) as connection:
        metadata = dict(connection.execute("SELECT name, value FROM metadata").fetchall())
        tiles = connection.execute("SELECT zoom_level, tile_data FROM tiles").fetchall()

    assert metadata["minzoom"] == metadata["maxzoom"] == "14"
    assert len(tiles) >= 4
    assert {zoom for zoom, _ in tiles} == {14}

    layers = {layer["id"] for layer in json.loads(metadata["json"])["vector_layers"]}
    assert {"buildings_poly", "roads_major_line", "paths_line", "water_poly"} <= layers
    assert {"transport_point", "poi_commerce_point", "poi_civic_point"} <= layers
    # Point channels have dots only, area channels polygons only.
    assert not {"poi_civic_poly", "poi_commerce_poly", "transport_line", "buildings_line"} & layers

    fullest = gzip.decompress(max((data for _, data in tiles), key=len))
    assert b"buildings_poly" in fullest
    assert b"poi_commerce_point" in fullest


def test_build_vector_tiles_wrong_input(
    features_gdf: gpd.GeoDataFrame, features_path: Path, tmp_path: Path
) -> None:
    """Test if a file without channels, or with nothing to draw, raises."""
    with pytest.raises(ValueError, match="no column of any channel"):
        build_vector_tiles(features_path, tmp_path / "tiles.mbtiles", {"rivers": "line"})

    with pytest.raises(ValueError, match="must be one of"):
        build_vector_tiles(features_path, tmp_path / "tiles.mbtiles", {"buildings": "polygon"})

    # A point has no area: nothing of a bus stop is drawn in a channel of areas.
    features_gdf[["geometry", "transport"]].iloc[3:4].to_parquet(tmp_path / "bus_stop.parquet")
    with pytest.raises(ValueError, match="no feature to draw"):
        build_vector_tiles(
            tmp_path / "bus_stop.parquet", tmp_path / "tiles.mbtiles", {"transport": "area"}
        )
