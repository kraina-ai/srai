"""Tests of vector tiles and rendered tiles of Loc2Vec."""

import gzip
import json
import sqlite3
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest

from srai.embedders.loc2vec.rendering import build_vector_tiles, render_tiles
from srai.loaders.osm_loaders.filters import LOC2VEC_CHANNEL_GEOMETRY
from tests.embedders.loc2vec.conftest import CENTER, meters, requires_renderer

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


@requires_renderer  # type: ignore
def test_render_tiles(mbtiles_path: Path) -> None:
    """Test if each feature is drawn where it lies, in its channel, in its way."""
    tiles = render_tiles(mbtiles_path, np.array([CENTER]))
    assert tiles.shape == (1, 12, 128, 128)
    assert tiles.dtype == np.uint8
    tile = dict(zip(CHANNELS, tiles[0]))

    # The building: a filled square of 40 m, without antialiasing.
    assert set(np.unique(tile["buildings"])) == {0, 255}
    assert _lit(tile["buildings"]) == pytest.approx((40 / PIXEL) ** 2, rel=0.1)
    assert tile["buildings"][60:68, 60:68].all()

    # The road: a band 4 pixels wide, 60 m (38 pixels) north of the center.
    assert _lit(tile["roads_major"]) == pytest.approx(4 * 128, rel=0.1)
    assert tile["roads_major"][25:27].all()
    assert not tile["roads_major"][32:].any()

    # The stream: a line 1.5 pixels wide, 80 m (51 pixels) west of the center.
    assert _lit(tile["water"]) == pytest.approx(1.5 * 128, rel=0.15)
    assert not tile["water"][:, 16:].any()

    # The bus stop and the school: one dot each, the school at the centroid of its polygon.
    # The antialiased edge of a dot of radius 2.5 lies inside it: it covers a circle of radius 2.
    dot = np.pi * 2.0**2
    assert _lit(tile["transport"]) == pytest.approx(dot, rel=0.1)
    assert tile["transport"][102, 25] == 255
    assert _lit(tile["poi_civic"]) == pytest.approx(dot, rel=0.1)
    assert tile["poi_civic"][102, 102] == 255

    # Channels without features in the file stay black.
    for channel in set(CHANNELS) - {"buildings", "roads_major", "water", "transport", "poi_civic"}:
        assert not tile[channel].any()


@requires_renderer  # type: ignore
def test_render_tiles_views(mbtiles_path: Path, features_path: Path, tmp_path: Path) -> None:
    """Test if centers, bearings, resolutions and encodings change tiles as they should."""
    north_up = render_tiles(mbtiles_path, np.array([CENTER]))[0]
    again, shifted, fine = render_tiles(
        mbtiles_path,
        np.array([CENTER, meters(80, 0), CENTER]),
        meters_per_pixel=np.array([PIXEL, PIXEL, PIXEL / 2]),
    )
    east_up = render_tiles(mbtiles_path, np.array([CENTER]), bearings=np.array([90.0]))[0]
    buildings, roads = CHANNELS.index("buildings"), CHANNELS.index("roads_major")

    np.testing.assert_array_equal(again, north_up)

    # A center 80 m (51 pixels) to the east moves the building to the left.
    assert shifted[buildings][60:68, 9:17].all()
    assert not shifted[buildings][:, 30:].any()

    # Twice the resolution: four times the building.
    assert _lit(fine[buildings]) == pytest.approx(4 * _lit(north_up[buildings]), rel=0.1)

    # Half the resolution needs vector tiles of a lower zoom: a quarter of the building, and
    # lines as wide as before.
    with pytest.raises(ValueError, match="too coarse"):
        render_tiles(mbtiles_path, np.array([CENTER]), meters_per_pixel=2 * PIXEL)
    coarse_path = build_vector_tiles(features_path, tmp_path / "coarse.mbtiles", zoom=13)
    coarse = render_tiles(coarse_path, np.array([CENTER]), meters_per_pixel=2 * PIXEL)[0]
    assert _lit(coarse[buildings]) == pytest.approx(_lit(north_up[buildings]) / 4, rel=0.1)
    assert _lit(coarse[roads]) == pytest.approx(4 * 128, rel=0.1)

    # East up: the map turns counterclockwise, the road in the north goes to the left.
    assert np.mean(east_up != np.rot90(north_up, axes=(1, 2))) < 0.01
    assert east_up[roads][:, 25:27].all()

    bits = render_tiles(mbtiles_path, np.array([CENTER]), pixel_encoding="bits")
    assert bits.shape == (1, 12, 128, 16)
    np.testing.assert_array_equal(bits[0], np.packbits(north_up >= 128, axis=-1))

    out = np.zeros((1, 12, 128, 128), dtype=np.uint8)
    assert render_tiles(mbtiles_path, np.array([CENTER]), out=out) is out
    np.testing.assert_array_equal(out[0], north_up)

    in_file = render_tiles(mbtiles_path, np.array([CENTER]), out=tmp_path / "tiles.npy")
    assert isinstance(in_file, np.memmap)
    np.testing.assert_array_equal(np.load(tmp_path / "tiles.npy")[0], north_up)


@requires_renderer  # type: ignore
def test_render_tiles_wrong_input(mbtiles_path: Path, tmp_path: Path) -> None:
    """Test if what would silently give black tiles raises instead."""
    with pytest.raises(ValueError, match="Nothing is drawn"):
        render_tiles(mbtiles_path, np.array([CENTER]), channel_geometry={"rivers": "line"})

    with pytest.raises(ValueError, match="too coarse"):
        render_tiles(mbtiles_path, np.array([[17.0, 75.0]]))

    with pytest.raises(FileNotFoundError):
        render_tiles(tmp_path / "missing.mbtiles", np.array([CENTER]))

    with pytest.raises(ValueError, match="out must have shape"):
        render_tiles(mbtiles_path, np.array([CENTER]), out=np.zeros((1, 12, 64, 64), np.uint8))

    assert render_tiles(mbtiles_path, np.empty((0, 2))).shape == (0, 12, 128, 128)


@requires_renderer  # type: ignore
def test_render_tiles_in_processes(monaco_mbtiles_path: Path) -> None:
    """Test if tiles of Monaco from a pool of processes equal those of one process."""
    generator = np.random.default_rng(0)
    centers = generator.uniform([7.412, 43.728], [7.432, 43.746], size=(300, 2))
    bearings = generator.uniform(0, 360, size=300)

    one = render_tiles(monaco_mbtiles_path, centers, bearings, processes=1)
    pool = render_tiles(monaco_mbtiles_path, centers, bearings, processes=2)

    np.testing.assert_array_equal(pool, one)
    # Every channel has something to show somewhere in Monaco.
    assert one.any(axis=(0, 2, 3)).all()
    assert (one[:, CHANNELS.index("buildings")].reshape(300, -1).any(axis=1)).mean() > 0.5
