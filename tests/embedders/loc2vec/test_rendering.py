"""Tests of rendered tiles of Loc2Vec."""

from pathlib import Path

import numpy as np
import pytest

from srai.embedders.loc2vec import SHORTBREAD_CHANNELS
from srai.embedders.loc2vec.channels import DOT_RADIUS, STREET_WIDTHS, WATER_LINE_WIDTHS
from srai.embedders.loc2vec.rendering import decode_tile, encode_tile, render_tiles
from tests.embedders.loc2vec.conftest import (
    CENTER,
    MADE_UP_SHORTBREAD,
    MONACO_SHORTBREAD,
    SEA,
    TOWN,
    meters,
    requires_renderer,
)

CHANNELS = list(SHORTBREAD_CHANNELS)
PIXEL = 200 / 128
ROAD = STREET_WIDTHS["primary"]


def _lit(tile: np.ndarray) -> float:
    """Return the area of a channel that is drawn, in pixels."""
    return float(tile.sum()) / 255


@requires_renderer  # type: ignore
def test_render_tiles() -> None:
    """Test if each feature is drawn where it lies, in its channel, in its way."""
    tiles = render_tiles(MADE_UP_SHORTBREAD, np.array([CENTER]))
    assert tiles.shape == (1, 12, 128, 128)
    assert tiles.dtype == np.uint8
    tile = dict(zip(CHANNELS, tiles[0]))

    # The building: a filled square of 40 m, without antialiasing.
    assert set(np.unique(tile["buildings"])) == {0, 255}
    assert _lit(tile["buildings"]) == pytest.approx((40 / PIXEL) ** 2, rel=0.1)
    assert tile["buildings"][60:68, 60:68].all()

    # The road: a band 9.34 pixels wide, 60 m (38 pixels) north of the center.
    assert _lit(tile["roads_major"]) == pytest.approx(ROAD * 128, rel=0.1)
    assert tile["roads_major"][23:29].all()
    assert not tile["roads_major"][32:].any()

    # The stream: a line 1.27 pixels wide, 80 m (51 pixels) west of the center.
    assert _lit(tile["water"]) == pytest.approx(WATER_LINE_WIDTHS["stream"] * 128, rel=0.15)
    assert not tile["water"][:, 16:].any()

    # The bus stop and the school: one dot each. The antialiased edge of a dot lies inside it: it
    # covers a circle of a radius half a pixel smaller.
    dot = np.pi * (DOT_RADIUS - 0.5) ** 2
    assert _lit(tile["transport"]) == pytest.approx(dot, rel=0.1)
    assert tile["transport"][102, 25] == 255
    assert _lit(tile["poi_civic"]) == pytest.approx(dot, rel=0.1)
    assert tile["poi_civic"][102, 102] == 255

    # Channels without features in the archive stay black.
    for channel in set(CHANNELS) - {"buildings", "roads_major", "water", "transport", "poi_civic"}:
        assert not tile[channel].any()


@requires_renderer  # type: ignore
def test_render_tiles_views() -> None:
    """Test if centers, bearings, resolutions and encodings change tiles as they should."""
    north_up = render_tiles(MADE_UP_SHORTBREAD, np.array([CENTER]))[0]
    again, shifted, fine = render_tiles(
        MADE_UP_SHORTBREAD,
        np.array([CENTER, meters(80, 0), CENTER]),
        meters_per_pixel=np.array([PIXEL, PIXEL, PIXEL / 2]),
    )
    east_up = render_tiles(MADE_UP_SHORTBREAD, np.array([CENTER]), np.array([90.0]))[0]
    buildings, roads = CHANNELS.index("buildings"), CHANNELS.index("roads_major")

    np.testing.assert_array_equal(again, north_up)

    # A center 80 m (51 pixels) to the east moves the building to the left.
    assert shifted[buildings][60:68, 9:17].all()
    assert not shifted[buildings][:, 30:].any()

    # Twice the resolution: four times the building.
    assert _lit(fine[buildings]) == pytest.approx(4 * _lit(north_up[buildings]), rel=0.1)

    # Half the resolution is drawn from vector tiles of zoom 13: a quarter of the building, and
    # lines as wide as before.
    coarse = render_tiles(MADE_UP_SHORTBREAD, np.array([CENTER]), meters_per_pixel=2 * PIXEL)[0]
    assert _lit(coarse[buildings]) == pytest.approx(_lit(north_up[buildings]) / 4, rel=0.1)
    assert _lit(coarse[roads]) == pytest.approx(ROAD * 128, rel=0.1)

    # East up: the map turns counterclockwise, the road in the north goes to the left.
    assert np.mean(east_up != np.rot90(north_up, axes=(1, 2))) < 0.01
    assert east_up[roads][:, 23:29].all()

    bits = render_tiles(MADE_UP_SHORTBREAD, np.array([CENTER]), pixel_encoding="bits")
    assert bits.shape == (1, 12, 128, 16)
    np.testing.assert_array_equal(bits[0], np.packbits(north_up >= 128, axis=-1))

    compressed = render_tiles(MADE_UP_SHORTBREAD, np.array([CENTER, CENTER]), compress=True)
    assert compressed.shape == (2,)
    assert isinstance(compressed[0], bytes)
    np.testing.assert_array_equal(np.round(decode_tile(compressed[1]) * 255), north_up)


def test_encode_tile() -> None:
    """Test if tiles of both encodings come back as values between 0 and 1."""
    pixels = np.random.default_rng(0).integers(0, 2, size=(3, 16, 16), dtype=np.uint8)
    pixels[0, 0, -1] = 0  # a trailing zero byte must survive
    from_bits = decode_tile(encode_tile(np.packbits(pixels, axis=-1)))
    from_bytes = decode_tile(encode_tile(pixels * 255))

    assert from_bits.dtype == np.float32
    np.testing.assert_array_equal(from_bits, pixels)
    np.testing.assert_array_equal(from_bytes, pixels)
    assert decode_tile(encode_tile(np.full((1, 8, 8), 51, np.uint8)))[0, 0, 0] == pytest.approx(0.2)


@requires_renderer  # type: ignore
def test_render_tiles_wrong_input(tmp_path: Path) -> None:
    """Test if wrong channels, latitudes or files raise."""
    labels = {"labels": [{"type": "symbol"}]}
    with pytest.raises(ValueError, match="must be of types"):
        render_tiles(MADE_UP_SHORTBREAD, np.array([CENTER]), channels=labels)

    # Beyond 85 degrees a view of 1.5625 m per pixel needs vector tiles of zoom 12.
    with pytest.raises(ValueError, match="too coarse"):
        render_tiles(MADE_UP_SHORTBREAD, np.array([[17.0, 85.0]]))

    with pytest.raises(FileNotFoundError):
        render_tiles(tmp_path / "missing.mbtiles", np.array([CENTER]))

    assert render_tiles(MADE_UP_SHORTBREAD, np.empty((0, 2))).shape == (0, 12, 128, 128)
    assert render_tiles(MADE_UP_SHORTBREAD, np.empty((0, 2)), compress=True).shape == (0,)


@requires_renderer  # type: ignore
def test_render_tiles_in_processes() -> None:
    """Test if tiles of Monaco from a pool of processes equal those of one process."""
    generator = np.random.default_rng(0)
    centers = generator.uniform([7.4267, 43.7290], [7.4487, 43.7449], size=(300, 2))
    bearings = generator.uniform(0, 360, size=300)

    one = render_tiles(MONACO_SHORTBREAD, centers, bearings, processes=1)
    pool = render_tiles(MONACO_SHORTBREAD, centers, bearings, processes=2)

    np.testing.assert_array_equal(pool, one)
    # The sea and the town of the tile are drawn.
    drawn = one.any(axis=(0, 2, 3))
    assert drawn[CHANNELS.index("water")] and drawn[CHANNELS.index("buildings")]


@requires_renderer  # type: ignore
def test_shortbread_channels() -> None:
    """Test if channels of Shortbread tiles fill the sea and draw a town of Monaco."""
    sea, town = render_tiles(MONACO_SHORTBREAD, np.array([SEA, TOWN]), processes=1)
    lit = {channel: float((tile >= 128).mean()) for channel, tile in zip(CHANNELS, town)}

    # The sea is a polygon of the ocean: the water channel is all white, the others black.
    assert (sea[CHANNELS.index("water")] == 255).all()
    assert not np.delete(sea, CHANNELS.index("water"), axis=0).any()

    for channel in ("buildings", "roads_minor", "paths", "poi_commerce"):
        assert lit[channel] > 0.002, channel
    assert lit["rail"] == 0
