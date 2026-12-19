"""Tests for VectorTiles class."""

import asyncio
import gzip
import json
import struct
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path

import httpx
import pytest
from shapely.geometry import Polygon

from srai.loaders import VectorTiles
from srai.loaders.vector_loaders import vector_tiles as module

brotli = pytest.importorskip("brotli")

URL = "https://download.test/osm/osm.versatiles"
# Wroclaw: tiles 559_342, 560_341 and 560_342 of zoom 10, parents 279_171, 280_170 and 280_171.
AREA = Polygon(
    [
        (16.8073393, 51.1389477),
        (17.0278673, 51.0426754),
        (17.1762192, 51.1063195),
        (16.9580276, 51.2093551),
        (16.8073393, 51.1389477),
    ]
)
TILES = {
    (10, 559, 342): b"tile 10/559/342",
    (10, 560, 341): b"tile 10/560/341",
    (10, 560, 342): b"tile 10/560/342",
    (10, 561, 341): b"tile 10/561/341, outside of the area",
    (9, 280, 170): b"tile 9/280/170",
    (2, 2, 1): b"tile 2/2/1",
}
METADATA = {"vector_layers": [{"id": "water"}], "attribution": "OSM"}


def versatiles(tiles: dict[tuple[int, int, int], bytes]) -> bytes:
    """Return a VersaTiles container of `tiles`, Brotli compressed."""
    body = bytearray(66)
    metadata = brotli.compress(json.dumps(METADATA).encode())
    metadata_offset = len(body)
    body += metadata
    blocks: dict[tuple[int, int, int], dict[tuple[int, int], bytes]] = defaultdict(dict)
    for (z, x, y), data in tiles.items():
        blocks[(z, x >> 8, y >> 8)][(x & 255, y & 255)] = data
    block_index = b""
    for (z, column, row), cells in blocks.items():
        cols, rows = [c for c, _ in cells], [r for _, r in cells]
        offset, blobs, entries = len(body), b"", b""
        for r in range(min(rows), max(rows) + 1):
            for c in range(min(cols), max(cols) + 1):
                blob = brotli.compress(cells[(c, r)]) if (c, r) in cells else b""
                entries += struct.pack(">QI", len(blobs) if blob else 0, len(blob))
                blobs += blob
        index = brotli.compress(entries)
        body += blobs + index
        bounds = (min(cols), min(rows), max(cols), max(rows))
        entry = (z, column, row, *bounds, offset, len(blobs), len(index))
        block_index += struct.pack(">BIIBBBBQQI", *entry)
    block_index = brotli.compress(block_index)
    index_offset = len(body)
    body += block_index
    zooms = [z for z, _, _ in tiles]
    body[:66] = (
        b"versatiles_v02"
        + bytes([0x20, 2, min(zooms), max(zooms)])
        + struct.pack(">iiii", -1800000000, -850511287, 1800000000, 850511287)
        + struct.pack(">QQQQ", metadata_offset, len(metadata), index_offset, len(block_index))
    )
    return bytes(body)


@pytest.fixture  # type: ignore
def remote(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Serve the container at URL with HTTP range requests; return the ranges requested."""
    archive = versatiles(TILES)
    ranges: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == URL
        ranges.append(request.headers["Range"])
        start, end = map(int, request.headers["Range"][len("bytes=") :].split("-"))
        return httpx.Response(206, content=archive[start : end + 1])

    monkeypatch.setattr(
        module, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    return ranges


def test_local_versatiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test if tiles of a local container are read, without missing ones and HTTP."""
    monkeypatch.setattr(module, "_client", lambda: pytest.fail("HTTP client of a local file"))
    path = tmp_path / "osm.versatiles"
    path.write_bytes(versatiles(TILES))
    tiles = VectorTiles(path, storage_path=tmp_path / "cache")

    assert tiles.tilejson() == METADATA | {"minzoom": 2, "maxzoom": 10}
    assert tiles.get_tiles(10, [(560, 341), (560, 342), (0, 0)]) == {
        (560, 341): TILES[(10, 560, 341)],
        (560, 342): TILES[(10, 560, 342)],
    }
    assert tiles.download(AREA) == path
    assert not (tmp_path / "cache").exists()


def test_remote_versatiles(tmp_path: Path, remote: list[str]) -> None:
    """Test if tiles of an area are downloaded once, read at once, and kept on disk."""
    tiles = VectorTiles(URL, storage_path=tmp_path)
    cache = tiles.download(AREA, min_zoom=9)

    assert cache.parent == tmp_path and cache.name.startswith("osm_")
    # header, metadata, block index, then of each block its tile index and tiles at once
    assert len(remote) == 3 + 2 * 2
    assert tiles.get_tiles(10, [(559, 342), (560, 341)]) == {
        (559, 342): TILES[(10, 559, 342)],
        (560, 341): TILES[(10, 560, 341)],
    }
    assert len(remote) == 7

    remote.clear()
    again = VectorTiles(URL, storage_path=tmp_path)
    assert again.get_tiles(9, [(280, 170), (280, 171)]) == {(280, 170): TILES[(9, 280, 170)]}
    # the cache is found from the header, (280, 171) is missing in the container
    assert len(remote) == 3 + 1
    # a tile out of the area is downloaded when asked for
    assert again.get_tiles(10, [(561, 341)]) == {(561, 341): TILES[(10, 561, 341)]}


@pytest.mark.parametrize("suffix", [".mbtiles", ".pmtiles"])  # type: ignore
def test_local_files(tmp_path: Path, suffix: str) -> None:
    """Test if tiles of local MBTiles and PMTiles files are read."""
    path = tmp_path / f"osm{suffix}"
    tilejson = METADATA | {"minzoom": 9, "maxzoom": 10}
    tiles = {key: value for key, value in TILES.items() if key[0] >= 9}
    if suffix == ".mbtiles":
        mbtiles = module._MBTiles(path, tilejson)
        for (z, x, y), data in tiles.items():
            mbtiles.put(z, {(x, y): data})
    else:
        from pmtiles.tile import Compression, TileType, zxy_to_tileid
        from pmtiles.writer import Writer

        with path.open("wb") as file:
            writer = Writer(file)
            for key in sorted(tiles, key=lambda key: zxy_to_tileid(*key)):
                writer.write_tile(zxy_to_tileid(*key), gzip.compress(tiles[key]))
            header = {"tile_type": TileType.MVT, "tile_compression": Compression.GZIP}
            writer.finalize(header, METADATA)

    vector_tiles = VectorTiles(path)
    assert vector_tiles.tilejson() == tilejson
    assert vector_tiles.get_tiles(10, [(560, 341), (0, 0)]) == {(560, 341): TILES[(10, 560, 341)]}


def test_short_local_file(tmp_path: Path) -> None:
    """Test if a truncated local container is an error."""
    path = tmp_path / "osm.versatiles"
    path.write_bytes(versatiles(TILES)[:-10])
    with pytest.raises(RuntimeError, match="Could not read"):
        VectorTiles(path).tilejson()


def test_cache_kept(tmp_path: Path) -> None:
    """Test if a cache is made once, and not replaced when opened again."""
    path = tmp_path / "cache" / "osm.mbtiles"
    module._MBTiles(path, {"minzoom": 0, "maxzoom": 14}).put(14, {(1, 2): b"tile"})
    cache = module._MBTiles(path, {"minzoom": 5, "maxzoom": 6})

    assert cache.tilejson["maxzoom"] == 14
    assert cache.keys(14, {(1, 2), (2, 1)}) == {(1, 2)}
    assert [file.name for file in path.parent.iterdir()] == ["osm.mbtiles"]


def test_cache_made_at_once(tmp_path: Path) -> None:
    """Test if a cache is made once by many at once, also in an empty file of one being made."""
    path = tmp_path / "osm.mbtiles"
    path.touch()
    keys = {(x, 0) for x in range(8)}

    def make(key: tuple[int, int]) -> None:
        module._MBTiles(path, {"minzoom": 0, "maxzoom": 14}).put(14, {key: b"tile"})

    with ThreadPoolExecutor(8) as executor:
        list(executor.map(make, keys))

    assert module._MBTiles(path).keys(14, keys) == keys
    assert [file.name for file in tmp_path.iterdir()] == ["osm.mbtiles"]


def test_range_not_answered(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test if a server sending the whole file to a range request is an error."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=versatiles(TILES))

    monkeypatch.setattr(
        module, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    with pytest.raises(RuntimeError, match="ranges"):
        VectorTiles(URL).tilejson()


@pytest.mark.parametrize("delay", ["7", "date"])  # type: ignore
def test_retry_after(monkeypatch: pytest.MonkeyPatch, delay: str) -> None:
    """Test if HTTP 429 is retried after its Retry-After, in seconds or until a date."""
    archive = versatiles(TILES)
    statuses: list[int] = []
    sleeps: list[float] = []
    if delay == "date":
        delay = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=30), usegmt=True)

    def handler(request: httpx.Request) -> httpx.Response:
        start, end = map(int, request.headers["Range"][len("bytes=") :].split("-"))
        statuses.append(429 if not statuses else 206)
        if statuses[-1] == 429:
            return httpx.Response(429, headers={"Retry-After": delay})
        return httpx.Response(206, content=archive[start : end + 1])

    async def sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", sleep)
    monkeypatch.setattr(
        module, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    assert VectorTiles(URL).tilejson()["maxzoom"] == 10
    assert statuses[:2] == [429, 206]
    assert sleeps[0] == 7 if delay == "7" else 20 < sleeps[0] <= 30


def test_wrong_source() -> None:
    """Test if a source of another format, or a remote MBTiles file, raises."""
    with pytest.raises(ValueError):
        VectorTiles("osm.osm.pbf")
    with pytest.raises(ValueError):
        VectorTiles("https://download.test/osm.mbtiles")


def test_remote_pmtiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test if tiles of a remote PMTiles file with leaf directories are read in ranges."""
    import io
    import random

    from pmtiles.tile import Compression, TileType, zxy_to_tileid
    from pmtiles.writer import Writer

    # tiles written out of order (not clustered), for leaf directories
    tiles = {
        (14, x, y): b"tile %d/%d" % (x, y) for x in range(8000, 9000) for y in range(5460, 5480)
    }
    tiles.update({key: value for key, value in TILES.items() if key[0] >= 9})
    buffer = io.BytesIO()
    writer = Writer(buffer)
    for key in random.Random(0).sample(sorted(tiles), len(tiles)):
        writer.write_tile(zxy_to_tileid(*key), gzip.compress(tiles[key]))
    header = {"tile_type": TileType.MVT, "tile_compression": Compression.GZIP}
    writer.finalize(header, METADATA)
    archive = buffer.getvalue()
    url = "https://download.test/planet.pmtiles"
    ranges: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == url
        ranges.append(request.headers["Range"])
        start, end = map(int, request.headers["Range"][len("bytes=") :].split("-"))
        return httpx.Response(206, content=archive[start : end + 1])

    monkeypatch.setattr(
        module, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    vector_tiles = VectorTiles(url, storage_path=tmp_path)
    assert vector_tiles.tilejson() == METADATA | {"minzoom": 9, "maxzoom": 14}
    assert int.from_bytes(archive[48:56], "little") > 0  # leaf directories
    xy = [(8964, 5470), (8964, 5471), (8001, 5479), (0, 0)]
    expected = {(x, y): tiles[(14, x, y)] for x, y in xy if (14, x, y) in tiles}
    assert vector_tiles.get_tiles(14, xy) == expected
    assert vector_tiles.get_tiles(10, [(560, 341)]) == {(560, 341): TILES[(10, 560, 341)]}

    ranges.clear()
    again = VectorTiles(url, storage_path=tmp_path)
    assert again.get_tiles(14, xy) == expected
    # the cache is found from the header, root directory and metadata; (0, 0), missing in the
    # file, is looked up in a leaf directory
    assert len(ranges) == 3 + 1
