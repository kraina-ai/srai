"""
Vector tiles.

This module implements reading vector tiles of areas from tile archives: VersaTiles containers
and PMTiles files, local or remote, and local MBTiles files. Tiles of remote archives are
downloaded with HTTP range requests and kept in a local MBTiles file, so each is downloaded once.
"""

import asyncio
import contextlib
import email.utils
import gzip
import hashlib
import json
import operator
import os
import sqlite3
import struct
import tempfile
from collections import defaultdict
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, TypeVar, Union, cast
from urllib.parse import urlparse

import geopandas as gpd
from shapely.geometry.base import BaseGeometry
from tqdm import tqdm

from srai import __version__
from srai._optional import import_optional_dependencies
from srai.loaders._base import prepare_area_gdf_for_loader
from srai.regionalizers.slippy_map_regionalizer import SlippyMapRegionalizer

if TYPE_CHECKING:  # pragma: no cover
    import httpx

T = TypeVar("T")
XY = tuple[int, int]
Read = Callable[[int, int], Awaitable[bytes]]

VERSATILES_OSM = "https://download.versatiles.org/osm-vector/osm-vector.versatiles"
"""VersaTiles' planet of OpenStreetMap in the Shortbread schema, zoom levels 0 to 14."""

USER_AGENT = f"srai/{__version__} (+https://github.com/kraina-ai/srai)"

_RETRIES = 3
_PARALLEL_REQUESTS = 4
# Tiles of an archive less than _GAP bytes apart are read at once, up to _MAX_READ bytes.
_GAP = 256 * 1024
_MAX_READ = 32 * 1024**2
# Tiles kept in memory at once while downloading.
_CHUNK = 1024


class VectorTiles:
    """
    Vector tiles of an archive, downloaded for areas.

    The archive is a VersaTiles container [1] or a PMTiles file [2], local or remote, or a local
    MBTiles [3] file, of Mapbox vector tiles. Tiles of a remote archive are read with HTTP range
    requests, as `versatiles convert --bbox` and `pmtiles extract` do, and kept in an MBTiles file
    in `storage_path` (one for each version of the archive), so each is downloaded once.

    By default the archive is VersaTiles' planet of OpenStreetMap, in the Shortbread schema [4] of
    the vector map of openstreetmap.org. Their download service is meant for downloading parts of
    it [5]; its requests are made 4 at a time with srai's User-Agent. Credit the data:
    "© OpenStreetMap contributors".

    References:
        1. https://github.com/versatiles-org/versatiles-spec
        2. https://github.com/protomaps/PMTiles
        3. https://github.com/mapbox/mbtiles-spec
        4. https://shortbread-tiles.org/schema/
        5. https://docs.versatiles.org/guides/download_tiles.html
    """

    def __init__(
        self,
        source: Union[str, Path] = VERSATILES_OSM,
        storage_path: Union[str, Path] = "files/vector_tiles",
        verbose: bool = False,
    ) -> None:
        """
        Initialize VectorTiles.

        Args:
            source (Union[str, Path], optional): URL or path of a `.versatiles` container or a
                `.pmtiles` file, or path of an `.mbtiles` file. Defaults to VersaTiles' planet of
                OpenStreetMap.
            storage_path (Union[str, Path], optional): directory of the downloaded tiles of remote
                archives. Defaults to "files/vector_tiles".
            verbose (bool, optional): should show the progress of downloads. Defaults to False.
        """
        self.source = str(source)
        self.storage_path = Path(storage_path)
        self.verbose = verbose
        self.remote = urlparse(self.source).scheme in ("http", "https")
        self._suffix = Path(urlparse(self.source).path if self.remote else self.source).suffix
        modules = {".versatiles": ["brotli"], ".pmtiles": ["pmtiles"], ".mbtiles": []}
        if self._suffix not in modules or (self.remote and self._suffix == ".mbtiles"):
            raise ValueError(
                "source must be an URL or path of a .versatiles container or a .pmtiles file, or a"
                f" path of an .mbtiles file, not {self.source}"
            )
        modules[self._suffix] += ["httpx"] if self.remote else []
        import_optional_dependencies(dependency_group="osm", modules=modules[self._suffix])
        self._archive: Optional[Union[_VersaTiles, _RemotePMTiles, _PMTiles, _MBTiles]] = None
        self._cache: Optional[_MBTiles] = None

    def tilejson(self) -> dict[str, Any]:
        """Return the TileJSON of the archive: its zoom levels, vector layers and attribution."""
        return self._call(self._tilejson)

    def download(
        self,
        area: Union[BaseGeometry, Iterable[BaseGeometry], gpd.GeoSeries, gpd.GeoDataFrame],
        min_zoom: Optional[int] = None,
        max_zoom: Optional[int] = None,
    ) -> Path:
        """
        Download the tiles of an area, of all zoom levels of the archive or the given ones.

        Args:
            area (Union[BaseGeometry, Iterable[BaseGeometry], gpd.GeoSeries, gpd.GeoDataFrame]):
                area to download the tiles of.
            min_zoom (int, optional): lowest zoom level. Defaults to that of the archive.
            max_zoom (int, optional): highest zoom level. Defaults to that of the archive.

        Returns:
            Path: the MBTiles file with the downloaded tiles, or the archive if it is local.
        """
        area_gdf = prepare_area_gdf_for_loader(area)

        async def download(read: Read) -> Path:
            tilejson = await self._tilejson(read)
            if self._cache is None:  # a local archive, with all of its tiles
                return Path(self.source)
            top = min(tilejson["maxzoom"] if max_zoom is None else max_zoom, tilejson["maxzoom"])
            bottom = max(tilejson["minzoom"] if min_zoom is None else min_zoom, tilejson["minzoom"])
            tiles = SlippyMapRegionalizer(zoom=top).transform(area_gdf)
            for zoom in range(bottom, top + 1):
                shift = top - zoom
                xy = {(x >> shift, y >> shift) for x, y in zip(tiles["x"], tiles["y"])}
                await self._fetch(zoom, xy, read)
            return self._local_path()

        return self._call(download)

    def get_tiles(self, zoom: int, xy: Iterable[XY]) -> dict[XY, bytes]:
        """
        Return tiles of a zoom level, downloading those missing.

        Args:
            zoom (int): zoom level of the tiles.
            xy (Iterable[tuple[int, int]]): x and y coordinates of the tiles.

        Returns:
            dict[tuple[int, int], bytes]: Uncompressed Mapbox vector tiles by their x and y. Tiles
                missing in the archive are left out.
        """
        return self._call(lambda read: self._get_tiles(zoom, set(xy), read))

    def _call(self, function: Callable[[Read], Awaitable[T]]) -> T:
        async def call() -> T:
            if not self.remote:
                return await function(self._read(None))
            async with _client() as client:
                return await function(self._read(client))

        return _run(call())

    def _read(self, client: Optional["httpx.AsyncClient"]) -> Read:
        """Return the function reading bytes of the archive: of the file, or with `client`."""
        semaphore = asyncio.Semaphore(_PARALLEL_REQUESTS)

        async def read(offset: int, length: int) -> bytes:
            data: Optional[bytes]
            if not self.remote:
                with open(self.source, "rb") as file:
                    file.seek(offset)
                    data = file.read(length)
            else:
                assert client is not None
                async with semaphore:
                    headers = {"Range": f"bytes={offset}-{offset + length - 1}"}
                    data = await _request(client, self.source, headers)
            if data is None or len(data) != length:
                raise RuntimeError(f"Could not read {length} bytes at {offset} of {self.source}")
            return data

        return read

    async def _tilejson(self, read: Read) -> dict[str, Any]:
        if self._archive is None:
            if self._suffix == ".pmtiles" and not self.remote:
                self._archive = _PMTiles(Path(self.source))
            elif self._suffix == ".mbtiles":
                self._archive = _MBTiles(Path(self.source))
            else:
                archive: Union[_VersaTiles, _RemotePMTiles]
                if self._suffix == ".pmtiles":
                    archive = await _RemotePMTiles.open(read)
                else:
                    archive = await _VersaTiles.open(read)
                if self.remote:
                    name = f"{Path(urlparse(self.source).path).stem}_{archive.key}.mbtiles"
                    self._cache = _MBTiles(self.storage_path / name, archive.tilejson)
                self._archive = archive
        return self._archive.tilejson

    def _local_path(self) -> Path:
        """Return the local archive of the tiles: the cache of a remote archive, once opened."""
        return self._cache.path if self._cache is not None else Path(self.source)

    async def _fetch(self, zoom: int, xy: set[XY], read: Read) -> None:
        """Keep the tiles of a remote archive missing in its cache."""
        await self._tilejson(read)
        if self._cache is None or self._archive is None:
            return
        missing = sorted(xy - self._cache.keys(zoom, xy))
        for start in tqdm(
            range(0, len(missing), _CHUNK),
            desc=f"Downloading vector tiles of zoom {zoom}",
            disable=not self.verbose or len(missing) <= _CHUNK,
        ):
            chunk = missing[start : start + _CHUNK]
            self._cache.put(zoom, await self._archive.tiles(zoom, chunk, read))

    async def _get_tiles(self, zoom: int, xy: set[XY], read: Read) -> dict[XY, bytes]:
        await self._fetch(zoom, xy, read)
        source = self._cache if self._cache is not None else self._archive
        assert source is not None
        return await source.tiles(zoom, xy, read)


class _VersaTiles:
    """A VersaTiles container, version 2 (https://github.com/versatiles-org/versatiles-spec)."""

    def __init__(self, header: bytes, tilejson: dict[str, Any], block_index: bytes) -> None:
        # differs between versions: the offsets of all blocks change with any tile
        self.key = hashlib.sha1(header + block_index).hexdigest()[:12]
        self.precompression = header[15]
        self.tilejson = tilejson
        self.blocks: dict[tuple[int, int, int], list[int]] = {}
        for i in range(0, len(block_index), 33):
            level, column, row, *rest = struct.unpack(">BIIBBBBQQI", block_index[i : i + 33])
            self.blocks[(level, column, row)] = rest
        self._indexes: dict[tuple[int, int, int], bytes] = {}

    @classmethod
    async def open(cls, read: Read) -> "_VersaTiles":
        import brotli

        header = await read(0, 66)
        if header[:14] != b"versatiles_v02" or header[14] != 0x20:
            raise ValueError("Not a VersaTiles container of Mapbox vector tiles")
        min_zoom, max_zoom = header[16], header[17]
        meta_offset, meta_length, index_offset, index_length = struct.unpack(">QQQQ", header[34:])
        metadata = await read(meta_offset, meta_length) if meta_length else b""
        metadata = _decompress(metadata, header[15]) or b"{}"
        tilejson = {**json.loads(metadata), "minzoom": min_zoom, "maxzoom": max_zoom}
        block_index = brotli.decompress(await read(index_offset, index_length))
        return cls(header, tilejson, block_index)

    async def tiles(self, zoom: int, xy: Iterable[XY], read: Read) -> dict[XY, bytes]:
        by_block = defaultdict(list)
        for x, y in xy:
            by_block[(zoom, x >> 8, y >> 8)].append((x, y))
        indexes = await asyncio.gather(*(self._tile_index(block, read) for block in by_block))
        ranges = {}
        for (block, coords), index in zip(by_block.items(), indexes):
            if index is None:
                continue
            col_min, row_min, col_max, row_max, offset, _, _ = self.blocks[block]
            for x, y in coords:
                col, row = x & 255, y & 255
                if col_min <= col <= col_max and row_min <= row <= row_max:
                    i = (row - row_min) * (col_max - col_min + 1) + col - col_min
                    tile_offset, length = struct.unpack_from(">QI", index, 12 * i)
                    if length:
                        ranges[(x, y)] = (offset + tile_offset, length)
        blobs = await _read_ranges(read, ranges)
        return {key: _decompress(blob, self.precompression) for key, blob in blobs.items()}

    async def _tile_index(self, block: tuple[int, int, int], read: Read) -> Optional[bytes]:
        import brotli

        if block not in self.blocks:
            return None
        if block not in self._indexes:
            *_, offset, tiles_length, index_length = self.blocks[block]
            data = await read(offset + tiles_length, index_length)
            self._indexes[block] = brotli.decompress(data)
        return self._indexes[block]


class _RemotePMTiles:
    """A PMTiles file, version 3 (https://github.com/protomaps/PMTiles), read in ranges."""

    def __init__(self, header: dict[str, Any], root: bytes, metadata: dict[str, Any]) -> None:
        from pmtiles.tile import deserialize_directory

        # differs between versions: the header and the root directory change with any tile
        self.key = hashlib.sha1(json.dumps(header, default=str).encode() + root).hexdigest()[:12]
        self.header = header
        self.tilejson = {**metadata, "minzoom": header["min_zoom"], "maxzoom": header["max_zoom"]}
        self.compression = _pmtiles_compression(header["tile_compression"])
        self.root = deserialize_directory(root)
        self._leaves: dict[tuple[int, int], list[Any]] = {}

    @classmethod
    async def open(cls, read: Read) -> "_RemotePMTiles":
        from pmtiles.tile import Compression, TileType, deserialize_header

        first = await read(0, 127)
        if first[:7] != b"PMTiles" or first[7] != 3:
            raise ValueError("Not a PMTiles file of version 3")
        header = cast("dict[str, Any]", deserialize_header(first))
        if header["tile_type"] != TileType.MVT:
            raise ValueError("Not a PMTiles file of Mapbox vector tiles")
        if header["internal_compression"] != Compression.GZIP:
            raise ValueError("Directories of the PMTiles file are not gzip compressed")
        root = await read(header["root_offset"], header["root_length"])
        length = header["metadata_length"]
        metadata = gzip.decompress(await read(header["metadata_offset"], length)) if length else b""
        return cls(header, root, json.loads(metadata or b"{}"))

    async def tiles(self, zoom: int, xy: Iterable[XY], read: Read) -> dict[XY, bytes]:
        from pmtiles.tile import zxy_to_tileid

        ranges = {}
        # one by one, in the order of the file: nearby tiles share leaf directories, read once
        for x, y in sorted(xy, key=lambda key: zxy_to_tileid(zoom, *key)):
            entry = await self._entry(zxy_to_tileid(zoom, x, y), read)
            if entry is not None:
                ranges[(x, y)] = (self.header["tile_data_offset"] + entry.offset, entry.length)
        blobs = await _read_ranges(read, ranges)
        return {key: _decompress(blob, self.compression) for key, blob in blobs.items()}

    async def _entry(self, tile_id: int, read: Read) -> Optional[Any]:
        """Return the directory entry of a tile, reading leaf directories on the way."""
        from pmtiles.tile import deserialize_directory, find_tile

        directory = self.root
        for _ in range(4):  # the root directory and up to three levels of leaves
            entry = find_tile(directory, tile_id)
            if entry is None or entry.run_length > 0:
                return entry
            key = (entry.offset, entry.length)
            if key not in self._leaves:
                offset = self.header["leaf_directory_offset"] + entry.offset
                self._leaves[key] = deserialize_directory(await read(offset, entry.length))
            directory = self._leaves[key]
        raise ValueError("PMTiles directories deeper than four levels")


class _PMTiles:
    """A PMTiles file (https://github.com/protomaps/PMTiles)."""

    def __init__(self, path: Path) -> None:
        from pmtiles.tile import TileType

        self.path = path
        with self._reader() as reader:
            header = reader.header()
            if header["tile_type"] != TileType.MVT:
                raise ValueError(f"{path} does not have Mapbox vector tiles")
            self.compression = _pmtiles_compression(header["tile_compression"])
            self.tilejson = {
                **reader.metadata(),
                "minzoom": header["min_zoom"],
                "maxzoom": header["max_zoom"],
            }

    @contextlib.contextmanager
    def _reader(self) -> Iterator[Any]:
        from pmtiles.reader import MmapSource, Reader

        with self.path.open("rb") as file:
            yield Reader(MmapSource(file))

    async def tiles(self, zoom: int, xy: Iterable[XY], read: Read) -> dict[XY, bytes]:
        with self._reader() as reader:
            blobs = {(x, y): reader.get(zoom, x, y) for x, y in xy}
        return {key: _decompress(blob, self.compression) for key, blob in blobs.items() if blob}


class _MBTiles:
    """An MBTiles file (https://github.com/mapbox/mbtiles-spec), made if `tilejson` is given."""

    def __init__(self, path: Path, tilejson: Optional[dict[str, Any]] = None) -> None:
        self.path = path
        if tilejson is not None and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            metadata = {
                "name": path.stem,
                "format": "pbf",
                "minzoom": tilejson["minzoom"],
                "maxzoom": tilejson["maxzoom"],
                "attribution": tilejson.get("attribution", ""),
                "json": json.dumps({"vector_layers": tilejson.get("vector_layers", [])}),
            }
            # Made aside and linked in when complete, without replacing one made meanwhile.
            descriptor, name = tempfile.mkstemp(suffix=".mbtiles", dir=path.parent)
            os.close(descriptor)
            temporary = Path(name)
            try:
                with self._connect(temporary) as connection:
                    connection.execute("CREATE TABLE metadata (name TEXT PRIMARY KEY, value TEXT)")
                    connection.execute(
                        "CREATE TABLE tiles (zoom_level INTEGER, tile_column INTEGER,"
                        " tile_row INTEGER, tile_data BLOB,"
                        " PRIMARY KEY (zoom_level, tile_column, tile_row))"
                    )
                    connection.executemany(
                        "INSERT INTO metadata VALUES (?, ?)",
                        [(k, str(v)) for k, v in metadata.items()],
                    )
                with contextlib.suppress(FileExistsError):
                    path.hardlink_to(temporary)
            finally:
                temporary.unlink()
        if not path.exists():
            raise FileNotFoundError(path)
        with self._connect() as connection:
            values = dict(connection.execute("SELECT name, value FROM metadata").fetchall())
        if values.get("format", "pbf") != "pbf":
            raise ValueError(f"{path} does not have Mapbox vector tiles")
        self.tilejson = {
            **json.loads(values.get("json", "{}")),
            "minzoom": int(values.get("minzoom", 0)),
            "maxzoom": int(values.get("maxzoom", 14)),
            "attribution": values.get("attribution", ""),
        }

    @contextlib.contextmanager
    def _connect(self, path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(path or self.path)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _select(self, column: str, zoom: int, xy: Iterable[XY]) -> dict[XY, Any]:
        """Return `column` of the tiles of `zoom` at `xy` in the file, by x and y (rows are TMS)."""
        flip = 2**zoom - 1
        query = (
            f"SELECT {column} FROM tiles WHERE zoom_level = ? AND tile_column = ? AND tile_row = ?"
        )
        found = {}
        with self._connect() as connection:
            for x, y in xy:
                row = connection.execute(query, (zoom, x, flip - y)).fetchone()
                if row is not None:
                    found[(x, y)] = row[0]
        return found

    def keys(self, zoom: int, xy: set[XY]) -> set[XY]:
        return set(self._select("1", zoom, xy))

    async def tiles(self, zoom: int, xy: Iterable[XY], read: Read) -> dict[XY, bytes]:
        return {
            key: gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data
            for key, data in self._select("tile_data", zoom, xy).items()
        }

    def put(self, zoom: int, tiles: dict[XY, bytes]) -> None:
        flip = 2**zoom - 1
        with self._connect() as connection:
            connection.executemany(
                "INSERT OR REPLACE INTO tiles VALUES (?, ?, ?, ?)",
                [(zoom, x, flip - y, gzip.compress(data, 6)) for (x, y), data in tiles.items()],
            )


async def _read_ranges(read: Read, ranges: dict[T, tuple[int, int]]) -> dict[T, bytes]:
    """Read byte ranges (offset, length) by key, those close to each other at once."""
    spans: list[tuple[int, int, list[tuple[T, int, int]]]] = []
    for key, (offset, length) in sorted(ranges.items(), key=operator.itemgetter(1)):
        if spans and offset - spans[-1][1] <= _GAP and offset + length - spans[-1][0] <= _MAX_READ:
            start, end, members = spans[-1]
            spans[-1] = (start, max(end, offset + length), members)
            members.append((key, offset, length))
        else:
            spans.append((offset, offset + length, [(key, offset, length)]))
    datas = await asyncio.gather(*(read(start, end - start) for start, end, _ in spans))
    return {
        key: data[offset - start : offset - start + length]
        for (start, _, members), data in zip(spans, datas)
        for key, offset, length in members
    }


def _decompress(data: bytes, compression: int) -> bytes:
    """Decompress `data` by a compression code of VersaTiles: none, gzip, Brotli or Zstandard."""
    if compression == 0 or not data:
        return data
    if compression == 1:
        return gzip.decompress(data)
    if compression == 2:
        import brotli

        decompressed: bytes = brotli.decompress(data)
        return decompressed
    raise ValueError("Zstandard compressed tiles are not supported")


def _pmtiles_compression(compression: Any) -> int:
    """Return the compression code of VersaTiles (see `_decompress`) of a PMTiles compression."""
    from pmtiles.tile import Compression

    codes = {Compression.GZIP: 1, Compression.BROTLI: 2, Compression.ZSTD: 3}
    return codes.get(compression, 0)


def _client() -> "httpx.AsyncClient":
    import httpx

    return httpx.AsyncClient(headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=60)


async def _request(
    client: "httpx.AsyncClient",
    url: str,
    headers: Optional[dict[str, str]] = None,
    count: Optional[Callable[[int], None]] = None,
) -> Optional[bytes]:
    """
    Return the resource at `url`, None if missing.

    Errors of the network and the server and HTTP 429 are retried, after its Retry-After. A request
    of a range must be answered with it: a server sending the whole file instead is an error.
    `count` is called with the size of each part of the response read, and stops reading by raising.
    """
    import httpx

    for attempt in range(_RETRIES + 1):
        last = attempt == _RETRIES
        wait = 2.0**attempt
        try:
            async with client.stream("GET", url, headers=headers) as response:
                if last or (response.status_code != 429 and response.status_code < 500):
                    if response.status_code == 404:
                        return None
                    response.raise_for_status()
                    if headers and "Range" in headers and response.status_code != 206:
                        raise RuntimeError(f"{url} does not answer requests of ranges")
                    parts = []
                    async for part in response.aiter_bytes():
                        if count is not None:
                            count(len(part))
                        parts.append(part)
                    return b"".join(parts)
                wait = _retry_after(response.headers.get("Retry-After", ""), wait)
        except httpx.TransportError:
            if last:
                raise
        await asyncio.sleep(wait)
    raise AssertionError("unreachable")  # pragma: no cover


def _retry_after(value: str, default: float) -> float:
    """Return the seconds to wait by a Retry-After header: its seconds or until its date."""
    if value.isdigit():
        return float(value)
    try:
        date = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return default
    if date.tzinfo is None:
        date = date.replace(tzinfo=timezone.utc)
    return max(0.0, (date - datetime.now(timezone.utc)).total_seconds())


def _run(coroutine: Coroutine[Any, Any, T]) -> T:
    """Run `coroutine`, in a thread of its own if an event loop runs here (Jupyter)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)
    with ThreadPoolExecutor(1) as pool:
        return pool.submit(asyncio.run, coroutine).result()
