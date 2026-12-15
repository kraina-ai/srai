"""
Loc2Vec map tiles.

This module makes the input of Loc2Vec [1]: features are written into vector tiles of one local
MBTiles file, and views of them are drawn, one channel at a time, by ml2drender [2].

Loc2Vec's authors rasterized OpenStreetMap from PostGIS with Mapnik and a customized
OpenStreetMap-Carto style. Another renderer and style are an unavoidable departure from them.

References:
    1. https://sentiance.com/loc2vec-learning-location-embeddings-w-triplet-loss-networks
    2. https://github.com/Kanahiro/ml2drender
"""

import asyncio
import os
import re
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Literal, Optional, Union

import numpy as np
from tqdm import tqdm

from srai._optional import import_optional_dependencies
from srai.constants import FORCE_TERMINAL
from srai.loaders.osm_loaders.filters import LOC2VEC_CHANNEL_GEOMETRY
from srai.loaders.vector_tiles import _MBTiles, _run

PixelEncoding = Literal["uint8", "bits"]

TILE_SIZE = 128
"""Side of a tile in pixels, as in Loc2Vec."""

TILE_EXTENT_METERS = 200.0
"""Side of a tile on the ground: Loc2Vec's "radius of 100 meters", read as a 200 m square."""

LINE_WIDTHS = {"roads_major": 4.0, "roads_minor": 2.5, "paths": 1.5, "rail": 2.0}
"""
Widths of lines of channels, in pixels.

An implementation decision: Loc2Vec does not give them. At the default 1.5625 m per pixel these are
6.3, 3.9, 2.3 and 3.1 m.
"""

DEFAULT_LINE_WIDTH = 1.5
"""Width of lines of channels that `LINE_WIDTHS` does not list, in pixels."""

DOT_RADIUS = 2.5
"""
Radius of dots of `point` channels, in pixels. An implementation decision, as line widths.

The antialiased edge of a dot lies inside its circle: a dot covers the area of a circle with
a radius half a pixel smaller (12.6 pixels at 2.5).
"""

VECTOR_TILES_ZOOM = 14
"""
Default zoom of the vector tiles.

One zoom level is enough: views are drawn at a fixed ground resolution, from overzoomed tiles.
At zoom 14 coordinates are kept to 0.6 m at the equator, less than half a pixel of a tile.
"""

# A tile has _EXTENT units a side and keeps features up to _BUFFER units around it (1/16 of
# a tile, some 100 m), which covers the widest line drawn across the edge of a tile.
_EXTENT = 4096
_BUFFER = 256
_HALF_WORLD = 20037508.342789244  # of Web Mercator, in meters
_TILE_URL = re.compile(r"mbtiles://(\d+)/(\d+)/(\d+)")
# Views rendered by one task of a process. A task returns up to 50 MB of pixels.
_CHUNK = 256
_LAYER_KINDS = {
    "line": ("poly", "line"),
    "area": ("poly",),
    "area+line": ("poly", "line"),
    "point": ("point",),
}


def _layers(channel_geometry: dict[str, str]) -> dict[str, list[str]]:
    """Return names of the layers of vector tiles of each channel, in drawing order."""
    unknown = set(channel_geometry.values()) - set(_LAYER_KINDS)
    if unknown:
        raise ValueError(
            f"Geometry of a channel must be one of {list(_LAYER_KINDS)}, not {sorted(unknown)}."
        )
    return {
        channel: [f"{channel}_{kind}" for kind in _LAYER_KINDS[geometry]]
        for channel, geometry in channel_geometry.items()
    }


def build_vector_tiles(
    features_path: Union[str, Path],
    mbtiles_path: Union[str, Path],
    channel_geometry: dict[str, str] = LOC2VEC_CHANNEL_GEOMETRY,
    zoom: int = VECTOR_TILES_ZOOM,
) -> Path:
    """
    Write features of a GeoParquet file into vector tiles of an MBTiles file.

    The file has tiles of one zoom level, each with a layer per channel and geometry type:
    `<channel>_poly`, `<channel>_line` and `<channel>_point`. A feature belongs to the channels
    whose columns are not null in its row. Features of `point` channels are replaced with their
    centroids, and geometry types that a channel does not draw are left out.

    Args:
        features_path (Union[str, Path]): GeoParquet file with a `geometry` column in WGS84 and
            a column per channel, as made by `OSMPbfLoader.load_to_geoparquet` with a grouped
            filter of channels (`LOC2VEC_CHANNELS`).
        mbtiles_path (Union[str, Path]): MBTiles file to write. An existing one is replaced.
        channel_geometry (dict[str, str], optional): How each channel is drawn: `line`, `area`,
            `area+line` or `point`. Defaults to `LOC2VEC_CHANNEL_GEOMETRY`.
        zoom (int, optional): Zoom of the vector tiles. Tiles coarser than 1.5625 m per pixel
            around the 45th parallel (twice that at the equator) need a lower one, and lose
            precision of coordinates with it. Defaults to 14.

    Returns:
        Path: The MBTiles file.

    Raises:
        ValueError: If the file has no column of any channel or no feature to draw.
    """
    import_optional_dependencies(dependency_group="osm", modules=["duckdb"])
    import duckdb

    if tuple(map(int, duckdb.__version__.split(".")[:2])) < (1, 4):
        raise ImportError(
            "Vector tiles are written with ST_AsMVT of DuckDB's spatial extension, which requires"
            f" duckdb>=1.4.0 (installed: {duckdb.__version__})."
        )
    layers = _layers(channel_geometry)
    mbtiles_path = Path(mbtiles_path)
    connection = duckdb.connect()
    connection.install_extension("spatial")
    connection.load_extension("spatial")

    file_columns = {
        row[0]
        for row in connection.execute(
            "DESCRIBE SELECT * FROM read_parquet(?)", [str(features_path)]
        ).fetchall()
    }
    channels = [channel for channel in channel_geometry if channel in file_columns]
    if not channels:
        raise ValueError(f"{features_path} has no column of any channel: {list(channel_geometry)}.")
    columns = [f'"{channel}"' for channel in channels]
    casts = ", ".join(f"CAST({column} AS VARCHAR) AS {column}" for column in columns)
    tile_size = 2 * _HALF_WORLD / 2**zoom
    pad = tile_size * _BUFFER / _EXTENT
    last = 2**zoom - 1
    # One row per simple geometry, layer and tile whose buffered extent its bounding box touches.
    connection.execute(
        f"""
        CREATE TEMP TABLE parts AS
        WITH features AS (
            SELECT
                channel,
                ST_Transform(geometry, 'EPSG:4326', 'EPSG:3857', always_xy := true) AS geom
            FROM (SELECT geometry::GEOMETRY AS geometry, {casts} FROM read_parquet($path))
            UNPIVOT (tag FOR channel IN ({", ".join(columns)}))
        ),
        simple AS (
            SELECT channel, unnest(ST_Dump(
                CASE WHEN list_contains($points, channel) THEN ST_Centroid(geom) ELSE geom END
            )).geom AS geom
            FROM features
        ),
        drawn AS (
            SELECT channel || '_' || CASE ST_GeometryType(geom)::VARCHAR
                WHEN 'POLYGON' THEN 'poly' WHEN 'LINESTRING' THEN 'line' WHEN 'POINT' THEN 'point'
            END AS layer, geom
            FROM simple
        ),
        boxes AS (
            SELECT layer, geom,
                greatest(floor((ST_XMin(geom) + {_HALF_WORLD} - {pad}) / {tile_size}), 0)::INT x0,
                least(floor((ST_XMax(geom) + {_HALF_WORLD} + {pad}) / {tile_size}), {last})::INT x1,
                greatest(floor(({_HALF_WORLD} - ST_YMax(geom) - {pad}) / {tile_size}), 0)::INT y0,
                least(floor(({_HALF_WORLD} - ST_YMin(geom) + {pad}) / {tile_size}), {last})::INT y1
            FROM drawn
            WHERE list_contains($layers, layer)
        ),
        columns AS (SELECT layer, geom, y0, y1, unnest(range(x0, x1 + 1))::INT AS x FROM boxes)
        SELECT layer, geom, x, unnest(range(y0, y1 + 1))::INT AS y FROM columns
        """,
        {
            "path": str(features_path),
            "points": [c for c in channels if channel_geometry[c] == "point"],
            "layers": [layer for channel in channels for layer in layers[channel]],
        },
    )
    # ponytail: all tiles are held in memory (some 30 MB per million features); write them
    # layer by layer if a whole country must fit.
    tiles: dict[tuple[int, int], bytes] = {}
    written_layers = [
        row[0]
        for row in connection.execute("SELECT DISTINCT layer FROM parts ORDER BY 1").fetchall()
    ]
    for layer in written_layers:
        rows = connection.execute(
            f"""
            SELECT x, y, ST_AsMVT({{'geom': geom}}, $layer, {_EXTENT}, 'geom')
            FROM (
                SELECT x, y, ST_AsMVTGeom(
                    geom, ST_Extent(ST_TileEnvelope({zoom}, x, y)),
                    {_EXTENT}, {_BUFFER}, true
                ) AS geom
                FROM parts WHERE layer = $layer
            )
            WHERE geom IS NOT NULL AND NOT ST_IsEmpty(geom)
            GROUP BY x, y
            """,
            {"layer": layer},
        ).fetchall()
        for x, y, blob in rows:
            # Layers of a vector tile are repeated fields of a message: their bytes concatenate.
            tiles[(x, y)] = tiles.get((x, y), b"") + bytes(blob)
    connection.close()
    if not tiles:
        raise ValueError(f"{features_path} has no feature to draw in channels {channels}.")

    mbtiles_path.unlink(missing_ok=True)
    tilejson = {
        "minzoom": zoom,
        "maxzoom": zoom,
        "vector_layers": [{"id": layer, "fields": {}} for layer in written_layers],
    }
    _MBTiles(mbtiles_path, tilejson).put(zoom, tiles)
    return mbtiles_path


def view_zooms(latitudes: np.ndarray, meters_per_pixel: Union[float, np.ndarray]) -> np.ndarray:
    """
    Calculate zooms of views of a ground resolution, which grow towards the equator.

    Args:
        latitudes (np.ndarray): Latitudes of centers of views.
        meters_per_pixel (Union[float, np.ndarray]): Ground resolution of all views or of each.

    Returns:
        np.ndarray: Zooms of MapLibre, whose world is 512 * 2**zoom pixels wide. Vector tiles of
            a view must have at most its zoom, rounded down.
    """
    circumference = 2 * _HALF_WORLD * np.cos(np.radians(latitudes))
    zooms: np.ndarray = np.log2(circumference / (512 * np.asarray(meters_per_pixel)))
    return zooms


def render_tiles(
    mbtiles_path: Union[str, Path],
    centers: np.ndarray,
    bearings: Optional[np.ndarray] = None,
    channel_geometry: dict[str, str] = LOC2VEC_CHANNEL_GEOMETRY,
    meters_per_pixel: Union[float, np.ndarray] = TILE_EXTENT_METERS / TILE_SIZE,
    tile_size: int = TILE_SIZE,
    line_widths: Optional[dict[str, float]] = None,
    dot_radius: float = DOT_RADIUS,
    pixel_encoding: PixelEncoding = "uint8",
    out: Union[np.ndarray, str, Path, None] = None,
    processes: Optional[int] = None,
) -> np.ndarray:
    """
    Render tiles: views of vector tiles of an MBTiles file, one image per channel.

    A tile is centered on a location and rotated by a bearing before it is rasterized, at the same
    ground resolution at any latitude. Channels are white on black: polygons are filled without
    antialiasing, lines and dots are antialiased.

    Nothing is downloaded: only tiles of the file are read. Views are rendered in spatial order,
    in several processes, each with a renderer per channel. Scripts must guard their entry point
    with `if __name__ == "__main__":`, as with any use of `multiprocessing`.

    Requires Python 3.11 or newer.

    Args:
        mbtiles_path (Union[str, Path]): MBTiles file made by `build_vector_tiles`.
        centers (np.ndarray): Centers of N tiles, longitudes and latitudes of shape (N, 2).
        bearings (Optional[np.ndarray], optional): Compass directions of the tops of tiles in
            degrees, of shape (N,). Defaults to None: north is up.
        channel_geometry (dict[str, str], optional): How each channel is drawn, in the order of
            channels of the result. Defaults to `LOC2VEC_CHANNEL_GEOMETRY`.
        meters_per_pixel (Union[float, np.ndarray], optional): Ground resolution of all tiles or
            of each. Defaults to 1.5625: 200 m in 128 pixels.
        tile_size (int, optional): Side of a tile in pixels. Defaults to 128.
        line_widths (Optional[dict[str, float]], optional): Widths of lines of channels in
            pixels, replacing those of `LINE_WIDTHS`. Defaults to None.
        dot_radius (float, optional): Radius of dots of `point` channels in pixels.
            Defaults to 2.5.
        pixel_encoding (PixelEncoding, optional): `uint8`: a byte per pixel. `bits`: a bit per
            pixel, set where the byte would be 128 or more, packed along rows as by
            `np.packbits`. Defaults to "uint8".
        out (Union[np.ndarray, str, Path, None], optional): Array to fill, or path of a `.npy`
            file to write and return memory-mapped, which keeps tiles out of memory.
            Defaults to None: a new array in memory.
        processes (Optional[int], optional): Number of processes. With 1, tiles are rendered in
            this process. Defaults to None: the number of CPUs, or fewer for few tiles.

    Returns:
        np.ndarray: Tiles of shape (N, channels, tile_size, tile_size), or
            (N, channels, tile_size, tile_size / 8) of `bits`, of dtype uint8.

    Raises:
        ValueError: If the fullest vector tile of the file renders black in all channels: the
            file was not made for these channels.
        ValueError: If a tile needs vector tiles of a lower zoom than the file has.
    """
    import_optional_dependencies(dependency_group="osm", modules=["ml2drender"])
    centers = np.asarray(centers, dtype=np.float64).reshape(-1, 2)
    count = len(centers)
    bits = pixel_encoding == "bits"
    shape = (count, len(channel_geometry), tile_size, tile_size // 8 if bits else tile_size)
    tiles: np.ndarray
    if isinstance(out, np.ndarray):
        tiles = out
    elif out is None or count == 0:  # an empty file cannot be memory-mapped
        tiles = np.empty(shape, dtype=np.uint8)
    else:
        tiles = np.lib.format.open_memmap(out, mode="w+", dtype=np.uint8, shape=shape)
    if tiles.shape != shape:
        raise ValueError(f"out must have shape {shape}, not {tiles.shape}.")
    if count == 0:
        return tiles

    archive = _MBTiles(Path(mbtiles_path))
    min_zoom, max_zoom = archive.tilejson["minzoom"], archive.tilejson["maxzoom"]
    longitudes, latitudes = centers[:, 0], centers[:, 1]
    zooms = view_zooms(latitudes, meters_per_pixel)
    if zooms.min() < min_zoom:
        raise ValueError(
            f"A tile needs vector tiles of zoom {int(np.floor(zooms.min()))}, the file starts at"
            f" {min_zoom}: its ground resolution is too coarse for its latitude (1.5625 m per"
            " pixel is, with vector tiles of zoom 14, beyond 70.9 degrees). Build vector tiles"
            " of a lower zoom."
        )
    views = np.column_stack(
        [centers, zooms, np.broadcast_to(0 if bearings is None else bearings, count)]
    )
    styles = _styles(channel_geometry, line_widths, dot_radius, min_zoom, max_zoom)

    # Neighbouring views reuse decoded vector tiles: order them by vector tile, then position.
    scale = 2**min_zoom
    tile_x = np.floor((longitudes + 180) / 360 * scale)
    tile_y = np.floor((1 - np.arcsinh(np.tan(np.radians(latitudes))) / np.pi) / 2 * scale)
    order = np.lexsort((latitudes, longitudes, tile_y, tile_x))
    chunks = [order[start : start + _CHUNK] for start in range(0, count, _CHUNK)]
    if processes is None:
        processes = min(os.cpu_count() or 1, len(chunks))

    def task(number: int) -> tuple[Any, ...]:
        chunk = chunks[number]
        return str(mbtiles_path), styles, views[chunk], tile_size, bits, number == 0

    with tqdm(total=count, desc="Rendering tiles", disable=FORCE_TERMINAL) as progress:
        if processes <= 1:
            for number, chunk in enumerate(chunks):
                tiles[chunk] = _run(_render(*task(number)))
                progress.update(len(chunk))
            return _flush(tiles)

        def collect(futures: set["Future[tuple[np.ndarray, np.ndarray]]"]) -> None:
            for future in futures:
                chunk, rendered = future.result()
                tiles[chunk] = rendered
                progress.update(len(chunk))

        with ProcessPoolExecutor(processes, mp_context=get_context("spawn")) as pool:
            pending: set[Future[tuple[np.ndarray, np.ndarray]]] = set()
            for number, chunk in enumerate(chunks):
                if len(pending) >= 2 * processes:  # bounds the tiles waiting in memory
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    collect(done)
                pending.add(pool.submit(_render_chunk, chunk, *task(number)))
            collect(pending)
    return _flush(tiles)


def _flush(tiles: np.ndarray) -> np.ndarray:
    """Write tiles of a memory-mapped file to disk."""
    if isinstance(tiles, np.memmap):
        tiles.flush()
    return tiles


def positive_views(
    centers: np.ndarray,
    count: int = 20,
    max_shift_meters: float = 80.0,
    seed: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Draw views of positives of locations: each shifted and rotated at random.

    Loc2Vec samples the offset "uniformly between 0 and 80 meters in both horizontal and vertical
    directions" and rotates the map before it is rasterized. Implementation decisions, as the post
    gives neither: the direction of the offset is random (each of the east and north offsets is
    uniform between -80 and 80 m) and the bearing is uniform between 0 and 360 degrees.

    Args:
        centers (np.ndarray): Longitudes and latitudes of N locations, of shape (N, 2).
        count (int, optional): Number of positives of a location. Defaults to 20.
        max_shift_meters (float, optional): The largest offset on an axis. Defaults to 80.
        seed (Optional[int], optional): Seed of the random generator. Defaults to None.

    Returns:
        tuple[np.ndarray, np.ndarray]: Centers of shape (N * count, 2) and bearings of shape
            (N * count,), positives of a location one after another.
    """
    generator = np.random.default_rng(seed)
    centers = np.repeat(np.asarray(centers, dtype=np.float64).reshape(-1, 2), count, axis=0)
    east, north = generator.uniform(-max_shift_meters, max_shift_meters, size=(2, len(centers)))
    # Meters of Web Mercator's sphere at the latitude of the location, as those of tiles.
    radius = _HALF_WORLD / np.pi
    longitudes = centers[:, 0] + np.degrees(east / (radius * np.cos(np.radians(centers[:, 1]))))
    latitudes = centers[:, 1] + np.degrees(north / radius)
    return np.column_stack([longitudes, latitudes]), generator.uniform(0, 360, len(centers))


def _styles(
    channel_geometry: dict[str, str],
    line_widths: Optional[dict[str, float]],
    dot_radius: float,
    min_zoom: int,
    max_zoom: int,
) -> list[dict[str, Any]]:
    """
    Return a MapLibre style per channel: its layers in white on a black background.

    Styles have no glyphs, sprites or symbols. Widths must stay constants: the zoom of a view
    changes with its latitude.
    """
    widths = {**LINE_WIDTHS, **(line_widths or {})}
    source = {
        "type": "vector",
        "tiles": ["mbtiles://{z}/{x}/{y}"],
        "minzoom": min_zoom,
        "maxzoom": max_zoom,
    }
    styles = []
    for channel, names in _layers(channel_geometry).items():
        paints: dict[str, dict[str, Any]] = {
            "poly": {"type": "fill", "paint": {"fill-color": "#ffffff", "fill-antialias": False}},
            "line": {
                "type": "line",
                "paint": {
                    "line-color": "#ffffff",
                    "line-width": widths.get(channel, DEFAULT_LINE_WIDTH),
                },
            },
            "point": {
                "type": "circle",
                "paint": {"circle-color": "#ffffff", "circle-radius": dot_radius},
            },
        }
        layers: list[dict[str, Any]] = [
            {"id": "background", "type": "background", "paint": {"background-color": "#000000"}}
        ]
        layers += [
            {"id": name, "source": "tiles", "source-layer": name, **paints[name.rsplit("_", 1)[1]]}
            for name in names
        ]
        styles.append({"version": 8, "sources": {"tiles": source}, "layers": layers})
    return styles


async def _render(
    mbtiles_path: str,
    styles: list[dict[str, Any]],
    views: np.ndarray,
    tile_size: int,
    bits: bool,
    check: bool,
) -> np.ndarray:
    """Render views (longitude, latitude, zoom, bearing) with a renderer per style."""
    from ml2drender import Renderer, View

    archive = _MBTiles(Path(mbtiles_path))

    async def load(url: str) -> Optional[bytes]:
        match = _TILE_URL.fullmatch(url)
        if match is None:  # offline: nothing but tiles of the file is ever read
            raise RuntimeError(f"Unexpected request of a renderer: {url}")
        zoom, x, y = map(int, match.groups())
        data: Optional[bytes] = archive._select("tile_data", zoom, [(x, y)]).get((x, y))
        return data  # None, a missing tile, is drawn empty

    # A renderer belongs to the thread that first renders with it, so they are made here.
    renderers = [Renderer(style, load) for style in styles]
    if check:
        # A style that matches no layer draws black tiles and raises nothing: make sure that
        # the fullest vector tile of the file does not come out black.
        with archive._connect() as connection:
            fullest = connection.execute(
                "SELECT zoom_level, tile_column, tile_row FROM tiles"
                " ORDER BY length(tile_data) DESC LIMIT 1"
            ).fetchone()
        if fullest is None:
            raise ValueError(f"{mbtiles_path} has no tiles.")
        zoom, x, row = fullest
        view = View.tile(zoom, x, 2**zoom - 1 - row, 512)
        if not any([any((await renderer.render_view(view))[::4]) for renderer in renderers]):
            raise ValueError(
                f"Nothing is drawn of the fullest tile of {mbtiles_path} ({zoom}/{x}/{row}):"
                " it must be made by build_vector_tiles with the same channels."
            )

    tiles = np.empty((len(views), len(renderers), tile_size, tile_size), dtype=np.uint8)
    for number, (longitude, latitude, zoom, bearing) in enumerate(views.tolist()):
        view = View((longitude, latitude), zoom, tile_size, tile_size, bearing)
        for channel, renderer in enumerate(renderers):
            rgba = await renderer.render_view(view)
            # White on black: the red channel is the image.
            tiles[number, channel] = np.frombuffer(rgba, dtype=np.uint8)[::4].reshape(
                tile_size, tile_size
            )
    return np.packbits(tiles >= 128, axis=-1) if bits else tiles


def _render_chunk(chunk: np.ndarray, *arguments: Any) -> tuple[np.ndarray, np.ndarray]:
    """Render views of a chunk in a process of a pool."""
    return chunk, asyncio.run(_render(*arguments))
