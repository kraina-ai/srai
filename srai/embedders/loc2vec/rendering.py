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

import re
from pathlib import Path
from typing import Literal, Union

from srai._optional import import_optional_dependencies
from srai.loaders.osm_loaders.filters import LOC2VEC_CHANNEL_GEOMETRY
from srai.loaders.vector_tiles import _MBTiles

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
