"""Write `made_up_shortbread.mbtiles`: made-up features of Loc2Vec tests in Shortbread tiles."""

import math
from typing import Optional

import duckdb
from shapely.geometry import LineString, Point
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from srai.loaders.vector_loaders.vector_tiles import _MBTiles
from tests.embedders.loc2vec.conftest import MADE_UP_SHORTBREAD, meters, square

# layer, kind, amenity, geometry
FEATURES: list[tuple[str, Optional[str], Optional[str], BaseGeometry]] = [
    ("buildings", None, None, square(0, 0, 40)),
    ("streets", "primary", None, LineString([meters(-400, 60), meters(400, 60)])),
    ("water_lines", "stream", None, LineString([meters(-80, -400), meters(-80, 400)])),
    ("public_transport", "bus_stop", None, Point(meters(-60, -60))),
    ("pois", None, "school", Point(meters(60, -60))),
]


def generate() -> None:
    """Write the features into vector tiles of zooms 13 and 14 with ST_AsMVT of DuckDB."""
    connection = duckdb.connect()
    connection.install_extension("spatial")
    connection.load_extension("spatial")
    connection.execute(
        "CREATE TABLE f (layer VARCHAR, kind VARCHAR, amenity VARCHAR, geom GEOMETRY)"
    )
    for layer, kind, amenity, geometry in FEATURES:
        connection.execute(
            "INSERT INTO f VALUES (?, ?, ?, ST_Transform(ST_GeomFromText(?), 'EPSG:4326',"
            " 'EPSG:3857', always_xy := true))",
            [layer, kind, amenity, geometry.wkt],
        )
    layers = [
        row[0] for row in connection.execute("SELECT DISTINCT layer FROM f ORDER BY 1").fetchall()
    ]
    MADE_UP_SHORTBREAD.unlink(missing_ok=True)
    vector_layers = [{"id": layer, "fields": {}} for layer in layers]
    mbtiles = _MBTiles(
        MADE_UP_SHORTBREAD, {"minzoom": 13, "maxzoom": 14, "vector_layers": vector_layers}
    )
    west, south, east, north = unary_union([geometry for *_, geometry in FEATURES]).bounds
    for zoom in (13, 14):
        x0, y0 = _tile(west, north, zoom)
        x1, y1 = _tile(east, south, zoom)
        tiles: dict[tuple[int, int], bytes] = {}
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                # Layers of a vector tile are repeated fields of a message: their bytes concatenate.
                tiles[(x, y)] = b"".join(
                    bytes(row[0])
                    for layer in layers
                    for row in connection.execute(
                        f"""
                        SELECT ST_AsMVT({{'kind': kind, 'amenity': amenity, 'geom': g}}, $layer)
                        FROM (
                            SELECT kind, amenity, ST_AsMVTGeom(
                                geom, ST_Extent(ST_TileEnvelope({zoom}, {x}, {y})), 4096, 256, true
                            ) AS g
                            FROM f WHERE layer = $layer
                        )
                        WHERE g IS NOT NULL AND NOT ST_IsEmpty(g)
                        """,
                        {"layer": layer},
                    ).fetchall()
                    if row[0]
                )
        mbtiles.put(zoom, tiles)


def _tile(longitude: float, latitude: float, zoom: int) -> tuple[int, int]:
    """Return the x and y of the tile of a point."""
    n = 2**zoom
    y = (1 - math.asinh(math.tan(math.radians(latitude))) / math.pi) / 2 * n
    return int((longitude + 180) / 360 * n), int(y)


if __name__ == "__main__":
    generate()
