"""Tests for vector tiles loaders and the vector tiles decoder."""

import json
from pathlib import Path
from typing import Optional, cast

import httpx
import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box

from srai.constants import FEATURES_INDEX, WGS84_CRS
from srai.loaders import MBTilesLoader, PMTilesLoader, VectorTilesLoader, VersaTilesLoader
from srai.loaders import vector_tiles as vector_tiles_module
from srai.loaders.osm_loaders.filters import OsmTagsFilter
from srai.loaders.vector_tiles_loader import PROTOMAPS, PROTOMAPS_ROADS, SHORTBREAD
from srai.loaders.vector_tiles_loader import loader as loader_module
from srai.loaders.vector_tiles_loader._mvt import decode

FILES = Path(__file__).parent / "test_files" / "vector_tiles"
# Wroclaw: tile 8964_5470 of zoom 14 of Shortbread, and its four tiles of zoom 15 of Protomaps.
SHORTBREAD_FILE = FILES / "shortbread_wroclaw_14_8964_5470.mbtiles"
PROTOMAPS_FILE = FILES / "protomaps_wroclaw_14_8964_5470.mbtiles"
TILE_AREA = box(16.962890625, 51.193115244645874, 16.98486328125, 51.20688339486561)
CORNER = box(16.962890625, 51.193115244645874, 16.966, 51.196)


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte, value = value & 0x7F, value >> 7
        out.append(byte | 0x80 if value else byte)
        if not value:
            return bytes(out)


def _field(number: int, value: "int | bytes") -> bytes:
    if isinstance(value, int):
        return _varint(number << 3) + _varint(value)
    return _varint(number << 3 | 2) + _varint(len(value)) + value


def _packed(values: list[int]) -> bytes:
    return b"".join(map(_varint, values))


def _tile_coordinates(geometry: shapely.Geometry) -> shapely.Geometry:
    """Return a geometry in EPSG:4326 of one in coordinates of tile 0/0/0 of extent 4096."""

    def transform(coordinates: np.ndarray) -> np.ndarray:
        x, y = coordinates[:, 0] / 4096, coordinates[:, 1] / 4096
        return np.c_[x * 360 - 180, np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * y))))]

    return shapely.transform(geometry, transform)


def test_decode() -> None:
    """Test if geometries and attributes of examples of the specification are decoded."""
    # https://github.com/mapbox/vector-tile-spec/tree/master/2.1#435-example-geometry-encodings
    geometries = {
        1: (1, [9, 50, 34]),
        2: (1, [17, 10, 14, 3, 9]),
        3: (2, [9, 4, 4, 18, 0, 16, 16, 0]),
        4: (3, [9, 6, 12, 18, 10, 12, 24, 44, 15]),
        5: (
            3,
            [9, 0, 0, 26, 20, 0, 0, 20, 19, 0, 15, 9, 22, 2, 26, 18, 0, 0, 18, 17, 0, 15]
            + [9, 4, 13, 26, 0, 8, 8, 0, 0, 7, 15],
        ),
    }
    keys = ["kind", "height", "level", "flag", "count"]
    values = [
        _field(1, b"a"),
        _varint(3 << 3 | 1) + np.float64(1.5).tobytes(),  # double
        _field(6, 5),  # sint: -3
        _field(7, 1),
        _field(5, 7),
    ]
    features = b""
    for fid, (kind, commands) in geometries.items():
        tags = [0, 0, 1, 1, 2, 2, 3, 3] if fid == 1 else [4, 4]
        feature = _field(1, fid) + _field(2, _packed(tags)) + _field(3, kind)
        features += _field(2, feature + _field(4, _packed(commands)))
    layer = _field(1, b"test") + features
    layer += b"".join(_field(3, key.encode()) for key in keys)
    layer += b"".join(_field(4, value) for value in values) + _field(5, 4096) + _field(15, 2)
    tile = _field(3, layer) + _field(3, _field(1, b"other") + _field(2, _field(3, 1)))

    decoded = decode(tile, 0, 0, 0, layers={"test"})
    expected = [
        Point(25, 17),
        shapely.MultiPoint([(5, 7), (3, 2)]),
        shapely.LineString([(2, 2), (2, 10), (10, 10)]),
        Polygon([(3, 6), (8, 12), (20, 34)]),
        MultiPolygon(
            [
                Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]),
                Polygon(
                    [(11, 11), (20, 11), (20, 20), (11, 20)],
                    [[(13, 13), (13, 17), (17, 17), (17, 13)]],
                ),
            ]
        ),
    ]
    assert decoded["mvt_layer"].unique().tolist() == ["test"]
    assert decoded["mvt_id"].tolist() == [1, 2, 3, 4, 5]
    for geometry, shape in zip(decoded["geometry"], expected):
        assert shapely.normalize(geometry).equals_exact(
            shapely.normalize(_tile_coordinates(shape)), tolerance=1e-9
        )
    first = decoded.iloc[0]
    assert (first["kind"], first["height"], first["level"], first["flag"]) == ("a", 1.5, -3, True)
    assert decoded["count"].tolist()[1:] == [7] * 4
    assert decode(tile, 0, 0, 0, attributes=["kind"]).columns.tolist() == [
        "mvt_layer",
        "mvt_id",
        "kind",
        "geometry",
    ]
    assert decode(tile, 0, 0, 0, layers={"missing"}).empty


@pytest.mark.parametrize(  # type: ignore
    "path,schema,features",
    [
        (SHORTBREAD_FILE, SHORTBREAD, 954),
        (SHORTBREAD_FILE, None, 972),
        (PROTOMAPS_FILE, PROTOMAPS_ROADS, 1134),
    ],
)
def test_mbtiles_loader(path: Path, schema: Optional[OsmTagsFilter], features: int) -> None:
    """Test if features of a local file are loaded by the schema, one row for each."""
    loaded = MBTilesLoader(path, schema).load(TILE_AREA)

    assert len(loaded) == features
    assert loaded.index.name == FEATURES_INDEX and loaded.index.is_unique
    assert loaded.crs == WGS84_CRS
    assert loaded.geometry.is_valid.all()
    layers = loaded.columns.drop("geometry")
    if schema is not None:
        assert layers.tolist() == list(schema)
        for layer in layers:
            assert set(loaded[layer].dropna()) <= set(cast("list[str]", schema[layer]))
    # each feature has a value in its layer only
    assert (loaded[layers].notna().sum(axis=1) == 1).all()


def test_pieces_merged() -> None:
    """Test if pieces of a feature in tiles next to each other are merged into one geometry."""
    loaded = MBTilesLoader(PROTOMAPS_FILE, PROTOMAPS_ROADS).load(TILE_AREA)
    buildings = loaded[loaded["buildings"].notna()]

    # 820 pieces of buildings in the four tiles
    assert len(buildings) == 684
    # borders between the four tiles of zoom 15
    borders = [
        LineString([(16.973876953125, 51.19), (16.973876953125, 51.21)]),
        LineString([(16.96, 51.19999983412069), (16.99, 51.19999983412069)]),
    ]
    polygons = buildings[buildings["buildings"] == "building"]
    crossing = polygons[polygons.crosses(borders[0]) | polygons.crosses(borders[1])]
    assert len(crossing) == 19
    assert (crossing.geom_type == "Polygon").all()
    assert {"residential", "footway", "secondary"} <= set(loaded["roads"].dropna())


def test_area() -> None:
    """Test if only features intersecting the area are loaded."""
    loaded = MBTilesLoader(SHORTBREAD_FILE, SHORTBREAD).load(CORNER)

    assert 0 < len(loaded) < 954
    assert loaded.intersects(CORNER).all()


def test_schema_of_another_archive() -> None:
    """Test if a schema with layers missing in the archive raises."""
    with pytest.raises(ValueError, match="not in"):
        MBTilesLoader(SHORTBREAD_FILE, PROTOMAPS).load(TILE_AREA)


def test_wrong_sources() -> None:
    """Test if a loader of a format raises for a source of another one."""
    with pytest.raises(ValueError, match=r"\.pmtiles"):
        PMTilesLoader("https://download.test/osm.versatiles")
    with pytest.raises(ValueError, match=r"\.versatiles"):
        VersaTilesLoader("planet.pmtiles")
    with pytest.raises(ValueError, match=r"\.mbtiles"):
        MBTilesLoader("planet.pmtiles")
    with pytest.raises(ValueError):
        MBTilesLoader("https://download.test/planet.mbtiles")
    with pytest.raises(ValueError):
        VectorTilesLoader("planet.osm.pbf")


def test_pmtiles_loader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test if the latest build is read with range requests, like the local file."""
    from pmtiles.convert import mbtiles_to_pmtiles

    mbtiles_to_pmtiles(str(PROTOMAPS_FILE), str(tmp_path / "build.pmtiles"), 15)
    archive = (tmp_path / "build.pmtiles").read_bytes()
    builds = [{"key": "20261217.pmtiles"}, {"key": "20261218.pmtiles"}]
    requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        if str(request.url) == loader_module.PROTOMAPS_BUILDS:
            return httpx.Response(200, content=json.dumps(builds).encode())
        assert str(request.url) == "https://build.protomaps.com/20261218.pmtiles"
        start, end = map(int, request.headers["Range"][len("bytes=") :].split("-"))
        return httpx.Response(206, content=archive[start : end + 1])

    monkeypatch.setattr(
        vector_tiles_module,
        "_client",
        lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    monkeypatch.setattr(
        loader_module,
        "_client",
        lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    loader = PMTilesLoader(storage_path=tmp_path / "cache")
    loaded = loader.load(TILE_AREA)

    assert loader.source == "https://build.protomaps.com/20261218.pmtiles"
    local = MBTilesLoader(PROTOMAPS_FILE, PROTOMAPS_ROADS).load(TILE_AREA)
    assert loaded.drop(columns="geometry").equals(local.drop(columns="geometry"))
    assert loaded.geom_equals(local).all()
    # the list of builds; the header, root directory and metadata; the tiles at once
    assert len(requests) == 1 + 3 + 1
