"""Tests for vector tiles loaders and the vector tiles decoder."""

import json
from pathlib import Path
from typing import Any, Optional, cast

import httpx
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box

from srai.constants import FEATURES_INDEX, WGS84_CRS
from srai.loaders import ProtomapsLoader, ShortbreadLoader, VectorTilesLoader
from srai.loaders.osm_loaders.filters import OsmTagsFilter
from srai.loaders.vector_loaders import (
    PROTOMAPS_TILES,
    PROTOMAPS_TILES_MEASURES,
    SHORTBREAD_TILES,
    SHORTBREAD_TILES_MEASURES,
)
from srai.loaders.vector_loaders import loaders as loader_module
from srai.loaders.vector_loaders import vector_tiles as vector_tiles_module
from srai.loaders.vector_loaders._mvt import decode

FILES = Path(__file__).parent.parent / "test_files" / "vector_tiles"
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
    "path,tags,features",
    [
        (SHORTBREAD_FILE, SHORTBREAD_TILES, 757),
        (SHORTBREAD_FILE, None, 972),
        (PROTOMAPS_FILE, PROTOMAPS_TILES, 1251),
    ],
)
def test_local_file(
    path: Path, tags: Optional[OsmTagsFilter], features: int, tmp_path: Path
) -> None:
    """Test if features of a local file are loaded by the tags, one row for each."""
    loaded = VectorTilesLoader(path, tags, storage_path=tmp_path).load(TILE_AREA)

    assert len(loaded) == features
    assert loaded.index.name == FEATURES_INDEX and loaded.index.is_unique
    assert loaded.crs == WGS84_CRS
    assert loaded.geometry.is_valid.all()
    layers = loaded.columns.drop("geometry")
    if tags is not None:
        assert layers.tolist() == list(tags)
        for layer in layers:
            assert set(loaded[layer].dropna()) <= set(cast("list[str]", tags[layer]))
    # each feature has a value in its layer only
    assert (loaded[layers].notna().sum(axis=1) == 1).all()


def test_pieces_merged(tmp_path: Path) -> None:
    """Test if pieces of a feature in tiles next to each other are merged into one geometry."""
    loaded = ProtomapsLoader(PROTOMAPS_FILE, storage_path=tmp_path).load(TILE_AREA)
    buildings = loaded[loaded["buildings"].notna()]

    # 820 pieces of buildings in the four tiles, with 117 addresses of the ids of their buildings
    assert len(buildings) == 801
    assert buildings.index.str.endswith("/address").sum() == 117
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


def test_area(tmp_path: Path) -> None:
    """Test if only features intersecting the area are loaded."""
    loaded = ShortbreadLoader(SHORTBREAD_FILE, storage_path=tmp_path).load(CORNER)

    assert 0 < len(loaded) < 954
    assert loaded.intersects(CORNER).all()


def test_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test if features are kept in GeoParquet and read again, by area and tags."""
    loader = ShortbreadLoader(SHORTBREAD_FILE, storage_path=tmp_path)
    loaded = loader.load(TILE_AREA)
    assert len(list((tmp_path / "features").glob("*.parquet"))) == 1

    monkeypatch.setattr(loader_module, "decode", lambda *args: pytest.fail("decoded again"))
    again = ShortbreadLoader(SHORTBREAD_FILE, storage_path=tmp_path).load(TILE_AREA)
    assert again.drop(columns="geometry").equals(loaded.drop(columns="geometry"))
    assert again.geom_equals(loaded).all()
    with pytest.raises(pytest.fail.Exception, match="decoded again"):
        ShortbreadLoader(SHORTBREAD_FILE, storage_path=tmp_path).load(CORNER)


def test_tags_of_another_archive(tmp_path: Path) -> None:
    """Test if tags with layers missing in the archive raise."""
    with pytest.raises(ValueError, match="not in"):
        ProtomapsLoader(SHORTBREAD_FILE, storage_path=tmp_path).load(TILE_AREA)
    with pytest.raises(ValueError, match="not in"):
        ShortbreadLoader(PROTOMAPS_FILE, storage_path=tmp_path).load(TILE_AREA)


def test_wrong_sources() -> None:
    """Test if sources of other formats, and remote MBTiles files, raise."""
    with pytest.raises(ValueError):
        VectorTilesLoader("https://download.test/planet.mbtiles")
    with pytest.raises(ValueError):
        VectorTilesLoader("planet.osm.pbf")


@pytest.mark.parametrize(  # type: ignore
    "tags,measures",
    [(SHORTBREAD_TILES, SHORTBREAD_TILES_MEASURES), (PROTOMAPS_TILES, PROTOMAPS_TILES_MEASURES)],
)
def test_measures(tags: OsmTagsFilter, measures: dict[str, Any]) -> None:
    """Test if measures are given for each layer of the tags, and for their values only."""
    assert list(measures) == list(tags)
    for layer, layer_measures in measures.items():
        by_value = layer_measures if isinstance(layer_measures, dict) else {"*": layer_measures}
        assert "*" in by_value
        assert set(by_value) - {"*"} <= set(cast("list[str]", tags[layer]))
        for measure in by_value.values():
            names = [measure] if isinstance(measure, str) else measure
            assert set(names) <= {"count", "length", "area"}


def test_protomaps_loader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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

    def client() -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(vector_tiles_module, "_client", client)
    monkeypatch.setattr(loader_module, "_client", client)
    loader = ProtomapsLoader(storage_path=tmp_path / "cache")
    loaded = loader.load(TILE_AREA)

    assert loader.source == "https://build.protomaps.com/20261218.pmtiles"
    local = ProtomapsLoader(PROTOMAPS_FILE, storage_path=tmp_path / "local").load(TILE_AREA)
    assert loaded.drop(columns="geometry").equals(local.drop(columns="geometry"))
    assert loaded.geom_equals(local).all()
    # the list of builds; the header, root directory and metadata; the tiles at once
    assert len(requests) == 1 + 3 + 1


def test_label_points_dropped(tmp_path: Path) -> None:
    """Test if points of a feature with a polygon of their value are left out, others kept."""
    lake = box(0, 0, 1, 1)
    pieces = pd.DataFrame(
        {
            "mvt_layer": ["water", "water", "water", "water"],
            "mvt_id": [1, 1, 2, 1],
            "value": ["lake", "lake", "fountain", "fountain"],
            # a label outside its piece, a fountain, and a fountain of the id of the lake
            "geometry": [lake, Point(1.5, 0.5), Point(2, 2), Point(0.5, 0.5)],
        }
    )
    tags: OsmTagsFilter = {"water": ["lake", "fountain"]}
    loader = VectorTilesLoader(SHORTBREAD_FILE, tags, storage_path=tmp_path)
    features = loader._features(pieces, box(-1, -1, 3, 3))

    assert len(features) == 3
    assert features.loc["water/1", "geometry"].equals(lake)
    assert features.loc["water/2", "geometry"].equals(Point(2, 2))
    assert features.loc["water/1/fountain", "water"] == "fountain"


def test_invalid_pieces(tmp_path: Path) -> None:
    """Test if overlapping polygons, which GEOS can fail to intersect, are repaired."""
    pieces = pd.DataFrame(
        {
            "mvt_layer": ["land"],
            "mvt_id": [1],
            "value": ["forest"],
            "geometry": [MultiPolygon([box(0, 0, 2, 2), box(0, 0, 2, 1)])],
        }
    )
    loader = VectorTilesLoader(SHORTBREAD_FILE, {"land": "forest"}, storage_path=tmp_path)
    features = loader._features(pieces, Point(1, 1).buffer(0.7))

    assert features.loc["land/1", "geometry"].equals(box(0, 0, 2, 2))
