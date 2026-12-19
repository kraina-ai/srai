"""Tests for OSMTileLoader class."""

import asyncio
import json
import tempfile
from collections.abc import AsyncIterator
from io import BytesIO
from pathlib import Path
from typing import Any, Optional, Union

import geopandas as gpd
import httpx
import pytest
from functional import seq
from PIL import Image
from shapely.geometry import Polygon

from srai.constants import WGS84_CRS
from srai.loaders import VectorTiles
from srai.loaders.osm_loaders import OSMTileLoader
from srai.loaders.osm_loaders import osm_tile_loader as module
from srai.loaders.vector_loaders.vector_tiles import _MBTiles

pytest.importorskip("ml2drender")

RESOURCE_TYPE = "png"
ZOOM = 10
RED = (255, 0, 0)
BACKGROUND: dict[str, Any] = {
    "version": 8,
    "sources": {},
    "layers": [{"id": "bg", "type": "background", "paint": {"background-color": "#ff0000"}}],
}


@pytest.fixture  # type: ignore
def gdf() -> gpd.GeoDataFrame:
    """GeoDataFrame approximating Wroclaw bounds."""
    polygon = Polygon(
        [
            (16.8073393, 51.1389477),
            (17.0278673, 51.0426754),
            (17.1762192, 51.1063195),
            (16.9580276, 51.2093551),
            (16.8073393, 51.1389477),
        ]
    )
    gdf = gpd.GeoDataFrame({"geometry": [polygon]}, crs=WGS84_CRS)
    return gdf


def _colors(image: Image.Image) -> set[Any]:
    return {color for _, color in image.getcolors()}


@pytest.mark.parametrize(  # type: ignore
    "data_collector_type",
    ["save", "return"],
)
def test_load_images_properly(data_collector_type: str, gdf: gpd.GeoDataFrame) -> None:
    """Test if load renders the tiles of the location and stores them by collector."""
    with tempfile.TemporaryDirectory() as tmp_dir_name:
        save_path = Path(tmp_dir_name)
        loader = OSMTileLoader(
            zoom=ZOOM,
            style=BACKGROUND,
            resource_type=RESOURCE_TYPE,
            data_collector=data_collector_type,
            storage_path=save_path,
        )
        tiles = loader.load(gdf)

        assert sorted(tiles.index) == [f"559_342_{ZOOM}", f"560_341_{ZOOM}", f"560_342_{ZOOM}"]
        for idx, tile in tiles["tile"].items():
            if data_collector_type == "save":
                assert tile == save_path / f"{idx}.{RESOURCE_TYPE}"
            image = Image.open(tile) if data_collector_type == "save" else tile
            assert image.size == (256, 256)
            assert _colors(image) == {RED}

    xs_by_index = seq(tiles.index).map(lambda x: int(x[:3])).to_list()
    ys_by_index = seq(tiles.index).map(lambda x: int(x[4:7])).to_list()
    zs_by_index = seq(tiles.index).map(lambda x: int(x[8:])).to_list()

    assert xs_by_index == tiles["x"].tolist()
    assert ys_by_index == tiles["y"].tolist()
    assert zs_by_index == tiles["z"].tolist()


def test_get_tile_inside_event_loop() -> None:
    """Test if a tile renders where an event loop runs, as in Jupyter, at 512 pixels."""
    loader = OSMTileLoader(zoom=2, style=BACKGROUND, tile_size=512)

    async def render() -> Image.Image:
        tile: Image.Image = loader.get_tile_by_x_y(2, 1)
        return tile

    image = asyncio.run(render())
    assert image.size == (512, 512)
    assert _colors(image) == {RED}


def test_raster_template(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test if a template of raster tiles is drawn from the tiles of the same zoom."""
    blue = BytesIO()
    Image.new("RGB", (256, 256), (0, 0, 255)).save(blue, "png")
    urls: list[str] = []

    async def get(client: Any, url: str, **kwargs: Any) -> Optional[bytes]:
        urls.append(url)
        return blue.getvalue()

    monkeypatch.setattr(module, "_request", get)
    loader = OSMTileLoader(zoom=ZOOM, style="https://raster.test/{z}/{x}/{y}.png")
    image = loader.get_tile_by_x_y(560, 341)

    assert _colors(image) == {(0, 0, 255)}
    assert f"https://raster.test/{ZOOM}/560/341.png" in urls
    assert all(url.startswith(f"https://raster.test/{ZOOM}/") for url in urls)


def test_relative_urls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test if relative URLs of a style are resolved against its URL after redirects."""
    blue = BytesIO()
    Image.new("RGB", (256, 256), (0, 0, 255)).save(blue, "png")
    style = {
        "version": 8,
        "sources": {"tiles": {"type": "raster", "tiles": ["tiles/{z}/{x}/{y}.png"]}},
        "layers": [{"id": "tiles", "type": "raster", "source": "tiles"}],
    }
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        if request.url.path == "/style":
            return httpx.Response(302, headers={"Location": "/v2/style.json"})
        if request.url.path == "/v2/style.json":
            return httpx.Response(200, json=style)
        return httpx.Response(200, content=blue.getvalue())

    transport = httpx.MockTransport(handler)
    client = lambda: httpx.AsyncClient(transport=transport, follow_redirects=True)  # noqa: E731
    monkeypatch.setattr(module, "_client", client)
    loader = OSMTileLoader(zoom=ZOOM, style="https://maps.test/style")

    assert _colors(loader.get_tile_by_x_y(560, 341)) == {(0, 0, 255)}
    assert urls[:2] == ["https://maps.test/style", "https://maps.test/v2/style.json"]
    assert len(urls) > 2
    assert all(url.startswith("https://maps.test/v2/tiles/") for url in urls[2:])


def test_public_servers_limit(monkeypatch: pytest.MonkeyPatch, gdf: gpd.GeoDataFrame) -> None:
    """Test if rendering stops at the limit of requests to the public servers."""
    style = {
        "version": 8,
        "sources": {
            "osm": {"type": "vector", "tiles": ["https://tiles.openfreemap.org/t/{z}/{x}/{y}"]}
        },
        "layers": [{"id": "water", "type": "fill", "source": "osm", "source-layer": "water"}],
    }

    async def get(client: Any, url: str, **kwargs: Any) -> Optional[bytes]:
        return json.dumps(style).encode() if url.endswith("/style") else None

    monkeypatch.setattr(module, "_request", get)
    monkeypatch.setattr(module, "_MAX_REQUESTS", 2)
    loader = OSMTileLoader(zoom=ZOOM, style="https://tiles.openfreemap.org/style")
    with pytest.raises(ValueError, match="2 requests"):
        loader.load(gdf)


def test_public_servers_bytes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test if reading a response stops at the limit of bytes from the public servers."""
    urls: list[str] = []
    sent: list[bytes] = []

    async def body() -> AsyncIterator[bytes]:
        for _ in range(100):
            sent.append(b"{}" * 4)
            yield sent[-1]

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(200, content=body())

    monkeypatch.setattr(
        module, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    monkeypatch.setattr(module, "_MAX_BYTES", 10)
    with pytest.raises(ValueError, match="MB"):
        OSMTileLoader(zoom=ZOOM, style="OpenFreeMap.Liberty").get_tile_by_x_y(560, 341)
    assert urls == [module.TILE_STYLES["OpenFreeMap.Liberty"]]
    assert len(sent) < 5  # the rest of the response is not read


def test_symbols() -> None:
    """Test if symbols keeps labels and icons, icons without labels, or neither."""
    layers = [
        {"id": "background", "type": "background"},
        {"id": "label", "type": "symbol", "layout": {"text-field": "{name}"}},
        {"id": "arrow", "type": "symbol", "layout": {"icon-image": "arrow"}},
        {
            "id": "poi",
            "type": "symbol",
            "layout": {"icon-image": "bus", "text-field": "{name}", "text-size": 10},
        },
        {
            "id": "shield",
            "type": "symbol",
            "layout": {
                "icon-image": "road",
                "text-field": "{ref}",
                "symbol-placement": ["step", ["zoom"], "point", 11, "line"],
            },
        },
        {
            "id": "fitted_shield",
            "type": "symbol",
            "layout": {"icon-image": "road", "text-field": "{ref}", "icon-text-fit": "both"},
        },
        {
            "id": "rail",
            "type": "symbol",
            "layout": {"icon-image": "rail", "text-field": "{name}", "icon-text-fit": "none"},
        },
    ]
    style = {"version": 8, "sources": {}, "layers": layers}

    assert module._with_symbols(style, "all") == style
    assert [layer["id"] for layer in module._with_symbols(style, "none")["layers"]] == [
        "background"
    ]
    icons = module._with_symbols(style, "icons")["layers"]
    assert [layer["id"] for layer in icons] == ["background", "arrow", "poi", "rail"]
    assert icons[2]["layout"] == {"icon-image": "bus"}
    assert icons[3]["layout"] == {"icon-image": "rail", "icon-text-fit": "none"}


def _varint(value: int) -> bytes:
    out = bytearray()
    while value > 0x7F:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    return bytes(out + bytes([value]))


def _field(number: int, value: Union[int, bytes]) -> bytes:
    if isinstance(value, int):
        return _varint(number << 3) + _varint(value)
    return _varint(number << 3 | 2) + _varint(len(value)) + value


def square_tile(layer: str) -> bytes:
    """Return a Mapbox vector tile with a polygon of the whole tile in `layer`."""
    # MoveTo(0, 0), LineTo(+4096, 0), (0, +4096), (-4096, 0), ClosePath, zigzag encoded
    geometry = b"".join(map(_varint, [9, 0, 0, 26, 8192, 0, 0, 8192, 8191, 0, 15]))
    feature = _field(3, 3) + _field(4, geometry)
    return _field(
        3, _field(15, 2) + _field(1, layer.encode()) + _field(2, feature) + _field(5, 4096)
    )


def test_vector_tiles(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Test if the vector tiles of a source are read from VectorTiles, without requests."""

    async def no_request(client: Any, url: str, **kwargs: Any) -> Optional[bytes]:
        raise AssertionError(f"requested {url}")

    monkeypatch.setattr(module, "_request", no_request)
    mbtiles = _MBTiles(tmp_path / "water.mbtiles", {"minzoom": 0, "maxzoom": 14})
    mbtiles.put(ZOOM - 1, {(280, 170): square_tile("water")})
    style = BACKGROUND | {
        "sources": {"osm": {"type": "vector", "tiles": ["https://tiles.test/{z}/{x}/{y}"]}},
        "layers": [
            *BACKGROUND["layers"],
            {
                "id": "water",
                "type": "fill",
                "source": "osm",
                "source-layer": "water",
                "paint": {"fill-color": "#0000ff"},
            },
        ],
    }
    loader = OSMTileLoader(zoom=ZOOM, style=style, vector_tiles={"osm": VectorTiles(mbtiles.path)})

    assert _colors(loader.get_tile_by_x_y(560, 341)) == {(0, 0, 255)}
    with pytest.raises(ValueError, match="no vector sources"):
        OSMTileLoader(
            zoom=ZOOM, style=style, vector_tiles={"water": VectorTiles(mbtiles.path)}
        ).get_tile_by_x_y(560, 341)
    # nothing is downloaded of a source below its minzoom, of which MapLibre draws nothing
    fetched: list[int] = []

    async def fetch(self: VectorTiles, zoom: int, *args: Any) -> None:
        fetched.append(zoom)

    monkeypatch.setattr(VectorTiles, "_fetch", fetch)
    loader.get_tile_by_x_y(560, 341)
    assert ZOOM - 1 in fetched
    fetched.clear()
    high = _MBTiles(tmp_path / "high.mbtiles", {"minzoom": ZOOM, "maxzoom": 14})
    loader = OSMTileLoader(zoom=ZOOM, style=style, vector_tiles={"osm": VectorTiles(high.path)})
    assert _colors(loader.get_tile_by_x_y(560, 341)) != {(0, 0, 255)}
    assert fetched == []
    # a source only of symbol layers left out is not read: this archive does not exist
    labels = style | {
        "sources": style["sources"] | {"labels": style["sources"]["osm"]},
        "layers": [
            *style["layers"],
            {"id": "label", "type": "symbol", "source": "labels", "layout": {"text-field": "x"}},
        ],
    }
    missing = VectorTiles(tmp_path / "missing.mbtiles")
    for symbols in ("none", "icons"):
        loader = OSMTileLoader(
            zoom=ZOOM,
            style=labels,
            symbols=symbols,
            vector_tiles={"osm": VectorTiles(mbtiles.path), "labels": missing},
        )
        assert _colors(loader.get_tile_by_x_y(560, 341)) == {(0, 0, 255)}
    with pytest.raises(ValueError, match="no vector sources"):
        OSMTileLoader(
            zoom=ZOOM,
            style="https://tiles.test/{z}/{x}/{y}.png",
            vector_tiles={"tiles": VectorTiles(mbtiles.path)},
        ).get_tile_by_x_y(560, 341)


def test_versatiles_sources() -> None:
    """Test if sources of tiles.versatiles.org are read from VersaTiles' download service."""
    sources = {
        "shortbread": {
            "type": "vector",
            "tiles": ["https://tiles.versatiles.org/tiles/osm-vector/{z}/{x}/{y}"],
        },
        "other": {"type": "vector", "tiles": ["https://tiles.test/{z}/{x}/{y}"]},
        "relative": {"type": "vector", "tiles": ["/tiles/osm-vector/{z}/{x}/{y}"]},
    }
    style = module._absolute_sources({"sources": sources}, "https://tiles.versatiles.org/style")
    stores = OSMTileLoader(zoom=ZOOM)._stores(style)

    assert list(stores) == ["shortbread", "relative"]
    assert stores["relative"] is stores["shortbread"]
    assert stores["shortbread"].source == (
        "https://download.versatiles.org/osm-vector/osm-vector.versatiles"
    )


def test_should_throw_with_save_and_not_path() -> None:
    """Test checking if throws on none path with save strategy."""
    with pytest.raises(ValueError):
        OSMTileLoader(zoom=ZOOM, data_collector="save", storage_path=None)


def test_wrong_symbols() -> None:
    """Test if an unknown value of symbols raises."""
    with pytest.raises(ValueError):
        OSMTileLoader(zoom=ZOOM, symbols="labels")  # type: ignore[arg-type]
