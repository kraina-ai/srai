"""
OSM tile loader.

This module implements rendering map tiles of OpenStreetMap data from MapLibre styles.
"""

import asyncio
import json
import math
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Literal, Optional, Union
from urllib.parse import urljoin, urlparse

import geopandas as gpd
from shapely.geometry.base import BaseGeometry

from srai._optional import import_optional_dependencies
from srai.loaders._base import prepare_area_gdf_for_loader
from srai.loaders.vector_tiles import VectorTiles, _client, _request, _run
from srai.regionalizers.slippy_map_regionalizer import SlippyMapRegionalizer

from .osm_tile_data_collector import (
    DataCollector,
    DataCollectorType,
    InMemoryDataCollector,
    get_collector,
)

Symbols = Literal["all", "icons", "none"]

_VERSATILES = "https://tiles.versatiles.org/assets/styles/{}/style.json"

TILE_STYLES: dict[str, str] = {
    **{
        f"OpenFreeMap.{name.title()}": f"https://tiles.openfreemap.org/styles/{name}"
        for name in ["liberty", "bright", "positron", "dark", "fiord"]
    },
    # Colorful is the style of the vector map of openstreetmap.org.
    **{
        f"VersaTiles.{name.title()}": _VERSATILES.format(name)
        for name in ["colorful", "natural", "muted", "gray", "toner"]
    },
}
"""
Named MapLibre styles of public servers whose terms allow rendering tiles of small areas.

The limits of their terms are kept by `OSMTileLoader`, see its documentation. The vector tiles of
VersaTiles' styles are downloaded from their download service, for areas of any size.
"""

DEFAULT_TILE_STYLE = "VersaTiles.Colorful"

# Terms of the servers of TILE_STYLES. OpenFreeMap allows a download of at most 3000 tiles and
# 50 MB, with at most 4 parallel requests and a User-Agent of the app (https://openfreemap.org/tos/).
# VersaTiles asks not to download large areas and to respect HTTP 429 and its Retry-After
# (https://versatiles.org/terms/), here with OpenFreeMap's limits.
_PUBLIC_SERVERS = ("tiles.openfreemap.org", "tiles.versatiles.org")
_MAX_REQUESTS = 3000
_MAX_BYTES = 50 * 1024**2
_PARALLEL_REQUESTS = 4
# Vector sources of tiles.versatiles.org, read from the containers of download.versatiles.org.
_VERSATILES_TILES = re.compile(r"https://tiles\.versatiles\.org/tiles/([\w-]+)/\{z\}/\{x\}/\{y\}$")
# Pseudo URL of the tiles of a source read from VectorTiles: {_VECTOR_TILES}{source}/{z}/{x}/{y}.
_VECTOR_TILES = "srai-vector-tiles://"


class OSMTileLoader:
    """
    OSM Tile Loader.

    Renders raster tiles [1] of an area from a MapLibre style [2] of OpenStreetMap data, with
    ml2drender [3]: vector tiles are downloaded and drawn locally, so tiles of higher zooms than
    the vector tiles (14 in `TILE_STYLES`) cost no more downloads.

    The vector tiles of VersaTiles' styles (the default, "VersaTiles.Colorful") are downloaded
    with `VectorTiles` from VersaTiles' download service, meant for downloading areas of any size,
    and kept on disk. Those of other sources can be read from local archives with `vector_tiles`.

    Other files of the styles of `TILE_STYLES` (styles, sprites, fonts, and the vector tiles of
    OpenFreeMap's styles) come from public servers, whose terms allow downloading small areas only.
    Requests to them are limited per call of `load` or `get_tile_by_x_y`, as OpenFreeMap's terms
    require: at most 3000 requests and 50 MB, 4 at a time, with srai's User-Agent, and HTTP 429
    answers are waited out. A larger area of OpenFreeMap's styles raises an error: load it in parts,
    or read its vector tiles from OpenFreeMap's planet file (https://btrfs.openfreemap.com).
    Credit the data: "© OpenStreetMap contributors", and for OpenFreeMap's styles "OpenFreeMap ©
    OpenMapTiles".

    Styles of other servers (tile.openstreetmap.org, vector.openstreetmap.org and CARTO's forbid
    bulk downloads) are rendered without these limits, under their own terms.

    Requires Python 3.11 or newer.

    References:
        1. https://wiki.openstreetmap.org/wiki/Slippy_map_tilenames
        2. https://maplibre.org/maplibre-style-spec/
        3. https://github.com/Kanahiro/ml2drender
    """

    def __init__(
        self,
        zoom: int,
        style: Union[str, dict[str, Any]] = DEFAULT_TILE_STYLE,
        symbols: Symbols = "icons",
        tile_size: int = 256,
        verbose: bool = False,
        resource_type: str = "png",
        data_collector: Optional[Union[str, DataCollector]] = None,
        storage_path: Optional[Union[str, Path]] = None,
        vector_tiles: Optional[dict[str, VectorTiles]] = None,
    ) -> None:
        """
        Initialize OSMTileLoader.

        Args:
            zoom (int): zoom level of the tiles [1].
            style (Union[str, dict[str, Any]], optional): MapLibre style: a name of `TILE_STYLES`,
                an URL of a style JSON, the style as a dict, or an URL template of raster tiles
                (with `{z}`, `{x}` and `{y}`). Defaults to "VersaTiles.Colorful".
            symbols (Literal["all", "icons", "none"], optional): symbol layers of the style to
                draw: all (labels and icons), icons without labels, or none. With "icons", the
                layers of icons with text placed along lines (road shields) are left out, and icons
                that labels hid are drawn. Defaults to "icons".
            tile_size (int, optional): size of the tiles in pixels. At 256 a tile shows the same
                as a tile of tile.openstreetmap.org at the same zoom, at 512 in more detail.
                Defaults to 256.
            verbose (bool, optional): should print logs. Defaults to False.
            resource_type (str, optional): file extension of the images. Defaults to "png".
            data_collector (Union[str, DataCollector], optional): DataCollector object or
                enum defining default collector. If None uses InMemoryDataCollector.
                Defaults to None.
                If `return` uses  InMemoryDataCollector.
                If `save` uses  SavingDataCollector.
            storage_path (Union[str, Path], optional): path to save data,
                used with SavingDataCollector. Defaults to None.
            vector_tiles (dict[str, VectorTiles], optional): archives of vector tiles to read
                the vector sources of the style from, by name of source, for example
                `{"openmaptiles": VectorTiles("planet.pmtiles")}` for OpenFreeMap's styles.
                Sources of tiles.versatiles.org are read from VersaTiles' download service
                without it. Defaults to None.

        References:
            1. https://wiki.openstreetmap.org/wiki/Slippy_map_tilenames
        """
        import_optional_dependencies(dependency_group="osm", modules=["PIL", "ml2drender"])
        if symbols not in ("all", "icons", "none"):
            raise ValueError(f"symbols must be 'all', 'icons' or 'none', not {symbols!r}")
        self.zoom = zoom
        self.style = style
        self.symbols = symbols
        self.tile_size = tile_size
        self.verbose = verbose
        self.resource_type = resource_type
        self.save_path = storage_path
        self.data_collector = (
            self._get_collector(data_collector)
            if data_collector is not None
            else InMemoryDataCollector()
        )
        self.regionalizer = SlippyMapRegionalizer(zoom=self.zoom)
        self.vector_tiles = dict(vector_tiles or {})
        self._versatiles: dict[str, VectorTiles] = {}

    def _get_collector(
        self, storage_strategy: Union[str, DataCollectorType, DataCollector]
    ) -> DataCollector:
        if isinstance(storage_strategy, str):
            return get_collector(
                storage_strategy, save_path=self.save_path, file_extension=self.resource_type
            )
        return storage_strategy

    def load(
        self,
        area: Union[BaseGeometry, Iterable[BaseGeometry], gpd.GeoSeries, gpd.GeoDataFrame],
    ) -> gpd.GeoDataFrame:
        """
        Return all tiles of region.

        Args:
            area (Union[BaseGeometry, Iterable[BaseGeometry], gpd.GeoSeries, gpd.GeoDataFrame]):
                Area for which to render tiles.

        Returns:
            gpd.GeoDataFrame: Tiles of the area, in the `tile` column transformed by DataCollector.
        """
        area_wgs84 = prepare_area_gdf_for_loader(area)
        regions = self.regionalizer.transform(gdf=area_wgs84)
        regions["tile"] = _run(self._render(list(zip(regions["x"], regions["y"], regions.index))))
        return regions

    def get_tile_by_x_y(self, x: int, y: int, idx: Any = None) -> Any:
        """
        Render single tile. Return tile processed by DataCollector.

        Args:
            x(int): x tile coordinate
            y(int): y tile coordinate
            idx (Any): id of tile, if non created as x_y_self.zoom
        """
        if idx is None:
            idx = f"{x}_{y}_{self.zoom}"
        return _run(self._render([(x, y, idx)]))[0]

    async def _render(self, tiles: list[tuple[int, int, Any]]) -> list[Any]:
        from ml2drender import Renderer, View
        from PIL import Image

        semaphore = asyncio.Semaphore(_PARALLEL_REQUESTS)
        counts = {"requests": 0, "bytes": 0}
        style = _resolve_style(self.style)
        base: Optional[str] = None  # the URL a fetched style came from, after redirects
        async with _client() as client:
            stores: dict[str, tuple[VectorTiles, Any]] = {}

            def count(size: int) -> None:
                counts["bytes"] += size
                if counts["bytes"] > _MAX_BYTES:
                    raise _limit_error(f"{_MAX_BYTES // 1024**2} MB")

            async def load(
                url: str, final_url: Optional[Callable[[str], None]] = None
            ) -> Optional[bytes]:
                if base is not None and not urlparse(url).scheme:  # sprite, glyphs
                    url = urljoin(base, url)
                if url.startswith(_VECTOR_TILES):
                    name, z, x, y = url[len(_VECTOR_TILES) :].rsplit("/", 3)
                    store, read = stores[name]
                    xy = (int(x), int(y))
                    return (await store._get_tiles(int(z), {xy}, read)).get(xy)
                public = urlparse(url).hostname in _PUBLIC_SERVERS
                if public:
                    counts["requests"] += 1
                    if counts["requests"] > _MAX_REQUESTS:
                        raise _limit_error(f"{_MAX_REQUESTS} requests")
                async with semaphore:
                    if public:
                        count(0)  # loads before this one may have spent the bytes
                    count_public = count if public else None
                    return await _request(client, url, count=count_public, final_url=final_url)

            if isinstance(style, str):
                urls = [style]
                data = await load(style, urls.append)
                if data is None:
                    raise ValueError(f"Style not found: {style}")
                base = urls[-1]
                style = _absolute_sources(json.loads(data), base)
            style = _with_symbols(style, self.symbols)
            used = {layer.get("source") for layer in style.get("layers", [])}
            for name, store in self._stores(style).items():
                if name in used:  # sources of left out symbol layers are not downloaded
                    stores[name] = (store, store._read(client))
                    style = await self._read_from(style, name, *stores[name], tiles)
            # ponytail: one renderer keeps every decoded tile of a call, load huge areas in parts.
            renderer = Renderer(style, load)
            stored = []
            for x, y, idx in tiles:
                if self.verbose:
                    print(f"Rendering tile {self.zoom}/{x}/{y}")
                rgba = await renderer.render_view(View.tile(self.zoom, x, y, self.tile_size))
                size = (self.tile_size, self.tile_size)
                # Maps are opaque: RGB, which every image format can store.
                image = Image.frombytes("RGBA", size, rgba).convert("RGB")
                stored.append(self.data_collector.store(idx, image))
        return stored

    def _stores(self, style: dict[str, Any]) -> dict[str, VectorTiles]:
        """Return the VectorTiles of the vector sources of `style`: given, or VersaTiles'."""
        sources = style.get("sources", {})
        vector = {name for name, source in sources.items() if source.get("type") == "vector"}
        unknown = self.vector_tiles.keys() - vector
        if unknown:
            raise ValueError(
                f"The style has no vector sources {sorted(unknown)}, only {sorted(vector)}"
            )
        stores = self.vector_tiles.copy()
        for name, source in sources.items():
            matches = [m for url in source.get("tiles", []) if (m := _VERSATILES_TILES.match(url))]
            if name not in stores and source.get("type") == "vector" and matches:
                tileset = matches[0][1]
                if tileset not in self._versatiles:
                    url = f"https://download.versatiles.org/{tileset}/{tileset}.versatiles"
                    self._versatiles[tileset] = VectorTiles(url, verbose=self.verbose)
                stores[name] = self._versatiles[tileset]
        return stores

    async def _read_from(
        self,
        style: dict[str, Any],
        name: str,
        store: VectorTiles,
        read: Any,
        tiles: list[tuple[int, int, Any]],
    ) -> dict[str, Any]:
        """Return `style` with the source `name` read from `store`, downloading it for `tiles`."""
        tilejson = await store._tilejson(read)
        # Styles are drawn at the zoom of 512 pixel tiles, with vector tiles of its integer part.
        zoom = math.floor(self.zoom + math.log2(self.tile_size / 512))
        zoom = min(max(zoom, tilejson["minzoom"]), tilejson["maxzoom"])
        shift = self.zoom - zoom
        if shift >= 0:
            await store._fetch(zoom, {(x >> shift, y >> shift) for x, y, _ in tiles}, read)
        source = {
            "type": "vector",
            "tiles": [f"{_VECTOR_TILES}{name}/{{z}}/{{x}}/{{y}}"],
            "minzoom": tilejson["minzoom"],
            "maxzoom": tilejson["maxzoom"],
            "attribution": tilejson.get("attribution", ""),
        }
        return style | {"sources": style["sources"] | {name: source}}


def _resolve_style(style: Union[str, dict[str, Any]]) -> Union[str, dict[str, Any]]:
    """Return the style dict, or the URL of its JSON."""
    if isinstance(style, dict):
        return style
    if "{z}" in style:
        source = {"type": "raster", "tiles": [style], "tileSize": 256}
        layer = {"id": "tiles", "type": "raster", "source": "tiles"}
        return {"version": 8, "sources": {"tiles": source}, "layers": [layer]}
    return TILE_STYLES.get(style, style)


def _absolute_sources(style: dict[str, Any], base: str) -> dict[str, Any]:
    """Return `style` with the relative URLs of its sources resolved against `base`."""
    sources = {}
    for name, source in style.get("sources", {}).items():
        sources[name] = absolute = source.copy()
        if "url" in source:
            absolute["url"] = urljoin(base, source["url"])
        if "tiles" in source:
            absolute["tiles"] = [urljoin(base, url) for url in source["tiles"]]
    return style | {"sources": sources}


def _with_symbols(style: dict[str, Any], symbols: Symbols) -> dict[str, Any]:
    """
    Return `style` with the symbol layers chosen by `symbols`.

    Symbol layers draw both labels and icons (of POIs, public transport stops, one-way arrows),
    often in one layer: "icons" keeps the icons of a layer without its text. Icons drawn behind
    text along lines (road shields) would be empty: those layers are left out.
    """
    if symbols == "all":
        return style
    layers = []
    for layer in style.get("layers", []):
        layout = layer.get("layout", {})
        if layer.get("type") != "symbol" or (symbols == "icons" and "text-field" not in layout):
            layers.append(layer)
        elif (
            symbols == "icons"
            and "icon-image" in layout
            and layout.get("icon-text-fit", "none") == "none"
            and layout.get("symbol-placement", "point") == "point"
        ):
            icons = {key: value for key, value in layout.items() if not key.startswith("text-")}
            layers.append({**layer, "layout": icons})
    return style | {"layers": layers}


def _limit_error(limit: str) -> ValueError:
    return ValueError(
        f"Rendering this area needs more than {limit} from the public tile servers, more than"
        " their terms allow in one download. Load a smaller area, use a style of VersaTiles, or"
        " read the vector tiles of the style from an archive with `vector_tiles`."
    )
