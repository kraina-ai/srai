"""
OSM tile loader.

This module implements rendering map tiles of OpenStreetMap data from MapLibre styles.
"""

import asyncio
import json
from collections.abc import Coroutine, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Optional, TypeVar, Union
from urllib.parse import urlparse

import geopandas as gpd
from shapely.geometry.base import BaseGeometry

from srai import __version__
from srai._optional import import_optional_dependencies
from srai.loaders._base import prepare_area_gdf_for_loader
from srai.regionalizers.slippy_map_regionalizer import SlippyMapRegionalizer

from .osm_tile_data_collector import (
    DataCollector,
    DataCollectorType,
    InMemoryDataCollector,
    get_collector,
)

if TYPE_CHECKING:  # pragma: no cover
    import httpx

T = TypeVar("T")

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

The limits of their terms are kept by `OSMTileLoader`, see its documentation.
"""

DEFAULT_TILE_STYLE = "OpenFreeMap.Liberty"

USER_AGENT = f"srai/{__version__} (+https://github.com/kraina-ai/srai)"

# Terms of the servers of TILE_STYLES. OpenFreeMap allows a download of at most 3000 tiles and
# 50 MB, with at most 4 parallel requests and a User-Agent of the app (https://openfreemap.org/tos/).
# VersaTiles asks not to download large areas and to respect HTTP 429 and its Retry-After
# (https://versatiles.org/terms/), here with OpenFreeMap's limits.
_PUBLIC_SERVERS = ("tiles.openfreemap.org", "tiles.versatiles.org")
_MAX_REQUESTS = 3000
_MAX_BYTES = 50 * 1024**2
_PARALLEL_REQUESTS = 4
_RETRIES = 3


class OSMTileLoader:
    """
    OSM Tile Loader.

    Renders raster tiles [1] of an area from a MapLibre style [2] of OpenStreetMap data, with
    ml2drender [3]: vector tiles are downloaded and drawn locally, so tiles of higher zooms than
    the vector tiles (14 in `TILE_STYLES`) cost no more downloads.

    The named styles of `TILE_STYLES` come from public servers, whose terms allow downloading
    small areas only. Requests to them are limited per call of `load` or `get_tile_by_x_y`, as
    OpenFreeMap's terms require: at most 3000 requests and 50 MB, 4 at a time, with srai's
    User-Agent, and HTTP 429 answers are waited out. A larger area raises an error: load it in
    parts, or render a style of your own tile server (OpenFreeMap and VersaTiles publish their
    tiles for download). Credit the data: "© OpenStreetMap contributors", and for OpenFreeMap's
    styles "OpenFreeMap © OpenMapTiles".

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
    ) -> None:
        """
        Initialize OSMTileLoader.

        Args:
            zoom (int): zoom level of the tiles [1].
            style (Union[str, dict[str, Any]], optional): MapLibre style: a name of `TILE_STYLES`,
                an URL of a style JSON, the style as a dict, or an URL template of raster tiles
                (with `{z}`, `{x}` and `{y}`). Defaults to "OpenFreeMap.Liberty".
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
        import httpx
        from ml2drender import Renderer, View
        from PIL import Image

        semaphore = asyncio.Semaphore(_PARALLEL_REQUESTS)
        counts = {"requests": 0, "bytes": 0}
        async with httpx.AsyncClient(
            headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=60
        ) as client:

            async def load(url: str) -> Optional[bytes]:
                public = urlparse(url).hostname in _PUBLIC_SERVERS
                if public:
                    counts["requests"] += 1
                    if counts["requests"] > _MAX_REQUESTS:
                        raise _limit_error(f"{_MAX_REQUESTS} requests")
                async with semaphore:
                    data = await _get(client, url)
                if public:
                    counts["bytes"] += len(data or b"")
                    if counts["bytes"] > _MAX_BYTES:
                        raise _limit_error(f"{_MAX_BYTES // 1024**2} MB")
                return data

            style = _resolve_style(self.style)
            if isinstance(style, str):
                data = await load(style)
                if data is None:
                    raise ValueError(f"Style not found: {style}")
                style = json.loads(data)
            # ponytail: one renderer keeps every decoded tile of a call, load huge areas in parts.
            renderer = Renderer(_with_symbols(style, self.symbols), load)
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


def _resolve_style(style: Union[str, dict[str, Any]]) -> Union[str, dict[str, Any]]:
    """Return the style dict, or the URL of its JSON."""
    if isinstance(style, dict):
        return style
    if "{z}" in style:
        source = {"type": "raster", "tiles": [style], "tileSize": 256}
        layer = {"id": "tiles", "type": "raster", "source": "tiles"}
        return {"version": 8, "sources": {"tiles": source}, "layers": [layer]}
    return TILE_STYLES.get(style, style)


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
            and "icon-text-fit" not in layout
            and layout.get("symbol-placement", "point") == "point"
        ):
            icons = {key: value for key, value in layout.items() if not key.startswith("text-")}
            layers.append({**layer, "layout": icons})
    return {**style, "layers": layers}


def _limit_error(limit: str) -> ValueError:
    return ValueError(
        f"Rendering this area needs more than {limit} from the public tile servers, more than"
        " their terms allow in one download. Load a smaller area, or a style of your own tile"
        " server."
    )


async def _get(client: "httpx.AsyncClient", url: str) -> Optional[bytes]:
    """Return the resource at `url`, None if missing; retries errors of the server and HTTP 429."""
    import httpx

    for attempt in range(_RETRIES + 1):
        last = attempt == _RETRIES
        try:
            response = await client.get(url)
        except httpx.TransportError:
            if last:
                raise
            await asyncio.sleep(2**attempt)
            continue
        if last or (response.status_code != 429 and response.status_code < 500):
            break
        retry_after = response.headers.get("Retry-After", "")
        await asyncio.sleep(float(retry_after) if retry_after.isdigit() else 2**attempt)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    content: bytes = response.content
    return content


def _run(coroutine: Coroutine[Any, Any, T]) -> T:
    """Run `coroutine`, in a thread of its own if an event loop runs here (Jupyter)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)
    with ThreadPoolExecutor(1) as pool:
        return pool.submit(asyncio.run, coroutine).result()
