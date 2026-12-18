"""
Loc2Vec map tiles.

This module makes the input of Loc2Vec [1]: views of vector tiles of a local archive, drawn one
channel at a time by ml2drender [2] with `StyleRenderer`. A channel is a list of MapLibre style
layers [3], as those of `SHORTBREAD_CHANNELS` over vector tiles of OpenStreetMap.

Loc2Vec's authors rasterized OpenStreetMap from PostGIS with Mapnik and a customized
OpenStreetMap-Carto style. Another renderer and style are an unavoidable departure from them.

References:
    1. https://sentiance.com/loc2vec-learning-location-embeddings-w-triplet-loss-networks
    2. https://github.com/Kanahiro/ml2drender
    3. https://maplibre.org/maplibre-style-spec/layers/
"""

import asyncio
import io
import os
import zlib
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Literal, Optional, Union

import numpy as np
from tqdm import tqdm

from srai._optional import import_optional_dependencies
from srai.constants import FORCE_TERMINAL
from srai.embedders.loc2vec.channels import SHORTBREAD_CHANNELS
from srai.loaders.vector_loaders import StyleRenderer, VectorTiles
from srai.loaders.vector_loaders.vector_tiles import _run

PixelEncoding = Literal["uint8", "bits"]

TILE_SIZE = 128
"""Side of a tile in pixels, as in Loc2Vec."""

TILE_EXTENT_METERS = 200.0
"""Side of a tile on the ground: Loc2Vec's "radius of 100 meters", read as a 200 m square."""

_HALF_WORLD = 20037508.342789244  # of Web Mercator, in meters
# Views rendered by one task of a process. A task returns up to 50 MB of pixels.
_CHUNK = 256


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


def source_zoom(zooms: np.ndarray, tilejson: dict[str, Any]) -> int:
    """
    Return the zoom of the vector tiles that views of `zooms` are drawn from.

    It is the highest of the archive up to the lowest of the views: views draw overzoomed tiles of
    one zoom. Positives lie at other latitudes than their locations, which changes their zooms by
    less than the 0.01 left.

    Args:
        zooms (np.ndarray): Zooms of views, as of `view_zooms`.
        tilejson (dict[str, Any]): TileJSON of the archive, with `minzoom` and `maxzoom`.

    Returns:
        int: The zoom.

    Raises:
        ValueError: If the views need a lower zoom than the archive has.
    """
    zoom = min(int(np.floor(zooms.min() - 0.01)), int(tilejson["maxzoom"]))
    if zoom < int(tilejson["minzoom"]):
        raise ValueError(
            f"A tile needs vector tiles of zoom {zoom}, the archive starts at"
            f" {tilejson['minzoom']}: its ground resolution is too coarse for its latitude"
            " (1.5625 m per pixel is, with vector tiles of zoom 14, beyond 70.9 degrees)."
        )
    return zoom


def encode_tile(tile: np.ndarray) -> bytes:
    """
    Compress a rendered tile: a `.npy` array, compressed with zlib.

    Args:
        tile (np.ndarray): A tile of `render_tiles`, of shape (channels, height, width) or
            (channels, height, width / 8) of `bits`.

    Returns:
        bytes: The compressed tile, some 1.2 kB of 12 channels of 128 pixels as `bits`.
    """
    buffer = io.BytesIO()
    np.save(buffer, tile)
    return zlib.compress(buffer.getvalue())


def decode_tile(data: bytes) -> np.ndarray:
    """
    Decompress a tile of `encode_tile` into the input of the model.

    Args:
        data (bytes): The compressed tile.

    Returns:
        np.ndarray: The tile of shape (channels, size, size), float32 between 0 and 1.
    """
    tile = np.load(io.BytesIO(zlib.decompress(data)))
    if tile.shape[-1] * 8 == tile.shape[-2]:  # bits packed along rows of a square tile
        return np.unpackbits(tile, axis=-1).astype(np.float32)
    return tile.astype(np.float32) / 255


def render_tiles(
    vector_tiles_path: Union[str, Path],
    centers: np.ndarray,
    bearings: Optional[np.ndarray] = None,
    channels: Optional[dict[str, list[dict[str, Any]]]] = None,
    meters_per_pixel: Union[float, np.ndarray] = TILE_EXTENT_METERS / TILE_SIZE,
    tile_size: int = TILE_SIZE,
    pixel_encoding: PixelEncoding = "uint8",
    compress: bool = False,
    processes: Optional[int] = None,
) -> np.ndarray:
    """
    Render tiles: views of vector tiles of a local archive, one image per channel.

    A tile is centered on a location and rotated by a bearing before it is rasterized, at the same
    ground resolution at any latitude. Channels are white on black: polygons are filled without
    antialiasing, lines and dots are antialiased.

    Nothing is downloaded: only tiles of the archive are read. Views are rendered in spatial order,
    in several processes, each with a renderer per channel. Scripts must guard their entry point
    with `if __name__ == "__main__":`, as with any use of `multiprocessing`.

    Requires Python 3.11 or newer.

    Args:
        vector_tiles_path (Union[str, Path]): A local `.mbtiles`, `.pmtiles` or `.versatiles`
            archive, as of `VectorTiles.download`.
        centers (np.ndarray): Centers of N tiles, longitudes and latitudes of shape (N, 2).
        bearings (Optional[np.ndarray], optional): Compass directions of the tops of tiles in
            degrees, of shape (N,). Defaults to None: north is up.
        channels (Optional[dict[str, list[dict[str, Any]]]], optional): Style layers of each
            channel, in the order of channels of the result. Defaults to None:
            `SHORTBREAD_CHANNELS`.
        meters_per_pixel (Union[float, np.ndarray], optional): Ground resolution of all tiles or
            of each. Defaults to 1.5625: 200 m in 128 pixels.
        tile_size (int, optional): Side of a tile in pixels. Defaults to 128.
        pixel_encoding (PixelEncoding, optional): `uint8`: a byte per pixel. `bits`: a bit per
            pixel, set where the byte would be 128 or more, packed along rows as by
            `np.packbits`. Defaults to "uint8".
        compress (bool, optional): Return each tile compressed by `encode_tile`. Defaults to
            False.
        processes (Optional[int], optional): Number of processes. With 1, tiles are rendered in
            this process. Defaults to None: the number of CPUs, or fewer for few tiles.

    Returns:
        np.ndarray: Tiles of shape (N, channels, tile_size, tile_size), or
            (N, channels, tile_size, tile_size / 8) of `bits`, of dtype uint8; or N compressed
            tiles, an array of bytes objects.

    Raises:
        ValueError: If a tile needs vector tiles of a lower zoom than the archive has.
    """
    import_optional_dependencies(dependency_group="osm", modules=["ml2drender"])
    channels = SHORTBREAD_CHANNELS if channels is None else channels
    centers = np.asarray(centers, dtype=np.float64).reshape(-1, 2)
    count = len(centers)
    bits = pixel_encoding == "bits"
    shape = (count, len(channels), tile_size, tile_size // 8 if bits else tile_size)
    tiles = np.empty(count, dtype=object) if compress else np.empty(shape, dtype=np.uint8)
    if count == 0:
        return tiles

    longitudes, latitudes = centers[:, 0], centers[:, 1]
    zooms = view_zooms(latitudes, meters_per_pixel)
    zoom = source_zoom(zooms, VectorTiles(vector_tiles_path).tilejson())
    views = np.column_stack(
        [centers, zooms, np.broadcast_to(0 if bearings is None else bearings, count)]
    )
    styles = _styles(channels)

    # Neighbouring views reuse decoded vector tiles: order them by vector tile, then position.
    scale = 2**zoom
    tile_x = np.floor((longitudes + 180) / 360 * scale)
    tile_y = np.floor((1 - np.arcsinh(np.tan(np.radians(latitudes))) / np.pi) / 2 * scale)
    order = np.lexsort((latitudes, longitudes, tile_y, tile_x))
    chunks = [order[start : start + _CHUNK] for start in range(0, count, _CHUNK)]
    if processes is None:
        processes = min(os.cpu_count() or 1, len(chunks))

    def task(number: int) -> tuple[Any, ...]:
        return (
            str(vector_tiles_path),
            styles,
            zoom,
            views[chunks[number]],
            tile_size,
            bits,
            compress,
        )

    def keep(chunk: np.ndarray, rendered: Union[np.ndarray, list[bytes]]) -> None:
        # A list of bytes would become an array of fixed-size bytes, which drops trailing zeros.
        tiles[chunk] = np.array(rendered, dtype=object) if compress else rendered

    with tqdm(total=count, desc="Rendering tiles", disable=FORCE_TERMINAL) as progress:
        if processes <= 1:
            for number, chunk in enumerate(chunks):
                keep(chunk, _run(_render(*task(number))))
                progress.update(len(chunk))
            return tiles

        def collect(futures: set["Future[tuple[np.ndarray, Any]]"]) -> None:
            for future in futures:
                chunk, rendered = future.result()
                keep(chunk, rendered)
                progress.update(len(chunk))

        with ProcessPoolExecutor(processes, mp_context=get_context("spawn")) as pool:
            pending: set[Future[tuple[np.ndarray, Any]]] = set()
            for number, chunk in enumerate(chunks):
                if len(pending) >= 2 * processes:  # bounds the tiles waiting in memory
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    collect(done)
                pending.add(pool.submit(_render_chunk, chunk, *task(number)))
            collect(pending)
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


def _styles(channels: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """
    Return a MapLibre style per channel: its layers in white on a black background.

    Styles have no glyphs, sprites or symbols. Widths must stay constants: the zoom of a view
    changes with its latitude. Their source `tiles` is the archive, added by `StyleRenderer`.
    """
    white: dict[str, dict[str, Any]] = {
        "fill": {"fill-color": "#ffffff", "fill-antialias": False},
        "line": {"line-color": "#ffffff"},
        "circle": {"circle-color": "#ffffff"},
    }
    styles = []
    for channel, layers in channels.items():
        drawn: list[dict[str, Any]] = [
            {"id": "background", "type": "background", "paint": {"background-color": "#000000"}}
        ]
        for number, layer in enumerate(layers):
            if layer.get("type") not in white:
                raise ValueError(
                    f"Layers of channels must be of types {list(white)}, not {layer.get('type')}"
                    f" (channel {channel})."
                )
            paint = layer.get("paint", {}) | white[layer["type"]]
            drawn.append(layer | {"id": f"{channel}_{number}", "source": "tiles", "paint": paint})
        styles.append({"version": 8, "layers": drawn})
    return styles


async def _render(
    vector_tiles_path: str,
    styles: list[dict[str, Any]],
    zoom: int,
    views: np.ndarray,
    tile_size: int,
    bits: bool,
    compress: bool,
) -> Union[np.ndarray, list[bytes]]:
    """Render views (longitude, latitude, zoom, bearing) of vector tiles of one zoom."""
    from ml2drender import View

    renderer = StyleRenderer(styles, {"tiles": vector_tiles_path}, zoom=zoom)
    tiles = np.empty((len(views), len(styles), tile_size, tile_size), dtype=np.uint8)
    rendered = renderer.render(
        View((longitude, latitude), view_zoom, tile_size, tile_size, bearing)
        for longitude, latitude, view_zoom, bearing in views.tolist()
    )
    number = 0
    async for channels in rendered:
        for channel, rgba in enumerate(channels):
            # White on black: the red channel is the image.
            tiles[number, channel] = np.frombuffer(rgba, dtype=np.uint8)[::4].reshape(
                tile_size, tile_size
            )
        number += 1
    if bits:
        tiles = np.packbits(tiles >= 128, axis=-1)
    return [encode_tile(tile) for tile in tiles] if compress else tiles


def _render_chunk(chunk: np.ndarray, *arguments: Any) -> tuple[np.ndarray, Any]:
    """Render views of a chunk in a process of a pool."""
    return chunk, asyncio.run(_render(*arguments))
