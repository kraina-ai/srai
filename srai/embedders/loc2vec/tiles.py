"""
Loc2VecTileRenderer.

The first stage of Loc2Vec [1]: tiles of regions, drawn from vector tiles into a GeoDataFrame that
`Loc2VecEmbedder` is trained on and embeds, as counts of `CountEmbedder` are for other embedders.

References:
    1. https://sentiance.com/loc2vec-learning-location-embeddings-w-triplet-loss-networks
"""

import warnings
from pathlib import Path
from typing import Any, Optional, Union

import geopandas as gpd
import numpy as np
import shapely

from srai.constants import WGS84_CRS
from srai.embedders.loc2vec.rendering import (
    TILE_EXTENT_METERS,
    TILE_SIZE,
    PixelEncoding,
    decode_tile,
    positive_views,
    render_tiles,
    source_zoom,
    view_zooms,
)
from srai.loaders.vector_loaders import VectorTiles

_RADIUS = 6378137  # of the sphere of Web Mercator, whose meters tiles are measured in


class Loc2VecTileRenderer:
    """
    Loc2Vec tile renderer.

    Draws a tile of each region: a square of the map around its centroid, with a channel per
    group of features, and positives of it, the same square shifted and rotated at random. Tiles
    are drawn by ml2drender from vector tiles, by default those of OpenStreetMap of VersaTiles,
    downloaded for the regions once (credit them: "© OpenStreetMap contributors").

    Requires Python 3.11 or newer.
    """

    def __init__(
        self,
        vector_tiles: Union[VectorTiles, str, Path, None] = None,
        channels: Optional[dict[str, list[dict[str, Any]]]] = None,
        tile_extent_meters: Optional[float] = TILE_EXTENT_METERS,
        tile_size: int = TILE_SIZE,
        positives_per_location: int = 20,
        max_shift_meters: float = 80.0,
        pixel_encoding: PixelEncoding = "bits",
    ) -> None:
        """
        Initialize the Loc2VecTileRenderer.

        Args:
            vector_tiles (Union[VectorTiles, str, Path, None], optional): Source of vector tiles,
                or path of a local archive. Defaults to None: `VectorTiles()`, OpenStreetMap in
                the Shortbread schema.
            channels (Optional[dict[str, list[dict[str, Any]]]], optional): Style layers of each
                channel. Defaults to None: `SHORTBREAD_CHANNELS`, which need Shortbread tiles.
            tile_extent_meters (Optional[float], optional): Side of a tile on the ground. With
                None a tile is the bounding square of its region, which is not in Loc2Vec: regions
                of `SlippyMapRegionalizer` are then drawn exactly, at a ground resolution that
                changes with latitude. Defaults to 200.
            tile_size (int, optional): Side of a tile in pixels. Defaults to 128.
            positives_per_location (int, optional): Number of positives of a region. Training
                needs them, embedding does not: 0 draws none. Defaults to 20.
            max_shift_meters (float, optional): The largest offset of a positive on an axis.
                Defaults to 80.
            pixel_encoding (PixelEncoding, optional): `bits`: a pixel is drawn or not, in an
                eighth of the space. `uint8`: edges of lines and dots keep their antialiased
                shades. Not given in the post. Defaults to "bits".
        """
        if not isinstance(vector_tiles, VectorTiles):
            vector_tiles = VectorTiles() if vector_tiles is None else VectorTiles(vector_tiles)
        self.vector_tiles = vector_tiles
        self.channels = channels
        self.tile_extent_meters = tile_extent_meters
        self.tile_size = tile_size
        self.positives_per_location = positives_per_location
        self.max_shift_meters = max_shift_meters
        self.pixel_encoding: PixelEncoding = pixel_encoding

    def transform(
        self,
        regions_gdf: gpd.GeoDataFrame,
        seed: Optional[int] = None,
        processes: Optional[int] = None,
    ) -> gpd.GeoDataFrame:
        """
        Draw tiles of regions.

        Tiles are compressed by `encode_tile` (`decode_tile` turns one into an array): some 1.2 kB
        of 12 channels of 128 pixels as `bits`, 25 kB with 20 positives. Scripts must guard their
        entry point with `if __name__ == "__main__":`, as with any use of `multiprocessing`.

        Args:
            regions_gdf (gpd.GeoDataFrame): Region indexes and geometries.
            seed (Optional[int], optional): Seed of shifts and rotations of positives.
                Defaults to None.
            processes (Optional[int], optional): Number of rendering processes.
                Defaults to None: the number of CPUs.

        Returns:
            gpd.GeoDataFrame: Index of regions, the square of the tile as geometry, and columns
                `tile` (bytes), `occupancy` (the share of drawn pixels of the tile, over all
                channels) and `positives` (a list of bytes), unless positives_per_location is 0.
        """
        geometries = regions_gdf.geometry.to_numpy()
        count = len(geometries)
        if self.tile_extent_meters is not None:
            centers = shapely.get_coordinates(shapely.centroid(geometries))
            sides = np.full(count, float(self.tile_extent_meters))
        else:
            west, south, east, north = shapely.bounds(geometries).T
            centers = np.column_stack([(west + east) / 2, (south + north) / 2])
            width = np.radians(east - west) * _RADIUS * np.cos(np.radians(centers[:, 1]))
            sides = np.maximum(width, np.radians(north - south) * _RADIUS)

        per_location = self.positives_per_location
        positives, bearings = positive_views(centers, per_location, self.max_shift_meters, seed)
        views = np.concatenate([centers, positives])
        meters_per_pixel = np.concatenate([sides, np.repeat(sides, per_location)]) / self.tile_size
        zoom = source_zoom(view_zooms(views[:, 1], meters_per_pixel), self.vector_tiles.tilejson())
        # A positive is rotated and shifted by up to max_shift_meters on each axis.
        reach = sides * np.sqrt(2) + 2 * self.max_shift_meters * (per_location > 0)
        path = self.vector_tiles.download(_squares(centers, reach), zoom, zoom)
        rendered = render_tiles(
            path,
            views,
            np.concatenate([np.zeros(count), bearings]),
            channels=self.channels,
            meters_per_pixel=meters_per_pixel,
            tile_size=self.tile_size,
            pixel_encoding=self.pixel_encoding,
            compress=True,
            processes=processes,
        )

        anchors = rendered[:count]
        occupancy = np.array([(decode_tile(tile) >= 0.5).mean() for tile in anchors])
        if count and not occupancy.any():
            warnings.warn(
                "Nothing is drawn in any tile: the regions may lie outside the vector tiles, or"
                " the vector tiles lack the layers of the channels.",
                stacklevel=2,
            )
        tiles_gdf = gpd.GeoDataFrame(
            {"tile": anchors, "occupancy": occupancy},
            geometry=_squares(centers, sides),
            index=regions_gdf.index,
            crs=WGS84_CRS,
        )
        if per_location:
            tiles_gdf["positives"] = [list(row) for row in rendered[count:].reshape(count, -1)]
        return tiles_gdf


def _squares(centers: np.ndarray, sides: np.ndarray) -> np.ndarray:
    """Return squares of sides in meters around centers, north up, as tiles are drawn."""
    half = np.degrees(sides / 2 / _RADIUS)
    half_width = half / np.cos(np.radians(centers[:, 1]))
    longitudes, latitudes = centers[:, 0], centers[:, 1]
    squares: np.ndarray = shapely.box(
        longitudes - half_width, latitudes - half, longitudes + half_width, latitudes + half
    )
    return squares
