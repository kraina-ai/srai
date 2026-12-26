"""
Vector tiles loaders.

This module contains loaders of features of vector tiles of archives, in the format of the
OpenStreetMap loaders: a column of each layer of the tiles, with the kind of a feature as value.
"""

import hashlib
import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Optional, Union
from urllib.parse import urlparse

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry.base import BaseGeometry

from srai.constants import FEATURES_INDEX, GEOMETRY_COLUMN, WGS84_CRS
from srai.loaders._base import Loader
from srai.loaders.osm_loaders.filters import OsmTagsFilter
from srai.loaders.vector_loaders._mvt import decode
from srai.loaders.vector_loaders.filters import PROTOMAPS_TILES, SHORTBREAD_TILES
from srai.loaders.vector_loaders.vector_tiles import (
    VERSATILES_OSM,
    VectorTiles,
    _client,
    _request,
    _run,
)
from srai.regionalizers.slippy_map_regionalizer import SlippyMapRegionalizer

KIND_ATTRIBUTES = [
    "kind",
    "subtype",
    "class",
    "basic_category",
    "amenity",
    "shop",
    "tourism",
    "leisure",
    "man_made",
    "historic",
    "office",
    "emergency",
    "craft",
    "sport",
]
"""Attributes of features of vector tiles with their kind, in order: the first present is used."""

DETAIL_ATTRIBUTE = "kind_detail"

PROTOMAPS_BUILDS = "https://build-metadata.protomaps.dev/builds.json"
PROTOMAPS_BUILD = "https://build.protomaps.com/{}"


class VectorTilesLoader(Loader):
    """
    Loader of features of vector tiles.

    Reads the vector tiles of an area from an archive with `VectorTiles` (remote archives with HTTP
    range requests, kept on disk), decodes them without GDAL and returns their features in the
    format of the OpenStreetMap loaders: a column of each layer, with the kind of a feature as
    value. Pieces of a feature cut by the borders of tiles are merged. Loaded features are kept in
    a GeoParquet file in `storage_path`, for the version of the archive, zoom, tags and area.

    The value of a feature is its first attribute of `KIND_ATTRIBUTES` (`kind`, `subtype`,
    `class`, `amenity`, `shop`, ...), "yes" if none. With `tags`, only features with their values
    are loaded, and `kind_detail` is used before `kind` where the tags have its value (e.g. roads
    of Protomaps by their OpenStreetMap `highway` value in `PROTOMAPS_TILES`).
    """

    def __init__(
        self,
        source: Union[str, Path],
        tags: Optional[OsmTagsFilter] = None,
        zoom: Optional[int] = None,
        storage_path: Union[str, Path] = "files/vector_tiles",
        verbose: bool = False,
    ) -> None:
        """
        Initialize VectorTilesLoader.

        Args:
            source (Union[str, Path]): URL or path of a `.versatiles` container or a `.pmtiles`
                file, or path of an `.mbtiles` file, of Mapbox vector tiles.
            tags (OsmTagsFilter, optional): layers and their values to load, e.g.
                `SHORTBREAD_TILES`; True instead of values loads all of a layer. Its layers must
                be in the archive. Defaults to None: all layers and values.
            zoom (int, optional): zoom level of the tiles. Defaults to the highest of the archive.
            storage_path (Union[str, Path], optional): directory of the downloaded tiles and the
                loaded features. Defaults to "files/vector_tiles".
            verbose (bool, optional): should show the progress of downloads. Defaults to False.
        """
        self.source = source
        self.tags = tags
        self.zoom = zoom
        self.storage_path = Path(storage_path)
        self.verbose = verbose
        self._tiles = VectorTiles(source, storage_path, verbose) if source else None

    def load(
        self, area: Union[BaseGeometry, Iterable[BaseGeometry], gpd.GeoSeries, gpd.GeoDataFrame]
    ) -> gpd.GeoDataFrame:
        """
        Load features of vector tiles of an area.

        Args:
            area (Union[BaseGeometry, Iterable[BaseGeometry], gpd.GeoSeries, gpd.GeoDataFrame]):
                area to load features of.

        Returns:
            gpd.GeoDataFrame: features intersecting the area, by ids `<layer>/<id in tiles>`
                (`<layer>/<id>/<value>` of points with the id of a line or polygon of another
                value), with a column of each layer (of the tags, if given) and geometries in tiles
                touching the area.
        """
        area_gdf = self._prepare_area_gdf(area)
        area_geometry = area_gdf.union_all()
        tiles = self._vector_tiles()
        tilejson = tiles.tilejson()
        self._check_tags(tilejson)
        zoom = tilejson["maxzoom"] if self.zoom is None else self.zoom
        cache = self._cache_path(tiles, zoom, area_geometry)
        if cache.exists():
            return gpd.read_parquet(cache)

        regions = SlippyMapRegionalizer(zoom=zoom).transform(area_gdf)
        layers = None if self.tags is None else list(self.tags)
        attributes = [DETAIL_ATTRIBUTE, *KIND_ATTRIBUTES]
        decoded = [
            table
            for (x, y), data in tiles.get_tiles(zoom, zip(regions["x"], regions["y"])).items()
            if len(table := decode(data, zoom, x, y, layers, attributes))
        ]
        pieces = pd.concat(decoded, ignore_index=True) if decoded else decode(b"", 0, 0, 0)
        features = self._features(self._with_values(pieces), area_geometry)

        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_suffix(f".{os.getpid()}.tmp")
        features.to_parquet(temporary)
        os.replace(temporary, cache)
        return features

    def _vector_tiles(self) -> VectorTiles:
        if self._tiles is None:
            raise ValueError("source of the vector tiles is required")
        return self._tiles

    def _cache_path(self, tiles: VectorTiles, zoom: int, area: BaseGeometry) -> Path:
        """Return the GeoParquet file of features of the archive's version, zoom, tags and area."""
        if tiles.remote:  # named after the version of the archive, once opened
            version = tiles._local_path().stem
        else:
            stat = Path(self.source).stat()
            version = f"{Path(self.source).resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
        key = json.dumps([version, zoom, self.tags, shapely.to_wkb(area, hex=True)])
        name = Path(urlparse(str(self.source)).path).stem
        return (
            self.storage_path
            / "features"
            / f"{name}_{hashlib.sha1(key.encode()).hexdigest()[:16]}.parquet"
        )

    def _check_tags(self, tilejson: dict[str, Any]) -> None:
        if self.tags is None or "vector_layers" not in tilejson:
            return
        layers = {layer["id"] for layer in tilejson["vector_layers"]}
        if missing := sorted(set(self.tags) - layers):
            raise ValueError(
                f"Layers {missing} of the tags are not in {self.source}, which has"
                f" {sorted(layers)}. Is it an archive of another schema?"
            )

    def _with_values(self, pieces: pd.DataFrame) -> pd.DataFrame:
        """Return pieces with their `value`, without those of values out of the tags."""
        value = pd.Series(None, index=pieces.index, dtype=object)
        for attribute in reversed(KIND_ATTRIBUTES):
            if attribute in pieces:
                value = pieces[attribute].where(pieces[attribute].notna(), value)
        value = value.fillna("yes").astype(str)
        if self.tags is None:
            return pieces.assign(value=value)
        detail = pieces.get(DETAIL_ATTRIBUTE, pd.Series(index=pieces.index, dtype=object))
        keep = pd.Series(False, index=pieces.index)
        for layer, values in self.tags.items():
            in_layer = pieces["mvt_layer"] == layer
            if values is True:
                keep |= in_layer
                continue
            if values is False:
                continue
            allowed = {values} if isinstance(values, str) else set(values)
            detailed = in_layer & detail.notna() & detail.astype(str).isin(allowed)
            value[detailed] = detail[detailed].astype(str)
            keep |= in_layer & value.isin(allowed)
        return pieces.assign(value=value)[keep]

    def _features(self, pieces: pd.DataFrame, area: BaseGeometry) -> gpd.GeoDataFrame:
        """Return features of pieces intersecting `area`, their pieces merged."""
        ids = pieces["mvt_layer"] + "/" + pieces["mvt_id"].astype(str)
        geometries = pieces["geometry"].to_numpy()
        # points of a feature with lines or polygons of its value are its labels (e.g. lakes of
        # Protomaps); of another value, other features (e.g. addresses of buildings of Protomaps)
        is_point = np.isin(shapely.get_type_id(geometries), [0, 4])
        valued = ids + "/" + pieces["value"]
        label = is_point & valued.isin(valued[~is_point]).to_numpy()
        ids = ids.where(~(is_point & ids.isin(ids[~is_point]).to_numpy()), valued)
        pieces, ids, geometries = pieces[~label], ids[~label], geometries[~label]
        invalid = ~shapely.is_valid(geometries)  # GEOS can fail to intersect or merge them
        geometries[invalid] = shapely.make_valid(geometries[invalid])
        near = ids.isin(ids[shapely.intersects(geometries, area)]).to_numpy()
        pieces, geometries = pieces.assign(id=ids)[near], geometries[near]
        repeated = pieces["id"].duplicated(keep=False).to_numpy()
        first = ~pieces["id"].duplicated().to_numpy()
        merged = pd.Series(geometries[repeated]).groupby(pieces["id"].to_numpy()[repeated])
        geometry = pd.Series(geometries[first], index=pieces["id"].to_numpy()[first])
        geometry.update(merged.agg(lambda parts: shapely.union_all(parts.to_numpy())))

        layers = list(self.tags) if self.tags is not None else sorted(pieces["mvt_layer"].unique())
        first_pieces = pieces[first]
        table = pd.DataFrame(
            {
                layer: np.where(first_pieces["mvt_layer"] == layer, first_pieces["value"], None)
                for layer in layers
            },
            index=pd.Index(first_pieces["id"].to_numpy(), name=FEATURES_INDEX),
        )
        table[GEOMETRY_COLUMN] = geometry.to_numpy()
        return gpd.GeoDataFrame(table, geometry=GEOMETRY_COLUMN, crs=WGS84_CRS)


class ShortbreadLoader(VectorTilesLoader):
    """
    Loader of features of vector tiles of the Shortbread schema.

    By default VersaTiles' planet of OpenStreetMap, zoom level 14, read with HTTP range requests
    (see `VectorTiles`) into the cache that `OSMTileLoader` with VersaTiles' styles and Loc2Vec
    read too, loaded by `SHORTBREAD_TILES`. Any archive of the Shortbread schema can be read, e.g.
    a local build of tilemaker. Credit the data: "© OpenStreetMap contributors".
    """

    def __init__(
        self,
        source: Union[str, Path] = VERSATILES_OSM,
        tags: Optional[OsmTagsFilter] = SHORTBREAD_TILES,
        zoom: Optional[int] = None,
        storage_path: Union[str, Path] = "files/vector_tiles",
        verbose: bool = False,
    ) -> None:
        """
        Initialize ShortbreadLoader.

        Args:
            source (Union[str, Path], optional): URL or path of an archive of Shortbread vector
                tiles. Defaults to VersaTiles' planet of OpenStreetMap.
            tags (OsmTagsFilter, optional): layers and their values to load. Defaults to
                `SHORTBREAD_TILES`; None loads all.
            zoom (int, optional): zoom level of the tiles. Defaults to the highest of the archive.
            storage_path (Union[str, Path], optional): directory of the downloaded tiles and the
                loaded features. Defaults to "files/vector_tiles".
            verbose (bool, optional): should show the progress of downloads. Defaults to False.
        """
        super().__init__(source, tags, zoom, storage_path, verbose)


class ProtomapsLoader(VectorTilesLoader):
    """
    Loader of features of vector tiles of the Protomaps basemap schema.

    By default the latest daily build of the planet of Protomaps (https://maps.protomaps.com/builds/)
    of OpenStreetMap, zoom level 15, read with HTTP range requests (see `VectorTiles`), loaded by
    `PROTOMAPS_TILES`. Builds are replaced daily and tiles are downloaded again for each: pass the
    URL of a build to keep using it. Credit the data: "© OpenStreetMap contributors" and
    Protomaps.
    """

    def __init__(
        self,
        source: Optional[Union[str, Path]] = None,
        tags: Optional[OsmTagsFilter] = PROTOMAPS_TILES,
        zoom: Optional[int] = None,
        storage_path: Union[str, Path] = "files/vector_tiles",
        verbose: bool = False,
    ) -> None:
        """
        Initialize ProtomapsLoader.

        Args:
            source (Union[str, Path], optional): URL or path of an archive of Protomaps vector
                tiles. Defaults to None: the latest build of the planet, found when loading.
            tags (OsmTagsFilter, optional): layers and their values to load. Defaults to
                `PROTOMAPS_TILES`; None loads all.
            zoom (int, optional): zoom level of the tiles. Defaults to the highest of the archive.
            storage_path (Union[str, Path], optional): directory of the downloaded tiles and the
                loaded features. Defaults to "files/vector_tiles".
            verbose (bool, optional): should show the progress of downloads. Defaults to False.
        """
        super().__init__(source or "", tags, zoom, storage_path, verbose)

    def _vector_tiles(self) -> VectorTiles:
        if self._tiles is None:
            self.source = latest_protomaps_build()
            self._tiles = VectorTiles(self.source, self.storage_path, self.verbose)
        return self._tiles


def latest_protomaps_build() -> str:
    """Return the URL of the latest daily build of the planet of Protomaps."""

    async def builds() -> Optional[bytes]:
        async with _client() as client:
            return await _request(client, PROTOMAPS_BUILDS)

    data = _run(builds())
    if data is None:
        raise RuntimeError(f"Could not find builds of Protomaps at {PROTOMAPS_BUILDS}")
    return PROTOMAPS_BUILD.format(max(build["key"] for build in json.loads(data)))
