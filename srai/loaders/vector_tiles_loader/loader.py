"""
Vector tiles loaders.

This module contains loaders of features from vector tiles of archives, in the format of the
OpenStreetMap loaders: a column of each layer of the tiles, with the kind of a feature as value.
"""

import json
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
from srai.loaders.vector_tiles import VERSATILES_OSM, VectorTiles, _client, _request, _run
from srai.loaders.vector_tiles_loader._mvt import decode
from srai.loaders.vector_tiles_loader.definitions import PROTOMAPS_ROADS, SHORTBREAD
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
    value. Pieces of a feature cut by the borders of tiles are merged.

    The value of a feature is its first attribute of `KIND_ATTRIBUTES` (`kind`, `subtype`,
    `class`, `amenity`, `shop`, ...), "yes" if none. With a `schema`, only features with its
    values are loaded, and `kind_detail` is used before `kind` where the schema has its value (e.g.
    roads of Protomaps by their OpenStreetMap `highway` value in `PROTOMAPS_ROADS`).
    """

    def __init__(
        self,
        source: Union[str, Path],
        schema: Optional[OsmTagsFilter] = None,
        zoom: Optional[int] = None,
        storage_path: Union[str, Path] = "files/vector_tiles",
        verbose: bool = False,
    ) -> None:
        """
        Initialize VectorTilesLoader.

        Args:
            source (Union[str, Path]): URL or path of a `.versatiles` container or a `.pmtiles`
                file, or path of an `.mbtiles` file, of Mapbox vector tiles.
            schema (OsmTagsFilter, optional): layers and their values to load, e.g. `SHORTBREAD`
                or `PROTOMAPS_ROADS`; True instead of values loads all of a layer. Its layers must
                be in the archive. Defaults to None: all layers and values.
            zoom (int, optional): zoom level of the tiles. Defaults to the highest of the archive.
            storage_path (Union[str, Path], optional): directory of the downloaded tiles of remote
                archives. Defaults to "files/vector_tiles".
            verbose (bool, optional): should show the progress of downloads. Defaults to False.
        """
        self.source = source
        self.schema = schema
        self.zoom = zoom
        self.storage_path = storage_path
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
            gpd.GeoDataFrame: features intersecting the area, by ids `<layer>/<id in tiles>`, with
                a column of each layer (of the schema, if given) and geometries in tiles touching
                the area.
        """
        area_gdf = self._prepare_area_gdf(area)
        tiles = self._vector_tiles()
        tilejson = tiles.tilejson()
        self._check_schema(tilejson)
        zoom = tilejson["maxzoom"] if self.zoom is None else self.zoom
        regions = SlippyMapRegionalizer(zoom=zoom).transform(area_gdf)
        layers = None if self.schema is None else list(self.schema)
        attributes = [DETAIL_ATTRIBUTE, *KIND_ATTRIBUTES]
        decoded = [
            table
            for (x, y), data in tiles.get_tiles(zoom, zip(regions["x"], regions["y"])).items()
            if len(table := decode(data, zoom, x, y, layers, attributes))
        ]
        pieces = pd.concat(decoded, ignore_index=True) if decoded else decode(b"", 0, 0, 0)
        pieces = self._with_values(pieces)
        return self._features(pieces, area_gdf.union_all())

    def _vector_tiles(self) -> VectorTiles:
        if self._tiles is None:
            raise ValueError("source of the vector tiles is required")
        return self._tiles

    def _check_schema(self, tilejson: dict[str, Any]) -> None:
        if self.schema is None or "vector_layers" not in tilejson:
            return
        layers = {layer["id"] for layer in tilejson["vector_layers"]}
        if missing := sorted(set(self.schema) - layers):
            raise ValueError(
                f"Layers {missing} of the schema are not in {self.source}, which has"
                f" {sorted(layers)}. Is it an archive of another schema?"
            )

    def _with_values(self, pieces: pd.DataFrame) -> pd.DataFrame:
        """Return pieces with their `value`, without those of values out of the schema."""
        value = pd.Series(None, index=pieces.index, dtype=object)
        for attribute in reversed(KIND_ATTRIBUTES):
            if attribute in pieces:
                value = pieces[attribute].where(pieces[attribute].notna(), value)
        value = value.fillna("yes").astype(str)
        if self.schema is None:
            return pieces.assign(value=value)
        detail = pieces.get(DETAIL_ATTRIBUTE, pd.Series(index=pieces.index, dtype=object))
        keep = pd.Series(False, index=pieces.index)
        for layer, values in self.schema.items():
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
        pieces = pieces.assign(id=ids)[ids.isin(ids[shapely.intersects(geometries, area)])]
        geometries = pieces["geometry"].to_numpy()
        repeated = pieces["id"].duplicated(keep=False).to_numpy()
        invalid = repeated & ~shapely.is_valid(geometries)
        geometries[invalid] = shapely.make_valid(geometries[invalid])
        first = ~pieces["id"].duplicated().to_numpy()
        merged = pd.Series(geometries[repeated]).groupby(pieces["id"].to_numpy()[repeated])
        geometry = pd.Series(geometries[first], index=pieces["id"].to_numpy()[first])
        geometry.update(merged.agg(lambda parts: shapely.union_all(parts.to_numpy())))

        layers = (
            list(self.schema) if self.schema is not None else sorted(pieces["mvt_layer"].unique())
        )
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


class VersaTilesLoader(VectorTilesLoader):
    """
    Loader of features of vector tiles of a VersaTiles container.

    By default VersaTiles' planet of OpenStreetMap in the Shortbread schema, zoom level 14, read
    with HTTP range requests (see `VectorTiles`), loaded by the `SHORTBREAD` definition.
    Credit the data: "© OpenStreetMap contributors".
    """

    def __init__(
        self,
        source: Union[str, Path] = VERSATILES_OSM,
        schema: Optional[OsmTagsFilter] = SHORTBREAD,
        zoom: Optional[int] = None,
        storage_path: Union[str, Path] = "files/vector_tiles",
        verbose: bool = False,
    ) -> None:
        """
        Initialize VersaTilesLoader.

        Args:
            source (Union[str, Path], optional): URL or path of a `.versatiles` container.
                Defaults to VersaTiles' planet of OpenStreetMap.
            schema (OsmTagsFilter, optional): layers and their values to load. Defaults to
                `SHORTBREAD`; None loads all.
            zoom (int, optional): zoom level of the tiles. Defaults to the highest of the archive.
            storage_path (Union[str, Path], optional): directory of the downloaded tiles.
                Defaults to "files/vector_tiles".
            verbose (bool, optional): should show the progress of downloads. Defaults to False.
        """
        _check_suffix(source, ".versatiles", type(self).__name__)
        super().__init__(source, schema, zoom, storage_path, verbose)


class PMTilesLoader(VectorTilesLoader):
    """
    Loader of features of vector tiles of a PMTiles file.

    By default the latest daily build of the Protomaps basemap (https://maps.protomaps.com/builds/)
    of OpenStreetMap, zoom level 15, read with HTTP range requests (see `VectorTiles`), loaded by
    the `PROTOMAPS_ROADS` definition. Builds are replaced daily, and tiles are downloaded again
    for each: pass the URL of a build to keep using it. Credit the data: "© OpenStreetMap
    contributors" and Protomaps.
    """

    def __init__(
        self,
        source: Optional[Union[str, Path]] = None,
        schema: Optional[OsmTagsFilter] = PROTOMAPS_ROADS,
        zoom: Optional[int] = None,
        storage_path: Union[str, Path] = "files/vector_tiles",
        verbose: bool = False,
    ) -> None:
        """
        Initialize PMTilesLoader.

        Args:
            source (Union[str, Path], optional): URL or path of a `.pmtiles` file. Defaults to
                None: the latest build of Protomaps, found when loading.
            schema (OsmTagsFilter, optional): layers and their values to load. Defaults to
                `PROTOMAPS_ROADS`; None loads all.
            zoom (int, optional): zoom level of the tiles. Defaults to the highest of the archive.
            storage_path (Union[str, Path], optional): directory of the downloaded tiles.
                Defaults to "files/vector_tiles".
            verbose (bool, optional): should show the progress of downloads. Defaults to False.
        """
        if source is not None:
            _check_suffix(source, ".pmtiles", type(self).__name__)
        super().__init__(source or "", schema, zoom, storage_path, verbose)

    def _vector_tiles(self) -> VectorTiles:
        if self._tiles is None:
            self.source = latest_protomaps_build()
            self._tiles = VectorTiles(self.source, self.storage_path, self.verbose)
        return self._tiles


class MBTilesLoader(VectorTilesLoader):
    """
    Loader of features of vector tiles of a local MBTiles file.

    MBTiles files are SQLite databases, read whole: there is no default source. Tiles of an area are
    selected from the file, e.g. a build of planetiler or tilemaker.
    """

    def __init__(
        self,
        source: Union[str, Path],
        schema: Optional[OsmTagsFilter] = None,
        zoom: Optional[int] = None,
    ) -> None:
        """
        Initialize MBTilesLoader.

        Args:
            source (Union[str, Path]): path of an `.mbtiles` file.
            schema (OsmTagsFilter, optional): layers and their values to load, e.g. `SHORTBREAD`.
                Defaults to None: all layers and values.
            zoom (int, optional): zoom level of the tiles. Defaults to the highest of the file.
        """
        _check_suffix(source, ".mbtiles", type(self).__name__)
        super().__init__(source, schema, zoom)


def latest_protomaps_build() -> str:
    """Return the URL of the latest daily build of the Protomaps basemap."""

    async def builds() -> Optional[bytes]:
        async with _client() as client:
            return await _request(client, PROTOMAPS_BUILDS)

    data = _run(builds())
    if data is None:
        raise RuntimeError(f"Could not find builds of Protomaps at {PROTOMAPS_BUILDS}")
    return PROTOMAPS_BUILD.format(max(build["key"] for build in json.loads(data)))


def _check_suffix(source: Union[str, Path], suffix: str, loader: str) -> None:
    path = urlparse(str(source)).path if "://" in str(source) else str(source)
    if Path(path).suffix != suffix:
        raise ValueError(f"{loader} reads {suffix} archives, not {source}")
