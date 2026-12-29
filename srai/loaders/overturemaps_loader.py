"""
Overture Maps Loader.

This module contains loader capable of loading Overture Maps features from the public dataset hosted
on the s3 bucket.
"""

from collections.abc import Iterable
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Optional, Union, cast

import geopandas as gpd
from shapely.geometry.base import BaseGeometry

from srai._optional import import_optional_dependencies
from srai.constants import FEATURES_INDEX, GEOMETRY_COLUMN, WGS84_CRS
from srai.loaders._base import Loader

if TYPE_CHECKING:  # pragma: no cover
    from overturemaestro.data_downloader import PYARROW_FILTER
    from overturemaestro.hierarchy_filter import GroupedHierarchyFilter, HierarchyFilter

    from srai.loaders.osm_loaders.filters import OsmTagsFilter


class OvertureMapsLoader(Loader):
    """
    OvertureMapsLoader.

    Overture Maps[1] loader is a loader capable of loading OvertureMaps features from dedicated
    s3 bucket. It can download multiple data types for different release versions and it can filter
    features using names from the data hierarchy (`hierarchy_filter`) and PyArrow[2] filters.

    This loader is a wrapper around `OvertureMaestro`[3] library.
    It utilizes the PyArrow streaming capabilities as well as `duckdb`[4] engine for transforming
    the data into the required format.

    References:
        1. https://overturemaps.org/
        2. https://arrow.apache.org/docs/python/
        3. https://github.com/kraina-ai/overturemaestro
        4. https://duckdb.org/
    """

    def __init__(
        self,
        theme_type_pairs: Optional[list[tuple[str, str]]] = None,
        release: Optional[str] = None,
        include_all_possible_columns: bool = True,
        hierarchy_depth: Optional[
            Union[int, Literal["auto"], list[Optional[Union[int, Literal["auto"]]]]]
        ] = "auto",
        download_directory: Union[str, Path] = "files",
        verbosity_mode: Literal["silent", "transient", "verbose"] = "transient",
        max_workers: Optional[int] = None,
        places_use_primary_category_only: bool = False,
        places_minimal_confidence: float = 0.75,
        pyarrow_filters: Optional[
            Union[list[Optional["PYARROW_FILTER"]], dict[tuple[str, str], "PYARROW_FILTER"]]
        ] = None,
        hierarchy_filter: Optional[Union["HierarchyFilter", "GroupedHierarchyFilter"]] = None,
    ) -> None:
        """
        Initialize Overture Maps loader.

        Pass a `hierarchy_filter` to select features by names from the Overture Maps hierarchy, like
        with the OSM tags filters. Datasets to download are taken from the filter.

        Args:
            theme_type_pairs (Optional[list[tuple[str, str]]], optional): List of theme type pairs
                to download. Not needed with a `hierarchy_filter`, which can only narrow down given
                pairs. If both are None, will download all available datasets. Defaults to None.
            release (Optional[str], optional): Release version. If not provided, will automatically
                load newest available release version and keep it for later calls, so that loaded
                and expected features come from the same release. Defaults to None.
            include_all_possible_columns (bool, optional): Whether to have always the same list of
                columns in the resulting file. This ensures that always the same set of columns is
                returned for a given release for different regions. This also means, that some
                columns might be all filled with a False value. Defaults to True.
            hierarchy_depth (Optional[Union[int, Literal["auto"], list]], optional): Depth used to
                calculate how many hierarchy columns should be used to generate the wide form of
                the data. Can be a single value or a list of values, one per theme type pair. If
                "auto", will use a single column per name from the `hierarchy_filter`, or a depth of
                1 without the filter. If None, will use all available columns. Must be a
                non-negative integer. Can't be changed with named groups in the `hierarchy_filter`.
                Defaults to "auto".
            download_directory (Union[str, Path], optional): Directory where to save the downloaded
                GeoParquet files. Defaults to "files".
            verbosity_mode (Literal["silent", "transient", "verbose"], optional): Set progress
                verbosity mode. Can be one of: silent, transient and verbose. Silent disables
                output completely. Transient tracks progress, but removes output after finished.
                Verbose leaves all progress outputs in the stdout. Defaults to "transient".
            max_workers (Optional[int], optional): Max number of multiprocessing workers used to
                process the dataset. Defaults to None.
            places_use_primary_category_only (bool, optional): Whether to use only the primary
                category for places. Defaults to False.
            places_minimal_confidence (float, optional): Minimal confidence level for the places
                dataset. Defaults to 0.75.
            pyarrow_filters (Optional[Union[list, dict]], optional): PyArrow filters used to select
                features: a dictionary with filters of chosen theme type pairs, or a list with
                a filter (or None) for each pair, in the same order. Filters of pairs that aren't
                downloaded are skipped. A single filter is an expression or a list of conditions,
                e.g. `[("class", "!=", "bicycle_rental")]`. If a condition uses a nested field, the
                filter has to be a list of lists of conditions, e.g.
                `[[(("taxonomy", "primary"), "=", "museum")]]`. Features with a null value in the
                filtered field are removed, also by the `!=` operator. Defaults to None.
            hierarchy_filter (Optional[Union[HierarchyFilter, GroupedHierarchyFilter]], optional):
                Names from the hierarchy (theme, type, subtype, class, subclass) used to select
                features, e.g. `{"base": {"water": True}, "transportation": {"segment": {"road":
                ["primary", "secondary"]}}, "places": {"place": ["restaurant", "museum"]}}`. Levels
                can't be skipped, except for places categories: a flat list of names from any level
                of the taxonomy, matching also all categories below them. Names are validated
                against the release. With named groups, e.g. `{"food": {"places": {"place":
                "restaurant"}}, "water": {"base": "water"}}`, the result has a single text column
                per group with the first matching name (e.g.
                `places|place|food_and_drink|restaurant`), like with the grouped OSM tags filters.
                See `OVERTURE_MAPS_LAYERS` from `srai.loaders.overturemaps_filters` for a predefined
                one. Defaults to None.
        """
        import_optional_dependencies(dependency_group="overturemaps", modules=["overturemaestro"])

        self.theme_type_pairs = theme_type_pairs
        self.release = release
        self.include_all_possible_columns = include_all_possible_columns
        self.hierarchy_depth = hierarchy_depth
        self.download_directory = download_directory
        self.verbosity_mode = verbosity_mode
        self.max_workers = max_workers
        self.places_minimal_confidence = places_minimal_confidence
        self.places_use_primary_category_only = places_use_primary_category_only
        self.pyarrow_filters = pyarrow_filters
        self.hierarchy_filter = hierarchy_filter

    def load(
        self,
        area: Union[BaseGeometry, Iterable[BaseGeometry], gpd.GeoSeries, gpd.GeoDataFrame],
        ignore_cache: bool = False,
    ) -> gpd.GeoDataFrame:
        """
        Load Overture Maps features for a given area in a wide format.

        The loader will automatically download matching GeoParquet files from
        the S3 bucket provided by the Overture Maps Foundation. Later it will filter
        features and transform them into a wide format. It will return a GeoDataFrame
        containing the `geometry` column and boolean columns for each category, or text columns for
        each named group of the `hierarchy_filter`.

        Note: Remember to set `count_subcategories` to `False` in `CountEmbedder` and its
            descendants for boolean columns.

        Note: Groups without any features in the given area are missing from the result. Use
            `get_expected_output_features` to have them in the embeddings.

        Note: If used with `include_all_possible_columns`=`False`, some key/value pairs might be
            missing from the resulting GeoDataFrame, simply because there are no such objects in
            the given area.

        Args:
            area (Union[BaseGeometry, Iterable[BaseGeometry], gpd.GeoSeries, gpd.GeoDataFrame]):
                Area for which to download objects.
            ignore_cache: (bool, optional): Whether to ignore precalculated geoparquet files or not.
                Defaults to False.

        Returns:
            gpd.GeoDataFrame: Downloaded features as a GeoDataFrame.
        """
        from overturemaestro.advanced_functions import (
            convert_geometry_to_wide_form_geodataframe_for_all_types,
            convert_geometry_to_wide_form_geodataframe_for_multiple_types,
        )

        area_wgs84 = self._prepare_area_gdf(area)

        if self.theme_type_pairs or self.hierarchy_filter is not None:
            features_gdf = convert_geometry_to_wide_form_geodataframe_for_multiple_types(
                theme_type_pairs=self.theme_type_pairs or None,
                geometry_filter=area_wgs84.union_all(),
                release=self._get_release(),
                include_all_possible_columns=self.include_all_possible_columns,
                hierarchy_depth=self._get_hierarchy_depth(),
                ignore_cache=ignore_cache,
                working_directory=self.download_directory,
                verbosity_mode=self.verbosity_mode,
                max_workers=self.max_workers,
                places_minimal_confidence=self.places_minimal_confidence,
                places_use_primary_category_only=self.places_use_primary_category_only,
                pyarrow_filters=self.pyarrow_filters,
                hierarchy_filter=self.hierarchy_filter,
            )
        else:
            features_gdf = convert_geometry_to_wide_form_geodataframe_for_all_types(
                geometry_filter=area_wgs84.union_all(),
                release=self._get_release(),
                include_all_possible_columns=self.include_all_possible_columns,
                hierarchy_depth=self._get_hierarchy_depth(),
                ignore_cache=ignore_cache,
                working_directory=self.download_directory,
                verbosity_mode=self.verbosity_mode,
                max_workers=self.max_workers,
                places_minimal_confidence=self.places_minimal_confidence,
                places_use_primary_category_only=self.places_use_primary_category_only,
                pyarrow_filters=self.pyarrow_filters,
            )

        features_gdf.index.name = FEATURES_INDEX
        features_gdf = features_gdf.to_crs(WGS84_CRS)

        features_columns = [
            column
            for column in features_gdf.columns
            if column != GEOMETRY_COLUMN and features_gdf[column].notnull().any()
        ]
        features_gdf = features_gdf[[GEOMETRY_COLUMN, *sorted(features_columns)]]

        return features_gdf

    def get_expected_output_features(self) -> Union[list[str], "OsmTagsFilter"]:
        """
        Get all features that this loader can return, to use as features expected by embedders.

        Pass the result as `expected_output_features` (or `target_features`) of the `CountEmbedder`
        and its descendants to have the same embedding columns for every area. Only the loader knows
        them: names depend on its release and hierarchy depth, and a hierarchy filter passed
        directly to an embedder can be read as an OSM tags filter with the same shape.

        Only the index with names from the release is read, without downloading any features.

        Returns:
            Union[list[str], OsmTagsFilter]: Names of boolean columns (embedders have to use
                `count_subcategories=False`), or a dictionary with possible values of the text
                column of each named group from the `hierarchy_filter`.
        """
        from overturemaestro.advanced_functions.wide_form import (
            get_all_possible_column_names,
            get_theme_type_classification,
        )
        from overturemaestro.hierarchy_filter import (
            is_grouped_hierarchy_filter,
            resolve_hierarchy_filter,
        )

        release = self._get_release()
        wide_form_pairs = list(get_theme_type_classification(release))

        def _get_names(hierarchy_filter: "HierarchyFilter") -> dict[tuple[str, str], list[str]]:
            selected_paths = resolve_hierarchy_filter(hierarchy_filter, release, wide_form_pairs)
            return {
                pair: ["|".join((*pair, *path)) for path in paths or [()]]
                for pair, paths in selected_paths.items()
            }

        if self.hierarchy_filter is None:
            names = {}
        elif is_grouped_hierarchy_filter(self.hierarchy_filter, release):
            return {
                group: list(chain.from_iterable(_get_names(group_filter).values()))
                for group, group_filter in cast(
                    "GroupedHierarchyFilter", self.hierarchy_filter
                ).items()
            }
        else:
            names = _get_names(self.hierarchy_filter)

        pairs = self.theme_type_pairs or list(names) or wide_form_pairs
        hierarchy_depth = self._get_hierarchy_depth()
        depths = (
            hierarchy_depth if isinstance(hierarchy_depth, list) else [hierarchy_depth] * len(pairs)
        )
        columns: set[str] = set()
        for pair, depth in zip(pairs, depths, strict=True):
            if depth == "auto" and pair in names:
                columns.update(names[pair])
                continue
            levels = None if depth in ("auto", None) else len(pair) + cast("int", depth)
            columns.update(
                "|".join(column.split("|")[:levels])
                for column in get_all_possible_column_names(release, *pair)
                if pair not in names
                or any(f"{column}|".startswith(f"{name}|") for name in names[pair])
            )
        return sorted(columns)

    def _get_release(self) -> str:
        """Get the given release or the newest one, kept for later calls."""
        from overturemaestro.release_index import get_newest_release_version

        self.release = self.release or get_newest_release_version()
        return cast("str", self.release)

    def _get_hierarchy_depth(
        self,
    ) -> Optional[Union[int, Literal["auto"], list[Optional[Union[int, Literal["auto"]]]]]]:
        if self.hierarchy_filter is not None:
            return self.hierarchy_depth
        if isinstance(self.hierarchy_depth, list):
            return [1 if depth == "auto" else depth for depth in self.hierarchy_depth]
        return 1 if self.hierarchy_depth == "auto" else self.hierarchy_depth
