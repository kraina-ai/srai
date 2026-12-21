"""
Measure Embedder.

This module contains measure embedder implementation.
"""

import warnings
from itertools import chain
from typing import Any, Literal, Optional, Union, cast

import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl
import pyproj
import shapely

from srai._typing import is_expected_type
from srai.constants import FEATURES_INDEX, GEOMETRY_COLUMN, REGIONS_INDEX, WGS84_CRS
from srai.embedders.count_embedder import CountEmbedder, _collect_streaming
from srai.loaders.osm_loaders.filters import GroupedOsmTagsFilter, OsmTagsFilter

Measure = Literal["count", "length", "area"]
MEASURES: tuple[Measure, ...] = ("count", "length", "area")
"""Output column suffixes for point, line and polygon features, in this order."""

MeasureSpec = Union[Measure, list[Measure]]
TagMeasures = dict[str, MeasureSpec]
OsmTagsMeasures = dict[str, Union[MeasureSpec, TagMeasures]]
GroupedOsmTagsMeasures = dict[str, Union[MeasureSpec, dict[str, Union[MeasureSpec, TagMeasures]]]]
"""
Measures of features, shaped like an `OsmTagsFilter` or a `GroupedOsmTagsFilter`.

Each level maps names to measures or to a nested level: groups, then OSM keys, then values. The
key `"*"` in a nested level holds the measures of that level itself, used for its values that
aren't listed, and at the top the measures of all features without measures of their own.
"""
ALL_MEASURES_KEY = "*"

_GEOD = pyproj.Geod(ellps="WGS84")
_EQUAL_AREA_CRS = "EPSG:6933"  # WGS 84 / NSIDC EASE-Grid 2.0 Global, cylindrical equal-area
# edges are straight in WGS84 coordinates, like in the intersection; densified edges keep sums of
# split features equal to the whole (a 20-degree edge drifts by up to a few percent otherwise)
_MAX_SEGMENT_DEGREES = 0.01
_MULTI_PART_TYPE_IDS = (4, 5, 6, 7)  # MultiPoint, MultiLineString, MultiPolygon, GeometryCollection
# internal column names, unlike feature columns
_MEASURE = "__measure_name"
_VALUE = "__measure_value"
_FEATURES = "features"  # encodings of features counted once per region


class MeasureEmbedder(CountEmbedder):
    """
    Embedder measuring the parts of features that lie inside each region.

    Each feature is clipped to every region it intersects and, depending on its geometry type:
    points are counted, lengths of lines are summed in metres and areas of polygons are summed
    in square metres. A feature cut into pieces (e.g. on vector tile boundaries) gives the same
    sums as the whole feature, unlike the counts of the `CountEmbedder`.
    """

    def __init__(
        self,
        expected_output_features: Optional[
            Union[list[str], OsmTagsFilter, GroupedOsmTagsFilter]
        ] = None,
        count_subcategories: bool = True,
        normalize: bool = False,
        expected_output_measures: Optional[GroupedOsmTagsMeasures] = None,
    ) -> None:
        """
        Init MeasureEmbedder.

        Args:
            expected_output_features
                (Union[List[str], OsmTagsFilter, GroupedOsmTagsFilter], optional):
                The features that are expected to be found in the resulting embedding, named like
                in the `CountEmbedder` (without the measure suffix). If not None, the output has
                `_count`, `_length` and `_area` columns (or the ones set in
                `expected_output_measures`) for every expected feature, missing ones filled with 0,
                and no other columns.
                Defaults to None.
            count_subcategories (bool, optional): Whether to measure all subcategories individually
                or measure features only on the highest level based on features column name.
                Defaults to True.
            normalize (bool, optional): Whether to divide counts by the region area in square
                kilometres, lengths by the length of the region boundary and areas by the region
                area. Regions with zero area or boundary length get 0. Defaults to False.
            expected_output_measures (GroupedOsmTagsMeasures, optional): Measures returned for given
                features, one or several per feature, to skip geometry types that a feature has only
                on the side. `"length"` measures only lines and `"area"` only polygons, while
                `"count"` counts features of every geometry type, each once per region it intersects
                (like the `CountEmbedder`, so a multipoint counts once). Keys are feature column
                names (an OSM key, group or tile layer), e.g. `{"buildings": "area", "pois":
                "count", "dams": ["length", "area"]}` for Shortbread layers. A key can map to a
                nested level shaped like the filter: OSM keys of a group, then their values, e.g.
                `{"traffic": {"*": "count", "barrier": {"fence": "length"}}}`, where `"*"` sets the
                measures of the level itself. Nested names are joined like `CountEmbedder` columns
                (`traffic_barrier=fence`, or `amenity_pub` for OSM tags filters) and can also be
                given flat. Names are matched exactly with the columns and values of features_gdf
                (and of `expected_output_features` filters): a subcategory gets the measures of its
                name, else of its OSM key in a group (`traffic_barrier`), else the `"*"` measures of
                its column. A warning lists malformed names (like `amenity=parking`) and names
                missing from the `expected_output_features` filter of their column. Features without
                measures get the default ones: those of the geometry types found in features_gdf, or
                all three for expected output features, or the `"*"` measures at the top of the dict
                if given. Without `count_subcategories`, a column gets the measures of all names
                nested in it (and the default ones if its tags without measures fall back to them),
                and each feature adds only to the measures of its subcategory, so the column equals
                the sum of its subcategories. Defaults to None.

        Raises:
            ValueError: If `expected_output_measures` holds names other than "count", "length"
                and "area".
        """
        super().__init__(expected_output_features, count_subcategories)
        self.normalize = normalize
        self.expected_output_measures: dict[str, tuple[Measure, ...]] = {}
        """Measures of feature names, with the measures of all nested names for each level."""
        self._own_measures: dict[str, tuple[Measure, ...]] = {}
        """Measures of feature names set directly, used for their unlisted subcategories."""
        self._default_measures: Optional[tuple[Measure, ...]] = None
        """Measures of features without measures of their own, set with a top-level `"*"`."""
        self._nested_names: dict[str, set[str]] = {}
        """Names parsed under each top-level key, including the key itself."""
        self._parse_measures(expected_output_measures or {}, prefix="", depth=0)
        self._filter_tags = _filter_tags(expected_output_features)
        """Values of the columns in the `expected_output_features` filter."""

    def transform(
        self,
        regions_gdf: gpd.GeoDataFrame,
        features_gdf: gpd.GeoDataFrame,
        joint_gdf: gpd.GeoDataFrame,
    ) -> pd.DataFrame:
        """
        Embed a given GeoDataFrame.

        Creates region embeddings by measuring the intersections of features with regions. Expects
        features_gdf to be in wide format with each column being a separate type of feature (e.g.
        amenity, leisure) and rows to hold values of these features for each object, like the
        `CountEmbedder`. Feature names are made like in the `CountEmbedder` (e.g. amenity_pub or
        amenity) and get a suffix of the measure, chosen by the geometry type of a feature: `_count`
        for points (number of points inside the region), `_length` for lines (geodesic length on the
        WGS84 ellipsoid, in metres) and `_area` for polygons (area in an equal-area projection, in
        square metres). A column holding features of several geometry types (e.g. points and
        polygons of amenities) gives a column for each of them. Without `expected_output_features`
        only the measures of geometry types present in features_gdf are returned.
        `expected_output_measures` replaces them with chosen measures for given features. A geometry
        collection is split by the types of its parts, each measured like a separate feature with
        the same values. Geometries are measured in WGS84, after reprojecting them if needed, with
        edges taken as straight lines in WGS84 coordinates like in the intersection: edges longer
        than 0.01 degree are densified before measuring, so a feature cut into pieces gives the same
        sums as the whole feature.

        Args:
            regions_gdf (gpd.GeoDataFrame): Region indexes and geometries.
            features_gdf (gpd.GeoDataFrame): Feature indexes, geometries and feature values.
            joint_gdf (gpd.GeoDataFrame): Joiner result with region-feature multi-index.
                If it has a geometry column (`IntersectionJoiner` with `return_geom=True`) in WGS84
                (or without a CRS), its geometries are measured as the parts of features inside
                regions. Otherwise features are intersected with regions here in WGS84, after
                repairing invalid geometries.

        Returns:
            pd.DataFrame: Embedding for each region in regions_gdf.

        Raises:
            ValueError: If features_gdf is empty and self.expected_output_features is not set.
            ValueError: If any of the gdfs index names is None.
            ValueError: If joint_gdf.index is not of type pd.MultiIndex or doesn't have 2 levels.
            ValueError: If index levels in gdfs don't overlap correctly.
            ValueError: If features_gdf contains boolean columns and count_subcategories is True.
        """
        self._validate_indexes(regions_gdf, features_gdf, joint_gdf)
        if features_gdf.empty:
            if self.expected_output_features is None:
                raise ValueError(
                    "Cannot embed with empty features_gdf and no expected_output_features."
                )
            output_columns = self._output_columns(
                list(self.expected_output_features), None, self._tags(features_gdf)
            )
            return pd.DataFrame(
                {
                    f"{feature}_{measure}": np.zeros(
                        len(regions_gdf), np.int64 if self._is_integer(measure) else np.float64
                    )
                    for feature, measure in output_columns
                },
                index=regions_gdf.index,
            )

        regions = _to_wgs84(regions_gdf)
        features = _to_wgs84(features_gdf)
        region_ids = joint_gdf.index.get_level_values(0)
        feature_ids = joint_gdf.index.get_level_values(1)
        # The measure follows the type of a feature, not of its parts inside a region, so
        # a polygon touching a region adds no length. Collections give a component per type.
        geometries = features.to_numpy()
        owners, dimensions, components = _components(geometries)
        rows = pd.DataFrame(
            {"pair": np.arange(len(joint_gdf)), "owner": features.index.get_indexer(feature_ids)}
        ).merge(pd.DataFrame({"owner": owners, "component": np.arange(len(owners))}), on="owner")
        pair_rows, component_rows = rows["pair"].to_numpy(), rows["component"].to_numpy()

        parts = np.empty(len(rows), dtype=object)
        from_joint = np.zeros(len(rows), dtype=bool)
        if GEOMETRY_COLUMN in joint_gdf.columns and (
            joint_gdf.crs is None or joint_gdf.crs.equals(WGS84_CRS)
        ):
            # the joiner intersected whole features in WGS84, enough for single-type ones
            from_joint = shapely.get_type_id(geometries[owners[component_rows]]) != 7
            parts[from_joint] = joint_gdf.geometry.to_numpy()[pair_rows[from_joint]]
        to_intersect = ~from_joint
        if to_intersect.any():
            needed = np.unique(component_rows[to_intersect])
            invalid = needed[~shapely.is_valid(components[needed])]
            components[invalid] = shapely.make_valid(components[invalid])
            parts[to_intersect] = shapely.intersection(
                components[component_rows[to_intersect]],
                regions.reindex(region_ids[pair_rows[to_intersect]]).to_numpy(),
            )

        row_dimensions = dimensions[component_rows]
        measures = np.zeros(len(rows))
        for dimension, measure_parts in enumerate((_point_counts, _geodesic_lengths, _equal_areas)):
            is_type = row_dimensions == dimension
            measures[is_type] = measure_parts(parts[is_type])

        feature_encodings, feature_columns = self._encode_features(features_gdf)
        rows_df = pl.DataFrame(
            {
                REGIONS_INDEX: pl.from_pandas(region_ids[pair_rows].to_series()),
                FEATURES_INDEX: pl.from_pandas(feature_ids[pair_rows].to_series()),
                _MEASURE: _measure_names(row_dimensions),
                _VALUE: measures,
            }
        ).lazy()
        tags = self._tags(features_gdf)
        tag_encodings = self._tag_encodings(features_gdf, feature_encodings, feature_columns)
        sums = (
            rows_df.join(tag_encodings, on=[FEATURES_INDEX, _MEASURE], how="left")
            .group_by(REGIONS_INDEX, _MEASURE)
            .agg((pl.col(col) * pl.col(_VALUE)).sum() for col in feature_columns)
        )

        regions_df = pl.from_pandas(regions_gdf[[]], include_index=True).lazy()
        if self.normalize:
            region_areas = _equal_areas(regions.to_numpy())
            regions_df = regions_df.with_columns(
                _count=region_areas / 1e6,  # counts per square kilometre
                _length=_geodesic_lengths(shapely.boundary(regions.to_numpy())),
                _area=region_areas,
            )
        for measure in MEASURES:
            regions_df = regions_df.join(
                sums.filter(pl.col(_MEASURE) == measure).select(
                    REGIONS_INDEX,
                    *(pl.col(col).alias(f"{col}_{measure}") for col in feature_columns),
                ),
                on=REGIONS_INDEX,
                how="left",
                maintain_order="left",
            )
        counted = [col for col in feature_columns if "count" in self._measures_of(col, (), tags)]
        if counted:
            # features counted once per region they intersect, whatever their geometry type
            joint_df = pl.from_pandas(joint_gdf[[]], include_index=True).lazy()
            regions_df = regions_df.join(
                joint_df.join(
                    tag_encodings.filter(pl.col(_MEASURE) == _FEATURES).drop(_MEASURE),
                    on=FEATURES_INDEX,
                    how="left",
                )
                .group_by(REGIONS_INDEX)
                .agg(pl.col(col).sum().alias(f"_features_{col}") for col in counted),
                on=REGIONS_INDEX,
                how="left",
                maintain_order="left",
            )

        if self.expected_output_features is None:
            found = self._found_measures(
                features.index[owners], dimensions, feature_encodings, feature_columns
            )
            output_columns = self._output_columns(feature_columns, found, tags)
        else:
            output_columns = self._output_columns(list(self.expected_output_features), None, tags)

        measured_columns = regions_df.collect_schema().names()
        values = []
        for feature, measure in output_columns:
            col = f"{feature}_{measure}"
            dtype = pl.Int64 if self._is_integer(measure) else pl.Float64
            sources = [col]
            if measure == "count" and feature in counted:
                # without subcategories, points of tags without measures are counted as points
                sources = [f"_features_{feature}"] + ([] if self.count_subcategories else [col])
            sources = [source for source in sources if source in measured_columns]
            if not sources:
                values.append(pl.lit(0, dtype).alias(col))
                continue
            value = pl.sum_horizontal(pl.col(source).fill_null(0) for source in sources)
            if self.normalize:
                region_measure = pl.col(f"_{measure}")
                value = pl.when(region_measure > 0).then(value / region_measure).otherwise(0)
            values.append(value.cast(dtype).alias(col))

        return (
            _collect_streaming(regions_df.select(REGIONS_INDEX, *values))
            .to_pandas()
            .set_index(REGIONS_INDEX)
        )

    def _is_integer(self, measure: Measure) -> bool:
        """Whether a measure is returned as integers (counts without normalization)."""
        return measure == "count" and not self.normalize

    def _measures_of(
        self,
        feature: str,
        default: tuple[Measure, ...],
        tags: Optional[dict[str, set[str]]] = None,
    ) -> tuple[Measure, ...]:
        """
        Get the measures set in `expected_output_measures` for a feature.

        Args:
            feature (str): Feature name without the measure suffix, e.g. `amenity_pub`.
            default (tuple[Measure, ...]): Measures of features without measures of their own.
            tags (dict[str, set[str]], optional): Values of each feature column, to find the column
                and value of a subcategory, or the names in a column. Defaults to the values of the
                `expected_output_features` filter.

        Returns:
            tuple[Measure, ...]: With `count_subcategories`, measures of the subcategory. Without,
            measures of all names in the column, and the default ones if some of its tags have no
            measures.
        """
        tags = self._filter_tags if tags is None else tags
        if self.count_subcategories:
            tag = _tag_of(feature, tags)
            if tag is not None:
                return self._subcategory_measures(*tag) or default
            key = feature.split("=", 1)[0]
            return (
                self._own_measures.get(feature)
                or ("=" in feature and self._own_measures.get(key))
                or self._default_measures
                or default
            )
        default = self._default_measures or default
        names = {feature, *self._nested_names.get(feature, ())}
        for value in tags.get(feature, ()):
            names.update((f"{feature}_{value}", f"{feature}_{value.split('=', 1)[0]}"))
        own = [self._own_measures[name] for name in names if name in self._own_measures]
        if not own:
            return default
        measures = set(chain.from_iterable(own))
        if feature not in self._own_measures:  # tags without measures get the default ones
            measures.update(default)
        return tuple(m for m in MEASURES if m in measures)

    def _subcategory_measures(self, column: str, value: str) -> Optional[tuple[Measure, ...]]:
        """
        Get the measures set for a value of a column, by exact names.

        Tries the name of the subcategory (`traffic_barrier=fence`), of its OSM key in a group
        (`traffic_barrier`) and of the column (`traffic`). Returns None if the subcategory falls
        back to the measures of its geometry types.
        """
        names = [f"{column}_{value}"]
        if "=" in value:
            names.append(f"{column}_{value.split('=', 1)[0]}")
        names.append(column)
        for name in names:
            if name in self._own_measures:
                return self._own_measures[name]
        return self._default_measures

    def _tags(self, features_gdf: gpd.GeoDataFrame) -> dict[str, set[str]]:
        """
        Get the values of each feature column, in features_gdf or the expected filter.

        Warns about names in `expected_output_measures` that match none of them.
        """
        tags = {col: values.copy() for col, values in self._filter_tags.items()}
        for col in features_gdf.columns:
            if col != GEOMETRY_COLUMN and features_gdf[col].dtype != bool:
                values = features_gdf[col].dropna().unique()
                tags.setdefault(col, set()).update(str(value) for value in values)
        unmatched = self._unmatched_names(tags)
        if unmatched:
            warnings.warn(
                "Measures of these names in expected_output_measures match no column and value "
                f"and are not used: {unmatched}. Subcategories are named `column_value`, with "
                "`group_key=value` for grouped filters.",
                UserWarning,
                stacklevel=3,
            )
        return tags

    def _unmatched_names(self, tags: dict[str, set[str]]) -> list[str]:
        """
        Get names with measures that cannot match a column and value.

        A name is reported if it is malformed (`=` before the column), or if its column is in the
        `expected_output_features` filter but its value or OSM key is not. Names missing only from
        features_gdf are not reported, as a definition may cover more groups, keys and values than
        are loaded in an area.
        """
        expected = (
            [] if self.expected_output_features is None else list(self.expected_output_features)
        )
        columns = set(tags) | (set() if self.count_subcategories else set(expected))
        matched = columns | set(expected) | {name.split("=", 1)[0] for name in expected}
        for col, values in tags.items():
            for value in values:
                matched.update((f"{col}_{value}", f"{col}_{value.split('=', 1)[0]}"))
        top_level_keys = {name: key for key, names in self._nested_names.items() for name in names}
        unmatched = []
        for name in self._own_measures:
            if name in matched:
                continue
            if "=" in name and "_" not in name.split("=", 1)[0]:
                unmatched.append(name)
                continue
            column = top_level_keys.get(name, name)
            columns_of_name = [
                col for col in columns if column == col or column.startswith(f"{col}_")
            ]
            if any(col in self._filter_tags for col in columns_of_name):
                unmatched.append(name)
        return sorted(unmatched)

    def _tag_encodings(
        self,
        features_gdf: gpd.GeoDataFrame,
        feature_encodings: pl.LazyFrame,
        feature_columns: list[str],
    ) -> pl.LazyFrame:
        """
        Get feature encodings for each measure, zeroed for measures that a feature's tag skips.

        Besides the measures, the `"features"` encodings select features counted once per region
        (`"count"` set in `expected_output_measures`). Without `count_subcategories`, a feature adds
        to a measure of its column only if its subcategory (e.g. `traffic_barrier=fence`) has that
        measure, so a column measures the same as the sum of its subcategories. Subcategories
        without measures add the measures of their geometry types: points to the counts, lines to
        the lengths and polygons to the areas.
        """
        measures = pl.LazyFrame({_MEASURE: [*MEASURES, _FEATURES]})
        if self.count_subcategories or not (self._own_measures or self._default_measures):
            return feature_encodings.join(measures, how="cross")
        frames = []
        for measure in (*MEASURES, _FEATURES):
            allowed = pd.DataFrame(index=features_gdf.index)
            for col in feature_columns:
                tag_allows = {
                    value: _tag_allows(self._subcategory_measures(col, str(value)), measure)
                    for value in features_gdf[col].dropna().unique()
                }
                allowed[col] = [tag_allows.get(value, True) for value in features_gdf[col]]
            frames.append(
                pl.from_pandas(allowed, include_index=True).with_columns(
                    pl.lit(measure).alias(_MEASURE)
                )
            )
        tag_allows_df = pl.concat(frames).lazy()
        return feature_encodings.join(tag_allows_df, on=FEATURES_INDEX, suffix="_allowed").select(
            FEATURES_INDEX,
            _MEASURE,
            *(pl.col(col) * pl.col(f"{col}_allowed").cast(pl.Int64) for col in feature_columns),
        )

    def _parse_measures(
        self, measures: dict[str, Any], prefix: str, depth: int, top_level_key: str = ""
    ) -> tuple[Measure, ...]:
        """
        Flatten nested measures to feature names, like the expected output features of filters.

        Names are joined like `CountEmbedder` columns: `group_key=value` for grouped filters and
        `key_value` for OSM tags filters.

        Returns:
            tuple[Measure, ...]: Measures of all names in this level.
        """
        found: set[str] = set()
        for name, value in measures.items():
            if name == ALL_MEASURES_KEY and depth == 0:
                self._default_measures = _parse_measure_spec(value, name)
                continue
            if name == ALL_MEASURES_KEY:
                feature = prefix
            else:
                feature = f"{prefix}{'=' if depth == 2 else '_' if depth else ''}{name}"
            if isinstance(value, dict) and name != ALL_MEASURES_KEY and depth < 2:
                parsed = self._parse_measures(value, feature, depth + 1, top_level_key or feature)
            else:
                parsed = _parse_measure_spec(value, feature)
                self._own_measures[feature] = parsed
            self.expected_output_measures[feature] = tuple(
                m
                for m in MEASURES
                if m in parsed or m in self.expected_output_measures.get(feature, ())
            )
            self._nested_names.setdefault(top_level_key or feature, set()).add(feature)
            found.update(self.expected_output_measures[feature])
        return tuple(m for m in MEASURES if m in found)

    def _output_columns(
        self,
        features: list[str],
        found: Optional[dict[str, tuple[Measure, ...]]],
        tags: dict[str, set[str]],
    ) -> list[tuple[str, Measure]]:
        """
        List output features and measures, in the order of output columns.

        Features without a key in `expected_output_measures` get the measures found for them, or
        all measures if `found` is None (expected output features).
        """
        output_columns: list[tuple[str, Measure]] = []
        for feature in features:
            default = MEASURES if found is None else found.get(feature, ())
            allowed = self._measures_of(feature, default, tags)
            output_columns.extend((feature, measure) for measure in MEASURES if measure in allowed)
        return output_columns

    def _found_measures(
        self,
        component_ids: pd.Index,
        dimensions: np.ndarray,
        feature_encodings: pl.LazyFrame,
        feature_columns: list[str],
    ) -> dict[str, tuple[Measure, ...]]:
        """Get the measures of geometry types found in features_gdf for each feature column."""
        feature_measures = pl.DataFrame(
            {
                FEATURES_INDEX: pl.from_pandas(component_ids.to_series()),
                _MEASURE: _measure_names(dimensions),
            }
        ).lazy()
        found = _collect_streaming(
            feature_encodings.join(feature_measures, on=FEATURES_INDEX)
            .group_by(_MEASURE)
            .agg(pl.col(col).max() for col in feature_columns)
        )
        found_by_measure = {row.pop(_MEASURE): row for row in found.iter_rows(named=True)}
        return {
            col: tuple(m for m in MEASURES if found_by_measure.get(m, {}).get(col))
            for col in feature_columns
        }


def _tag_of(feature: str, tags: dict[str, set[str]]) -> Optional[tuple[str, str]]:
    """Get the column and value that a subcategory name is made of, from known values."""
    matches = [
        (col, feature[len(col) + 1 :])
        for col, values in tags.items()
        if feature.startswith(f"{col}_") and feature[len(col) + 1 :] in values
    ]
    return max(matches, key=lambda match: len(match[0])) if matches else None


def _filter_tags(
    osm_filter: Optional[Union[list[str], OsmTagsFilter, GroupedOsmTagsFilter]],
) -> dict[str, set[str]]:
    """Get the values of each column in a filter, as `key=value` for grouped filters."""
    if is_expected_type(osm_filter, OsmTagsFilter):
        tags_filter = cast("OsmTagsFilter", osm_filter)
        return {key: set(_filter_values(values)) for key, values in tags_filter.items()}
    if is_expected_type(osm_filter, GroupedOsmTagsFilter):
        grouped_filter = cast("GroupedOsmTagsFilter", osm_filter)
        return {
            group: {
                f"{key}={value}" for key, values in tags.items() for value in _filter_values(values)
            }
            for group, tags in grouped_filter.items()
        }
    return {}


def _filter_values(values: Union[bool, str, list[str]]) -> list[str]:
    """Get the values of an OSM key in a filter (none for a boolean)."""
    return [] if isinstance(values, bool) else [values] if isinstance(values, str) else values


def _tag_allows(explicit: Optional[tuple[Measure, ...]], measure: str) -> bool:
    """
    Whether a subcategory adds to a measure (or to the features counted once, `"features"`).

    Subcategories without measures (None) add the measures of their geometry types.
    """
    if measure == _FEATURES:
        return explicit is not None and "count" in explicit
    if explicit is None:
        return True
    # points of subcategories counted once per region are not counted again
    return measure != "count" and measure in explicit


def _to_wgs84(gdf: gpd.GeoDataFrame) -> gpd.GeoSeries:
    """Get geometries in WGS84, assuming WGS84 if the CRS is not set."""
    return gdf.geometry if gdf.crs is None else gdf.geometry.to_crs(WGS84_CRS)


def _components(geometries: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Split geometries into components of a single geometry dimension.

    A geometry collection gives a multi-part component for each dimension of its parts, so its
    points are counted, its lines measured by length and its polygons by area. Other geometries
    are a component of their own.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: Positions of the geometries the components
        come from, dimensions of the components (-1 for missing geometries) and components.
    """
    is_collection = shapely.get_type_id(geometries) == 7
    single = np.flatnonzero(~is_collection)
    owners = [single]
    dimensions = [shapely.get_dimensions(geometries[single])]
    components = [geometries[single]]

    parts, part_owners = _flat_parts(geometries[is_collection])
    part_owners = np.flatnonzero(is_collection)[part_owners]
    part_dimensions = shapely.get_dimensions(parts)
    multi_part = (shapely.multipoints, shapely.multilinestrings, shapely.multipolygons)
    for dimension, make_multi_part in enumerate(multi_part):
        is_dimension = part_dimensions == dimension
        dimension_owners, indices = np.unique(part_owners[is_dimension], return_inverse=True)
        owners.append(dimension_owners)
        dimensions.append(np.full(len(dimension_owners), dimension))
        components.append(make_multi_part(parts[is_dimension], indices=indices))

    return np.concatenate(owners), np.concatenate(dimensions), np.concatenate(components)


def _flat_parts(geometries: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Get single-part geometries and their owner positions, also from nested collections."""
    parts, part_owners = shapely.get_parts(geometries, return_index=True)
    while np.isin(shapely.get_type_id(parts), _MULTI_PART_TYPE_IDS).any():
        parts, subpart_owners = shapely.get_parts(parts, return_index=True)
        part_owners = part_owners[subpart_owners]
    return parts, part_owners


def _typed_parts(
    geometries: np.ndarray, type_ids: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Get non-empty single-part geometries of given types and their owner positions."""
    parts, part_owners = _flat_parts(geometries)
    is_type = np.isin(shapely.get_type_id(parts), type_ids) & ~shapely.is_empty(parts)
    return parts[is_type], part_owners[is_type]


def _point_counts(geometries: np.ndarray) -> np.ndarray:
    """Count points in geometries, ignoring other geometry types."""
    _, owners = _typed_parts(geometries, (0,))  # Point
    return np.bincount(owners, minlength=len(geometries))


def _parse_measure_spec(value: Any, feature: str) -> tuple[Measure, ...]:
    """Parse one measure or a list of measures, raising on unknown names."""
    measures = [value] if isinstance(value, str) else value
    if not isinstance(measures, list) or not measures or set(measures) - set(MEASURES):
        raise ValueError(
            f"Wrong measures {value!r} of {feature!r}, expected one or a list of {MEASURES}."
        )
    return tuple(m for m in MEASURES if m in measures)


def _measure_names(dimensions: np.ndarray) -> list[Optional[str]]:
    """Get measure names for geometry dimensions (None for missing geometries)."""
    return [MEASURES[dimension] if dimension >= 0 else None for dimension in dimensions]


def _geodesic_lengths(geometries: np.ndarray) -> np.ndarray:
    """
    Sum geodesic lengths of linear parts of WGS84 geometries, in metres.

    Segments are measured on the WGS84 ellipsoid in one vectorized call, without projecting.
    """
    densified = shapely.segmentize(geometries, _MAX_SEGMENT_DEGREES)
    lines, line_owners = _typed_parts(densified, (1, 2))  # LineString, LinearRing
    coords, coord_owners = shapely.get_coordinates(lines, return_index=True)
    is_segment = coord_owners[1:] == coord_owners[:-1]
    starts, ends = coords[:-1][is_segment], coords[1:][is_segment]
    _, _, distances = _GEOD.inv(starts[:, 0], starts[:, 1], ends[:, 0], ends[:, 1])
    segment_owners = line_owners[coord_owners[:-1][is_segment]]
    return np.bincount(segment_owners, weights=distances, minlength=len(geometries))


def _equal_areas(geometries: np.ndarray) -> np.ndarray:
    """Sum areas of polygonal parts of WGS84 geometries in square metres, in an equal-area CRS."""
    densified = shapely.segmentize(geometries, _MAX_SEGMENT_DEGREES)
    polygons, polygon_owners = _typed_parts(densified, (3,))  # Polygon
    areas = gpd.GeoSeries(polygons, crs=WGS84_CRS).to_crs(_EQUAL_AREA_CRS).area.to_numpy()
    return np.bincount(polygon_owners, weights=areas, minlength=len(geometries))
