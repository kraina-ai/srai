"""
Measure Embedder.

This module contains measure embedder implementation and its contextual version.
"""

from typing import Any, Literal, Optional, Union

import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl
import pyproj
import shapely

from srai.constants import FEATURES_INDEX, GEOMETRY_COLUMN, REGIONS_INDEX, WGS84_CRS
from srai.embedders.contextual_count_embedder import ContextualEmbedderMixin
from srai.embedders.count_embedder import CountEmbedder, _collect_streaming
from srai.loaders.osm_loaders.filters import GroupedOsmTagsFilter, OsmTagsFilter
from srai.neighbourhoods import Neighbourhood
from srai.neighbourhoods._base import IndexType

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
                given flat. A subcategory without a name of its own gets the `"*"` measures of the
                closest level above it. Features without measures get the default ones: those of
                the geometry types found in features_gdf, or all three for expected output
                features, or the `"*"` measures at the top of the dict if given. Without
                `count_subcategories`, a column gets the measures of all names nested in it (and
                the default ones if its tags without measures fall back to them), and each feature
                adds only to the measures of its subcategory, so the column equals the sum of its
                subcategories. Defaults to None.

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
        self._parse_measures(expected_output_measures or {}, prefix="", depth=0)
        self._open_columns = {
            col
            for col in (expected_output_measures or {})
            if col != ALL_MEASURES_KEY and col not in self._own_measures
        }
        """Columns with nested measures but no `"*"`, whose unlisted tags get the default ones."""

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
                If it has a geometry column (`IntersectionJoiner` with `return_geom=True`), its
                geometries are measured as the parts of features inside regions. Otherwise
                features are intersected with regions here, after repairing invalid geometries.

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
            output_columns = self._output_columns(list(self.expected_output_features), None)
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
        invalid = ~shapely.is_valid(components)
        components[invalid] = shapely.make_valid(components[invalid])
        rows = pd.DataFrame(
            {"pair": np.arange(len(joint_gdf)), "owner": features.index.get_indexer(feature_ids)}
        ).merge(pd.DataFrame({"owner": owners, "component": np.arange(len(owners))}), on="owner")
        pair_rows, component_rows = rows["pair"].to_numpy(), rows["component"].to_numpy()

        parts = np.empty(len(rows), dtype=object)
        from_joint = np.zeros(len(rows), dtype=bool)
        if GEOMETRY_COLUMN in joint_gdf.columns:
            # the joiner intersected whole features, which is enough for single-type ones
            from_joint = shapely.get_type_id(geometries[owners[component_rows]]) != 7
            parts[from_joint] = _to_wgs84(joint_gdf).to_numpy()[pair_rows[from_joint]]
        to_intersect = ~from_joint
        if to_intersect.any():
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
                "_measure": _measure_names(row_dimensions),
                "_value": measures,
            }
        ).lazy()
        tag_encodings = self._tag_encodings(features_gdf, feature_encodings, feature_columns)
        sums = (
            rows_df.join(tag_encodings, on=[FEATURES_INDEX, "_measure"], how="left")
            .group_by(REGIONS_INDEX, "_measure")
            .agg((pl.col(col) * pl.col("_value")).sum() for col in feature_columns)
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
                sums.filter(pl.col("_measure") == measure).select(
                    REGIONS_INDEX,
                    *(pl.col(col).alias(f"{col}_{measure}") for col in feature_columns),
                ),
                on=REGIONS_INDEX,
                how="left",
                maintain_order="left",
            )
        counted = [col for col in feature_columns if "count" in self._measures_of(col, ())]
        if counted:
            # features counted once per region they intersect, whatever their geometry type
            joint_df = pl.from_pandas(joint_gdf[[]], include_index=True).lazy()
            regions_df = regions_df.join(
                joint_df.join(
                    tag_encodings.filter(pl.col("_measure") == "count").drop("_measure"),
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
            output_columns = self._output_columns(feature_columns, found)
        else:
            output_columns = self._output_columns(list(self.expected_output_features), None)

        measured_columns = regions_df.collect_schema().names()
        values = []
        for feature, measure in output_columns:
            col = f"{feature}_{measure}"
            dtype = pl.Int64 if self._is_integer(measure) else pl.Float64
            source = col
            if measure == "count" and feature in counted:
                source = f"_features_{feature}"
            if source not in measured_columns:
                values.append(pl.lit(0, dtype).alias(col))
                continue
            value = pl.col(source).fill_null(0)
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

    def _measures_of(self, feature: str, default: tuple[Measure, ...]) -> tuple[Measure, ...]:
        """
        Get the measures set in `expected_output_measures` for a feature.

        Args:
            feature (str): Feature name without the measure suffix, e.g. `amenity_pub`.
            default (tuple[Measure, ...]): Measures returned if the feature has no key.

        Returns:
            tuple[Measure, ...]: Measures of the feature key or, with `count_subcategories`,
            of the longest feature column name the feature starts with.
        """
        if self.count_subcategories:
            return self._tag_measures(feature, default)
        default = self._default_measures or default
        measures = self.expected_output_measures.get(feature)
        if measures is None:
            return default
        if feature in self._open_columns:
            return tuple(m for m in MEASURES if m in measures or m in default)
        return measures

    def _tag_measures(self, feature: str, default: tuple[Measure, ...]) -> tuple[Measure, ...]:
        """Get the measures of a subcategory, or of the closest level above it with own ones."""
        if feature in self.expected_output_measures:
            return self.expected_output_measures[feature]
        levels = [col for col in self._own_measures if feature.startswith((f"{col}_", f"{col}="))]
        if levels:
            return self._own_measures[max(levels, key=len)]
        return self._default_measures or default

    def _tag_encodings(
        self,
        features_gdf: gpd.GeoDataFrame,
        feature_encodings: pl.LazyFrame,
        feature_columns: list[str],
    ) -> pl.LazyFrame:
        """
        Get feature encodings for each measure, zeroed for measures that a feature's tag skips.

        Without `count_subcategories`, a feature adds to a measure of its column only if its
        subcategory (e.g. `traffic_barrier=fence`) has that measure, so a column measures the
        same as the sum of its subcategories.
        """
        measures = pl.LazyFrame({"_measure": list(MEASURES)})
        if self.count_subcategories or not self._own_measures:
            return feature_encodings.join(measures, how="cross")
        frames = []
        for measure in MEASURES:
            allowed = pd.DataFrame(index=features_gdf.index)
            for col in feature_columns:
                tag_allows = {
                    value: measure in self._tag_measures(f"{col}_{value}", MEASURES)
                    for value in features_gdf[col].dropna().unique()
                }
                allowed[col] = [tag_allows.get(value, True) for value in features_gdf[col]]
            frames.append(
                pl.from_pandas(allowed, include_index=True).with_columns(_measure=pl.lit(measure))
            )
        tag_allows_df = pl.concat(frames).lazy()
        return feature_encodings.join(tag_allows_df, on=FEATURES_INDEX, suffix="_allowed").select(
            FEATURES_INDEX,
            "_measure",
            *(pl.col(col) * pl.col(f"{col}_allowed").cast(pl.Int64) for col in feature_columns),
        )

    def _parse_measures(
        self, measures: dict[str, Any], prefix: str, depth: int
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
                parsed = self._parse_measures(value, feature, depth + 1)
            else:
                parsed = _parse_measure_spec(value, feature)
                self._own_measures[feature] = parsed
            self.expected_output_measures[feature] = tuple(
                m
                for m in MEASURES
                if m in parsed or m in self.expected_output_measures.get(feature, ())
            )
            found.update(self.expected_output_measures[feature])
        return tuple(m for m in MEASURES if m in found)

    def _output_columns(
        self, features: list[str], found: Optional[dict[str, tuple[Measure, ...]]]
    ) -> list[tuple[str, Measure]]:
        """
        List output features and measures, in the order of output columns.

        Features without a key in `expected_output_measures` get the measures found for them, or
        all measures if `found` is None (expected output features).
        """
        output_columns: list[tuple[str, Measure]] = []
        for feature in features:
            default = MEASURES if found is None else found.get(feature, ())
            allowed = self._measures_of(feature, default)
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
                "_measure": _measure_names(dimensions),
            }
        ).lazy()
        found = _collect_streaming(
            feature_encodings.join(feature_measures, on=FEATURES_INDEX)
            .group_by("_measure")
            .agg(pl.col(col).max() for col in feature_columns)
        )
        found_by_measure = {row.pop("_measure"): row for row in found.iter_rows(named=True)}
        return {
            col: tuple(m for m in MEASURES if found_by_measure.get(m, {}).get(col))
            for col in feature_columns
        }


class ContextualMeasureEmbedder(ContextualEmbedderMixin, MeasureEmbedder):
    """MeasureEmbedder with measures aggregated over the neighbours of each region."""

    def __init__(
        self,
        neighbourhood: Neighbourhood[IndexType],
        neighbourhood_distance: int,
        concatenate_vectors: bool = False,
        expected_output_features: Optional[
            Union[list[str], OsmTagsFilter, GroupedOsmTagsFilter]
        ] = None,
        count_subcategories: bool = False,
        normalize: bool = False,
        expected_output_measures: Optional[GroupedOsmTagsMeasures] = None,
        aggregation_function: Literal["average", "median", "sum", "min", "max"] = "average",
        num_of_multiprocessing_workers: int = -1,
        multiprocessing_activation_threshold: Optional[int] = None,
    ) -> None:
        """
        Init ContextualMeasureEmbedder.

        Args:
            neighbourhood (Neighbourhood[T]): Neighbourhood object used to get neighbours for
                the contextualization.
            neighbourhood_distance (int): How many neighbours levels should be included in
                the embedding.
            concatenate_vectors (bool, optional): Whether to sum all neighbours into a single vector
                with the same width as `MeasureEmbedder`, or to concatenate them to the wide format
                and keep all neighbour levels separate. Defaults to False.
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
                Defaults to False.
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
                given flat. A subcategory without a name of its own gets the `"*"` measures of the
                closest level above it. Features without measures get the default ones: those of
                the geometry types found in features_gdf, or all three for expected output
                features, or the `"*"` measures at the top of the dict if given. Without
                `count_subcategories`, a column gets the measures of all names nested in it (and
                the default ones if its tags without measures fall back to them), and each feature
                adds only to the measures of its subcategory, so the column equals the sum of its
                subcategories. Defaults to None.
            aggregation_function (Literal["average", "median", "sum", "min", "max"], optional):
                Function used to aggregate data from the neighbours. Defaults to average.
            num_of_multiprocessing_workers (int, optional): Number of workers used for
                multiprocessing. Defaults to -1 which results in a total number of available
                cpu threads. `0` and `1` values disable multiprocessing.
                Similar to `n_jobs` parameter from `scikit-learn` library.
            multiprocessing_activation_threshold (int, optional): Number of seeds required to start
                processing on multiple processes. Activating multiprocessing for a small
                amount of points might not be feasible. Defaults to 100.

        Raises:
            ValueError: If `neighbourhood_distance` is negative.
            ValueError: If `expected_output_measures` holds names other than "count", "length"
                and "area".
        """
        super().__init__(
            expected_output_features, count_subcategories, normalize, expected_output_measures
        )
        self._init_context(
            neighbourhood,
            neighbourhood_distance,
            concatenate_vectors,
            aggregation_function,
            num_of_multiprocessing_workers,
            multiprocessing_activation_threshold,
        )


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
    """Get single-part geometries and their owner positions, also from collections."""
    parts, part_owners = shapely.get_parts(geometries, return_index=True)
    parts, subpart_owners = shapely.get_parts(parts, return_index=True)
    return parts, part_owners[subpart_owners]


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
