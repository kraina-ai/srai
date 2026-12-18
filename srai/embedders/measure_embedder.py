"""
Measure Embedder.

This module contains measure embedder implementation and its contextual version.
"""

from typing import Literal, Optional, Union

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

MEASURES = ("count", "length", "area")
"""Output column suffixes for point, line and polygon features, in this order."""

_GEOD = pyproj.Geod(ellps="WGS84")
_EQUAL_AREA_CRS = "EPSG:6933"  # WGS 84 / NSIDC EASE-Grid 2.0 Global, cylindrical equal-area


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
    ) -> None:
        """
        Init MeasureEmbedder.

        Args:
            expected_output_features
                (Union[List[str], OsmTagsFilter, GroupedOsmTagsFilter], optional):
                The features that are expected to be found in the resulting embedding, named like
                in the `CountEmbedder` (without the measure suffix). If not None, the output has
                `_count`, `_length` and `_area` columns for every expected feature, missing ones
                filled with 0, and no other columns. Defaults to None.
            count_subcategories (bool, optional): Whether to measure all subcategories individually
                or measure features only on the highest level based on features column name.
                Defaults to True.
            normalize (bool, optional): Whether to divide lengths by the length of the region
                boundary and areas by the region area. Counts are never normalized.
                Defaults to False.
        """
        super().__init__(expected_output_features, count_subcategories)
        self.normalize = normalize

    def transform(
        self,
        regions_gdf: gpd.GeoDataFrame,
        features_gdf: gpd.GeoDataFrame,
        joint_gdf: gpd.GeoDataFrame,
    ) -> pd.DataFrame:
        """
        Embed a given GeoDataFrame.

        Creates region embeddings by measuring the intersections of features with regions.
        Expects features_gdf to be in wide format with each column being a separate type of
        feature (e.g. amenity, leisure) and rows to hold values of these features for each object,
        like the `CountEmbedder`. Feature names are made like in the `CountEmbedder`
        (e.g. amenity_pub or amenity) and get a suffix of the measure, chosen by the geometry
        type of a feature: `_count` for points (number of points inside the region), `_length`
        for lines (geodesic length on the WGS84 ellipsoid, in metres) and `_area` for polygons
        (area in an equal-area projection, in square metres). A column holding features of
        several geometry types (e.g. points and polygons of amenities) gives a column for each
        of them. Without `expected_output_features` only the measures of geometry types present
        in features_gdf are returned. Geometries are measured in WGS84, after reprojecting them
        if needed.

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
            return pd.DataFrame(0, index=regions_gdf.index, columns=list(self._expected_columns()))

        regions = _to_wgs84(regions_gdf)
        region_ids = joint_gdf.index.get_level_values(0)
        feature_ids = joint_gdf.index.get_level_values(1)
        # the measure follows the type of the whole feature, not of its part inside a region
        dimensions = shapely.get_dimensions(features_gdf.geometry.reindex(feature_ids).to_numpy())
        if GEOMETRY_COLUMN in joint_gdf.columns:
            parts = _to_wgs84(joint_gdf).to_numpy()
        else:
            parts = _intersections(regions, _to_wgs84(features_gdf), region_ids, feature_ids)

        measures = np.zeros(len(parts))
        measured = {
            "count": shapely.get_num_geometries,
            "length": _geodesic_lengths,
            "area": _equal_areas,
        }
        for dimension, measure in enumerate(MEASURES):
            is_type = dimensions == dimension
            measures[is_type] = measured[measure](parts[is_type])

        feature_encodings, feature_columns = self._encode_features(features_gdf)
        joint_df = pl.DataFrame(
            {
                REGIONS_INDEX: pl.from_pandas(region_ids.to_series()),
                FEATURES_INDEX: pl.from_pandas(feature_ids.to_series()),
                "_measure": _measure_names(dimensions),
                "_value": measures,
            }
        ).lazy()
        sums = (
            joint_df.join(feature_encodings, on=FEATURES_INDEX, how="left")
            .group_by(REGIONS_INDEX, "_measure")
            .agg((pl.col(col) * pl.col("_value")).sum() for col in feature_columns)
        )

        regions_df = pl.from_pandas(regions_gdf[[]], include_index=True).lazy()
        if self.normalize:
            regions_df = regions_df.with_columns(
                _length=_geodesic_lengths(shapely.boundary(regions.to_numpy())),
                _area=_equal_areas(regions.to_numpy()),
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

        if self.expected_output_features is None:
            output_columns = self._present_columns(
                features_gdf.geometry, feature_encodings, feature_columns
            )
        else:
            output_columns = self._expected_columns()

        measured_columns = regions_df.collect_schema().names()
        values = []
        for col, measure in output_columns.items():
            dtype = pl.Int64 if measure == "count" else pl.Float64
            if col not in measured_columns:
                values.append(pl.lit(0, dtype).alias(col))
                continue
            value = pl.col(col).fill_null(0)
            if self.normalize and measure != "count":
                value = value / pl.col(f"_{measure}")
            values.append(value.cast(dtype))

        return (
            _collect_streaming(regions_df.select(REGIONS_INDEX, *values))
            .to_pandas()
            .set_index(REGIONS_INDEX)
        )

    def _expected_columns(self) -> dict[str, str]:
        """Map output columns to their measures: all measures of every expected feature."""
        assert self.expected_output_features is not None
        return {
            f"{feature}_{measure}": measure
            for feature in self.expected_output_features
            for measure in MEASURES
        }

    def _present_columns(
        self, features: gpd.GeoSeries, feature_encodings: pl.LazyFrame, feature_columns: list[str]
    ) -> dict[str, str]:
        """Map output columns to their measures: measures of geometry types found per column."""
        feature_measures = pl.DataFrame(
            {
                FEATURES_INDEX: pl.from_pandas(features.index.to_series()),
                "_measure": _measure_names(shapely.get_dimensions(features.to_numpy())),
            }
        ).lazy()
        found = _collect_streaming(
            feature_encodings.join(feature_measures, on=FEATURES_INDEX)
            .group_by("_measure")
            .agg(pl.col(col).max() for col in feature_columns)
        )
        found_by_measure = {row.pop("_measure"): row for row in found.iter_rows(named=True)}
        return {
            f"{col}_{measure}": measure
            for col in feature_columns
            for measure in MEASURES
            if found_by_measure.get(measure, {}).get(col)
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
                `_count`, `_length` and `_area` columns for every expected feature, missing ones
                filled with 0, and no other columns. Defaults to None.
            count_subcategories (bool, optional): Whether to measure all subcategories individually
                or measure features only on the highest level based on features column name.
                Defaults to False.
            normalize (bool, optional): Whether to divide lengths by the length of the region
                boundary and areas by the region area. Counts are never normalized.
                Defaults to False.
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
        """
        super().__init__(expected_output_features, count_subcategories, normalize)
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


def _intersections(
    regions: gpd.GeoSeries,
    features: gpd.GeoSeries,
    region_ids: pd.Index,
    feature_ids: pd.Index,
) -> np.ndarray:
    """Intersect features with regions for every region-feature pair, repairing invalid features."""
    valid_features = np.array(features)  # a copy, input geometries stay untouched
    invalid = ~shapely.is_valid(valid_features)
    valid_features[invalid] = shapely.make_valid(valid_features[invalid])
    feature_geometries = pd.Series(valid_features, features.index).reindex(feature_ids)
    return shapely.intersection(
        feature_geometries.to_numpy(), regions.reindex(region_ids).to_numpy()
    )


def _measure_names(dimensions: np.ndarray) -> list[Optional[str]]:
    """Get measure names for geometry dimensions (None for missing geometries)."""
    return [MEASURES[dimension] if dimension >= 0 else None for dimension in dimensions]


def _geodesic_lengths(geometries: np.ndarray) -> np.ndarray:
    """
    Sum geodesic lengths of linear parts of WGS84 geometries, in metres.

    Segments are measured on the WGS84 ellipsoid in one vectorized call, without projecting.
    """
    parts, part_owners = shapely.get_parts(geometries, return_index=True)
    # a second level for collections holding multi-part geometries
    parts, subpart_owners = shapely.get_parts(parts, return_index=True)
    part_owners = part_owners[subpart_owners]
    is_linear = np.isin(shapely.get_type_id(parts), (1, 2))  # LineString, LinearRing
    coords, coord_owners = shapely.get_coordinates(parts[is_linear], return_index=True)
    is_segment = coord_owners[1:] == coord_owners[:-1]
    starts, ends = coords[:-1][is_segment], coords[1:][is_segment]
    _, _, distances = _GEOD.inv(starts[:, 0], starts[:, 1], ends[:, 0], ends[:, 1])
    segment_owners = part_owners[is_linear][coord_owners[:-1][is_segment]]
    return np.bincount(segment_owners, weights=distances, minlength=len(geometries))


def _equal_areas(geometries: np.ndarray) -> np.ndarray:
    """Get areas of WGS84 geometries in square metres, using an equal-area projection."""
    return gpd.GeoSeries(geometries, crs=WGS84_CRS).to_crs(_EQUAL_AREA_CRS).area.to_numpy()
