"""
Contextual Measure Embedder.

This module contains contextual measure embedder implementation, adding the neighbourhood context of
the contextual count embedder to the measure embedder.
"""

from typing import Literal, Optional, Union

from srai.embedders.contextual_embedder_mixin import ContextualEmbedderMixin
from srai.embedders.measure_embedder import GroupedOsmTagsMeasures, MeasureEmbedder
from srai.loaders.osm_loaders.filters import GroupedOsmTagsFilter, OsmTagsFilter
from srai.neighbourhoods import Neighbourhood
from srai.neighbourhoods._base import IndexType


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
