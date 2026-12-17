"""
NeighbourDataset.

This dataset is used to train a model to predict whether regions are neighbours or not.
As defined in Hex2Vec paper[1].

References:
    [1] https://dl.acm.org/doi/10.1145/3486635.3491076
"""

from typing import TYPE_CHECKING, Any, Generic, NamedTuple, Optional, TypeVar

import numpy as np
import pandas as pd
from tqdm import tqdm

from srai._optional import import_optional_dependencies
from srai.constants import FORCE_TERMINAL
from srai.neighbourhoods import Neighbourhood

if TYPE_CHECKING:  # pragma: no cover
    import torch

try:  # pragma: no cover
    from torch.utils.data import Dataset

except ImportError:
    from srai.embedders._pytorch_stubs import Dataset


T = TypeVar("T")


class NeighbourDatasetItem(NamedTuple):
    """
    Neighbour dataset item.

    Attributes:
        X_anchor (torch.Tensor): Anchor regions.
        X_positive (torch.Tensor): Positive regions.
            Data for the regions that are neighbours of regions in X_anchor.
        X_negative (torch.Tensor): Negative regions.
            Data for the regions that are NOT neighbours of the regions in X_anchor.
    """

    X_anchor: "torch.Tensor"
    X_positive: "torch.Tensor"
    X_negative: "torch.Tensor"


class NeighbourDataset(Dataset[NeighbourDatasetItem], Generic[T]):  # type: ignore
    """
    Dataset for training a model to predict neighbours.

    It works by returning triplets of regions: anchor, positive and negative. A model can be trained
    to predict that the anchor region is a neighbour of the positive region, and that it is not a
    neighbour of the negative region.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        neighbourhood: Neighbourhood[T],
        negative_sample_k_distance: int = 2,
        negative_groups: Optional[np.ndarray] = None,
        fixed_negatives_seed: Optional[int] = None,
    ):
        """
        Initialize NeighbourDataset.

        Args:
            data (pd.DataFrame): Data to use for training. Raw counts of features in regions.
            neighbourhood (Neighbourhood[T]): Neighbourhood to use for training.
                It has to be initialized with the same data as the data argument.
            negative_sample_k_distance (int): How many neighbours away to sample negative regions.
                For example, if k=2, then the negative regions will be sampled from regions that are
                at least 3 hops away from the anchor region. Has to be >= 2.
            negative_groups (Optional[np.ndarray]): Group label of every row of data. Negatives
                of an anchor are sampled only from rows of its group; positive pairs use all rows.
                Defaults to None (one group).
            fixed_negatives_seed (Optional[int]): Draw every pair's negative once, with this seed,
                instead of anew at each access: a validation set then gives the same loss for the
                same model. Defaults to None (a new negative at each access).

        Raises:
            ValueError: If negative_sample_k_distance < 2.
        """
        import_optional_dependencies(dependency_group="torch", modules=["torch"])
        import torch

        self._data = torch.Tensor(data.to_numpy())
        self._assert_negative_sample_k_distance_correct(negative_sample_k_distance)
        self._negative_sample_k_distance = negative_sample_k_distance
        self._groups = (
            np.zeros(len(data), dtype=int)
            if negative_groups is None
            else np.asarray(negative_groups)
        )
        self._group_rows = {
            group: np.flatnonzero(self._groups == group) for group in set(self._groups)
        }

        self._anchor_df_locs_lookup: np.ndarray
        self._positive_df_locs_lookup: np.ndarray
        self._excluded_from_negatives: dict[int, set[int]] = {}

        self._region_index_to_df_loc: dict[T, int] = {
            region_index: i for i, region_index in enumerate(data.index)
        }
        self._df_loc_to_region_index: dict[int, T] = {
            i: region_index for region_index, i in self._region_index_to_df_loc.items()
        }

        self._build_lookup_tables(data, neighbourhood)
        self._fixed_negatives: Optional[np.ndarray] = None
        if fixed_negatives_seed is not None:
            rng = np.random.default_rng(fixed_negatives_seed)
            self._fixed_negatives = np.array(
                [self._get_random_negative_df_loc(a, rng) for a in self._anchor_df_locs_lookup],
                dtype=int,
            )

    def _build_lookup_tables(self, data: pd.DataFrame, neighbourhood: Neighbourhood[T]) -> None:
        anchor_df_locs_lookup: list[int] = []
        positive_df_locs_lookup: list[int] = []

        for region_df_loc, region_index in tqdm(
            enumerate(data.index), total=len(data), disable=FORCE_TERMINAL
        ):
            # neighbours missing from data (e.g. dropped empty regions) are skipped
            region_direct_neighbours = neighbourhood.get_neighbours(
                region_index, include_center=False
            )
            neighbours_df_locs: set[int] = {
                self._region_index_to_df_loc[neighbour_index]
                for neighbour_index in region_direct_neighbours
                if neighbour_index in self._region_index_to_df_loc
            }
            anchor_df_locs_lookup.extend([region_df_loc] * len(neighbours_df_locs))
            positive_df_locs_lookup.extend(neighbours_df_locs)

            # the anchor itself is never a valid negative
            indices_excluded_from_negatives = neighbourhood.get_neighbours_up_to_distance(
                region_index, self._negative_sample_k_distance, include_center=True
            )
            excluded = {
                self._region_index_to_df_loc[excluded_index]
                for excluded_index in indices_excluded_from_negatives
                if excluded_index in self._region_index_to_df_loc
            }
            # a region without positive pairs is never an anchor, so it needs no negatives
            group = self._groups[region_df_loc]
            excluded_in_group = sum(self._groups[loc] == group for loc in excluded)
            if neighbours_df_locs and excluded_in_group >= len(self._group_rows[group]):
                raise ValueError(
                    f"Region {region_index} has no negative candidates: all regions of its group"
                    f" are within {self._negative_sample_k_distance} hops. Use more regions."
                )
            self._excluded_from_negatives[region_df_loc] = excluded

        self._anchor_df_locs_lookup = np.array(anchor_df_locs_lookup)
        self._positive_df_locs_lookup = np.array(positive_df_locs_lookup)

    def __len__(self) -> int:
        """
        Return the number of anchor-positive pairs available in the dataset.

        Returns:
            int: The number of pairs.
        """
        return len(self._anchor_df_locs_lookup)

    def __getitem__(self, data_row_index: Any) -> NeighbourDatasetItem:
        """
        Return a single dataset item (anchor, positive, negative).

        Args:
            data_row_index (Any): The index of the dataset item to return.

        Returns:
            NeighbourDatasetItem: The dataset item.
                This includes the anchor region, positive region
                and arandomly sampled negative region.
        """
        anchor_df_loc = self._anchor_df_locs_lookup[data_row_index]
        positive_df_loc = self._positive_df_locs_lookup[data_row_index]
        negative_df_loc = (
            self._get_random_negative_df_loc(anchor_df_loc)
            if self._fixed_negatives is None
            else self._fixed_negatives[data_row_index]
        )

        anchor_region = self._data[anchor_df_loc]
        positive_region = self._data[positive_df_loc]
        negative_region = self._data[negative_df_loc]

        return NeighbourDatasetItem(anchor_region, positive_region, negative_region)

    def _get_random_negative_df_loc(
        self, input_df_loc: int, rng: Optional[np.random.Generator] = None
    ) -> int:
        excluded_df_locs = self._excluded_from_negatives[input_df_loc]
        candidates = self._group_rows[self._groups[input_df_loc]]
        draw = np.random.randint if rng is None else rng.integers  # noqa: NPY002
        negative_candidate = int(candidates[draw(len(candidates))])
        while negative_candidate in excluded_df_locs:
            negative_candidate = int(candidates[draw(len(candidates))])
        return negative_candidate

    def _assert_negative_sample_k_distance_correct(self, negative_sample_k_distance: int) -> None:
        if negative_sample_k_distance < 2:
            raise ValueError(
                "negative_sample_k_distance must be at least 2, "
                f"but was {negative_sample_k_distance}"
            )
