"""NeighbourDataset tests."""

from contextlib import nullcontext as does_not_raise
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from srai.embedders.hex2vec.neighbour_dataset import NeighbourDataset
from srai.neighbourhoods import H3Neighbourhood

if TYPE_CHECKING:  # pragma: no cover
    from pytest_mock import MockerFixture


@pytest.fixture  # type: ignore
def regions_data_df() -> pd.DataFrame:
    """Get example regions for testing."""
    root_region = "891e205194bffff"
    neighbourhood = H3Neighbourhood()
    regions_indices = list(neighbourhood.get_neighbours_up_to_distance(root_region, 25))
    regions_indices.append(root_region)
    data_df = pd.DataFrame(0, index=regions_indices, columns=["data"])
    return data_df


@pytest.mark.parametrize(  # type: ignore
    "negative_sample_k_distance,expectation",
    [
        (-1, pytest.raises(ValueError)),
        (0, pytest.raises(ValueError)),
        (1, pytest.raises(ValueError)),
        (2, does_not_raise()),
        (3, does_not_raise()),
    ],
)
def test_raises_with_incorrect_sample_k_distance(
    negative_sample_k_distance: int, expectation: Any, mocker: "MockerFixture"
) -> None:
    """Test if NeighbourDataset checks negative_sample_k_distance correctness."""
    data = pd.DataFrame()
    neighbourhood = mocker.Mock()
    with expectation:
        NeighbourDataset(data, neighbourhood, negative_sample_k_distance=negative_sample_k_distance)


@pytest.mark.parametrize("negative_sample_k_distance", [2, 3, 4])  # type: ignore
def test_lookup_tables_construction(
    negative_sample_k_distance: int, regions_data_df: pd.DataFrame
) -> None:
    """Test if NeighbourDataset constructs lookup tables correctly."""
    neighbourhood = H3Neighbourhood(regions_data_df)
    dataset = NeighbourDataset(
        regions_data_df, neighbourhood, negative_sample_k_distance=negative_sample_k_distance
    )

    positives_correct = [
        regions_data_df.index[positive_df_loc]
        in neighbourhood.get_neighbours(regions_data_df.index[anchor_df_loc])
        for anchor_df_loc, positive_df_loc in zip(
            dataset._anchor_df_locs_lookup, dataset._positive_df_locs_lookup
        )
    ]

    assert all(positives_correct)

    excluded_correct = []
    for i, index in enumerate(regions_data_df.index):
        excluded_df_locs = dataset._excluded_from_negatives[i]
        excluded_df_indices = set(regions_data_df.index[list(excluded_df_locs)])
        excluded_correct.append(
            neighbourhood.get_neighbours_up_to_distance(
                index, negative_sample_k_distance, include_center=True
            )
            == excluded_df_indices
        )

    assert all(excluded_correct)


def test_dataset_length(regions_data_df: pd.DataFrame) -> None:
    """Test if NeighbourDataset has correct length."""
    neighbourhood = H3Neighbourhood(regions_data_df)
    expected_length = sum(
        len(neighbourhood.get_neighbours(region)) for region in regions_data_df.index
    )
    dataset = NeighbourDataset(regions_data_df, neighbourhood)
    assert len(dataset) == expected_length


def test_anchor_is_never_its_own_negative(regions_data_df: pd.DataFrame) -> None:
    """Each anchor is in its own exclusion zone, as in the original hex2vec."""
    dataset: NeighbourDataset[str] = NeighbourDataset(regions_data_df, H3Neighbourhood())
    for anchor_loc, excluded in dataset._excluded_from_negatives.items():
        assert anchor_loc in excluded


def test_raises_without_negative_candidates() -> None:
    """Sampling negatives would never end when every region is within the exclusion zone."""
    root_region = "891e205194bffff"
    neighbourhood = H3Neighbourhood()
    regions = [root_region, *neighbourhood.get_neighbours(root_region)]
    data_df = pd.DataFrame(1, index=regions, columns=["data"])
    with pytest.raises(ValueError, match="no negative candidates"):
        NeighbourDataset(data_df, neighbourhood, negative_sample_k_distance=2)


def test_region_without_positives_needs_no_negatives() -> None:
    """A region with no neighbours in the data is never an anchor, so it may lack negatives."""
    root_region = "891e205194bffff"
    neighbourhood = H3Neighbourhood()
    far_region = next(iter(neighbourhood.get_neighbours_at_distance(root_region, 10)))
    data_df = pd.DataFrame(1, index=[far_region, root_region], columns=["data"])
    dataset = NeighbourDataset(data_df, neighbourhood, negative_groups=np.array([1, 0]))
    assert len(dataset) == 0


def test_negative_groups_keep_positive_pairs(regions_data_df: pd.DataFrame) -> None:
    """Groups change where negatives come from, not the anchor-positive pairs."""
    neighbourhood = H3Neighbourhood()
    plain: NeighbourDataset[str] = NeighbourDataset(regions_data_df, neighbourhood)
    groups = np.arange(len(regions_data_df)) % 2
    grouped: NeighbourDataset[str] = NeighbourDataset(
        regions_data_df, neighbourhood, negative_groups=groups
    )
    assert (grouped._anchor_df_locs_lookup == plain._anchor_df_locs_lookup).all()
    assert (grouped._positive_df_locs_lookup == plain._positive_df_locs_lookup).all()
    for anchor in range(0, len(regions_data_df), 97):
        assert groups[grouped._get_random_negative_df_loc(anchor)] == groups[anchor]


def test_fixed_negatives(regions_data_df: pd.DataFrame) -> None:
    """With a seed every pair keeps one negative, the same for the same seed."""
    neighbourhood = H3Neighbourhood(regions_data_df)
    dataset = NeighbourDataset(regions_data_df, neighbourhood, fixed_negatives_seed=0)
    same = NeighbourDataset(regions_data_df, neighbourhood, fixed_negatives_seed=0)
    for i in range(len(dataset)):
        assert dataset[i].X_negative.equal(dataset[i].X_negative)
        assert dataset[i].X_negative.equal(same[i].X_negative)
