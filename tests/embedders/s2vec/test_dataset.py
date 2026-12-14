"""S2Vec Dataset tests."""

import geopandas as gpd
import pandas as pd
import pytest
import torch

from srai.embedders.s2vec.dataset import S2VecDataset
from srai.embedders.s2vec.s2_utils import get_patches_from_img_gdf

ROOT_REGIONS = ["470fc275", "470fc277"]
PARENT_LEVEL = 14
TARGET_LEVEL = 18


@pytest.fixture  # type: ignore
def empty_gdf() -> gpd.GeoDataFrame:
    """Get empty GeoDataFrame."""
    return gpd.GeoDataFrame(geometry=[])


@pytest.fixture  # type: ignore
def data_and_joint_dfs() -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    """Get example regions for testing."""
    target_level = TARGET_LEVEL
    regions_tokens = ROOT_REGIONS
    img_df = pd.DataFrame(index=regions_tokens)
    patches_gdf, img_patch_joint_gdf = get_patches_from_img_gdf(
        img_gdf=img_df, target_level=target_level
    )
    data_df = pd.DataFrame(list(range(len(patches_gdf))), index=patches_gdf.index, columns=["data"])
    return data_df, img_patch_joint_gdf


def test_dataset_length(data_and_joint_dfs: tuple[pd.DataFrame, gpd.GeoDataFrame]) -> None:
    """Test if S2VecDataset constructs lookup tables correctly."""
    data_df, img_patch_joint_gdf = data_and_joint_dfs
    dataset = S2VecDataset(data_df, img_patch_joint_gdf)  # type: ignore
    assert len(dataset) == len(ROOT_REGIONS)


def test_dataset_get_item_shape(data_and_joint_dfs: tuple[pd.DataFrame, gpd.GeoDataFrame]) -> None:
    """Test if S2VecDataset items have the correct size."""
    data_df, img_patch_joint_gdf = data_and_joint_dfs
    dataset = S2VecDataset(data_df, img_patch_joint_gdf)  # type: ignore

    item_0 = dataset[0]

    assert isinstance(item_0, torch.Tensor)
    assert item_0.shape == torch.Size([4 ** (TARGET_LEVEL - PARENT_LEVEL), 1])


def test_patch_ids_follow_output_order() -> None:
    """Patch ids must be listed in the order the dataset returns patches."""
    data = pd.DataFrame({"f": [10.0, 11.0, 12.0, 13.0]}, index=["b1", "b2", "a1", "a2"])
    # images given unsorted: "b" before "a"
    joint = gpd.GeoDataFrame(
        index=pd.MultiIndex.from_tuples([("b", "b1"), ("b", "b2"), ("a", "a1"), ("a", "a2")])
    )
    dataset: S2VecDataset[str] = S2VecDataset(data, joint)

    returned = torch.cat([dataset[i] for i in range(len(dataset))])[:, 0].tolist()
    assert returned == data.loc[dataset.patch_s2_ids, "f"].tolist()
