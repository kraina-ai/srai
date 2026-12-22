"""Tests for splitting datasets without downloading the data."""

import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point

from srai.datasets import HouseSalesInKingCountyDataset, PortoTaxiDataset


@pytest.fixture  # type: ignore
def trajectories_gdf() -> gpd.GeoDataFrame:
    """Create synthetic H3 trajectories."""
    return gpd.GeoDataFrame(
        {
            "trip_id": range(40),
            "duration": [float(i) for i in range(40)],
            "h3_sequence": [[f"cell_{j}" for j in range(i % 8 + 2)] for i in range(40)],
        },
        geometry=[LineString([(0, 0), (1, 1)])] * 40,
        crs=4326,
    )


@pytest.mark.parametrize("task", ["TTE", "HMP"])  # type: ignore
@pytest.mark.parametrize("validation_split", [False, True])  # type: ignore
def test_trajectory_split_drops_helper_columns(
    trajectories_gdf: gpd.GeoDataFrame, task: str, validation_split: bool
) -> None:
    """Test if columns used for stratification are not present in any of the splits."""
    dataset = PortoTaxiDataset()
    dataset.train_gdf = trajectories_gdf

    splits = dataset.train_test_split(
        target_column="trip_id", task=task, validation_split=validation_split, random_state=42
    )

    for split in splits:
        assert not {"x_len", "y_len", "stratification_bin", "stratify_col"} & set(split.columns)


def test_failed_point_split_keeps_resolution_unset() -> None:
    """Test if a failed split doesn't set the resolution, so it can be retried with another one."""
    dataset = HouseSalesInKingCountyDataset()
    dataset.resolution = None
    dataset.train_gdf = gpd.GeoDataFrame(
        {"price": range(40)},
        geometry=[Point(-122.3 + i * 0.01, 47.6 + (i % 5) * 0.01) for i in range(40)],
        crs=4326,
    )

    with pytest.raises(ValueError):
        dataset.train_test_split(resolution=8, test_size=20.0)
    assert dataset.resolution is None

    train, test = dataset.train_test_split(resolution=7, test_size=10, random_state=0)
    assert dataset.resolution == 7
    assert len(train) + len(test) == 40
