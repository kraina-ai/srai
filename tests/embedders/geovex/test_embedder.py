"""GeoVexEmbedder tests."""

import os
from contextlib import nullcontext as does_not_raise
from pathlib import Path
from typing import Any, Union, cast

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import torch
from pandas.testing import assert_frame_equal, assert_series_equal
from pytorch_lightning import seed_everything

from srai.embedders.geovex.embedder import GeoVexEmbedder
from srai.embedders.geovex.model import GeoVexModel
from srai.exceptions import ModelNotFitException
from srai.loaders.osm_loaders.filters import HEX2VEC_FILTER
from srai.neighbourhoods import H3Neighbourhood
from tests.embedders.conftest import TRAINER_KWARGS
from tests.embedders.geovex.constants import (
    EMBEDDING_SIZE,
    PREDEFINED_TEST_CASES,
)


@pytest.mark.parametrize(  # type: ignore
    "target_features, conv_layer_size, expectation",
    [
        (None, 256, does_not_raise()),
        (["building", "amenity"], 32, does_not_raise()),
        (["building", "amenity"], 256, pytest.raises(ValueError)),
    ],
)
def test_checking_encoder_sizes(
    target_features: Union[str, list[str]], conv_layer_size: int, expectation: Any
) -> None:
    """Test that incorrect encoder sizes raise ValueError."""
    target_tags: dict[str, list[str]] = target_features or HEX2VEC_FILTER  # type: ignore
    target_features = [f"{t}_{st}" for t in target_tags for st in HEX2VEC_FILTER[t]]  # type: ignore

    with expectation:
        GeoVexEmbedder(
            target_features=target_features,
            convolutional_layer_size=conv_layer_size,
        )


def test_too_few_features_message_suggests_a_size() -> None:
    """The error names a convolutional_layer_size that the same features accept."""
    features = [f"tag_{i}" for i in range(28)]
    with pytest.raises(ValueError, match="convolutional_layer_size=16"):
        GeoVexEmbedder(target_features=features, convolutional_layer_size=256)
    GeoVexEmbedder(target_features=features, convolutional_layer_size=16)


def test_embedder_not_fitted() -> None:
    """Test that GeoVexEmbedder raises ModelNotFitException if not fitted."""
    embedder = GeoVexEmbedder(
        [f"{t}_{st}" for t in HEX2VEC_FILTER for st in HEX2VEC_FILTER[t]],  # type: ignore
    )
    with pytest.raises(ModelNotFitException):
        embedder.transform(gpd.GeoDataFrame(geometry=[]), gpd.GeoDataFrame(), gpd.GeoDataFrame())


def test_embedder() -> None:
    """Test GeoVexEmbedder on predefined test cases."""
    test_files_path = Path(__file__).parent / "test_files"
    for test_case in PREDEFINED_TEST_CASES:
        name = test_case["test_case_name"]
        seed = test_case["seed"]
        radius: int = test_case["model_radius"]  # type: ignore
        print(name, seed)

        expected = pd.read_parquet(test_files_path / f"{name}_result.parquet")
        regions_gdf = gpd.read_parquet(test_files_path / f"{name}_regions.parquet")
        features_gdf = gpd.read_parquet(test_files_path / f"{name}_features.parquet")
        joint_gdf = pd.read_parquet(test_files_path / f"{name}_joint.parquet")
        seed_everything(seed, workers=True)
        os.environ["PYTHONHASHSEED"] = str(seed)
        torch.use_deterministic_algorithms(True)

        neighbourhood = H3Neighbourhood(regions_gdf)
        target_features = [
            f"{st}_{t}"
            for st in test_case["tags"]  # type: ignore
            for t in test_case["tags"][st]  # type: ignore
        ]
        embedder = GeoVexEmbedder(
            target_features=target_features,
            batch_size=10,
            neighbourhood_radius=radius,
            embedding_size=EMBEDDING_SIZE,
            convolutional_layers=test_case["num_layers"],  # type: ignore
            convolutional_layer_size=test_case["convolutional_layer_size"],  # type: ignore
        )

        counts_df, _, _ = embedder._prepare_dataset(
            regions_gdf,
            features_gdf,
            joint_gdf,
            neighbourhood,
            embedder._batch_size,
            shuffle=True,
        )

        embedder._prepare_model(counts_df, 0.001)

        for _, param in cast("GeoVexModel", embedder._model).named_parameters():
            param.data.fill_(0.01)

        result_df = embedder.fit_transform(
            regions_gdf,
            features_gdf,
            joint_gdf,
            neighbourhood,
            trainer_kwargs=TRAINER_KWARGS,
            learning_rate=0.001,
            lr_schedule="cosine",
        )
        result_df.columns = result_df.columns.astype(str)
        print(result_df.head())
        print(expected.head())
        assert_frame_equal(result_df, expected, atol=1e-4)
        assert cast("GeoVexModel", embedder._model).trainer.lr_scheduler_configs  # cosine

        # BatchNorm runs on training statistics in transform, so batches do not affect results
        embedder._batch_size = 3
        rebatched_df = embedder.transform(regions_gdf, features_gdf, joint_gdf)
        rebatched_df.columns = rebatched_df.columns.astype(str)
        assert_frame_equal(rebatched_df, result_df, atol=1e-5)


def test_embedder_save_load() -> None:
    """Test GeoVexEmbedder model saving and loading."""
    test_files_path = Path(__file__).parent / "test_files"
    for test_case in PREDEFINED_TEST_CASES:
        name = test_case["test_case_name"]
        seed = test_case["seed"]
        radius: int = test_case["model_radius"]  # type: ignore

        # Load  data from parquet files
        regions_gdf = gpd.read_parquet(test_files_path / f"{name}_regions.parquet")
        features_gdf = gpd.read_parquet(test_files_path / f"{name}_features.parquet")
        joint_gdf = pd.read_parquet(test_files_path / f"{name}_joint.parquet")

        # Set seed for reproducibility
        seed_everything(seed, workers=True)
        os.environ["PYTHONHASHSEED"] = str(seed)
        torch.use_deterministic_algorithms(True)

        # Initialize neighbourhood and target features for the embedder
        neighbourhood = H3Neighbourhood(regions_gdf)

        # Initialize GeoVexEmbedder with the given parameters
        embedder = GeoVexEmbedder(
            target_features=test_case["tags"],  # type: ignore[arg-type]
            batch_size=10,
            neighbourhood_radius=radius,
            embedding_size=EMBEDDING_SIZE,
            convolutional_layers=test_case["num_layers"],  # type: ignore
            convolutional_layer_size=test_case["convolutional_layer_size"],  # type: ignore
        )

        # Prepare dataset for the embedder
        counts_df, _, _ = embedder._prepare_dataset(
            regions_gdf,
            features_gdf,
            joint_gdf,
            neighbourhood,
            embedder._batch_size,
            shuffle=True,
        )

        embedder._prepare_model(counts_df, 0.001)

        # Initialize model parameters to a constant value for reproducibility
        for _, param in cast("GeoVexModel", embedder._model).named_parameters():
            param.data.fill_(0.01)

        result_df = embedder.fit_transform(
            regions_gdf,
            features_gdf,
            joint_gdf,
            neighbourhood,
            trainer_kwargs=TRAINER_KWARGS,
            learning_rate=0.001,
            lr_schedule="cosine",
        )

        tmp_models_dir = Path(__file__).parent / "test_files" / "tmp_models"

        # test model saving functionality
        embedder.save(tmp_models_dir / "test_model")

        # load the saved model
        loaded_embedder = GeoVexEmbedder.load(tmp_models_dir / "test_model")

        # get embeddings from the loaded model
        loaded_result_df = loaded_embedder.transform(
            regions_gdf,
            features_gdf,
            joint_gdf,
        )

        # verify that the model was loaded correctly
        assert_series_equal(
            embedder.expected_output_features, loaded_embedder.expected_output_features
        )
        assert_frame_equal(result_df, loaded_result_df, atol=1e-5)

        # check type of model
        assert isinstance(loaded_embedder._model, GeoVexModel)

        # safely clean up tmp_models directory
        (tmp_models_dir / "test_model" / "model.pt").unlink()
        (tmp_models_dir / "test_model" / "config.json").unlink()
        os.rmdir(tmp_models_dir / "test_model")
        os.rmdir(tmp_models_dir)


def _disk_gdfs(radius: int) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """H3 res 9 cells around one cell, each with one to three cafes or bars."""
    import h3
    from shapely.geometry import Point

    from srai.constants import FEATURES_INDEX, REGIONS_INDEX, WGS84_CRS
    from srai.h3 import h3_to_geoseries
    from srai.joiners import IntersectionJoiner

    cells = sorted(h3.grid_disk("891e2040887ffff", radius))
    regions_gdf = gpd.GeoDataFrame(
        geometry=h3_to_geoseries(cells).to_numpy(),
        index=pd.Index(cells, name=REGIONS_INDEX),
        crs=WGS84_CRS,
    )
    rows = [
        (cell, "cafe" if i % 3 else "bar") for i, cell in enumerate(cells) for _ in range(i % 3 + 1)
    ]
    features_gdf = gpd.GeoDataFrame(
        {"amenity": [kind for _, kind in rows]},
        geometry=[Point(*h3.cell_to_latlng(cell)[::-1]) for cell, _ in rows],
        index=pd.Index(range(len(rows)), name=FEATURES_INDEX),
        crs=WGS84_CRS,
    )
    joint_gdf = IntersectionJoiner().transform(regions_gdf, features_gdf)
    return regions_gdf, features_gdf, joint_gdf


def _small_embedder() -> GeoVexEmbedder:
    return GeoVexEmbedder(
        target_features=["amenity_cafe", "amenity_bar"],
        batch_size=16,
        neighbourhood_radius=2,
        embedding_size=4,
        convolutional_layers=2,
        convolutional_layer_size=2,
    )


def test_adaptive_holds_out_validation_blocks(mocker: Any) -> None:
    """Adaptive: disjoint train and validation cells, the lr callback and 100 epochs at most."""
    regions_gdf, features_gdf, joint_gdf = _disk_gdfs(14)
    trainer_class = mocker.patch("pytorch_lightning.Trainer")
    embedder = _small_embedder()
    embedder.fit(regions_gdf, features_gdf, joint_gdf, H3Neighbourhood(regions_gdf))

    _, train_loader, validation_loader = trainer_class.return_value.fit.call_args.args
    train, validation = set(train_loader.dataset.indices), set(validation_loader.dataset.indices)
    assert train and validation and not train & validation
    assert len(train | validation) == len(train_loader.dataset.dataset)
    assert cast("GeoVexModel", embedder._model).lr_schedule == "adaptive"
    trainer_kwargs = trainer_class.call_args.kwargs
    assert trainer_kwargs["max_epochs"] == 100
    assert [type(c).__name__ for c in trainer_kwargs["callbacks"]] == ["AdaptiveLearningRate"]


def test_adaptive_falls_back_to_cosine_without_validation() -> None:
    """Too few cells for a spatial validation set: a warning and the cosine schedule."""
    regions_gdf, features_gdf, joint_gdf = _disk_gdfs(3)
    embedder = _small_embedder()
    with pytest.warns(UserWarning, match="lr_schedule='cosine'"):
        embedder.fit(
            regions_gdf,
            features_gdf,
            joint_gdf,
            H3Neighbourhood(regions_gdf),
            trainer_kwargs=TRAINER_KWARGS | {"max_epochs": 2},
        )
    model = cast("GeoVexModel", embedder._model)
    assert model.lr_schedule == "cosine"
    assert model.trainer.lr_scheduler_configs


def test_spatial_validation_mask_per_connected_part() -> None:
    """Two separate grids of different size (two cities): each gives about 15% of its regions."""
    from shapely.geometry import box

    from srai.embedders._base import connected_parts, spatial_validation_mask

    step = 0.003
    big = [(17.0 + i * step, 51.1 + j * step) for i in range(60) for j in range(60)]
    small = [(21.0 + i * step, 52.2 + j * step) for i in range(25) for j in range(25)]
    regions_gdf = gpd.GeoDataFrame(
        geometry=[box(x, y, x + step, y + step) for x, y in big + small], crs="EPSG:4326"
    )
    is_small = np.arange(len(regions_gdf)) >= len(big)
    parts = connected_parts(regions_gdf)
    assert len(set(parts[~is_small])) == len(set(parts[is_small])) == 1
    assert parts[0] != parts[-1]
    mask = spatial_validation_mask(regions_gdf)
    assert mask is not None
    assert 0.05 < mask[~is_small].mean() < 0.3
    assert 0.05 < mask[is_small].mean() < 0.3
