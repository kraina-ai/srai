"""S2VecEmbedder tests."""

import json
import os
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import torch
from pandas.testing import assert_frame_equal, assert_series_equal
from pytorch_lightning import seed_everything
from s2sphere import CellId

from srai.embedders.s2vec.embedder import S2VecEmbedder
from srai.embedders.s2vec.model import S2VecModel
from srai.exceptions import ModelNotFitException
from srai.loaders.osm_loaders.filters import HEX2VEC_FILTER
from tests.embedders.conftest import TRAINER_KWARGS
from tests.embedders.s2vec.constants import PREDEFINED_TEST_CASES


def test_embedder_not_fitted() -> None:
    """Test that S2VecEmbedder raises ModelNotFitException if not fitted."""
    embedder = S2VecEmbedder(
        target_features=[f"{t}_{st}" for t in HEX2VEC_FILTER for st in HEX2VEC_FILTER[t]]  # type: ignore
    )
    with pytest.raises(ModelNotFitException):
        embedder.transform(gpd.GeoDataFrame(geometry=[]), gpd.GeoDataFrame())


def test_wrong_region_level() -> None:
    """Regions that are not S2 cells of level img_res are rejected before any work."""
    test_case = PREDEFINED_TEST_CASES[0]
    name = test_case["test_case_name"]
    regions_gdf = gpd.read_parquet(Path(__file__).parent / "test_files" / f"{name}_regions.parquet")
    parent = regions_gdf.set_axis(
        [CellId.from_token(t).parent().to_token() for t in regions_gdf.index]
    )
    embedder = S2VecEmbedder(
        target_features=test_case["tags"],  # type: ignore
        img_res=test_case["img_res"],  # type: ignore
        patch_res=test_case["patch_res"],  # type: ignore
    )
    with pytest.raises(ValueError, match="img_res"):
        embedder.fit(parent, gpd.GeoDataFrame(geometry=[]))


def test_levels() -> None:
    """One level given: the other is 4 away; none: img_res from the regions given to fit."""
    features = ["amenity_bar"]
    assert S2VecEmbedder(features, img_res=11).img_size == 16
    assert S2VecEmbedder(features, patch_res=15)._img_res == 11
    with pytest.raises(ValueError):
        S2VecEmbedder(features, img_res=12, patch_res=11)

    test_case = PREDEFINED_TEST_CASES[0]
    name = test_case["test_case_name"]
    test_files_path = Path(__file__).parent / "test_files"
    regions_gdf = gpd.read_parquet(test_files_path / f"{name}_regions.parquet")
    features_gdf = gpd.read_parquet(test_files_path / f"{name}_features.parquet")
    embedder = S2VecEmbedder(test_case["tags"])  # type: ignore
    embedder._prepare_dataset(regions_gdf, features_gdf, 10)
    assert (embedder._img_res, embedder._patch_res) == (
        test_case["img_res"],
        test_case["img_res"] + 4,  # type: ignore
    )


def fit_test_case(
    test_case: dict[str, Any],
) -> tuple[S2VecEmbedder, pd.DataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Train on a predefined test case, seeded; generation.py uses it for the expected result."""
    test_files_path = Path(__file__).parent / "test_files"
    name = test_case["test_case_name"]
    regions_gdf = gpd.read_parquet(test_files_path / f"{name}_regions.parquet")
    features_gdf = gpd.read_parquet(test_files_path / f"{name}_features.parquet")
    seed = test_case["seed"]
    seed_everything(seed, workers=True)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.use_deterministic_algorithms(True)

    target_features = [f"{st}_{t}" for st in test_case["tags"] for t in test_case["tags"][st]]
    embedder = S2VecEmbedder(
        target_features=target_features,
        batch_size=10,
        img_res=test_case["img_res"],
        patch_res=test_case["patch_res"],
        num_heads=test_case["num_heads"],
        encoder_layers=test_case["encoder_layers"],
        decoder_layers=test_case["decoder_layers"],
        embedding_dim=test_case["embedding_dim"],
        decoder_dim=test_case["decoder_dim"],
        mask_ratio=test_case["mask_ratio"],
        dropout_prob=test_case["dropout_prob"],
    )
    result_df = embedder.fit_transform(
        regions_gdf, features_gdf, learning_rate=0.001, trainer_kwargs=TRAINER_KWARGS
    )
    result_df.columns = result_df.columns.astype(str)
    return embedder, result_df, regions_gdf, features_gdf


def test_embedder() -> None:
    """Test S2VecEmbedder on predefined test cases: expected result, shape and invariants."""
    test_files_path = Path(__file__).parent / "test_files"
    for test_case in PREDEFINED_TEST_CASES:
        name = test_case["test_case_name"]
        embedder, result_df, regions_gdf, features_gdf = fit_test_case(test_case)
        expected = pd.read_parquet(test_files_path / f"{name}_result.parquet")
        assert_frame_equal(result_df, expected, atol=1e-4)

        patches_per_image = 4 ** (test_case["patch_res"] - test_case["img_res"])  # type: ignore
        assert result_df.shape == (
            len(regions_gdf) * patches_per_image,
            test_case["embedding_dim"],
        )
        assert result_df.index.is_unique
        assert not result_df.isna().any().any()

        # inference is deterministic and each patch keeps its embedding whatever the input order
        transformed_df = embedder.transform(regions_gdf, features_gdf)
        transformed_df.columns = transformed_df.columns.astype(str)
        assert_frame_equal(transformed_df, result_df, atol=1e-5)
        reversed_df = embedder.transform(regions_gdf.iloc[::-1], features_gdf)
        reversed_df.columns = reversed_df.columns.astype(str)
        assert_frame_equal(reversed_df.loc[result_df.index], result_df, atol=1e-5)


def test_embedder_save_load() -> None:
    """Test S2VecEmbedder model saving and loading."""
    test_files_path = Path(__file__).parent / "test_files"
    for test_case in PREDEFINED_TEST_CASES:
        name = test_case["test_case_name"]
        seed = test_case["seed"]

        regions_gdf = gpd.read_parquet(test_files_path / f"{name}_regions.parquet")
        features_gdf = gpd.read_parquet(test_files_path / f"{name}_features.parquet")

        seed_everything(seed, workers=True)
        os.environ["PYTHONHASHSEED"] = str(seed)
        torch.use_deterministic_algorithms(True)

        embedder = S2VecEmbedder(
            target_features=test_case["tags"],  # type: ignore
            batch_size=1,
            img_res=test_case["img_res"],  # type: ignore
            patch_res=test_case["patch_res"],  # type: ignore
            num_heads=test_case["num_heads"],  # type: ignore
            encoder_layers=test_case["encoder_layers"],  # type: ignore
            decoder_layers=test_case["decoder_layers"],  # type: ignore
            embedding_dim=test_case["embedding_dim"],  # type: ignore
            decoder_dim=test_case["decoder_dim"],  # type: ignore
            mask_ratio=test_case["mask_ratio"],  # type: ignore
        )

        result_df = embedder.fit_transform(
            regions_gdf,
            features_gdf,
            learning_rate=0.001,
            trainer_kwargs=TRAINER_KWARGS,
        )

        tmp_models_dir = test_files_path / "tmp_models"

        # test model saving functionality
        embedder.save(tmp_models_dir / "test_model")

        # load the saved model
        loaded_embedder = S2VecEmbedder.load(tmp_models_dir / "test_model")

        # get embeddings from the loaded model
        loaded_result_df = loaded_embedder.transform(
            regions_gdf,
            features_gdf,
        )

        # verify that the model was loaded correctly
        assert_series_equal(
            embedder.expected_output_features, loaded_embedder.expected_output_features
        )
        assert_frame_equal(result_df, loaded_result_df, atol=1e-5)

        # check type of model
        assert isinstance(loaded_embedder._model, S2VecModel)

        # safely clean up tmp_models directory
        (tmp_models_dir / "test_model" / "model.pt").unlink()
        (tmp_models_dir / "test_model" / "config.json").unlink()
        os.rmdir(tmp_models_dir / "test_model")
        os.rmdir(tmp_models_dir)


def test_debias_positions(tmp_path: Path) -> None:
    """Debiased embeddings have zero mean at every in-image position and survive save/load."""
    test_files_path = Path(__file__).parent / "test_files"
    test_case = PREDEFINED_TEST_CASES[0]
    name = test_case["test_case_name"]
    regions_gdf = gpd.read_parquet(test_files_path / f"{name}_regions.parquet")
    features_gdf = gpd.read_parquet(test_files_path / f"{name}_features.parquet")
    seed_everything(test_case["seed"], workers=True)

    embedder = S2VecEmbedder(
        target_features=test_case["tags"],  # type: ignore
        batch_size=10,
        img_res=test_case["img_res"],  # type: ignore
        patch_res=test_case["patch_res"],  # type: ignore
        num_heads=test_case["num_heads"],  # type: ignore
        encoder_layers=test_case["encoder_layers"],  # type: ignore
        decoder_layers=test_case["decoder_layers"],  # type: ignore
        embedding_dim=test_case["embedding_dim"],  # type: ignore
        decoder_dim=test_case["decoder_dim"],  # type: ignore
        debias_positions=True,
        overlapping_windows=False,  # the per-position means hold for one pass per image
    )
    result_df = embedder.fit_transform(
        regions_gdf, features_gdf, learning_rate=0.001, trainer_kwargs=TRAINER_KWARGS
    )

    patches_per_image = 4 ** (test_case["patch_res"] - test_case["img_res"])  # type: ignore
    per_position = result_df.to_numpy().reshape(-1, patches_per_image, result_df.shape[1])
    assert abs(per_position.mean(axis=0)).max() < 1e-4
    assert result_df.std().min() > 0  # only the positional offset is removed

    embedder.save(tmp_path / "model")
    loaded_df = S2VecEmbedder.load(tmp_path / "model").transform(regions_gdf, features_gdf)
    assert_frame_equal(loaded_df, result_df, atol=1e-5)


@pytest.mark.parametrize("debias", [False, True])  # type: ignore
def test_overlapping_windows(tmp_path: Path, debias: bool) -> None:
    """Every patch is embedded from overlapping windows; the option survives save/load."""
    test_files_path = Path(__file__).parent / "test_files"
    test_case = PREDEFINED_TEST_CASES[0]
    name = test_case["test_case_name"]
    regions_gdf = gpd.read_parquet(test_files_path / f"{name}_regions.parquet")
    features_gdf = gpd.read_parquet(test_files_path / f"{name}_features.parquet")
    seed_everything(test_case["seed"], workers=True)
    embedder = S2VecEmbedder(
        target_features=test_case["tags"],  # type: ignore
        batch_size=10,
        img_res=test_case["img_res"],  # type: ignore
        patch_res=test_case["patch_res"],  # type: ignore
        num_heads=test_case["num_heads"],  # type: ignore
        encoder_layers=test_case["encoder_layers"],  # type: ignore
        decoder_layers=test_case["decoder_layers"],  # type: ignore
        embedding_dim=test_case["embedding_dim"],  # type: ignore
        decoder_dim=test_case["decoder_dim"],  # type: ignore
        debias_positions=debias,
        overlapping_windows=True,
    )
    result_df = embedder.fit_transform(
        regions_gdf, features_gdf, learning_rate=0.001, trainer_kwargs=TRAINER_KWARGS
    )
    assert result_df.notna().all().all()

    embedder._overlapping_windows = False
    tiles_df = embedder.transform(regions_gdf, features_gdf)
    assert result_df.index.equals(tiles_df.index)
    assert not np.allclose(result_df.to_numpy(), tiles_df.to_numpy(), atol=1e-3)

    embedder._overlapping_windows = True
    embedder.save(tmp_path / "model")
    loaded_df = S2VecEmbedder.load(tmp_path / "model").transform(regions_gdf, features_gdf)
    assert_frame_equal(loaded_df, result_df, atol=1e-5)

    # models saved before these options load with both off: one pass per image, as then
    config_path = tmp_path / "model" / "config.json"
    config = json.loads(config_path.read_text())
    del config["embedder_config"]["debias_positions"]
    del config["embedder_config"]["overlapping_windows"]
    config_path.write_text(json.dumps(config))
    old = S2VecEmbedder.load(tmp_path / "model")
    assert not old._debias_positions and not old._overlapping_windows
