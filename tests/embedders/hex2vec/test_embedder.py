"""Hex2VecEmbedder tests."""

import json
import os
from contextlib import nullcontext as does_not_raise
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import torch
from pandas.testing import assert_frame_equal, assert_series_equal
from pytest_snapshot.plugin import Snapshot
from pytorch_lightning import seed_everything

from srai.embedders.hex2vec.embedder import Hex2VecEmbedder
from srai.embedders.hex2vec.model import Hex2VecModel
from srai.exceptions import ModelNotFitException
from srai.neighbourhoods import H3Neighbourhood
from tests.embedders.conftest import TRAINER_KWARGS
from tests.embedders.hex2vec.constants import (
    ENCODER_SIZES,
    PREDEFINED_TEST_CASES,
)


@pytest.mark.parametrize(  # type: ignore
    "encoder_sizes,expectation",
    [
        ([150, 75, 50], does_not_raise()),
        ([10, 5], does_not_raise()),
        ([5], does_not_raise()),
        ([], pytest.raises(ValueError)),
        ([-1, 0], pytest.raises(ValueError)),
        ([0], pytest.raises(ValueError)),
    ],
)
def test_checking_encoder_sizes(encoder_sizes: list[int], expectation: Any) -> None:
    """Test that incorrect encoder sizes raise ValueError."""
    with expectation:
        Hex2VecEmbedder(encoder_sizes)


def test_embedder_not_fitted() -> None:
    """Test that Hex2VecEmbedder raises ModelNotFitException if not fitted."""
    embedder = Hex2VecEmbedder()
    with pytest.raises(ModelNotFitException):
        embedder.transform(gpd.GeoDataFrame(), gpd.GeoDataFrame(), gpd.GeoDataFrame())


def test_embedder_default_encoder_sizes() -> None:
    """Test that Hex2VecEmbedder uses default encoder sizes if not specified."""
    embedder = Hex2VecEmbedder()
    assert embedder._encoder_sizes == Hex2VecEmbedder.DEFAULT_ENCODER_SIZES


def test_embedder(snapshot: Snapshot) -> None:
    """Test Hex2VecEmbedder on predefined test cases."""
    test_files_path = Path(__file__).parent / "test_files"
    snapshot.snapshot_dir = test_files_path.as_posix()

    for test_case in PREDEFINED_TEST_CASES:
        name = test_case["test_case_name"]
        seed = test_case["seed"]
        print(name, seed)

        regions_gdf = gpd.read_parquet(test_files_path / f"{name}_regions.parquet")
        features_gdf = gpd.read_parquet(test_files_path / f"{name}_features.parquet")
        joint_gdf = gpd.read_parquet(test_files_path / f"{name}_joint.parquet")
        seed_everything(seed)

        neighbourhood = H3Neighbourhood(regions_gdf)
        embedder = Hex2VecEmbedder(encoder_sizes=ENCODER_SIZES)
        result_df = embedder.fit_transform(
            regions_gdf,
            features_gdf,
            joint_gdf,
            neighbourhood,
            trainer_kwargs=TRAINER_KWARGS,
        )
        result_df.columns = result_df.columns.astype(str)
        print(result_df.head())

        # FIXME(Calychas): readd after making neighbourhoods deterministic.
        # See [#441](https://github.com/kraina-ai/srai/pull/441)
        # snapshot.assert_match(result_df.to_json(
        #     orient="index", indent=True), f"{name}_result.json"
        # )
        assert not result_df.empty
        assert result_df.shape[0] == regions_gdf.shape[0]
        assert result_df.shape[1] == ENCODER_SIZES[-1]


def test_embedder_save_load() -> None:
    """Test GeoVexEmbedder model saving and loading."""
    test_files_path = Path(__file__).parent / "test_files"
    for test_case in PREDEFINED_TEST_CASES:
        name = test_case["test_case_name"]
        seed = test_case["seed"]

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
        embedder = Hex2VecEmbedder(
            encoder_sizes=ENCODER_SIZES,
            expected_output_features=test_case["tags"],  # type: ignore[arg-type]
        )

        result_df = embedder.fit_transform(
            regions_gdf,
            features_gdf,
            joint_gdf,
            neighbourhood,
            trainer_kwargs=TRAINER_KWARGS,
            learning_rate=0.001,
        )

        tmp_models_dir = Path(__file__).parent / "test_files" / "tmp_models"

        # test model saving functionality
        embedder.save(tmp_models_dir / "test_model")

        # load the saved model
        loaded_embedder = Hex2VecEmbedder.load(tmp_models_dir / "test_model")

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
        assert isinstance(loaded_embedder._model, Hex2VecModel)

        # safely clean up tmp_models directory
        (tmp_models_dir / "test_model" / "model.pt").unlink()
        (tmp_models_dir / "test_model" / "config.json").unlink()
        os.rmdir(tmp_models_dir / "test_model")
        os.rmdir(tmp_models_dir)


def test_save_load_keeps_count_subcategories(tmp_path: Path) -> None:
    """A reloaded embedder counts features the same way as the saved one."""
    embedder = Hex2VecEmbedder(encoder_sizes=[4], count_subcategories=False)
    embedder._model = Hex2VecModel(layer_sizes=[3, 4])
    embedder._is_fitted = True
    embedder.save(tmp_path / "model")
    assert Hex2VecEmbedder.load(tmp_path / "model").count_subcategories is False


def test_log1p_counts(tmp_path: Path) -> None:
    """Counts go through log1p by default, the flag survives save/load, old configs mean raw."""
    test_files_path = Path(__file__).parent / "test_files"
    name = PREDEFINED_TEST_CASES[0]["test_case_name"]
    regions_gdf = gpd.read_parquet(test_files_path / f"{name}_regions.parquet")
    features_gdf = gpd.read_parquet(test_files_path / f"{name}_features.parquet")
    joint_gdf = gpd.read_parquet(test_files_path / f"{name}_joint.parquet")
    raw = Hex2VecEmbedder(log1p_counts=False)._get_counts(regions_gdf, features_gdf, joint_gdf)

    embedder = Hex2VecEmbedder(encoder_sizes=[4])
    embedder._model = Hex2VecModel(layer_sizes=[raw.shape[1], 4])
    embedder._is_fitted = True
    expected = embedder._model(torch.from_numpy(np.log1p(raw.to_numpy()))).detach().numpy()
    result = embedder.transform(regions_gdf, features_gdf, joint_gdf)
    np.testing.assert_allclose(result.to_numpy(), expected, atol=1e-6)

    embedder.save(tmp_path / "model")
    assert Hex2VecEmbedder.load(tmp_path / "model")._log1p_counts is True
    config_path = tmp_path / "model" / "config.json"
    config = json.loads(config_path.read_text())
    del config["embedder_config"]["log1p_counts"]
    config_path.write_text(json.dumps(config))
    assert Hex2VecEmbedder.load(tmp_path / "model")._log1p_counts is False


@pytest.mark.parametrize(  # type: ignore
    "kwargs,weight_decay,final_lr",
    [
        ({"lr_schedule": "cosine"}, 0.1, 0.01 * 0.001),
        ({"weight_decay": 0.0, "lr_schedule": "constant"}, 0.0, 0.001),
    ],
)
def test_optimizer(kwargs: dict[str, Any], weight_decay: float, final_lr: float) -> None:
    """AdamW 0.1, cosine down to 1% by the end; weight_decay=0 and a constant rate = paper."""
    test_files_path = Path(__file__).parent / "test_files"
    name = PREDEFINED_TEST_CASES[0]["test_case_name"]
    regions_gdf = gpd.read_parquet(test_files_path / f"{name}_regions.parquet")
    features_gdf = gpd.read_parquet(test_files_path / f"{name}_features.parquet")
    joint_gdf = gpd.read_parquet(test_files_path / f"{name}_joint.parquet")
    embedder = Hex2VecEmbedder(encoder_sizes=ENCODER_SIZES)
    embedder.fit(
        regions_gdf,
        features_gdf,
        joint_gdf,
        H3Neighbourhood(regions_gdf),
        trainer_kwargs=TRAINER_KWARGS | {"max_epochs": 2},
        **kwargs,
    )
    group = embedder._model.trainer.optimizers[0].param_groups[0]  # type: ignore[union-attr]
    assert group["weight_decay"] == weight_decay
    assert group["lr"] == pytest.approx(final_lr)


def test_cosine_lr_needs_finite_training() -> None:
    """Without max_epochs or max_steps the cosine schedule has no end, which is an error."""
    test_files_path = Path(__file__).parent / "test_files"
    name = PREDEFINED_TEST_CASES[0]["test_case_name"]
    regions_gdf = gpd.read_parquet(test_files_path / f"{name}_regions.parquet")
    features_gdf = gpd.read_parquet(test_files_path / f"{name}_features.parquet")
    joint_gdf = gpd.read_parquet(test_files_path / f"{name}_joint.parquet")
    with pytest.raises(ValueError, match="lr_schedule"):
        Hex2VecEmbedder(encoder_sizes=ENCODER_SIZES).fit(
            regions_gdf,
            features_gdf,
            joint_gdf,
            H3Neighbourhood(regions_gdf),
            trainer_kwargs=TRAINER_KWARGS | {"max_epochs": -1},
            lr_schedule="cosine",
        )


def test_negative_sample_groups() -> None:
    """A region goes to the first area it intersects, regions outside all areas to one more."""
    from shapely.geometry import Point, box

    from srai.embedders.hex2vec.embedder import _negative_sample_groups

    regions = gpd.GeoDataFrame(
        geometry=[Point(0.5, 0.5), Point(1.5, 0.5), Point(5, 5)], index=["a", "b", "c"], crs=4326
    )
    groups = _negative_sample_groups(regions, [box(0, 0, 2, 1), box(1, 0, 2, 1)])
    assert groups.tolist() == [0, 0, 2]
    areas = gpd.GeoSeries([box(1, 0, 2, 1), box(0, 0, 1, 1)], crs=4326).to_crs(3857)
    assert _negative_sample_groups(regions, areas).tolist() == [1, 0, 2]


def test_negatives_within_areas(mocker: Any) -> None:
    """Areas restrict negatives to the anchor's area and keep all positive pairs."""
    from shapely.geometry import box

    test_files_path = Path(__file__).parent / "test_files"
    name = PREDEFINED_TEST_CASES[0]["test_case_name"]
    regions_gdf = gpd.read_parquet(test_files_path / f"{name}_regions.parquet")
    features_gdf = gpd.read_parquet(test_files_path / f"{name}_features.parquet")
    joint_gdf = gpd.read_parquet(test_files_path / f"{name}_joint.parquet")
    minx, miny, maxx, maxy = regions_gdf.total_bounds
    west = box(minx, miny, (minx + maxx) / 2, maxy)
    fit = mocker.patch("pytorch_lightning.Trainer.fit")

    datasets = []
    for areas in (None, [west]):
        Hex2VecEmbedder(encoder_sizes=[4]).fit(
            regions_gdf,
            features_gdf,
            joint_gdf,
            H3Neighbourhood(regions_gdf),
            trainer_kwargs={"max_epochs": 1},
            negative_sample_areas=areas,
            lr_schedule="cosine",  # no validation split: all pairs in one dataset
        )
        datasets.append(fit.call_args.args[1].dataset)
    plain, split = datasets

    def pairs(dataset: Any) -> set[tuple[str, str]]:
        ids = dataset._df_loc_to_region_index
        return {
            (ids[a], ids[p])
            for a, p in zip(dataset._anchor_df_locs_lookup, dataset._positive_df_locs_lookup)
        }

    assert pairs(split) == pairs(plain)
    in_west = regions_gdf.intersects(west)
    for anchor in set(split._anchor_df_locs_lookup):
        region = split._df_loc_to_region_index[anchor]
        for _ in range(20):
            negative = split._df_loc_to_region_index[split._get_random_negative_df_loc(anchor)]
            assert in_west[negative] == in_west[region]


@pytest.mark.parametrize("failure", ["scheduler", "dataset", "dataset_with_areas"])  # type: ignore
def test_failed_refit_leaves_embedder_unfitted(failure: str, tmp_path: Path) -> None:
    """A fit that fails after replacing the model must not leave it usable or savable."""
    import h3
    from shapely.geometry import Point

    from srai.constants import FEATURES_INDEX, REGIONS_INDEX, WGS84_CRS
    from srai.h3 import h3_to_geoseries
    from srai.joiners import IntersectionJoiner

    if failure == "scheduler":
        test_files_path = Path(__file__).parent / "test_files"
        name = PREDEFINED_TEST_CASES[0]["test_case_name"]
        regions_gdf = gpd.read_parquet(test_files_path / f"{name}_regions.parquet")
        features_gdf = gpd.read_parquet(test_files_path / f"{name}_features.parquet")
        joint_gdf = gpd.read_parquet(test_files_path / f"{name}_joint.parquet")
        trainer_kwargs, match = {"max_epochs": -1}, "finite"
    else:
        # a cell and its ring: every region is within k=2 hops of the others, so no negatives
        cells = h3.grid_disk("891e2040807ffff", 1)
        regions_gdf = gpd.GeoDataFrame(
            geometry=h3_to_geoseries(cells).to_numpy(), index=pd.Index(cells, name=REGIONS_INDEX)
        )
        regions_gdf = regions_gdf.set_crs(WGS84_CRS)
        features_gdf = gpd.GeoDataFrame(
            {"amenity": "cafe"},
            geometry=[Point(*h3.cell_to_latlng(cell)[::-1]) for cell in cells],
            index=pd.Index(range(len(cells)), name=FEATURES_INDEX),
            crs=WGS84_CRS,
        )
        joint_gdf = IntersectionJoiner().transform(regions_gdf, features_gdf)
        trainer_kwargs, match = {"max_epochs": 1}, "no negative candidates"

    embedder = Hex2VecEmbedder(encoder_sizes=[4])
    embedder._is_fitted = True
    with pytest.raises(ValueError, match=match):
        embedder.fit(
            regions_gdf,
            features_gdf,
            joint_gdf,
            H3Neighbourhood(regions_gdf),
            trainer_kwargs=trainer_kwargs,
            negative_sample_areas=regions_gdf.geometry if failure == "dataset_with_areas" else None,
            lr_schedule="cosine",
        )
    with pytest.raises(ModelNotFitException):
        embedder.transform(regions_gdf, features_gdf, joint_gdf)
    with pytest.raises(ModelNotFitException):
        embedder.save(tmp_path / "model")


def _test_case_gdfs() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    test_files_path = Path(__file__).parent / "test_files"
    name = PREDEFINED_TEST_CASES[0]["test_case_name"]
    return tuple(
        gpd.read_parquet(test_files_path / f"{name}_{part}.parquet")
        for part in ("regions", "features", "joint")
    )


def test_adaptive_holds_out_validation_blocks(mocker: Any) -> None:
    """Adaptive: train and validation pairs come from disjoint regions, with the lr callback."""
    regions_gdf, features_gdf, joint_gdf = _test_case_gdfs()
    trainer_class = mocker.patch("pytorch_lightning.Trainer")
    embedder = Hex2VecEmbedder(encoder_sizes=[4])
    embedder.fit(regions_gdf, features_gdf, joint_gdf, H3Neighbourhood(regions_gdf))

    _, train_loader, validation_loader = trainer_class.return_value.fit.call_args.args
    train, validation = train_loader.dataset, validation_loader.dataset
    train_regions = set(train._df_loc_to_region_index.values())
    validation_regions = set(validation._df_loc_to_region_index.values())
    assert train_regions and validation_regions
    assert not train_regions & validation_regions
    assert validation._fixed_negatives is not None
    assert embedder._model.lr_schedule == "adaptive"  # type: ignore[union-attr]
    trainer_kwargs = trainer_class.call_args.kwargs
    assert trainer_kwargs["max_epochs"] == 100
    assert [type(c).__name__ for c in trainer_kwargs["callbacks"]] == ["AdaptiveLearningRate"]


@pytest.mark.parametrize("learning_rate", [0.01, 1e-6])  # type: ignore
def test_adaptive_stops_at_the_floor(learning_rate: float) -> None:
    """Adaptive training lowers the rate to 1% and stops before the epoch limit."""
    regions_gdf, features_gdf, joint_gdf = _test_case_gdfs()
    seed_everything(42)
    embedder = Hex2VecEmbedder(encoder_sizes=[4])
    embedder.fit(
        regions_gdf,
        features_gdf,
        joint_gdf,
        H3Neighbourhood(regions_gdf),
        learning_rate=learning_rate,
        trainer_kwargs=TRAINER_KWARGS | {"max_epochs": 500},
    )
    trainer = embedder._model.trainer  # type: ignore[union-attr]
    assert trainer.current_epoch < 500
    assert trainer.optimizers[0].param_groups[0]["lr"] == pytest.approx(learning_rate * 0.01)


def test_adaptive_falls_back_to_cosine_without_validation() -> None:
    """Too few regions for a spatial validation set: a warning and the cosine schedule."""
    import h3
    from shapely.geometry import Point

    from srai.constants import FEATURES_INDEX, REGIONS_INDEX, WGS84_CRS
    from srai.h3 import h3_to_geoseries
    from srai.joiners import IntersectionJoiner

    cells = list(h3.grid_disk("891e2040807ffff", 3))
    regions_gdf = gpd.GeoDataFrame(
        geometry=h3_to_geoseries(cells).to_numpy(),
        index=pd.Index(cells, name=REGIONS_INDEX),
        crs=WGS84_CRS,
    )
    features_gdf = gpd.GeoDataFrame(
        {"amenity": "cafe"},
        geometry=[Point(*h3.cell_to_latlng(cell)[::-1]) for cell in cells],
        index=pd.Index(range(len(cells)), name=FEATURES_INDEX),
        crs=WGS84_CRS,
    )
    joint_gdf = IntersectionJoiner().transform(regions_gdf, features_gdf)
    embedder = Hex2VecEmbedder(encoder_sizes=[4])
    with pytest.warns(UserWarning, match="lr_schedule='cosine'"):
        embedder.fit(
            regions_gdf,
            features_gdf,
            joint_gdf,
            H3Neighbourhood(regions_gdf),
            trainer_kwargs=TRAINER_KWARGS | {"max_epochs": 2},
        )
    assert embedder._model.lr_schedule == "cosine"  # type: ignore[union-attr]


def test_unknown_lr_schedule() -> None:
    """A misspelt schedule is an error, not a silent constant rate."""
    regions_gdf, features_gdf, joint_gdf = _test_case_gdfs()
    with pytest.raises(ValueError, match="lr_schedule"):
        Hex2VecEmbedder(encoder_sizes=[4]).fit(
            regions_gdf,
            features_gdf,
            joint_gdf,
            H3Neighbourhood(regions_gdf),
            lr_schedule="cosinus",  # type: ignore[arg-type]
        )


def test_spatial_validation_mask_any_regions() -> None:
    """Square regions (not H3): about 15% held out, in blocks of several regions."""
    from shapely.geometry import box

    from srai.embedders._base import spatial_validation_mask

    step = 0.003  # ~200-300 m squares
    regions_gdf = gpd.GeoDataFrame(
        geometry=[
            box(17.0 + i * step, 51.1 + j * step, 17.0 + (i + 1) * step, 51.1 + (j + 1) * step)
            for i in range(60)
            for j in range(60)
        ],
        crs="EPSG:4326",
    )
    mask = spatial_validation_mask(regions_gdf)
    assert mask is not None
    assert 0.05 < mask.mean() < 0.3
    # blocks: most held-out squares have a held-out square next to them
    grid = mask.reshape(60, 60)
    neighbours = np.zeros_like(grid)
    neighbours[1:] |= grid[:-1]
    neighbours[:-1] |= grid[1:]
    assert (neighbours[grid]).mean() > 0.8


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


def test_spatial_validation_mask_crs() -> None:
    """Projected regions give the same blocks as in degrees; regions without a CRS give none."""
    from shapely.geometry import box

    from srai.embedders._base import spatial_validation_mask

    step = 0.003
    regions_gdf = gpd.GeoDataFrame(
        geometry=[
            box(17.0 + i * step, 51.1 + j * step, 17.0 + (i + 1) * step, 51.1 + (j + 1) * step)
            for i in range(40)
            for j in range(40)
        ],
        crs="EPSG:4326",
    )
    mask = spatial_validation_mask(regions_gdf)
    assert mask is not None
    assert (spatial_validation_mask(regions_gdf.to_crs(3857)) == mask).all()
    assert spatial_validation_mask(regions_gdf.set_crs(None, allow_override=True)) is None
    arctic = regions_gdf.translate(yoff=34.5)  # north of 84°N, outside all UTM zones
    assert spatial_validation_mask(arctic) is None


def _cells_case(cells: list[str]) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Regions of the given H3 cells with one feature each."""
    import h3
    from shapely.geometry import Point

    from srai.constants import FEATURES_INDEX, REGIONS_INDEX, WGS84_CRS
    from srai.h3 import h3_to_geoseries
    from srai.joiners import IntersectionJoiner

    regions_gdf = gpd.GeoDataFrame(
        geometry=h3_to_geoseries(cells).to_numpy(),
        index=pd.Index(cells, name=REGIONS_INDEX),
        crs=WGS84_CRS,
    )
    features_gdf = gpd.GeoDataFrame(
        {"amenity": "cafe"},
        geometry=[Point(*h3.cell_to_latlng(cell)[::-1]) for cell in cells],
        index=pd.Index(range(len(cells)), name=FEATURES_INDEX),
        crs=WGS84_CRS,
    )
    return regions_gdf, features_gdf, IntersectionJoiner().transform(regions_gdf, features_gdf)


@pytest.mark.parametrize(  # type: ignore
    "held_out", ["isolated_cell", "group_far_regions", "all_training_pairs"]
)
def test_adaptive_falls_back_when_holdout_is_unusable(held_out: str, mocker: Any) -> None:
    """
    Unusable held-out blocks: all regions train with the cosine schedule.

    Blocks without validation pairs, or that leave training without negatives, would otherwise
    never lower the rate or fail the fit.
    """
    import h3

    near_size = {"isolated_cell": 3, "group_far_regions": 1, "all_training_pairs": 0}[held_out]
    near = list(h3.grid_disk("891e2040807ffff", near_size))
    far = list(h3.grid_disk(h3.cell_to_center_child(h3.cell_to_parent(near[0], 5), 9), 0))
    if held_out != "isolated_cell":
        far = list(h3.grid_disk(far[0], 3))  # a validation set with pairs and negatives
    cells = near + far
    regions_gdf, features_gdf, joint_gdf = _cells_case(cells)
    mocker.patch(
        "srai.embedders.hex2vec.embedder.spatial_validation_mask",
        return_value=regions_gdf.index.isin(far),
    )
    fit = mocker.patch("pytorch_lightning.Trainer.fit")
    embedder = Hex2VecEmbedder(encoder_sizes=[4])
    with pytest.warns(UserWarning, match="lr_schedule='cosine'"):
        embedder.fit(
            regions_gdf,
            features_gdf,
            joint_gdf,
            H3Neighbourhood(regions_gdf),
            trainer_kwargs=TRAINER_KWARGS | {"max_epochs": 2},
        )
    assert len(fit.call_args.args) == 2  # no validation loader
    assert len(fit.call_args.args[1].dataset._data) == len(cells)
    assert embedder._model.lr_schedule == "cosine"  # type: ignore[union-attr]
