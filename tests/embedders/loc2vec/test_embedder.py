"""Tests of Loc2VecEmbedder, on tiles of a vector tile of Monaco."""

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import torch
from pytorch_lightning import seed_everything
from shapely.geometry import box

from srai.constants import REGIONS_INDEX, WGS84_CRS
from srai.embedders import Loc2VecEmbedder
from srai.embedders.loc2vec import Loc2VecTileRenderer
from srai.embedders.loc2vec.model import Loc2VecModel
from srai.embedders.loc2vec.rendering import encode_tile
from srai.exceptions import ModelNotFitException
from srai.regionalizers import H3Regionalizer
from tests.embedders.conftest import TRAINER_KWARGS
from tests.embedders.loc2vec.conftest import MONACO_SHORTBREAD, requires_renderer

FIT: dict[str, Any] = {
    "trainer_kwargs": {**TRAINER_KWARGS, "logger": False, "enable_checkpointing": False}
}
SMALL: dict[str, Any] = {"batch_size": 4, "positives_per_batch": 3}


@pytest.fixture(scope="module")  # type: ignore
def monaco_tiles() -> gpd.GeoDataFrame:
    """Get tiles of hexagons of the south of Monte Carlo and the sea, with 6 positives each."""
    area = gpd.GeoDataFrame(geometry=[box(7.429, 43.726, 7.446, 43.738)], crs=WGS84_CRS)
    regions = H3Regionalizer(resolution=9).transform(area)
    renderer = Loc2VecTileRenderer(MONACO_SHORTBREAD, positives_per_location=6)
    return renderer.transform(regions, seed=0, processes=1)


def test_not_fitted(tmp_path: Path) -> None:
    """Test if an embedder that is not fit refuses to embed and to be saved."""
    embedder = Loc2VecEmbedder()
    tiles = pd.DataFrame(
        {"tile": [encode_tile(np.zeros((12, 128, 16), np.uint8))]},
        index=pd.Index(["a"], name=REGIONS_INDEX),
    )
    with pytest.raises(ModelNotFitException):
        embedder.transform(tiles)
    with pytest.raises(ModelNotFitException):
        embedder.save(tmp_path / "embedder")


def test_save_and_load(tmp_path: Path) -> None:
    """Test if a saved embedder comes back with its model and settings."""
    embedder = Loc2VecEmbedder(embedding_size=8, batch_size=4, embedding_norm_penalty=0.01)
    seed_everything(0)
    embedder._model = Loc2VecModel(in_channels=2, tile_size=64, embedding_size=8)
    embedder._is_fitted = True
    embedder.save(tmp_path / "embedder")

    config = json.loads((tmp_path / "embedder" / "config.json").read_text())
    assert config["embedder_config"]["embedding_norm_penalty"] == 0.01
    assert config["model_config"]["in_channels"] == 2

    loaded = Loc2VecEmbedder.load(tmp_path / "embedder")
    assert vars(loaded).keys() == vars(embedder).keys()
    for name, value in vars(embedder).items():
        if name != "_model":
            assert getattr(loaded, name) == value, name
    assert loaded._model is not None
    tiles = torch.rand(3, 2, 64, 64)
    assert torch.equal(loaded._model.eval()(tiles), embedder._model.eval()(tiles))


@requires_renderer  # type: ignore
def test_fit_transform_monaco(monaco_tiles: gpd.GeoDataFrame, tmp_path: Path) -> None:
    """Test an epoch on Monaco: repeatable embeddings, in one step or two, and after a load."""
    seed_everything(0)
    embedder = Loc2VecEmbedder(**SMALL)
    embeddings = embedder.fit_transform(monaco_tiles, **FIT)

    assert embeddings.shape == (len(monaco_tiles), 16)
    assert embeddings.index.equals(monaco_tiles.index)
    assert embeddings.index.name == REGIONS_INDEX
    assert np.isfinite(embeddings.to_numpy()).all()
    # Hexagons of the open sea have the same tile: they all get one embedding, others differ.
    assert 1 < len(embeddings.drop_duplicates()) < len(monaco_tiles)

    # The fit model gives the same embeddings again, also of tiles without positives.
    pd.testing.assert_frame_equal(
        embedder.transform(monaco_tiles.drop(columns="positives")), embeddings, atol=1e-5
    )

    # The same seed gives the same model in two steps.
    seed_everything(0)
    in_steps = Loc2VecEmbedder(**SMALL)
    in_steps.fit(monaco_tiles, **FIT)
    pd.testing.assert_frame_equal(in_steps.transform(monaco_tiles), embeddings, atol=1e-5)

    embedder.save(tmp_path / "embedder")
    loaded = Loc2VecEmbedder.load(tmp_path / "embedder")
    pd.testing.assert_frame_equal(loaded.transform(monaco_tiles), embeddings, atol=1e-5)

    with pytest.raises(ValueError, match="must be of shape"):
        embedder.transform(pd.DataFrame({"tile": [encode_tile(np.zeros((5, 64, 8), np.uint8))]}))
    assert embedder.transform(monaco_tiles.iloc[:0]).shape == (0, 16)


@requires_renderer  # type: ignore
def test_fit_options(monaco_tiles: gpd.GeoDataFrame) -> None:
    """Test all regions, weighting by occupancy, frames of cities, too few regions, no positives."""
    seed_everything(0)
    embedder = Loc2VecEmbedder(**SMALL)
    embeddings = embedder.fit_transform(
        monaco_tiles, min_occupancy=None, occupancy_weighting=True, **FIT
    )
    assert embeddings.shape == (len(monaco_tiles), 16)
    assert np.isfinite(embeddings.to_numpy()).all()

    # Frames of two "cities": batches of one each, embeddings of both one after another.
    halves = [monaco_tiles.iloc[::2], monaco_tiles.iloc[1::2]]
    embeddings = Loc2VecEmbedder(**SMALL).fit_transform(halves, **FIT)
    assert embeddings.index.equals(pd.concat(halves).index)

    with pytest.raises(ValueError, match="two or more are needed"):
        Loc2VecEmbedder(**SMALL).fit(monaco_tiles, min_occupancy=0.9, **FIT)
    with pytest.raises(ValueError, match="needs positives"):
        Loc2VecEmbedder(**SMALL).fit(monaco_tiles.drop(columns="positives"), **FIT)
