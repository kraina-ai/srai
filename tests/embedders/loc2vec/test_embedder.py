"""Tests of Loc2VecEmbedder."""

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

from srai.constants import FEATURES_INDEX, REGIONS_INDEX, WGS84_CRS
from srai.embedders import Loc2VecEmbedder
from srai.embedders.loc2vec.model import Loc2VecModel
from srai.exceptions import ModelNotFitException
from srai.joiners import IntersectionJoiner
from srai.loaders.osm_loaders.filters import LOC2VEC_CHANNEL_GEOMETRY, LOC2VEC_CHANNELS
from srai.regionalizers import H3Regionalizer, SlippyMapRegionalizer
from tests.embedders.conftest import TRAINER_KWARGS
from tests.embedders.loc2vec.conftest import requires_renderer, square

FIT: dict[str, Any] = {
    "trainer_kwargs": {**TRAINER_KWARGS, "logger": False, "enable_checkpointing": False},
    "processes": 1,
}
SMALL: dict[str, Any] = {"batch_size": 4, "positives_per_location": 6, "positives_per_batch": 3}


@pytest.fixture(scope="module")  # type: ignore
def monaco(monaco_features_path: Path) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, Any]:
    """Get hexagons of a part of Monaco and the sea, features of Monaco and their joint."""
    area = gpd.GeoDataFrame(geometry=[box(7.418, 43.722, 7.432, 43.734)], crs=WGS84_CRS)
    regions = H3Regionalizer(resolution=9).transform(area)
    features = gpd.read_parquet(monaco_features_path).set_index(FEATURES_INDEX)
    return regions, features, IntersectionJoiner().transform(regions, features)


def test_channels() -> None:
    """Test if an embedder keeps its channels and refuses ones that do not match."""
    embedder = Loc2VecEmbedder()
    assert embedder.channels == LOC2VEC_CHANNELS
    assert embedder.channel_geometry == LOC2VEC_CHANNEL_GEOMETRY

    with pytest.raises(ValueError, match="same channels"):
        Loc2VecEmbedder(channels={"roads": {"highway": True}}, channel_geometry={"rail": "line"})


def test_not_fitted(tmp_path: Path) -> None:
    """Test if an embedder that is not fit refuses to embed and to be saved."""
    embedder = Loc2VecEmbedder()
    regions = gpd.GeoDataFrame(
        geometry=[square(0, 0, 100)], index=pd.Index(["a"], name=REGIONS_INDEX), crs=WGS84_CRS
    )
    with pytest.raises(ModelNotFitException):
        embedder.transform_from_geoparquet(regions, tmp_path / "features.parquet")
    with pytest.raises(ModelNotFitException):
        embedder.save(tmp_path / "embedder")


def test_save_and_load(tmp_path: Path) -> None:
    """Test if a saved embedder comes back with its model, channels and way of drawing."""
    channels = {"roads": {"highway": ["primary", "residential"]}, "shops": {"shop": True}}
    embedder = Loc2VecEmbedder(
        channels=channels,  # type: ignore[arg-type]
        channel_geometry={"roads": "line", "shops": "point"},
        tile_extent_meters=None,
        tile_size=64,
        embedding_size=8,
        line_widths={"roads": 3.0},
        pixel_encoding="uint8",
    )
    seed_everything(0)
    embedder._model = Loc2VecModel(in_channels=2, tile_size=64, embedding_size=8)
    embedder._is_fitted = True
    embedder.save(tmp_path / "embedder")

    config = json.loads((tmp_path / "embedder" / "config.json").read_text())
    assert config["embedder_config"]["channels"] == channels
    assert config["embedder_config"]["channel_geometry"] == {"roads": "line", "shops": "point"}
    assert config["embedder_config"]["line_widths"] == {"roads": 3.0, "shops": 1.5}
    assert config["model_config"]["in_channels"] == 2

    loaded = Loc2VecEmbedder.load(tmp_path / "embedder")
    assert loaded.channels == channels
    assert list(loaded.channel_geometry) == ["roads", "shops"]
    assert vars(loaded).keys() == vars(embedder).keys()
    for name, value in vars(embedder).items():
        if name != "_model":
            assert getattr(loaded, name) == value, name
    assert loaded._model is not None
    tiles = torch.rand(3, 2, 64, 64)
    assert torch.equal(loaded._model.eval()(tiles), embedder._model.eval()(tiles))


@requires_renderer  # type: ignore
def test_fit_transform_monaco(
    monaco: tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, Any],
    monaco_features_path: Path,
    tmp_path: Path,
) -> None:
    """Test an epoch on Monaco: repeatable embeddings from GeoDataFrames, a file and a load."""
    regions, features, joint = monaco

    seed_everything(0)
    embedder = Loc2VecEmbedder(**SMALL)
    embeddings = embedder.fit_transform(regions, features, joint, **FIT)

    assert embeddings.shape == (len(regions), 16)
    assert embeddings.index.equals(regions.index)
    assert embeddings.index.name == REGIONS_INDEX
    assert np.isfinite(embeddings.to_numpy()).all()
    # Hexagons of the sea have black tiles: they all get one embedding, others differ.
    assert 1 < len(embeddings.drop_duplicates()) < len(regions)

    # The fit model gives the same embeddings again, also when tiles are kept.
    again = embedder.transform(regions, features, joint, tile_store_path=tmp_path, processes=1)
    pd.testing.assert_frame_equal(again, embeddings, atol=1e-5)
    anchors = np.load(tmp_path / "anchors.npy")
    assert anchors.shape == (len(regions), 12, 128, 16)
    assert (tmp_path / "features.mbtiles").exists()
    assert 1 < anchors.any(axis=(1, 2, 3)).sum() < len(regions)

    # The same seed gives the same model, from GeoDataFrames in two steps and from a file.
    seed_everything(0)
    in_steps = Loc2VecEmbedder(**SMALL)
    in_steps.fit(regions, features, joint, **FIT)
    pd.testing.assert_frame_equal(
        in_steps.transform(regions, features, joint, processes=1), embeddings, atol=1e-5
    )
    seed_everything(0)
    from_file = Loc2VecEmbedder(**SMALL).fit_transform_from_geoparquet(
        regions, monaco_features_path, tile_store_path=tmp_path / "fit", **FIT
    )
    pd.testing.assert_frame_equal(from_file, embeddings, atol=1e-5)
    # Regions of the sea did not train: there are positives of the others only.
    positives = np.load(tmp_path / "fit" / "positives.npy", mmap_mode="r")
    assert len(positives) == 6 * anchors.any(axis=(1, 2, 3)).sum()

    embedder.save(tmp_path / "embedder")
    loaded = Loc2VecEmbedder.load(tmp_path / "embedder")
    pd.testing.assert_frame_equal(
        loaded.transform_from_geoparquet(regions, monaco_features_path, processes=1),
        embeddings,
        atol=1e-5,
    )

    with pytest.raises(ValueError, match="1st level of joint_gdf.index"):
        embedder.transform(regions.rename_axis("id"), features, joint)


@requires_renderer  # type: ignore
def test_fit_options(
    monaco: tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, Any], tmp_path: Path
) -> None:
    """Test bytes instead of bits, all regions, weighting by occupancy and too few regions."""
    regions, features, joint = monaco
    seed_everything(0)
    embedder = Loc2VecEmbedder(pixel_encoding="uint8", **SMALL)
    embeddings = embedder.fit_transform(
        regions,
        features,
        joint,
        min_occupancy=None,
        occupancy_weighting=True,
        tile_store_path=tmp_path,
        **FIT,
    )
    assert embeddings.shape == (len(regions), 16)
    assert np.isfinite(embeddings.to_numpy()).all()
    assert np.load(tmp_path / "anchors.npy", mmap_mode="r").shape == (len(regions), 12, 128, 128)
    assert len(np.load(tmp_path / "positives.npy", mmap_mode="r")) == 6 * len(regions)

    with pytest.raises(ValueError, match="two or more are needed"):
        Loc2VecEmbedder(**SMALL).fit(regions, features, joint, min_occupancy=0.9, **FIT)


@requires_renderer  # type: ignore
def test_tiles_of_slippy_map_regions(features_gdf: gpd.GeoDataFrame, tmp_path: Path) -> None:
    """Test if a tile without a fixed extent is the square of its region."""
    area = gpd.GeoDataFrame(geometry=[square(0, 0, 500)], crs=WGS84_CRS)
    regions = SlippyMapRegionalizer(zoom=16).transform(area)
    joint = IntersectionJoiner().transform(regions, features_gdf)
    channels = ["buildings", "roads_major", "water", "transport", "poi_civic"]

    seed_everything(0)
    embedder = Loc2VecEmbedder(
        channels={channel: LOC2VEC_CHANNELS[channel] for channel in channels},
        channel_geometry={channel: LOC2VEC_CHANNEL_GEOMETRY[channel] for channel in channels},
        tile_extent_meters=None,
        pixel_encoding="uint8",
        **SMALL,
    )
    embeddings = embedder.fit_transform(
        regions, features_gdf, joint, tile_store_path=tmp_path, **FIT
    )
    assert embeddings.shape == (len(regions), 16)

    # A tile of zoom 16 is 384 m wide here, 3 m per pixel: vector tiles of zoom 13 are needed,
    # and the building of 40 m is a square of 13 pixels in the tile of the region it lies in.
    anchors = np.load(tmp_path / "anchors.npy")
    assert anchors.shape == (len(regions), 5, 128, 128)
    buildings = anchors[:, 0].reshape(len(regions), -1).sum(axis=1) / 255
    assert buildings.sum() == pytest.approx((40 / 3.0) ** 2, rel=0.15)
    home = regions.index.get_loc(regions.index[regions.contains(square(0, 0, 1).centroid)][0])
    assert buildings[home] > 0.2 * buildings.sum()
    # The road crosses the whole area: every tile it passes shows a band from edge to edge.
    roads = anchors[:, 1].reshape(len(regions), -1).sum(axis=1) / 255
    assert roads.max() == pytest.approx(4 * 128, rel=0.1)
