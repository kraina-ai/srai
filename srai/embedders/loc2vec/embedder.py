"""
Loc2Vec Embedder.

This module contains the embedder of Loc2Vec [1].

References:
    1. https://sentiance.com/loc2vec-learning-location-embeddings-w-triplet-loss-networks
"""

import json
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional, Union, cast

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from srai._optional import import_optional_dependencies
from srai.constants import GEOMETRY_COLUMN
from srai.embedders import Embedder
from srai.embedders.loc2vec.dataset import Loc2VecDataset, render_training_tiles
from srai.embedders.loc2vec.model import Loc2VecModel
from srai.embedders.loc2vec.rendering import (
    DEFAULT_LINE_WIDTH,
    DOT_RADIUS,
    LINE_WIDTHS,
    TILE_EXTENT_METERS,
    TILE_SIZE,
    VECTOR_TILES_ZOOM,
    PixelEncoding,
    build_vector_tiles,
    render_tiles,
    view_zooms,
)
from srai.exceptions import ModelNotFitException
from srai.loaders.osm_loaders.filters import (
    LOC2VEC_CHANNEL_GEOMETRY,
    LOC2VEC_CHANNELS,
    GroupedOsmTagsFilter,
)

try:  # pragma: no cover
    from torch.utils.data import DataLoader

except ImportError:
    from srai.embedders._pytorch_stubs import DataLoader

_EARTH_RADIUS = 6378137  # of the sphere of Web Mercator, whose meters tiles are measured in


class Loc2VecEmbedder(Embedder):
    """
    Loc2Vec Embedder.

    Embeds a region with a convolutional network that looks at a picture of the map around it:
    a tile of 200 m with a channel per group of OpenStreetMap features [1]. The network is trained
    without labels on triplets: the tile of a location must lie closer to shifted and rotated
    tiles of the same location than to the tile of another one.

    Defaults are those of the post: the network of its Figure 12, the SoftPN loss, tiles of
    128 pixels and 12 channels, an embedding of 16 numbers, batches of 20 locations with 5 of
    their 20 positives each, random negatives of the batch. What the post leaves out is decided
    here and said so where it is decided: in `Loc2VecModel`, `positive_views`, `LINE_WIDTHS` and
    the arguments below. The channels themselves are a reconstruction, the post does not list
    them: see `LOC2VEC_CHANNELS`.

    Tiles are drawn by ml2drender, which requires Python 3.11 or newer.
    """

    def __init__(
        self,
        channels: Optional[GroupedOsmTagsFilter] = None,
        channel_geometry: Optional[dict[str, str]] = None,
        tile_extent_meters: Optional[float] = TILE_EXTENT_METERS,
        tile_size: int = TILE_SIZE,
        embedding_size: int = 16,
        batch_size: int = 20,
        positives_per_location: int = 20,
        positives_per_batch: int = 5,
        max_shift_meters: float = 80.0,
        input_dropout: float = 0.1,
        hidden_dropout: float = 0.1,
        channel_dropout: float = 0.2,
        embedding_norm_penalty: float = 0.0,
        line_widths: Optional[dict[str, float]] = None,
        dot_radius: float = DOT_RADIUS,
        pixel_encoding: PixelEncoding = "bits",
    ) -> None:
        """
        Initialize the Loc2VecEmbedder.

        Args:
            channels (Optional[GroupedOsmTagsFilter], optional): Tags of features of each channel.
                The embedder does not read tags: features come with a column per channel. It
                keeps the filter to load features with (`embedder.channels`) and saves it with
                the model. Defaults to None: `LOC2VEC_CHANNELS`.
            channel_geometry (Optional[dict[str, str]], optional): How each channel is drawn:
                `line`, `area`, `area+line` or `point`, in the order of channels of a tile.
                Defaults to None: `LOC2VEC_CHANNEL_GEOMETRY`.
            tile_extent_meters (Optional[float], optional): Side of the tile of a region on the
                ground, centered on the centroid of the region. With None a tile is the bounding
                square of its region, which is not in Loc2Vec: regions of
                `SlippyMapRegionalizer` are then drawn exactly, at a ground resolution that
                changes with latitude. Defaults to 200.
            tile_size (int, optional): Side of a tile in pixels. Defaults to 128.
            embedding_size (int, optional): Size of the embedding. Defaults to 16.
            batch_size (int, optional): Number of locations in a batch. Defaults to 20.
            positives_per_location (int, optional): Number of positives rendered of a location.
                Defaults to 20.
            positives_per_batch (int, optional): Number of positives of a location drawn into
                a batch: a batch has batch_size * positives_per_batch triplets. Defaults to 5.
            max_shift_meters (float, optional): The largest offset of a positive on an axis.
                Defaults to 80.
            input_dropout (float, optional): Probability of zeroing a channel of any input tile.
                Defaults to 0.1.
            hidden_dropout (float, optional): Probability of dropout in hidden layers. Not given
                in the post. Defaults to 0.1.
            channel_dropout (float, optional): Probability of disabling a channel of a positive.
                Not given in the post. Defaults to 0.2.
            embedding_norm_penalty (float, optional): Weight of the mean squared norm of
                embeddings, added to the loss. Not in Loc2Vec, where nothing limits the scale of
                embeddings: they grow for as long as training lasts. A penalty makes the scale
                settle. Defaults to 0: no penalty, as in the post.
            line_widths (Optional[dict[str, float]], optional): Widths of lines of channels in
                pixels, replacing those of `LINE_WIDTHS`. Not given in the post.
                Defaults to None.
            dot_radius (float, optional): Radius of dots of `point` channels in pixels. Not given
                in the post. Defaults to 2.5.
            pixel_encoding (PixelEncoding, optional): How rendered tiles are kept and shown to
                the model. `bits`: a pixel is drawn or not, in an eighth of the space. `uint8`:
                edges of lines and dots keep their antialiased shades. Not given in the post.
                Defaults to "bits".

        Raises:
            ValueError: If `channels` and `channel_geometry` do not name the same channels.
        """
        import_optional_dependencies(
            dependency_group="torch", modules=["torch", "pytorch_lightning"]
        )
        self.channels = LOC2VEC_CHANNELS if channels is None else channels
        self.channel_geometry = (
            LOC2VEC_CHANNEL_GEOMETRY if channel_geometry is None else channel_geometry
        )
        if set(self.channels) != set(self.channel_geometry):
            raise ValueError(
                "channels and channel_geometry must have the same channels, not"
                f" {sorted(self.channels)} and {sorted(self.channel_geometry)}."
            )
        self._tile_extent_meters = tile_extent_meters
        self._tile_size = tile_size
        self._embedding_size = embedding_size
        self._batch_size = batch_size
        self._positives_per_location = positives_per_location
        self._positives_per_batch = positives_per_batch
        self._max_shift_meters = max_shift_meters
        self._input_dropout = input_dropout
        self._hidden_dropout = hidden_dropout
        self._channel_dropout = channel_dropout
        self._embedding_norm_penalty = embedding_norm_penalty
        # Widths of all channels, so that a saved model does not depend on later defaults.
        widths = {**LINE_WIDTHS, **(line_widths or {})}
        self._line_widths = {
            channel: widths.get(channel, DEFAULT_LINE_WIDTH) for channel in self.channel_geometry
        }
        self._dot_radius = dot_radius
        self._pixel_encoding: PixelEncoding = pixel_encoding

        self._model: Optional[Loc2VecModel] = None
        self._is_fitted = False

    def transform(
        self,
        regions_gdf: gpd.GeoDataFrame,
        features_gdf: gpd.GeoDataFrame,
        joint_gdf: gpd.GeoDataFrame,
        tile_store_path: Optional[Union[str, Path]] = None,
        processes: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Create region embeddings.

        Args:
            regions_gdf (gpd.GeoDataFrame): Region indexes and geometries.
            features_gdf (gpd.GeoDataFrame): Feature indexes, geometries and a column per
                channel, not null in rows of features of the channel, as loaded by
                `OSMPbfLoader` with `embedder.channels`.
            joint_gdf (gpd.GeoDataFrame): Joiner result with region-feature multi-index. Only its
                index is validated: a tile shows all features around a region, joined or not.
            tile_store_path (Optional[Union[str, Path]], optional): Directory that keeps
                rendered tiles (`anchors.npy`) and vector tiles (`features.mbtiles`).
                Defaults to None: a temporary directory, deleted afterwards.
            processes (Optional[int], optional): Number of rendering processes.
                Defaults to None: the number of CPUs.

        Returns:
            pd.DataFrame: Region embeddings.

        Raises:
            ModelNotFitException: If the model is not fit.
            ValueError: If indexes of the GeoDataFrames do not match.
        """
        self._validate_indexes(regions_gdf, features_gdf, joint_gdf)
        with self._features_file(features_gdf) as features_path:
            return self.transform_from_geoparquet(
                regions_gdf, features_path, tile_store_path, processes
            )

    def transform_from_geoparquet(
        self,
        regions_gdf: gpd.GeoDataFrame,
        features_path: Union[str, Path],
        tile_store_path: Optional[Union[str, Path]] = None,
        processes: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Create region embeddings from a file of features.

        Args:
            regions_gdf (gpd.GeoDataFrame): Region indexes and geometries.
            features_path (Union[str, Path]): GeoParquet file with a `geometry` column in WGS84
                and a column per channel, as made by `OSMPbfLoader.load_to_geoparquet` with
                `embedder.channels`. Features are not read into memory.
            tile_store_path (Optional[Union[str, Path]], optional): As in `transform`.
            processes (Optional[int], optional): As in `transform`.

        Returns:
            pd.DataFrame: Region embeddings.

        Raises:
            ModelNotFitException: If the model is not fit.
        """
        self._check_is_fitted()
        with self._tile_store(tile_store_path) as directory:
            mbtiles_path, render_arguments = self._prepare_tiles(
                regions_gdf, features_path, directory, processes
            )
            centers = render_arguments.pop("centers")
            anchors = render_tiles(
                mbtiles_path, centers, out=directory / "anchors.npy", **render_arguments
            )
            return self._embed(regions_gdf, anchors)

    def fit(
        self,
        regions_gdf: gpd.GeoDataFrame,
        features_gdf: gpd.GeoDataFrame,
        joint_gdf: gpd.GeoDataFrame,
        min_occupancy: Optional[float] = 0.0,
        occupancy_weighting: bool = False,
        learning_rate: float = 0.001,
        trainer_kwargs: Optional[dict[str, Any]] = None,
        tile_store_path: Optional[Union[str, Path]] = None,
        processes: Optional[int] = None,
    ) -> None:
        """
        Fit the model to the data.

        Training locations are centroids of regions. An anchor and `positives_per_location`
        positives of each are rendered once, before training, and read from disk during it:
        about 0.5 MB per location as `bits`, 4 MB as `uint8`.

        Args:
            regions_gdf (gpd.GeoDataFrame): Region indexes and geometries.
            features_gdf (gpd.GeoDataFrame): Feature indexes, geometries and a column per
                channel, not null in rows of features of the channel, as loaded by
                `OSMPbfLoader` with `embedder.channels`.
            joint_gdf (gpd.GeoDataFrame): Joiner result with region-feature multi-index. Only its
                index is validated: a tile shows all features around a region, joined or not.
            min_occupancy (Optional[float], optional): Regions train only if a larger share of
                pixels of their tile is drawn. Not in Loc2Vec, whose locations were visited
                places. Defaults to 0: regions with empty tiles are left out. None keeps all.
            occupancy_weighting (bool, optional): Draw locations of an epoch in proportion to
                the share of drawn pixels of their tiles, with replacement, which favours dense
                areas. Not in Loc2Vec. Defaults to False: every location once, in random order.
            learning_rate (float, optional): Learning rate. Defaults to 0.001.
            trainer_kwargs (Optional[dict[str, Any]], optional): Trainer kwargs.
                This is where the number of epochs can be set. Defaults to None.
            tile_store_path (Optional[Union[str, Path]], optional): Directory that keeps
                rendered tiles (`anchors.npy`, `positives.npy`) and vector tiles
                (`features.mbtiles`). Defaults to None: a temporary directory, deleted
                afterwards.
            processes (Optional[int], optional): Number of rendering processes.
                Defaults to None: the number of CPUs.

        Raises:
            ValueError: If indexes of the GeoDataFrames do not match.
            ValueError: If fewer than two regions are left to train on.
        """
        self._validate_indexes(regions_gdf, features_gdf, joint_gdf)
        with self._features_file(features_gdf) as features_path:
            self._fit(
                regions_gdf,
                features_path,
                min_occupancy=min_occupancy,
                occupancy_weighting=occupancy_weighting,
                learning_rate=learning_rate,
                trainer_kwargs=trainer_kwargs,
                tile_store_path=tile_store_path,
                processes=processes,
            )

    def fit_transform(
        self,
        regions_gdf: gpd.GeoDataFrame,
        features_gdf: gpd.GeoDataFrame,
        joint_gdf: gpd.GeoDataFrame,
        min_occupancy: Optional[float] = 0.0,
        occupancy_weighting: bool = False,
        learning_rate: float = 0.001,
        trainer_kwargs: Optional[dict[str, Any]] = None,
        tile_store_path: Optional[Union[str, Path]] = None,
        processes: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Fit the model to the data and create region embeddings.

        Tiles of regions are rendered once, for both.

        Args:
            regions_gdf (gpd.GeoDataFrame): Region indexes and geometries.
            features_gdf (gpd.GeoDataFrame): Feature indexes, geometries and a column per
                channel, as in `fit`.
            joint_gdf (gpd.GeoDataFrame): Joiner result with region-feature multi-index, as in
                `fit`.
            min_occupancy (Optional[float], optional): As in `fit`. Defaults to 0.
            occupancy_weighting (bool, optional): As in `fit`. Defaults to False.
            learning_rate (float, optional): Learning rate. Defaults to 0.001.
            trainer_kwargs (Optional[dict[str, Any]], optional): Trainer kwargs.
                This is where the number of epochs can be set. Defaults to None.
            tile_store_path (Optional[Union[str, Path]], optional): As in `fit`.
            processes (Optional[int], optional): As in `fit`.

        Returns:
            pd.DataFrame: Region embeddings, also of regions that were left out of training.

        Raises:
            ValueError: If indexes of the GeoDataFrames do not match.
            ValueError: If fewer than two regions are left to train on.
        """
        self._validate_indexes(regions_gdf, features_gdf, joint_gdf)
        with self._features_file(features_gdf) as features_path:
            return self._fit(
                regions_gdf,
                features_path,
                transform=True,
                min_occupancy=min_occupancy,
                occupancy_weighting=occupancy_weighting,
                learning_rate=learning_rate,
                trainer_kwargs=trainer_kwargs,
                tile_store_path=tile_store_path,
                processes=processes,
            )

    def fit_from_geoparquet(
        self,
        regions_gdf: gpd.GeoDataFrame,
        features_path: Union[str, Path],
        **fit_arguments: Any,
    ) -> None:
        """
        Fit the model to a file of features.

        Args:
            regions_gdf (gpd.GeoDataFrame): Region indexes and geometries.
            features_path (Union[str, Path]): GeoParquet file with a `geometry` column in WGS84
                and a column per channel, as made by `OSMPbfLoader.load_to_geoparquet` with
                `embedder.channels`. Features are not read into memory.
            **fit_arguments (Any): Other arguments of `fit`.

        Raises:
            ValueError: If fewer than two regions are left to train on.
        """
        self._fit(regions_gdf, features_path, **fit_arguments)

    def fit_transform_from_geoparquet(
        self,
        regions_gdf: gpd.GeoDataFrame,
        features_path: Union[str, Path],
        **fit_arguments: Any,
    ) -> pd.DataFrame:
        """
        Fit the model to a file of features and create region embeddings.

        Args:
            regions_gdf (gpd.GeoDataFrame): Region indexes and geometries.
            features_path (Union[str, Path]): GeoParquet file of features, as in
                `fit_from_geoparquet`.
            **fit_arguments (Any): Other arguments of `fit`.

        Returns:
            pd.DataFrame: Region embeddings, also of regions that were left out of training.

        Raises:
            ValueError: If fewer than two regions are left to train on.
        """
        return self._fit(regions_gdf, features_path, transform=True, **fit_arguments)

    def _fit(
        self,
        regions_gdf: gpd.GeoDataFrame,
        features_path: Union[str, Path],
        transform: bool = False,
        min_occupancy: Optional[float] = 0.0,
        occupancy_weighting: bool = False,
        learning_rate: float = 0.001,
        trainer_kwargs: Optional[dict[str, Any]] = None,
        tile_store_path: Optional[Union[str, Path]] = None,
        processes: Optional[int] = None,
    ) -> Optional[pd.DataFrame]:
        import pytorch_lightning as pl
        import torch
        from torch.utils.data import WeightedRandomSampler

        with self._tile_store(tile_store_path) as directory:
            mbtiles_path, render_arguments = self._prepare_tiles(
                regions_gdf, features_path, directory, processes
            )
            anchors, positives, locations, occupancy = render_training_tiles(
                mbtiles_path,
                directory=directory,
                positives_per_location=self._positives_per_location,
                max_shift_meters=self._max_shift_meters,
                min_occupancy=min_occupancy,
                # Drawn from the generator of PyTorch: seed_everything makes tiles repeatable.
                seed=int(torch.randint(2**31 - 1, (1,)).item()),
                **render_arguments,
            )
            if len(locations) < 2:
                raise ValueError(
                    f"{len(locations)} of {len(regions_gdf)} regions have anything drawn in their"
                    " tiles: two or more are needed, negatives are tiles of other regions."
                )
            dataset = Loc2VecDataset(
                anchors, positives, locations, self._positives_per_batch, self._pixel_encoding
            )
            sampler = (
                WeightedRandomSampler(occupancy[locations].tolist(), len(locations))
                if occupancy_weighting
                else None
            )
            dataloader = DataLoader(
                dataset,
                batch_size=self._batch_size,
                shuffle=sampler is None,
                sampler=sampler,
                # A last batch of one location would have no negative.
                drop_last=len(dataset) % self._batch_size == 1,
            )

            if self._model is None:
                self._model = Loc2VecModel(
                    in_channels=len(self.channel_geometry),
                    tile_size=self._tile_size,
                    embedding_size=self._embedding_size,
                    input_dropout=self._input_dropout,
                    hidden_dropout=self._hidden_dropout,
                    channel_dropout=self._channel_dropout,
                    learning_rate=learning_rate,
                    embedding_norm_penalty=self._embedding_norm_penalty,
                )
            trainer = pl.Trainer(**self._prepare_trainer_kwargs(trainer_kwargs))
            trainer.fit(self._model, dataloader)
            self._is_fitted = True

            return self._embed(regions_gdf, anchors) if transform else None

    def _prepare_tiles(
        self,
        regions_gdf: gpd.GeoDataFrame,
        features_path: Union[str, Path],
        directory: Path,
        processes: Optional[int],
    ) -> tuple[Path, dict[str, Any]]:
        """Write vector tiles of features and return them with arguments of `render_tiles`."""
        geometries = regions_gdf.geometry.to_numpy()
        meters_per_pixel: Union[float, np.ndarray]
        if self._tile_extent_meters is not None:
            centers = shapely.get_coordinates(shapely.centroid(geometries))
            meters_per_pixel = self._tile_extent_meters / self._tile_size
        else:
            west, south, east, north = shapely.bounds(geometries).T
            centers = np.column_stack([(west + east) / 2, (south + north) / 2])
            width = np.radians(east - west) * _EARTH_RADIUS * np.cos(np.radians(centers[:, 1]))
            height = np.radians(north - south) * _EARTH_RADIUS
            meters_per_pixel = np.maximum(width, height) / self._tile_size

        # Views draw vector tiles of their zoom or a lower one: of the coarsest view, which
        # is zoom 14 for tiles of 200 m up to 70 degrees of latitude. Positives lie at other
        # latitudes than their regions, which changes their zoom by less than the 0.01 left.
        zoom = int(np.floor(view_zooms(centers[:, 1], meters_per_pixel).min() - 0.01))
        mbtiles_path = build_vector_tiles(
            features_path,
            directory / "features.mbtiles",
            self.channel_geometry,
            zoom=min(zoom, VECTOR_TILES_ZOOM),
        )
        return mbtiles_path, {
            "centers": centers,
            "channel_geometry": self.channel_geometry,
            "meters_per_pixel": meters_per_pixel,
            "tile_size": self._tile_size,
            "line_widths": self._line_widths,
            "dot_radius": self._dot_radius,
            "pixel_encoding": self._pixel_encoding,
            "processes": processes,
        }

    def _embed(self, regions_gdf: gpd.GeoDataFrame, anchors: np.ndarray) -> pd.DataFrame:
        import torch

        model: Loc2VecModel = self._model  # type: ignore[assignment]
        dataset = Loc2VecDataset(anchors, pixel_encoding=self._pixel_encoding)
        model.eval()
        with torch.no_grad():
            embeddings = [
                model(batch.to(model.device)).cpu().numpy()
                for batch in DataLoader(dataset, batch_size=256)
            ]
        model.train()
        return pd.DataFrame(np.concatenate(embeddings), index=regions_gdf.index)

    @contextmanager
    def _features_file(self, features_gdf: gpd.GeoDataFrame) -> Iterator[Path]:
        """Write geometries and channels of features to a temporary GeoParquet file."""
        columns = [channel for channel in self.channel_geometry if channel in features_gdf.columns]
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            path = Path(directory) / "features.parquet"
            features_gdf[[GEOMETRY_COLUMN, *columns]].to_parquet(path)
            yield path

    @contextmanager
    def _tile_store(self, tile_store_path: Optional[Union[str, Path]]) -> Iterator[Path]:
        if tile_store_path is not None:
            Path(tile_store_path).mkdir(parents=True, exist_ok=True)
            yield Path(tile_store_path)
        else:
            # Windows does not delete files that are still memory-mapped: they are left to it.
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
                yield Path(directory)

    def _check_is_fitted(self) -> None:
        if not self._is_fitted or self._model is None:
            raise ModelNotFitException("Model not fitted. Call fit() or fit_transform() first.")

    def _prepare_trainer_kwargs(self, trainer_kwargs: Optional[dict[str, Any]]) -> dict[str, Any]:
        if trainer_kwargs is None:
            trainer_kwargs = {}
        if "max_epochs" not in trainer_kwargs:
            trainer_kwargs["max_epochs"] = 10
        return trainer_kwargs

    def save(self, path: Union[Path, str]) -> None:
        """
        Save the model to a directory.

        Args:
            path (Union[Path, str]): Path to the directory.

        Raises:
            ModelNotFitException: If the model is not fit.
        """
        self._check_is_fitted()
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        model: Loc2VecModel = self._model  # type: ignore[assignment]
        model.save(path / "model.pt")
        config = {
            "model_config": model.get_config(),
            "embedder_config": {
                "channels": self.channels,
                "channel_geometry": self.channel_geometry,
                "tile_extent_meters": self._tile_extent_meters,
                "tile_size": self._tile_size,
                "embedding_size": self._embedding_size,
                "batch_size": self._batch_size,
                "positives_per_location": self._positives_per_location,
                "positives_per_batch": self._positives_per_batch,
                "max_shift_meters": self._max_shift_meters,
                "input_dropout": self._input_dropout,
                "hidden_dropout": self._hidden_dropout,
                "channel_dropout": self._channel_dropout,
                "embedding_norm_penalty": self._embedding_norm_penalty,
                "line_widths": self._line_widths,
                "dot_radius": self._dot_radius,
                "pixel_encoding": self._pixel_encoding,
            },
        }
        with (path / "config.json").open("w") as f:
            json.dump(config, f, ensure_ascii=False, indent=4)

    @classmethod
    def load(cls, path: Union[Path, str]) -> "Loc2VecEmbedder":
        """
        Load the model from a directory.

        Args:
            path (Union[Path, str]): Path to the directory.

        Returns:
            Loc2VecEmbedder: The saved embedder, with its channels and its way of drawing tiles.
        """
        path = Path(path)
        with (path / "config.json").open("r") as f:
            config = json.load(f)
        embedder = cls(**config["embedder_config"])
        embedder._model = cast(
            "Loc2VecModel", Loc2VecModel.load(path / "model.pt", **config["model_config"])
        )
        embedder._is_fitted = True
        return embedder
