"""
Loc2Vec Embedder.

This module contains the embedder of Loc2Vec [1].

References:
    1. https://sentiance.com/loc2vec-learning-location-embeddings-w-triplet-loss-networks
"""

import json
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Optional, Union, cast

import geopandas as gpd
import numpy as np
import pandas as pd

from srai._optional import import_optional_dependencies
from srai.embedders import Embedder
from srai.embedders._base import (
    ADAPTIVE_MAX_EPOCHS,
    adaptive_lr_callback,
    spatial_validation_mask,
)
from srai.embedders.loc2vec.dataset import GroupBatchSampler, Loc2VecDataset
from srai.embedders.loc2vec.model import Loc2VecModel
from srai.embedders.loc2vec.rendering import decode_tile
from srai.exceptions import ModelNotFitException

try:  # pragma: no cover
    from torch.utils.data import DataLoader

except ImportError:
    from srai.embedders._pytorch_stubs import DataLoader


class Loc2VecEmbedder(Embedder):
    """
    Loc2Vec Embedder.

    Embeds a region with a convolutional network that looks at a picture of the map around it:
    a tile of 200 m with a channel per group of OpenStreetMap features [1], as drawn by
    `Loc2VecTileRenderer`. The network is trained without labels on triplets: the tile of
    a location must lie closer to shifted and rotated tiles of the same location than to the tile
    of another one.

    Defaults are those of the post: the network of its Figure 12, the SoftPN loss, an embedding of
    16 numbers, batches of 20 locations with 5 of their 20 positives each, random negatives of the
    batch. What the post leaves out is decided here and said so where it is decided: in
    `Loc2VecModel`, `positive_views`, `SHORTBREAD_CHANNELS` and the arguments below.
    """

    def __init__(
        self,
        embedding_size: int = 16,
        batch_size: int = 20,
        positives_per_batch: int = 5,
        input_dropout: float = 0.1,
        hidden_dropout: float = 0.1,
        channel_dropout: float = 0.2,
        embedding_norm_penalty: float = 0.0,
        normalize_embeddings: bool = False,
        temperature: float = 0.1,
    ) -> None:
        """
        Initialize the Loc2VecEmbedder.

        Args:
            embedding_size (int, optional): Size of the embedding. Defaults to 16.
            batch_size (int, optional): Number of locations in a batch. Defaults to 20.
            positives_per_batch (int, optional): Number of positives of a location drawn into
                a batch: a batch has batch_size * positives_per_batch triplets. Defaults to 5.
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
            normalize_embeddings (bool, optional): Scale embeddings to a length of 1, as
                AlphaEarth Foundations does: their values are then between -1 and 1. Not in
                Loc2Vec. It fixes their scale instead of the penalty. Defaults to False.
            temperature (float, optional): Divisor of distances of normalized embeddings in
                SoftPN. An implementation decision, see `Loc2VecModel`. Defaults to 0.1.
        """
        import_optional_dependencies(
            dependency_group="torch", modules=["torch", "pytorch_lightning"]
        )
        self._embedding_size = embedding_size
        self._batch_size = batch_size
        self._positives_per_batch = positives_per_batch
        self._input_dropout = input_dropout
        self._hidden_dropout = hidden_dropout
        self._channel_dropout = channel_dropout
        self._embedding_norm_penalty = embedding_norm_penalty
        self._normalize_embeddings = normalize_embeddings
        self._temperature = temperature

        self._model: Optional[Loc2VecModel] = None
        self._is_fitted = False

    def transform(self, tiles_gdf: pd.DataFrame) -> pd.DataFrame:  # type: ignore[override]
        """
        Create region embeddings.

        Args:
            tiles_gdf (pd.DataFrame): Tiles of regions, as of `Loc2VecTileRenderer`, with
                a `tile` column, drawn as the tiles the model was trained on.

        Returns:
            pd.DataFrame: Region embeddings, with the index of tiles_gdf.

        Raises:
            ModelNotFitException: If the model is not fit.
            ValueError: If tiles are of another shape than those the model was trained on.
        """
        self._check_is_fitted()
        import torch

        model: Loc2VecModel = self._model  # type: ignore[assignment]
        if len(tiles_gdf):
            shape = decode_tile(tiles_gdf["tile"].iloc[0]).shape
            trained = (model.in_channels, model.tile_size, model.tile_size)
            if shape != trained:
                raise ValueError(f"Tiles must be of shape {trained}, as in training, not {shape}.")
        dataset = Loc2VecDataset(tiles_gdf["tile"].to_numpy())
        model.eval()
        with torch.no_grad():
            embeddings = [
                model(batch.to(model.device)).cpu().numpy()
                for batch in DataLoader(dataset, batch_size=256)
            ]
        model.train()
        return pd.DataFrame(
            np.concatenate(embeddings) if embeddings else np.empty((0, self._embedding_size)),
            index=tiles_gdf.index,
        )

    def fit(
        self,
        tiles_gdf: Union[pd.DataFrame, Sequence[pd.DataFrame]],
        min_occupancy: Optional[float] = 0.0,
        occupancy_weighting: bool = False,
        learning_rate: float = 0.001,
        trainer_kwargs: Optional[dict[str, Any]] = None,
    ) -> None:
        """
        Fit the model to tiles of regions.

        Training runs on its own until the embedding settles; not in Loc2Vec, which trained for
        two weeks with no stopping rule it describes. 15% of the regions of every frame are held
        out for validation in blocks of H3 cells three resolutions coarser than the regions, so
        they do not neighbour training regions. Their loss is SoftPN with their first
        `positives_per_batch` positives and fixed negatives. The learning rate halves when it
        stops improving and training stops once the rate is at 1% of `learning_rate`. Without
        a validation set (too few regions, or tiles without geometry and CRS) it trains on all
        regions at a constant rate for `max_epochs` (default 10) and warns.

        To train with another schedule, train `Loc2VecModel` directly.

        Args:
            tiles_gdf (Union[pd.DataFrame, Sequence[pd.DataFrame]]): Tiles of regions with their
                positives, as of `Loc2VecTileRenderer`: columns `tile`, `positives` and
                `occupancy`. Or a sequence of such frames, such as one per city: every batch is
                then of one frame, so negatives of a location are of its own city. Not in Loc2Vec,
                which trained on one area. A concatenated frame mixes cities in batches instead.
            min_occupancy (Optional[float], optional): Regions train only if a larger share of
                pixels of their tile is drawn. Not in Loc2Vec, whose locations were visited
                places. Defaults to 0: regions with empty tiles are left out. None keeps all.
            occupancy_weighting (bool, optional): Draw locations of an epoch in proportion to
                the share of drawn pixels of their tiles, with replacement, which favours dense
                areas. Not in Loc2Vec. Defaults to False: every location once, in random order.
            learning_rate (float, optional): Learning rate, also of a model trained before.
                Defaults to 0.001.
            trainer_kwargs (Optional[dict[str, Any]], optional): Trainer kwargs. `max_epochs`
                (default 100) is only an upper bound: training stops on its own (see above).
                Defaults to None.

        Raises:
            ValueError: If tiles have no positives.
            ValueError: If no frame has two regions left to train on.
        """
        import pytorch_lightning as pl
        from torch.utils.data import ConcatDataset

        frames = [tiles_gdf] if isinstance(tiles_gdf, pd.DataFrame) else list(tiles_gdf)
        if any("positives" not in frame.columns for frame in frames):
            raise ValueError(
                "Training needs positives of tiles: draw them with positives_per_location > 0."
            )
        threshold = -1 if min_occupancy is None else min_occupancy
        frames = [frame[frame["occupancy"].to_numpy() > threshold] for frame in frames]
        if max(len(frame) for frame in frames) < 2:
            raise ValueError(
                f"At most {max(len(frame) for frame in frames)} regions of a frame have more than"
                f" {min_occupancy} of their tiles drawn: two or more are needed, negatives are"
                " tiles of other regions of the frame."
            )

        is_validation = self._validation_mask(frames)
        if is_validation is None:
            warnings.warn(
                "No spatial validation set (too few regions, or tiles without geometry and CRS):"
                " training on all regions at a constant learning rate for max_epochs"
                " (default 10).",
                stacklevel=2,
            )
            train_frames, validation_frames = frames, []
        else:
            train_frames = [frame[~held] for frame, held in zip(frames, is_validation)]
            validation_frames = [frame[held] for frame, held in zip(frames, is_validation)]

        def dataset(frame: pd.DataFrame, validation: bool = False) -> Loc2VecDataset:
            positives = frame["positives"].to_numpy()
            if validation:  # the first ones, all of them in every validation
                positives = [list(p)[: self._positives_per_batch] for p in positives]
            return Loc2VecDataset(frame["tile"].to_numpy(), positives, self._positives_per_batch)

        datasets = [dataset(frame) for frame in train_frames]
        weights = (
            np.concatenate([frame["occupancy"].to_numpy() for frame in train_frames]).tolist()
            if occupancy_weighting
            else None
        )
        train_loader = DataLoader(
            ConcatDataset(datasets),
            batch_sampler=GroupBatchSampler([len(d) for d in datasets], self._batch_size, weights),
        )

        if self._model is None:
            first = next(dataset for dataset in datasets if len(dataset))
            channels, tile_size, _ = decode_tile(first._tiles[0]).shape
            self._model = Loc2VecModel(
                in_channels=channels,
                tile_size=tile_size,
                embedding_size=self._embedding_size,
                input_dropout=self._input_dropout,
                hidden_dropout=self._hidden_dropout,
                channel_dropout=self._channel_dropout,
                learning_rate=learning_rate,
                embedding_norm_penalty=self._embedding_norm_penalty,
                normalize_embeddings=self._normalize_embeddings,
                temperature=self._temperature,
            )
        self._model.learning_rate = learning_rate  # also of a model trained before

        trainer_kwargs = dict(trainer_kwargs or {})
        if "max_epochs" not in trainer_kwargs:
            # adaptive: an upper bound, training stops when the validation loss settles
            trainer_kwargs["max_epochs"] = ADAPTIVE_MAX_EPOCHS if validation_frames else 10
        if not validation_frames:
            pl.Trainer(**trainer_kwargs).fit(self._model, train_loader)
        else:
            validation = [dataset(frame, validation=True) for frame in validation_frames]
            batches, start = [], 0
            for part in validation:  # fixed batches of one frame each
                batches += [
                    list(range(i, min(i + self._batch_size, start + len(part))))
                    for i in range(start, start + len(part), self._batch_size)
                ]
                start += len(part)
            validation_loader = DataLoader(
                ConcatDataset(validation), batch_sampler=[b for b in batches if len(b) > 1]
            )
            callbacks = trainer_kwargs.get("callbacks") or []  # Lightning takes None or one
            trainer_kwargs["callbacks"] = [
                *(callbacks if isinstance(callbacks, list) else [callbacks]),
                adaptive_lr_callback("val_loss"),
            ]
            pl.Trainer(**trainer_kwargs).fit(self._model, train_loader, validation_loader)
        self._is_fitted = True

    def _validation_mask(self, frames: list[pd.DataFrame]) -> Optional[list[np.ndarray]]:
        """
        Held-out regions of each frame, or None if there is no usable validation set.

        Usable: a validation batch of two regions or more of one frame, and two training regions
        of one frame.
        """
        if not all(isinstance(f, gpd.GeoDataFrame) and f.crs is not None for f in frames):
            return None
        regions = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=frames[0].crs)
        groups = np.repeat(np.arange(len(frames)), [len(f) for f in frames])
        # by frame: squares of tiles of neighbouring regions need not touch, so connected parts
        # could be single regions
        held = spatial_validation_mask(regions, groups=groups)
        if held is None:
            return None
        parts: list[np.ndarray] = np.split(
            np.asarray(held), np.cumsum([len(f) for f in frames])[:-1]
        )
        if max(part.sum() for part in parts) < 2 or max((~part).sum() for part in parts) < 2:
            return None
        return parts

    def fit_transform(
        self, tiles_gdf: Union[pd.DataFrame, Sequence[pd.DataFrame]], **fit_arguments: Any
    ) -> pd.DataFrame:
        """
        Fit the model to tiles of regions and create region embeddings.

        Args:
            tiles_gdf (Union[pd.DataFrame, Sequence[pd.DataFrame]]): Tiles of regions with their
                positives, or a sequence of such frames, as in `fit`.
            **fit_arguments (Any): Other arguments of `fit`.

        Returns:
            pd.DataFrame: Region embeddings, also of regions that were left out of training, of
                all frames one after another.
        """
        self.fit(tiles_gdf, **fit_arguments)
        if not isinstance(tiles_gdf, pd.DataFrame):
            tiles_gdf = pd.concat(list(tiles_gdf))
        return self.transform(tiles_gdf)

    def _check_is_fitted(self) -> None:
        if not self._is_fitted or self._model is None:
            raise ModelNotFitException("Model not fitted. Call fit() or fit_transform() first.")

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
                "embedding_size": self._embedding_size,
                "batch_size": self._batch_size,
                "positives_per_batch": self._positives_per_batch,
                "input_dropout": self._input_dropout,
                "hidden_dropout": self._hidden_dropout,
                "channel_dropout": self._channel_dropout,
                "embedding_norm_penalty": self._embedding_norm_penalty,
                "normalize_embeddings": self._normalize_embeddings,
                "temperature": self._temperature,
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
            Loc2VecEmbedder: The saved embedder.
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
