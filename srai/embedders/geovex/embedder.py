"""
GeoVex Embedder.

This module contains embedder from GeoVex paper[1].

References:
    [1] https://openreview.net/forum?id=7bvWopYY1H
"""

import json
from collections.abc import Collection
from pathlib import Path
from typing import Any, Optional, TypeVar, Union, cast

import geopandas as gpd
import numpy as np
import pandas as pd

from srai._optional import import_optional_dependencies
from srai.constants import REGIONS_INDEX
from srai.embedders import CountEmbedder, ModelT
from srai.embedders._base import (
    ADAPTIVE_MAX_EPOCHS,
    LrSchedule,
    adaptive_lr_callback,
    resolve_lr_schedule,
    spatial_validation_mask,
)
from srai.embedders.geovex.dataset import HexagonalDataset
from srai.embedders.geovex.model import GeoVexModel, too_few_features_message
from srai.exceptions import ModelNotFitException
from srai.loaders.osm_loaders.filters import GroupedOsmTagsFilter, OsmTagsFilter
from srai.neighbourhoods import H3Neighbourhood

T = TypeVar("T")

try:  # pragma: no cover
    from torch.utils.data import DataLoader

except ImportError:
    from srai.embedders._pytorch_stubs import DataLoader


class GeoVexEmbedder(CountEmbedder):
    """GeoVex Embedder."""

    def __init__(
        self,
        target_features: Union[list[str], OsmTagsFilter, GroupedOsmTagsFilter],
        count_subcategories: bool = True,
        batch_size: Optional[int] = 32,
        neighbourhood_radius: int = 7,
        convolutional_layers: int = 3,
        embedding_size: int = 32,
        convolutional_layer_size: int = 256,
    ) -> None:
        """
        Initialize GeoVex Embedder.

        Args:
            target_features (Union[List[str], OsmTagsFilter, GroupedOsmTagsFilter]): The features
                that are to be used in the embedding. Should be in "flat" format,
                i.e. "<super-tag>_<sub-tag>", or use OsmTagsFilter object.
            count_subcategories (bool, optional): Whether to count all subcategories individually
                or count features only on the highest level based on features column name.
                Defaults to False.
            batch_size (int, optional): Batch size. Defaults to 32.
            convolutional_layers (int, optional): Number of convolutional layers. Defaults to 3,
                as in the paper (Fig. 4: 16x16 -> 8x8 -> 4x4).
            neighbourhood_radius (int, optional): Radius of the neighbourhood. Defaults to 7,
                as in the paper (a 16x16 input grid). Radius and number of layers must fit
                together (e.g. 7 and 3, or 4 and 2); other pairs raise a ValueError. Only
                regions whose whole neighbourhood of this radius is in the data get embeddings,
                so a band of `neighbourhood_radius` rings along the edge of the data is left out.
                To embed a whole area, extend the regions first, e.g. with
                `srai.h3.ring_buffer_h3_regions_gdf(regions_gdf, neighbourhood_radius)`, and
                load features for the extended area.
            embedding_size (int, optional): Size of the embedding. Defaults to 32.
            convolutional_layer_size (int, optional): Size of the first convolutional layer.
        """
        import_optional_dependencies(
            dependency_group="torch", modules=["torch", "pytorch_lightning"]
        )

        super().__init__(
            expected_output_features=target_features,
            count_subcategories=count_subcategories,
        )

        if self.expected_output_features is None:
            raise ValueError("GeoVex embedder expects target_features to be defined.")

        self._assert_feature_length(self.expected_output_features, convolutional_layer_size)

        self._model: Optional[GeoVexModel] = None
        self._is_fitted = False
        self._r = neighbourhood_radius
        self._embedding_size = embedding_size
        self._convolutional_layers = convolutional_layers
        self._convolutional_layer_size = convolutional_layer_size

        self._batch_size = batch_size

        # save invalid h3s for later
        self._invalid_cells: list[str] = []
        self._dataset: DataLoader = None

    @property
    def invalid_cells(self) -> list[str]:
        """List of invalid h3s."""
        return self._invalid_cells

    def transform(
        self,
        regions_gdf: gpd.GeoDataFrame,
        features_gdf: gpd.GeoDataFrame,
        joint_gdf: gpd.GeoDataFrame,
    ) -> pd.DataFrame:
        """
        Create region embeddings.

        Args:
            regions_gdf (gpd.GeoDataFrame): Region indexes and geometries.
            features_gdf (gpd.GeoDataFrame): Feature indexes, geometries and feature values.
            joint_gdf (gpd.GeoDataFrame): Joiner result with region-feature multi-index.

        Returns:
            pd.DataFrame: Region embeddings.
        """
        self._check_is_fitted()

        neighbourhood = H3Neighbourhood(
            regions_gdf=regions_gdf,
        )

        _, dataloader, self._dataset = self._prepare_dataset(
            regions_gdf,
            features_gdf,
            joint_gdf,
            neighbourhood,
            self._batch_size,
            shuffle=False,
        )

        return self._transform(dataset=self._dataset, dataloader=dataloader)

    def _transform(
        self,
        dataset: HexagonalDataset[T],
        dataloader: Optional[DataLoader] = None,
    ) -> pd.DataFrame:
        if dataloader is None:
            dataloader = DataLoader(dataset, batch_size=self._batch_size, shuffle=False)

        import torch

        # eval mode: BatchNorm must use running statistics, not the statistics of each batch
        was_training = self._model.training  # type: ignore[union-attr]
        self._model.eval()  # type: ignore[union-attr]
        with torch.no_grad():
            embeddings = [
                self._model.encoder(batch).numpy()  # type: ignore[union-attr]
                for batch in dataloader
            ]
        self._model.train(was_training)  # type: ignore[union-attr]
        if dataset.get_invalid_cells():
            print(
                "Warning: Some regions were not able to be encoded, as they don't have"
                f" r={self._r} neighbors."
            )
        df = pd.DataFrame(np.concatenate(embeddings), index=dataset.get_valid_cells())
        df.index.name = REGIONS_INDEX
        return df

    def fit(
        self,
        regions_gdf: gpd.GeoDataFrame,
        features_gdf: gpd.GeoDataFrame,
        joint_gdf: gpd.GeoDataFrame,
        neighbourhood: H3Neighbourhood,
        learning_rate: float = 1e-4,
        trainer_kwargs: Optional[dict[str, Any]] = None,
        lr_schedule: LrSchedule = "adaptive",
    ) -> None:
        """
        Fit the model to the data.

        Args:
            regions_gdf (gpd.GeoDataFrame): Region indexes and geometries.
            features_gdf (gpd.GeoDataFrame): Feature indexes, geometries and feature values.
            joint_gdf (gpd.GeoDataFrame): Joiner result with region-feature multi-index.
            neighbourhood (H3Neighbourhood): The neighbourhood to use.
                Should be intialized with the same regions.
            learning_rate (float, optional): Learning rate. Defaults to 1e-4. The paper gives
                no training hyperparameters. At 1e-3 the loss jumps by orders of magnitude in
                the first steps and the embedding can collapse to a few dimensions, depending on
                the seed.
            trainer_kwargs (Optional[Dict[str, Any]], optional): Trainer kwargs.
                This is where the number of epochs can be set. Defaults to None.
            lr_schedule (str, optional): How the learning rate changes; not in the paper, which
                gives no training schedule. With a constant rate ("constant") the embedding does
                not settle. "adaptive" holds out 15% of the regions in spatial blocks for
                validation (blocks of H3 cells three resolutions coarser than the regions),
                halves the rate when the validation loss stops improving and stops training once
                the rate is at 1% of `learning_rate`; `max_epochs` (default 100) is only an upper
                bound. With too few regions for a validation set it falls back to "cosine" with a
                warning. "cosine" lowers the rate step by step to 1% at the end of training and
                needs a finite `max_epochs` or `max_steps` (default 3). Defaults to "adaptive".
        """
        import pytorch_lightning as pl
        from torch.utils.data import Subset

        counts_df, dataloader, dataset = self._prepare_dataset(  # type: ignore
            regions_gdf,
            features_gdf,
            joint_gdf,
            neighbourhood,
            self._batch_size,
            shuffle=True,
        )
        is_validation = None
        if lr_schedule == "adaptive":
            is_validation = spatial_validation_mask(regions_gdf.loc[dataset.get_valid_cells()])
        lr_schedule = resolve_lr_schedule(lr_schedule, is_validation is not None)
        trainer_kwargs = self._prepare_trainer_kwargs(trainer_kwargs, lr_schedule)

        self._prepare_model(counts_df, learning_rate, lr_schedule)
        self._model.lr_schedule = lr_schedule  # type: ignore[union-attr]  # also a kept model

        if is_validation is None:
            pl.Trainer(**trainer_kwargs).fit(self._model, dataloader)
        else:
            train_loader = DataLoader(
                Subset(dataset, np.flatnonzero(~is_validation)),
                batch_size=self._batch_size,
                shuffle=True,
            )
            validation_loader = DataLoader(
                Subset(dataset, np.flatnonzero(is_validation)), batch_size=self._batch_size
            )
            trainer_kwargs["callbacks"] = [
                *trainer_kwargs.get("callbacks", []),
                adaptive_lr_callback("validation_loss_epoch"),
            ]
            pl.Trainer(**trainer_kwargs).fit(self._model, train_loader, validation_loader)
        self._is_fitted = True
        self._dataset = dataset

    def _prepare_model(
        self, counts_df: pd.DataFrame, learning_rate: float, lr_schedule: LrSchedule = "adaptive"
    ) -> None:
        if self._model is None:
            self._model = GeoVexModel(
                k_dim=len(counts_df.columns),
                radius=self._r,
                conv_layers=self._convolutional_layers,
                emb_size=self._embedding_size,
                learning_rate=learning_rate,
                conv_layer_size=self._convolutional_layer_size,
                lr_schedule=lr_schedule,
            )

    def _prepare_dataset(
        self,
        regions_gdf: gpd.GeoDataFrame,
        features_gdf: gpd.GeoDataFrame,
        joint_gdf: gpd.GeoDataFrame,
        neighbourhood: H3Neighbourhood,
        batch_size: Optional[int],
        shuffle: bool = True,
    ) -> tuple[pd.DataFrame, DataLoader, HexagonalDataset[T]]:
        counts_df = self._get_raw_counts(regions_gdf, features_gdf, joint_gdf)
        dataset: HexagonalDataset[T] = HexagonalDataset(
            counts_df,
            neighbourhood,
            neighbor_k_ring=self._r,
        )
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
        return counts_df, dataloader, dataset

    def fit_transform(
        self,
        regions_gdf: gpd.GeoDataFrame,
        features_gdf: gpd.GeoDataFrame,
        joint_gdf: gpd.GeoDataFrame,
        neighbourhood: H3Neighbourhood,
        learning_rate: float = 1e-4,
        trainer_kwargs: Optional[dict[str, Any]] = None,
        lr_schedule: LrSchedule = "adaptive",
    ) -> pd.DataFrame:
        """
        Fit the model to the data and create region embeddings.

        Args:
            regions_gdf (gpd.GeoDataFrame): Region indexes and geometries.
            features_gdf (gpd.GeoDataFrame): Feature indexes, geometries and feature values.
            joint_gdf (gpd.GeoDataFrame): Joiner result with region-feature multi-index.
            neighbourhood (H3Neighbourhood): The neighbourhood to use.
                Should be intialized with the same regions.
            negative_sample_k_distance (int, optional): Distance of negative samples. Defaults to 2.
            learning_rate (float, optional): Learning rate. Defaults to 1e-4. The paper gives
                no training hyperparameters. At 1e-3 the loss jumps by orders of magnitude in
                the first steps and the embedding can collapse to a few dimensions, depending on
                the seed.
            trainer_kwargs (Optional[Dict[str, Any]], optional): Trainer kwargs. This is where the
                number of epochs can be set. Defaults to None.
            lr_schedule (str, optional): How the learning rate changes; not in the paper, which
                gives no training schedule. With a constant rate ("constant") the embedding does
                not settle. "adaptive" holds out 15% of the regions in spatial blocks for
                validation (blocks of H3 cells three resolutions coarser than the regions),
                halves the rate when the validation loss stops improving and stops training once
                the rate is at 1% of `learning_rate`; `max_epochs` (default 100) is only an upper
                bound. With too few regions for a validation set it falls back to "cosine" with a
                warning. "cosine" lowers the rate step by step to 1% at the end of training and
                needs a finite `max_epochs` or `max_steps` (default 3). Defaults to "adaptive".
        """
        self.fit(
            regions_gdf=regions_gdf,
            features_gdf=features_gdf,
            joint_gdf=joint_gdf,
            neighbourhood=neighbourhood,
            learning_rate=learning_rate,
            trainer_kwargs=trainer_kwargs,
            lr_schedule=lr_schedule,
        )
        assert self._dataset is not None  # for mypy
        return self._transform(dataset=self._dataset)

    def _get_raw_counts(
        self,
        regions_gdf: pd.DataFrame,
        features_gdf: pd.DataFrame,
        joint_gdf: pd.DataFrame,
    ) -> pd.DataFrame:
        return super().transform(regions_gdf, features_gdf, joint_gdf).astype(np.float32)

    def _check_is_fitted(self) -> None:
        if not self._is_fitted or self._model is None:
            raise ModelNotFitException("Model not fitted. Call fit() or fit_transform() first.")

    def _prepare_trainer_kwargs(
        self, trainer_kwargs: Optional[dict[str, Any]], lr_schedule: LrSchedule = "adaptive"
    ) -> dict[str, Any]:
        trainer_kwargs = dict(trainer_kwargs or {})
        if "max_epochs" not in trainer_kwargs:
            # adaptive: an upper bound, training stops when the validation loss settles
            trainer_kwargs["max_epochs"] = ADAPTIVE_MAX_EPOCHS if lr_schedule == "adaptive" else 3
        if "gradient_clip_val" not in trainer_kwargs:
            # Not in the paper, which gives no training hyperparameters: keeps rare, very large
            # counts from producing single huge updates.
            trainer_kwargs["gradient_clip_val"] = 1.0
        return trainer_kwargs

    def _assert_feature_length(
        self, target_features: Collection[str], conv_layer_size: int
    ) -> None:
        if len(target_features) < conv_layer_size:
            raise ValueError(too_few_features_message(len(target_features), conv_layer_size))

    def save(self, path: Union[str, Any]) -> None:
        """
        Save the model to a directory.

        Args:
            path (Union[str, Any]): Path to the directory.
        """
        # embedder_config must match the constructor signature:
        # target_features: Union[list[str], OsmTagsFilter, GroupedOsmTagsFilter],
        # batch_size: Optional[int] = 32,
        # neighbourhood_radius: int = 7,
        # convolutional_layers: int = 3,
        # embedding_size: int = 32,
        # convolutional_layer_size: int = 256,
        embedder_config = {
            "target_features": cast("pd.Series[str]", self.expected_output_features).to_json(
                orient="records"
            ),
            "batch_size": self._batch_size,
            "neighbourhood_radius": self._r,
            "convolutional_layers": self._convolutional_layers,
            "embedding_size": self._embedding_size,
            "convolutional_layer_size": self._convolutional_layer_size,
        }
        self._save(path, embedder_config)

    def _save(self, path: Union[str, Any], embedder_config: dict[str, Any]) -> None:
        if isinstance(path, str):
            path = Path(path)

        self._check_is_fitted()

        path.mkdir(parents=True, exist_ok=True)

        # save model and config
        self._model.save(path / "model.pt")  # type: ignore
        # combine model config and embedder config
        model_config = self._model.get_config()  # type: ignore

        config = {
            "model_config": model_config,
            "embedder_config": embedder_config,
        }

        with (path / "config.json").open("w") as f:
            json.dump(config, f, ensure_ascii=False, indent=4)

    @classmethod
    def load(cls, path: Union[Path, str]) -> "GeoVexEmbedder":
        """
        Load the model from a directory.

        Args:
            path (Union[Path, str]): Path to the directory.
            model_module (type[ModelT]): Model class.

        Returns:
            GeoVexEmbedder: GeoVexEmbedder object.
        """
        return cls._load(path, GeoVexModel)

    @classmethod
    def _load(cls, path: Union[Path, str], model_module: type[ModelT]) -> "GeoVexEmbedder":
        if isinstance(path, str):
            path = Path(path)
        with (path / "config.json").open("r") as f:
            config = json.load(f)

        config["embedder_config"]["target_features"] = json.loads(
            config["embedder_config"]["target_features"]
        )
        embedder = cls(**config["embedder_config"])
        model_path = path / "model.pt"
        model = model_module.load(model_path, **config["model_config"])
        embedder._model = model
        embedder._is_fitted = True
        return embedder
