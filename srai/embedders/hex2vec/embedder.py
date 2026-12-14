"""
Hex2Vec Embedder.

This module contains embedder from Hex2Vec paper[1].

References:
    [1] https://dl.acm.org/doi/10.1145/3486635.3491076
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Optional, TypeVar, Union

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry.base import BaseGeometry

from srai._optional import import_optional_dependencies
from srai.embedders import CountEmbedder, ModelT
from srai.embedders.hex2vec.model import Hex2VecModel
from srai.embedders.hex2vec.neighbour_dataset import NeighbourDataset
from srai.exceptions import ModelNotFitException
from srai.loaders.osm_loaders.filters import GroupedOsmTagsFilter, OsmTagsFilter
from srai.neighbourhoods import Neighbourhood

T = TypeVar("T")

NegativeSampleAreas = Union[gpd.GeoSeries, gpd.GeoDataFrame, Sequence[BaseGeometry]]


def _negative_sample_groups(regions_gdf: gpd.GeoDataFrame, areas: NegativeSampleAreas) -> pd.Series:
    """
    Group number of every region: the first area it intersects, len(areas) if none.

    Plain geometries are taken to be in the regions' CRS.
    """
    if isinstance(areas, gpd.GeoDataFrame):
        areas = areas.geometry
    if isinstance(areas, gpd.GeoSeries) and None not in (areas.crs, regions_gdf.crs):
        areas = areas.to_crs(regions_gdf.crs)
    group = pd.Series(len(areas), index=regions_gdf.index)
    for number, area in reversed(list(enumerate(areas))):  # earlier areas overwrite later ones
        group[regions_gdf.geometry.intersects(area).to_numpy()] = number
    return group


class Hex2VecEmbedder(CountEmbedder):
    """Hex2Vec Embedder."""

    # Not the paper's [150, 75, 50]: in our sweeps (London, Paris; 3 seeds) three layers ending in
    # 64 dimensions were better on 3 of 4 Airbnb probe targets; a single layer was clearly worse.
    DEFAULT_ENCODER_SIZES = [256, 128, 64]

    def __init__(
        self,
        encoder_sizes: Optional[list[int]] = None,
        expected_output_features: Optional[
            Union[list[str], OsmTagsFilter, GroupedOsmTagsFilter]
        ] = None,
        count_subcategories: bool = True,
        log1p_counts: bool = True,
    ) -> None:
        """
        Initialize Hex2VecEmbedder.

        Args:
            encoder_sizes (List[int], optional): Sizes of the encoder layers.
                The input layer size shouldn't be included - it's inferred from the data.
                The last element is the embedding size. Defaults to [256, 128, 64]; the paper and
                the original implementation use [150, 75, 50]. For 32 dimensions [128, 64, 32]
                worked best in our checks.
            expected_output_features
                (Union[List[str], OsmTagsFilter, GroupedOsmTagsFilter], optional):
                List of expected output features. Defaults to None. The paper uses the tags of
                `HEX2VEC_FILTER` (725 key=value pairs). In our four-city checks features loaded
                with `GEOFABRIK_LAYERS` (about 350 pairs) gave the same linear-probe quality.
            count_subcategories (bool, optional): Whether to count all subcategories individually
                or count features only on the highest level based on features column name.
                Keep it on: with top-level keys only (15-28 columns) the probe of Airbnb prices
                in Paris dropped from about 0.35 to 0.05-0.17. Defaults to True.
            log1p_counts (bool, optional): Whether to pass the counts through log(1 + x) before
                the encoder. Not in the paper, which feeds raw counts. Raw counts have a heavy
                tail (a few tags such as building=yes make up most objects, single regions reach
                thousands of one tag), so dense regions get large-norm embeddings and pairs are
                told apart by how much is in a region more than by what is in it. In our checks
                (London and Paris, 9 encoder sizes, one seed) log1p gave a better linear probe of
                Airbnb prices in 17 of 18 configurations and a lower validation loss.
                Set to False to reproduce the paper. Defaults to True.
        """
        super().__init__(
            expected_output_features=expected_output_features,
            count_subcategories=count_subcategories,
        )
        import_optional_dependencies(
            dependency_group="torch", modules=["torch", "pytorch_lightning"]
        )
        if encoder_sizes is None:
            encoder_sizes = Hex2VecEmbedder.DEFAULT_ENCODER_SIZES
        self._assert_encoder_sizes_correct(encoder_sizes)
        self._encoder_sizes = encoder_sizes
        self._log1p_counts = log1p_counts
        self._model: Optional[Hex2VecModel] = None
        self._is_fitted = False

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
            pd.DataFrame: Embedding and geometry index for each region in regions_gdf.

        Raises:
            ValueError: If features_gdf is empty and self.expected_output_features is not set.
            ValueError: If any of the gdfs index names is None.
            ValueError: If joint_gdf.index is not of type pd.MultiIndex or doesn't have 2 levels.
            ValueError: If index levels in gdfs don't overlap correctly.
        """
        import torch

        self._check_is_fitted()
        counts_df = self._get_counts(regions_gdf, features_gdf, joint_gdf)
        counts_tensor = torch.from_numpy(counts_df.values)
        embeddings = self._model(counts_tensor).detach().numpy()  # type: ignore
        return pd.DataFrame(embeddings, index=counts_df.index)

    def fit(
        self,
        regions_gdf: gpd.GeoDataFrame,
        features_gdf: gpd.GeoDataFrame,
        joint_gdf: gpd.GeoDataFrame,
        neighbourhood: Neighbourhood[T],
        negative_sample_k_distance: int = 2,
        batch_size: int = 512,
        learning_rate: float = 0.001,
        trainer_kwargs: Optional[dict[str, Any]] = None,
        weight_decay: float = 0.1,
        cosine_lr: bool = True,
        negative_sample_areas: Optional[NegativeSampleAreas] = None,
    ) -> None:
        """
        Fit the model to the data.

        Args:
            regions_gdf (gpd.GeoDataFrame): Region indexes and geometries.
            features_gdf (gpd.GeoDataFrame): Feature indexes, geometries and feature values.
            joint_gdf (gpd.GeoDataFrame): Joiner result with region-feature multi-index.
            neighbourhood (Neighbourhood[T]): The neighbourhood to use.
                Should be intialized with the same regions.
            negative_sample_k_distance (int, optional): When sampling negative samples,
                sample from a distance > k. Defaults to 2.
            batch_size (int, optional): Batch size. Defaults to 512, as in the original
                implementation (the paper does not give one).
            learning_rate (float, optional): Learning rate. Defaults to 0.001.
            trainer_kwargs (Optional[Dict[str, Any]], optional): Trainer kwargs. Defaults to None.
            weight_decay (float, optional): Decoupled weight decay (AdamW). Not in the paper,
                which uses Adam (weight_decay=0). Without it long runs overfit: in our four-city
                runs of 300 epochs the validation loss rose from 0.446 to 0.494 and the linear
                probe of Airbnb listings fell in every city; with 0.1 the validation loss did not
                rise. At 30 epochs 0.1 did not lower the probe. Defaults to 0.1.
            cosine_lr (bool, optional): Lower the learning rate along a cosine curve, step by
                step, to 1% of `learning_rate` at the end of training. Not in the paper, which
                keeps it constant: then the embedding does not settle however long it runs (in
                our 300-epoch runs it changed as much between the last snapshots as in the first
                tenth of training). Needs a finite `max_epochs` or `max_steps`. Defaults to True.
            negative_sample_areas (Optional[NegativeSampleAreas], optional): Areas (a GeoSeries,
                GeoDataFrame or list of shapely geometries) to sample negatives within: a region
                gets negatives only from regions of its own group, the first area it intersects
                (regions intersecting none form one more group). Not in the paper, which samples
                from all regions: with several cities in one dataset most negatives then come
                from another city and the model mostly learns which city a region is in (in our
                four-city runs a linear classifier told the city from the embedding at 0.95
                accuracy, and the Airbnb price probe in Paris fell from 0.41 to 0.03 R²). Pass
                the cities' boundaries to avoid that. Positive pairs are not affected. Defaults
                to None (all regions, as in the paper).

        Raises:
            ValueError: If features_gdf is empty and self.expected_output_features is not set.
            ValueError: If any of the gdfs index names is None.
            ValueError: If joint_gdf.index is not of type pd.MultiIndex or doesn't have 2 levels.
            ValueError: If index levels in gdfs don't overlap correctly.
            ValueError: If negative_sample_k_distance < 2.
        """
        import pytorch_lightning as pl
        from torch.utils.data import DataLoader

        trainer_kwargs = self._prepare_trainer_kwargs(trainer_kwargs)

        counts_df = self._get_counts(regions_gdf, features_gdf, joint_gdf)

        self.expected_output_features: Optional[pd.Series]
        if self.expected_output_features is None:
            self.expected_output_features = pd.Series(counts_df.columns)

        num_features = len(self.expected_output_features)
        self._model = Hex2VecModel(
            layer_sizes=[num_features, *self._encoder_sizes],
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            cosine_lr=cosine_lr,
        )
        # as in the paper: empty regions would all share one embedding and act as noisy pairs
        non_empty_counts_df = counts_df[counts_df.sum(axis=1) > 0]
        if negative_sample_areas is None:
            dataset = NeighbourDataset(
                non_empty_counts_df, neighbourhood, negative_sample_k_distance
            )
        else:
            from torch.utils.data import ConcatDataset

            groups = _negative_sample_groups(regions_gdf, negative_sample_areas)
            groups = groups.reindex(non_empty_counts_df.index)
            # one dataset per group, so negatives come from the anchor's own group; the loader
            # still shuffles pairs of all groups into shared batches
            dataset = ConcatDataset(
                [
                    NeighbourDataset(
                        non_empty_counts_df[(groups == group).to_numpy()],
                        neighbourhood,
                        negative_sample_k_distance,
                    )
                    for group in sorted(groups.unique())
                ]
            )
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        trainer = pl.Trainer(**trainer_kwargs)
        trainer.fit(self._model, dataloader)
        self._is_fitted = True

    def fit_transform(
        self,
        regions_gdf: gpd.GeoDataFrame,
        features_gdf: gpd.GeoDataFrame,
        joint_gdf: gpd.GeoDataFrame,
        neighbourhood: Neighbourhood[T],
        negative_sample_k_distance: int = 2,
        batch_size: int = 512,
        learning_rate: float = 0.001,
        trainer_kwargs: Optional[dict[str, Any]] = None,
        weight_decay: float = 0.1,
        cosine_lr: bool = True,
        negative_sample_areas: Optional[NegativeSampleAreas] = None,
    ) -> pd.DataFrame:
        """
        Fit the model to the data and return the embeddings.

        Args:
            regions_gdf (gpd.GeoDataFrame): Region indexes and geometries.
            features_gdf (gpd.GeoDataFrame): Feature indexes, geometries and feature values.
            joint_gdf (gpd.GeoDataFrame): Joiner result with region-feature multi-index.
            neighbourhood (Neighbourhood[T]): The neighbourhood to use.
                Should be intialized with the same regions.
            negative_sample_k_distance (int, optional): When sampling negative samples,
                sample from a distance > k. Defaults to 2.
            batch_size (int, optional): Batch size. Defaults to 512, as in the original
                implementation (the paper does not give one).
            learning_rate (float, optional): Learning rate. Defaults to 0.001.
            trainer_kwargs (Optional[Dict[str, Any]], optional): Trainer kwargs. Defaults to None.
            weight_decay (float, optional): Decoupled weight decay (AdamW). Not in the paper,
                which uses Adam (weight_decay=0). Without it long runs overfit: in our four-city
                runs of 300 epochs the validation loss rose from 0.446 to 0.494 and the linear
                probe of Airbnb listings fell in every city; with 0.1 the validation loss did not
                rise. At 30 epochs 0.1 did not lower the probe. Defaults to 0.1.
            cosine_lr (bool, optional): Lower the learning rate along a cosine curve, step by
                step, to 1% of `learning_rate` at the end of training. Not in the paper, which
                keeps it constant: then the embedding does not settle however long it runs (in
                our 300-epoch runs it changed as much between the last snapshots as in the first
                tenth of training). Needs a finite `max_epochs` or `max_steps`. Defaults to True.
            negative_sample_areas (Optional[NegativeSampleAreas], optional): Areas (a GeoSeries,
                GeoDataFrame or list of shapely geometries) to sample negatives within: a region
                gets negatives only from regions of its own group, the first area it intersects
                (regions intersecting none form one more group). Not in the paper, which samples
                from all regions: with several cities in one dataset most negatives then come
                from another city and the model mostly learns which city a region is in (in our
                four-city runs a linear classifier told the city from the embedding at 0.95
                accuracy, and the Airbnb price probe in Paris fell from 0.41 to 0.03 R²). Pass
                the cities' boundaries to avoid that. Positive pairs are not affected. Defaults
                to None (all regions, as in the paper).

        Returns:
            pd.DataFrame: Region embeddings.

        Raises:
            ValueError: If features_gdf is empty and self.expected_output_features is not set.
            ValueError: If any of the gdfs index names is None.
            ValueError: If joint_gdf.index is not of type pd.MultiIndex or doesn't have 2 levels.
            ValueError: If index levels in gdfs don't overlap correctly.
            ValueError: If negative_sample_k_distance < 2.
        """
        self.fit(
            regions_gdf,
            features_gdf,
            joint_gdf,
            neighbourhood,
            negative_sample_k_distance,
            batch_size,
            learning_rate,
            trainer_kwargs,
            weight_decay,
            cosine_lr,
            negative_sample_areas,
        )
        return self.transform(regions_gdf, features_gdf, joint_gdf)

    def _prepare_trainer_kwargs(self, trainer_kwargs: Optional[dict[str, Any]]) -> dict[str, Any]:
        if trainer_kwargs is None:
            trainer_kwargs = {}
        if "max_epochs" not in trainer_kwargs:
            trainer_kwargs["max_epochs"] = 3
        return trainer_kwargs

    def _get_counts(
        self, regions_gdf: pd.DataFrame, features_gdf: pd.DataFrame, joint_gdf: pd.DataFrame
    ) -> pd.DataFrame:
        counts_df = super().transform(regions_gdf, features_gdf, joint_gdf).astype(np.float32)
        return np.log1p(counts_df) if self._log1p_counts else counts_df  # see `log1p_counts`

    def _check_is_fitted(self) -> None:
        if not self._is_fitted or self._model is None:
            raise ModelNotFitException("Model not fitted. Call fit() or fit_transform() first.")

    def _assert_encoder_sizes_correct(self, encoder_sizes: list[int]) -> None:
        if len(encoder_sizes) < 1:
            raise ValueError("Encoder sizes must have at least one element - embedding size.")
        if any(size <= 0 for size in encoder_sizes):
            raise ValueError("Encoder sizes must be positive integers.")

    def _save(self, path: Union[Path, str], embedder_config: dict[str, Any]) -> None:
        if isinstance(path, str):
            path = Path(path)

        self._check_is_fitted()

        path.mkdir(parents=True, exist_ok=True)

        self._model.save(path / "model.pt")  # type: ignore

        config = {
            "model_config": self._model.get_config(),  # type: ignore
            "embedder_config": embedder_config,
        }
        with (path / "config.json").open("w") as f:
            json.dump(config, f, ensure_ascii=False, indent=4)

    def save(self, path: Union[Path, str]) -> None:
        """
        Save the model to a directory.

        Args:
            path (Path): Path to the directory.
        """
        embedder_config = {
            "encoder_sizes": self._encoder_sizes,
            "count_subcategories": self.count_subcategories,
            "log1p_counts": self._log1p_counts,
            "expected_output_features": (
                self.expected_output_features.tolist()
                if self.expected_output_features is not None
                else None
            ),
        }
        self._save(path, embedder_config)

    @classmethod
    def _load(cls, path: Union[Path, str], model_module: type[ModelT]) -> "Hex2VecEmbedder":
        if isinstance(path, str):
            path = Path(path)

        with (path / "config.json").open("r") as f:
            config = json.load(f)
        # saved before the option existed: such models were trained on raw counts
        config["embedder_config"].setdefault("log1p_counts", False)
        embedder = cls(**config["embedder_config"])
        model_path = path / "model.pt"
        model = model_module.load(model_path, **config["model_config"])
        embedder._model = model
        embedder._is_fitted = True
        return embedder

    @classmethod
    def load(cls, path: Union[Path, str]) -> "Hex2VecEmbedder":
        """
        Load the model from a directory.

        Args:
            path (Path): Path to the directory.

        Returns:
            Hex2VecEmbedder: The loaded embedder.
        """
        return cls._load(path, Hex2VecModel)
