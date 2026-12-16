"""
S2Vec Embedder.

This module contains embedder from S2Vec paper [1].

References:
    [1] https://arxiv.org/abs/2504.16942
"""

import json
from pathlib import Path
from typing import Any, Optional, TypeVar, Union, cast

import geopandas as gpd
import numpy as np
import numpy.typing as npt
import pandas as pd
from s2sphere import CellId

from srai._optional import import_optional_dependencies
from srai.constants import REGIONS_INDEX
from srai.embedders import CountEmbedder, ModelT
from srai.embedders.s2vec.dataset import S2VecDataset
from srai.embedders.s2vec.model import S2VecModel
from srai.embedders.s2vec.s2_utils import get_patches_from_img_gdf, get_window_rows
from srai.exceptions import ModelNotFitException
from srai.joiners.intersection_joiner import IntersectionJoiner
from srai.loaders.osm_loaders.filters import GroupedOsmTagsFilter, OsmTagsFilter

T = TypeVar("T")

try:  # pragma: no cover
    from torch.utils.data import DataLoader

except ImportError:
    from srai.embedders._pytorch_stubs import DataLoader


class S2VecEmbedder(CountEmbedder):
    """S2Vec Embedder."""

    def __init__(
        self,
        target_features: Union[list[str], OsmTagsFilter, GroupedOsmTagsFilter],
        count_subcategories: bool = True,
        batch_size: Optional[int] = 256,
        img_res: Optional[int] = None,
        patch_res: Optional[int] = None,
        num_heads: int = 8,
        encoder_layers: int = 6,
        decoder_layers: int = 2,
        embedding_dim: int = 256,
        decoder_dim: int = 128,
        mask_ratio: float = 0.5,
        dropout_prob: float = 0.2,
        debias_positions: bool = True,
        overlapping_windows: bool = True,
    ) -> None:
        """
        Initialize S2Vec Embedder.

        Args:
            target_features (Union[List[str], OsmTagsFilter, GroupedOsmTagsFilter]): The features
                that are to be used in the embedding. Should be in "flat" format,
                i.e. "<super-tag>_<sub-tag>", or use OsmTagsFilter object.
            count_subcategories (bool, optional): Whether to count all subcategories individually
                or count features only on the highest level based on features column name.
                Defaults to True.
            batch_size (int, optional): Batch size. Defaults to 256, as in the paper. If a batch
                does not fit in memory (with ~350 feature columns a batch of 256 took about 12 GB
                on an Apple GPU), pass e.g. `batch_size=64` and
                `trainer_kwargs={"accumulate_grad_batches": 4}`: the optimiser then steps on the
                gradient of 4 x 64 = 256 images, the same as one batch of 256 (the model has no
                batch normalisation and every image has the same number of masked patches), only
                slower.
            img_res (Optional[int], optional): S2 level of the images, the regions passed to
                `fit` and `transform` (e.g. from `S2Regionalizer`). Defaults to None: the level
                of the regions given to `fit`, or `patch_res - 4` if `patch_res` is set.
            patch_res (Optional[int], optional): S2 level of the patches, the cells that get
                embeddings. Defaults to None: `img_res + 4`, i.e. images of 16 x 16 patches as
                in the paper (levels 8 and 12 there, images of about 1300 km²; for a single city
                that gives only a few images, so finer levels suit it better). Each image is
                `img_size` x `img_size` patches, `img_size = 2 ** (patch_res - img_res)`: one S2
                level splits a cell into 2 x 2, so a difference of 4 gives 16 x 16 patches and
                `img_size ** 2` embeddings per region.
            num_heads (int, optional): Number of heads in the transformer. Defaults to 8.
            encoder_layers (int, optional): Number of encoder layers in the transformer.
                Defaults to 6.
            decoder_layers (int, optional): Number of decoder layers in the transformer.
                Defaults to 2.
            embedding_dim (int, optional): Embedding dimension. Defaults to 256.
            decoder_dim (int, optional): Decoder dimension. Defaults to 128.
            mask_ratio (float, optional): Mask ratio for the transformer. Defaults to 0.5,
                as in the paper (Table 1, chosen from 0.25 / 0.5 / 0.75).
            dropout_prob (float, optional): The dropout probability. Defaults to 0.2.
            debias_positions (bool, optional): Not in the paper. The encoder adds to each patch
                an offset that depends on the patch's position in its image (positional
                embeddings, less attention context at image borders). The same offsets repeat in
                every image, so maps of the embeddings show the image grid as seams. If True,
                the mean embedding of each in-image position over the training images is
                computed at the end of `fit`, saved with the model and subtracted in `transform`.
                Defaults to True (the paper: False).
            overlapping_windows (bool, optional): Not in the paper. In `transform`, embed every
                patch in the windows of `img_size` x `img_size` patches shifted by half an image
                that contain it (four per patch) and average them, instead of one pass per S2
                image. Every patch then has context on all sides and the image grid shows much
                less. About four times slower than one pass per image. With `debias_positions`
                the positional offsets are removed from every window before averaging. Places
                next to the given images that are not in them count as having no features.
                Works for any `patch_res - img_res` (images of 2 ** (patch_res - img_res)
                patches per side, windows shifted by half of that); with `patch_res == img_res`
                an image is one patch and nothing changes. Defaults to True (the paper: False).
        """
        import_optional_dependencies(
            dependency_group="torch", modules=["torch", "pytorch_lightning", "timm"]
        )

        super().__init__(
            expected_output_features=target_features,
            count_subcategories=count_subcategories,
        )

        assert 0.0 <= mask_ratio <= 1.0, "Mask ratio must be between 0 and 1."
        assert 0.0 <= dropout_prob <= 1.0, "Dropout probability must be between 0 and 1."

        self._model: Optional[S2VecModel] = None
        self._is_fitted = False
        if img_res is None and patch_res is not None:
            img_res = patch_res - 4
        if patch_res is None and img_res is not None:
            patch_res = img_res + 4
        if img_res is not None and patch_res is not None and not 0 <= img_res <= patch_res <= 30:
            raise ValueError(f"Need 0 <= img_res <= patch_res <= 30, got {img_res}, {patch_res}.")
        self._img_res = img_res
        self._patch_res = patch_res
        self._num_heads = num_heads
        self._encoder_layers = encoder_layers
        self._decoder_layers = decoder_layers
        self._embedding_dim = embedding_dim
        self._decoder_dim = decoder_dim
        self._mask_ratio = mask_ratio
        self._dropout_prob = dropout_prob
        self._debias_positions = debias_positions
        self._overlapping_windows = overlapping_windows
        self._position_means: Optional[npt.NDArray[np.float32]] = None

        self._batch_size = batch_size

        self._dataset: DataLoader = None

    def transform(  # type: ignore[override]
        self,
        regions_gdf: gpd.GeoDataFrame,
        features_gdf: gpd.GeoDataFrame,
    ) -> pd.DataFrame:
        """
        Create region embeddings.

        Args:
            regions_gdf (gpd.GeoDataFrame): Region indexes and geometries.
            features_gdf (gpd.GeoDataFrame): Feature indexes, geometries and feature values.

        Returns:
            pd.DataFrame: Embeddings of the patches (S2 cells of level `patch_res`) inside the
                regions, indexed by patch token, not by the regions' index.
        """
        self._check_is_fitted()

        _, dataloader, self._dataset = self._prepare_dataset(
            regions_gdf,
            features_gdf,
            self._batch_size,
            shuffle=False,
            is_fitting=False,
        )

        return self._transform(dataset=self._dataset, dataloader=dataloader)

    def _transform(
        self,
        dataset: S2VecDataset[T],
        dataloader: Optional[DataLoader] = None,
    ) -> pd.DataFrame:
        if dataloader is None:
            dataloader = DataLoader(dataset, batch_size=self._batch_size, shuffle=False)

        if self._overlapping_windows:
            embeddings = self._encode_overlapping(dataset)
        else:
            embeddings = self._encode(dataloader)
            if self._debias_positions:
                assert self._position_means is not None  # set at the end of fit, restored by load
                embeddings = embeddings - self._position_means

        df = pd.DataFrame(embeddings.reshape(-1, self._embedding_dim), index=dataset.patch_s2_ids)
        df.index.name = REGIONS_INDEX
        return df

    def _encode(self, dataloader: "DataLoader[Any]") -> npt.NDArray[np.float32]:
        """Patch embeddings of every image, shaped (images, patches per image, embedding_dim)."""
        import torch

        self._model.encoder.eval()  # type: ignore[union-attr]
        with torch.no_grad():
            embeddings = [
                self._model.encode(batch, mask_ratio=0)[0].detach().numpy()  # type: ignore[union-attr]
                for batch in dataloader
            ]
        self._model.encoder.train()  # type: ignore[union-attr]
        return np.concatenate([embedding[:, 1:, :] for embedding in embeddings])  # no cls token

    def _encode_overlapping(self, dataset: S2VecDataset[T]) -> npt.NDArray[np.float32]:
        """Patch embeddings averaged over the windows shifted by half an image that contain them."""
        import torch

        patches = torch.cat([dataset[k] for k in range(len(dataset))])  # patch_s2_ids order
        no_features = torch.from_numpy(-self._feature_means / self._feature_stds).to(patches)
        values = torch.cat([patches, no_features[None, :]])  # row -1: places outside the images
        windows = get_window_rows(dataset.patch_s2_ids, self.img_size, max(1, self.img_size // 2))
        sums = np.zeros((len(patches), self._embedding_dim))
        hits = np.zeros(len(patches))
        size = self._batch_size or 256
        self._model.encoder.eval()  # type: ignore[union-attr]
        with torch.no_grad():
            for start in range(0, len(windows), size):
                rows = windows[start : start + size]
                encoded = self._model.encode(values[rows], mask_ratio=0)[0]  # type: ignore[union-attr]
                tokens = encoded[:, 1:, :].numpy()  # no cls token
                if self._debias_positions:
                    assert self._position_means is not None  # set at the end of fit
                    tokens = tokens - self._position_means
                inside = rows >= 0
                np.add.at(sums, rows[inside], tokens[inside])
                np.add.at(hits, rows[inside], 1)
        self._model.encoder.train()  # type: ignore[union-attr]
        return (sums / hits[:, None]).astype(np.float32)

    def fit(
        self,
        regions_gdf: gpd.GeoDataFrame,
        features_gdf: gpd.GeoDataFrame,
        learning_rate: float = 5e-4,
        trainer_kwargs: Optional[dict[str, Any]] = None,
    ) -> None:
        """
        Fit the model to the data.

        Args:
            regions_gdf (gpd.GeoDataFrame): Region indexes and geometries.
            features_gdf (gpd.GeoDataFrame): Feature indexes, geometries and feature values.
            learning_rate (float, optional): Learning rate. Defaults to 5e-4, as in the paper.
            trainer_kwargs (Optional[Dict[str, Any]], optional): Trainer kwargs.
                This is where the number of epochs can be set. Defaults to None, which trains
                for 50 epochs as in the paper.
        """
        import pytorch_lightning as pl

        trainer_kwargs = self._prepare_trainer_kwargs(trainer_kwargs)
        counts_df, dataloader, dataset = self._prepare_dataset(  # type: ignore
            regions_gdf,
            features_gdf,
            self._batch_size,
            shuffle=True,
            is_fitting=True,
        )

        self._prepare_model(counts_df, learning_rate)

        trainer = pl.Trainer(**trainer_kwargs)
        trainer.fit(self._model, dataloader)
        self._is_fitted = True
        self._dataset = dataset
        if self._debias_positions:
            in_order = DataLoader(dataset, batch_size=self._batch_size, shuffle=False)
            self._position_means = self._encode(in_order).mean(axis=0)

    @property
    def img_size(self) -> int:
        """Image side in patches, 2 ** (patch_res - img_res); an image has img_size ** 2 patches."""
        return int(2 ** (cast("int", self._patch_res) - cast("int", self._img_res)))

    def _prepare_model(self, counts_df: pd.DataFrame, learning_rate: float) -> None:
        if self._model is None:
            self._model = S2VecModel(
                img_size=self.img_size,
                patch_size=1,
                in_ch=len(counts_df.columns),
                num_heads=self._num_heads,
                encoder_layers=self._encoder_layers,
                decoder_layers=self._decoder_layers,
                embed_dim=self._embedding_dim,
                decoder_dim=self._decoder_dim,
                mask_ratio=self._mask_ratio,
                dropout_prob=self._dropout_prob,
                lr=learning_rate,
            )

    def _prepare_dataset(
        self,
        regions_gdf: gpd.GeoDataFrame,
        features_gdf: gpd.GeoDataFrame,
        batch_size: Optional[int],
        shuffle: bool = True,
        is_fitting: bool = True,
    ) -> tuple[pd.DataFrame, DataLoader, S2VecDataset[T]]:
        levels = sorted({CellId.from_token(str(token)).level() for token in regions_gdf.index})
        if self._img_res is None and len(levels) == 1 and levels[0] <= 26:
            self._img_res, self._patch_res = levels[0], levels[0] + 4  # images of 16 x 16 patches
        if levels != [self._img_res]:
            expected = "one level" if self._img_res is None else f"level img_res={self._img_res}"
            raise ValueError(
                f"Regions must be S2 cells of {expected} (S2 tokens as the index, e.g. from"
                f" S2Regionalizer); got levels {levels}."
            )
        patches_gdf, img_patch_joint_gdf = get_patches_from_img_gdf(
            img_gdf=regions_gdf, target_level=cast("int", self._patch_res)
        )
        joiner = IntersectionJoiner()
        patch_feature_joint_gdf = joiner.transform(patches_gdf, features_gdf)
        counts_df = self._get_raw_counts(patches_gdf, features_gdf, patch_feature_joint_gdf)

        # Calculate mean and std from training dataset
        if is_fitting:
            eps = 1e-8
            self._feature_means = np.mean(counts_df.values, axis=0)
            self._feature_stds = np.std(counts_df.values, axis=0)
            self._empty_features_mask = self._feature_stds < eps
            self._feature_stds[self._empty_features_mask] = 1.0

        # Disable features that were empty in the training dataset
        counts_df.loc[:, self._empty_features_mask] = 0
        # Normalise raw counts
        counts_df = (counts_df - self._feature_means) / self._feature_stds

        dataset: S2VecDataset[T] = S2VecDataset(counts_df, img_patch_joint_gdf)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
        return counts_df, dataloader, dataset

    def fit_transform(
        self,
        regions_gdf: gpd.GeoDataFrame,
        features_gdf: gpd.GeoDataFrame,
        learning_rate: float = 5e-4,
        trainer_kwargs: Optional[dict[str, Any]] = None,
    ) -> pd.DataFrame:
        """
        Fit the model to the data and create region embeddings.

        Args:
            regions_gdf (gpd.GeoDataFrame): Region indexes and geometries.
            features_gdf (gpd.GeoDataFrame): Feature indexes, geometries and feature values.
            learning_rate (float, optional): Learning rate. Defaults to 5e-4, as in the paper.
            trainer_kwargs (Optional[Dict[str, Any]], optional): Trainer kwargs. This is where the
                number of epochs can be set. Defaults to None, which trains for 50 epochs as in
                the paper.
        """
        self.fit(
            regions_gdf=regions_gdf,
            features_gdf=features_gdf,
            learning_rate=learning_rate,
            trainer_kwargs=trainer_kwargs,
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

    def _prepare_trainer_kwargs(self, trainer_kwargs: Optional[dict[str, Any]]) -> dict[str, Any]:
        if trainer_kwargs is None:
            trainer_kwargs = {}
        if "gradient_clip_val" not in trainer_kwargs:
            trainer_kwargs["gradient_clip_val"] = 1.0
        if "max_epochs" not in trainer_kwargs:
            trainer_kwargs["max_epochs"] = 50  # as in the paper
        return trainer_kwargs

    def save(self, path: Union[str, Any]) -> None:
        """
        Save the S2VecEmbedder model to a directory.

        Args:
            path (Union[str, Any]): Path to the directory.
        """
        embedder_config = {
            "target_features": cast("pd.Series", self.expected_output_features).to_json(
                orient="records"
            ),
            "count_subcategories": self.count_subcategories,
            "batch_size": self._batch_size,
            "img_res": self._img_res,
            "patch_res": self._patch_res,
            "num_heads": self._num_heads,
            "encoder_layers": self._encoder_layers,
            "decoder_layers": self._decoder_layers,
            "embedding_dim": self._embedding_dim,
            "decoder_dim": self._decoder_dim,
            "mask_ratio": self._mask_ratio,
            "dropout_prob": self._dropout_prob,
            "debias_positions": self._debias_positions,
            "overlapping_windows": self._overlapping_windows,
        }

        normalisation_config = {
            "feature_means": self._feature_means.tolist(),
            "feature_stds": self._feature_stds.tolist(),
            "empty_features_mask": self._empty_features_mask.tolist(),
            "position_means": (
                None if self._position_means is None else self._position_means.tolist()
            ),
        }

        self._save(path, embedder_config, normalisation_config)

    def _save(
        self,
        path: Union[str, Any],
        embedder_config: dict[str, Any],
        normalisation_config: dict[str, Any],
    ) -> None:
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
            "normalisation_config": normalisation_config,
        }

        with (path / "config.json").open("w") as f:
            json.dump(config, f, ensure_ascii=False, indent=4)

    @classmethod
    def load(cls, path: Union[Path, str]) -> "S2VecEmbedder":
        """
        Load the model from a directory.

        Args:
            path (Union[Path, str]): Path to the directory.
            model_module (type[ModelT]): Model class.

        Returns:
            S2VecEmbedder: S2VecEmbedder object.
        """
        return cls._load(path, S2VecModel)

    @classmethod
    def _load(cls, path: Union[Path, str], model_module: type[ModelT]) -> "S2VecEmbedder":
        if isinstance(path, str):
            path = Path(path)
        with (path / "config.json").open("r") as f:
            config = json.load(f)

        config["embedder_config"]["target_features"] = json.loads(
            config["embedder_config"]["target_features"]
        )
        # models saved before these options embed as they did then (one pass per image)
        config["embedder_config"].setdefault("debias_positions", False)
        config["embedder_config"].setdefault("overlapping_windows", False)
        embedder = cls(**config["embedder_config"])
        model_path = path / "model.pt"
        model = model_module.load(model_path, **config["model_config"])
        embedder._model = model
        embedder._is_fitted = True
        embedder._feature_means = np.array(config["normalisation_config"]["feature_means"])
        embedder._feature_stds = np.array(config["normalisation_config"]["feature_stds"])
        embedder._empty_features_mask = np.array(
            config["normalisation_config"]["empty_features_mask"]
        )
        position_means = config["normalisation_config"].get("position_means")
        if position_means is not None:
            embedder._position_means = np.array(position_means, dtype=np.float32)

        return embedder
