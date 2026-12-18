"""Base class for embedders and models."""

import abc
import warnings
from pathlib import Path
from typing import Any, TypeVar, Union

import geopandas as gpd
import numpy as np
import pandas as pd

from srai.constants import GEOMETRY_COLUMN

try:  # pragma: no cover
    from pytorch_lightning import LightningModule

except ImportError:
    from srai.embedders._pytorch_stubs import LightningModule


class Model(LightningModule):  # type: ignore
    """Class for model based on LightningModule."""

    def get_config(self) -> dict[str, Any]:
        """Get model config."""
        model_config = {
            k: v
            for k, v in vars(self).items()
            if k[0] != "_"
            and k
            not in (
                "training",
                "prepare_data_per_node",
                "allow_zero_length_dataloader_with_multiple_devices",
            )
        }

        return model_config

    def save(self, path: Union[Path, str]) -> None:
        """
        Save the model to a directory.

        Args:
            path (Path): Path to the directory.
        """
        import torch

        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path: Union[Path, str], **kwargs: Any) -> "Model":
        """
        Load model from a file.

        Args:
            path (Union[Path, str]): Path to the file.
            **kwargs (dict): Additional kwargs to pass to the model constructor.
        """
        import torch

        if isinstance(path, str):
            path = Path(path)

        model = cls(**kwargs)
        model.load_state_dict(torch.load(path))
        return model


VALIDATION_FRACTION = 0.15
ADAPTIVE_MAX_EPOCHS = 100


def connected_parts(regions_gdf: gpd.GeoDataFrame) -> np.ndarray:
    """Label of the connected part (regions linked by touching) each region belongs to."""
    geometries = gpd.GeoDataFrame(geometry=regions_gdf.geometry.to_numpy(), crs=regions_gdf.crs)
    pairs = gpd.sjoin(geometries, geometries, predicate="intersects")
    parent = np.arange(len(geometries))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return int(i)

    for a, b in zip(pairs.index.to_numpy(), pairs["index_right"].to_numpy()):
        parent[root(a)] = root(b)
    return np.array([root(i) for i in range(len(geometries))])


def spatial_validation_mask(
    regions_gdf: gpd.GeoDataFrame,
    fraction: float = VALIDATION_FRACTION,
    seed: int = 0,
    groups: "np.ndarray | None" = None,
) -> "np.ndarray | None":
    """
    Mark whole blocks of regions for validation, so they do not interleave with training regions.

    Blocks are H3 cells three resolutions coarser than the regions (from their median area, so
    any regions work), two coarser for small areas. Every group (by default each connected part
    of the regions, e.g. one per city) gives about `fraction` of its regions, so a small city
    does not lose most of its regions to one block. Returns None when the regions are too few
    to split.
    """
    import h3

    from srai.spatial_split import train_test_spatial_split

    if regions_gdf.crs is None:  # areas and H3 cells need to know what the coordinates are
        return None
    try:
        utm_crs = regions_gdf.estimate_utm_crs()
    except RuntimeError:  # no UTM zone, e.g. all regions north of 84°N
        return None
    area = regions_gdf.geometry.to_crs(utm_crs).area.median()
    resolution = min(range(16), key=lambda r: abs(np.log(h3.average_hexagon_area(r, "m^2") / area)))
    # stratified by group only: counts of regions per block need not vary
    points = gpd.GeoDataFrame(
        {"block": connected_parts(regions_gdf) if groups is None else np.asarray(groups)},
        geometry=regions_gdf.representative_point(),
        crs=regions_gdf.crs,
        index=regions_gdf.index,
    ).to_crs(4326)  # H3 indexes longitude and latitude
    for parent in (resolution - 3, resolution - 2):
        if parent < 0:
            continue
        _, validation = train_test_spatial_split(
            points,
            parent,
            target_column="block",
            categorical=True,
            test_size=fraction,
            random_state=seed,
            verbose=False,
        )
        if validation is not None and 0 < len(validation) < len(points):
            return regions_gdf.index.isin(validation.index)
    return None


def warn_no_validation() -> None:
    """Warn that training runs without a validation set, at a constant rate."""
    warnings.warn(
        "No spatial validation set (too few regions, no CRS, or held-out blocks without usable"
        " pairs): training on all regions at a constant learning rate for max_epochs"
        " (default 3).",
        stacklevel=3,
    )


def adaptive_lr_callback(monitor: str, patience: int = 2, floor_fraction: float = 0.01) -> Any:
    """
    Halve the learning rate when the validation loss stops improving, stop training at the floor.

    After `patience` validations without a new best the rate halves (ReduceLROnPlateau); once it
    reaches `floor_fraction` x the initial rate and the loss still does not improve for `patience`
    validations, training stops. The data decide the length; max_epochs is only an upper bound.
    When training ends the model gets back the weights of the epoch with the lowest validation
    loss, so validations after the best one only cost time.
    """
    import pytorch_lightning as pl
    import torch

    class AdaptiveLearningRate(pl.Callback):  # type: ignore[misc]
        def __init__(self) -> None:
            self.scheduler: Any = None
            self.flat = 0  # validations at the floor without a new best
            self.best_loss = float("inf")
            self.best_weights: Any = None

        def on_validation_epoch_end(self, trainer: Any, module: Any) -> None:
            if trainer.sanity_checking or monitor not in trainer.callback_metrics:
                return
            optimizer = trainer.optimizers[0]
            if self.scheduler is None:
                self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer,
                    factor=0.5,
                    patience=patience,
                    threshold=1e-3,
                    min_lr=floor_fraction * optimizer.param_groups[0]["lr"],
                    eps=0,  # the default 1e-8 would stop small rates above their floor
                )
            at_floor = optimizer.param_groups[0]["lr"] <= self.scheduler.min_lrs[0] * (1 + 1e-6)
            best = self.scheduler.best
            loss = float(trainer.callback_metrics[monitor])
            if loss < self.best_loss:
                self.best_loss = loss
                self.best_weights = {
                    k: v.detach().to("cpu", copy=True) for k, v in module.state_dict().items()
                }
            self.scheduler.step(loss)
            # ReduceLROnPlateau resets its own counter at the floor, so count here
            self.flat = self.flat + 1 if at_floor and self.scheduler.best == best else 0
            if self.flat > patience:
                trainer.should_stop = True

        def on_fit_end(self, trainer: Any, module: Any) -> None:
            if self.best_weights is not None:
                module.load_state_dict(self.best_weights)

    return AdaptiveLearningRate()


class Embedder(abc.ABC):
    """Abstract class for embedders."""

    @abc.abstractmethod
    def transform(
        self,
        regions_gdf: gpd.GeoDataFrame,
        features_gdf: gpd.GeoDataFrame,
        joint_gdf: gpd.GeoDataFrame,
    ) -> pd.DataFrame:  # pragma: no cover
        """
        Embed regions using features.

        Args:
            regions_gdf (gpd.GeoDataFrame): Region indexes and geometries.
            features_gdf (gpd.GeoDataFrame): Feature indexes, geometries and feature values.
            joint_gdf (gpd.GeoDataFrame): Joiner result with region-feature multi-index.

        Returns:
            pd.DataFrame: Embedding and geometry index for each region in regions_gdf.

        Raises:
            ValueError: If any of the gdfs index names is None.
            ValueError: If joint_gdf.index is not of type pd.MultiIndex or doesn't have 2 levels.
            ValueError: If index levels in gdfs don't overlap correctly.
        """
        raise NotImplementedError

    # @abc.abstractmethod
    # def save(self, path: Union[Path, str]) -> None:
    #     """
    #     Save the embedder to a directory.

    #     Args:
    #         path (Path): Path to the directory.
    #     """
    #     raise NotImplementedError

    # @classmethod
    # @abc.abstractmethod
    # def load(cls, path: Union[Path, str]) -> "Embedder":
    #     """
    #     Load the embedder from a directory.

    #     Args:
    #         path (Path): Path to the directory.

    #     Returns:
    #         Embedder: The loaded embedder.
    #     """
    #     raise NotImplementedError

    def _validate_indexes(
        self,
        regions_gdf: gpd.GeoDataFrame,
        features_gdf: gpd.GeoDataFrame,
        joint_gdf: gpd.GeoDataFrame,
    ) -> None:
        if regions_gdf.index.name is None:
            raise ValueError("regions_gdf must have a named index.")

        if features_gdf.index.name is None:
            raise ValueError("features_gdf must have a named index.")

        if not isinstance(joint_gdf.index, pd.MultiIndex):
            raise ValueError(
                f"joint_gdf.index must be of type pandas.MultiIndex, not {type(joint_gdf.index)}"
            )

        if len(joint_gdf.index.names) != 2:
            raise ValueError(
                f"joint_gdf.index must have 2 levels, has {len(joint_gdf.index.names)}"
            )

        if regions_gdf.index.name != joint_gdf.index.names[0]:
            raise ValueError(
                f"Name of regions_gdf.index ({regions_gdf.index.name}) must be equal to the name of"
                f" the 1st level of joint_gdf.index ({joint_gdf.index.names[0]})"
            )

        if features_gdf.index.name != joint_gdf.index.names[1]:
            raise ValueError(
                f"Name of features_gdf.index ({features_gdf.index.name}) must be equal to the name"
                f" of the 2nd level of joint_gdf.index ({joint_gdf.index.names[1]})"
            )

    def _remove_geometry_if_present(self, data: gpd.GeoDataFrame) -> pd.DataFrame:
        if GEOMETRY_COLUMN in data.columns:
            data = data.drop(columns=GEOMETRY_COLUMN)
        return pd.DataFrame(data)


ModelT = TypeVar("ModelT", bound=Model)
