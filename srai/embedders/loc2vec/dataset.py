"""
Loc2VecDataset.

Tiles of locations that Loc2Vec [1] is trained on: an anchor and positives of each location, as
drawn by `Loc2VecTileRenderer`.

References:
    1. https://sentiance.com/loc2vec-learning-location-embeddings-w-triplet-loss-networks
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Optional, Union

import numpy as np

from srai._optional import import_optional_dependencies
from srai.embedders.loc2vec.rendering import decode_tile

if TYPE_CHECKING:  # pragma: no cover
    import torch

try:  # pragma: no cover
    from torch.utils.data import Dataset

except ImportError:
    from srai.embedders._pytorch_stubs import Dataset


class Loc2VecDataset(Dataset["torch.Tensor"]):  # type: ignore
    """
    Dataset of tiles of locations.

    An item is a location: its anchor with a few of its positives, drawn at random each time, or
    its anchor alone if the dataset has no positives.
    """

    def __init__(
        self,
        tiles: Sequence[bytes],
        positives: Optional[Sequence[Sequence[bytes]]] = None,
        positives_per_item: int = 5,
    ):
        """
        Initialize the Loc2VecDataset.

        Tiles stay compressed and are decoded item by item: all of them as 32-bit floats would
        take 32 times the memory of `bits`, and some 600 times that of compressed tiles.

        Args:
            tiles (Sequence[bytes]): Compressed anchors of N locations, as in the `tile` column of
                `Loc2VecTileRenderer`.
            positives (Optional[Sequence[Sequence[bytes]]], optional): Compressed positives of
                each location, as in the `positives` column. Defaults to None: items are anchors.
            positives_per_item (int, optional): Number of positives drawn of a location, without
                replacement. Loc2Vec draws 5 of 20. Defaults to 5.
        """
        import_optional_dependencies(dependency_group="torch", modules=["torch"])
        self._tiles = tiles
        self._positives = positives
        self._positives_per_item = positives_per_item
        if positives is not None and len(positives) != len(tiles):
            raise ValueError(
                f"There must be positives of each of {len(tiles)} locations,"
                f" not of {len(positives)}."
            )

    def __len__(self) -> int:
        """
        Return the number of locations.

        Returns:
            int: Number of locations.
        """
        return len(self._tiles)

    def __getitem__(
        self, index: int
    ) -> Union["torch.Tensor", tuple["torch.Tensor", "torch.Tensor"]]:
        """
        Return tiles of a location.

        Args:
            index (int): Number of the location in the dataset.

        Returns:
            Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]: The anchor of shape
                (channels, tile_size, tile_size) and positives of shape
                (positives_per_item, channels, tile_size, tile_size), or the anchor alone. Values
                are between 0 and 1.
        """
        import torch

        anchor = torch.from_numpy(decode_tile(self._tiles[index]))
        if self._positives is None:
            return anchor
        own = self._positives[index]
        drawn = torch.randperm(len(own))[: self._positives_per_item].sort().values.tolist()
        return anchor, torch.from_numpy(np.stack([decode_tile(own[i]) for i in drawn]))
