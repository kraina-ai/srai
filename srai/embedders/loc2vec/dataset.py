"""
Loc2VecDataset.

Tiles of locations that Loc2Vec [1] is trained on: an anchor and positives of each location, as
drawn by `Loc2VecTileRenderer`.

References:
    1. https://sentiance.com/loc2vec-learning-location-embeddings-w-triplet-loss-networks
"""

from collections.abc import Iterator, Sequence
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

        Raises:
            ValueError: If there are positives of another number of locations, or fewer than
                positives_per_item of a location.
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
        if positives is not None and any(len(own) < positives_per_item for own in positives):
            raise ValueError(
                f"Every location needs {positives_per_item} positives or more: draw more of them"
                " (positives_per_location) or fewer into a batch (positives_per_batch)."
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


class GroupBatchSampler:
    """
    Batches of locations of one group each, such as of one city.

    Negatives of a location are the other locations of its batch: in batches of one city, they are
    of its city. Groups are consecutive ranges of locations, as datasets of a `ConcatDataset`.
    Every epoch, the locations of each group are shuffled, or drawn in proportion to weights with
    replacement, and cut into batches; batches of all groups come in random order. A location
    drawn twice into a batch is kept once there, as it would be its own negative. A batch of one
    location is left out, as it has no negative, and so is a group of weights that are all zero.
    """

    def __init__(
        self,
        group_sizes: Sequence[int],
        batch_size: int,
        weights: Optional[Sequence[float]] = None,
    ):
        """
        Initialize the GroupBatchSampler.

        Args:
            group_sizes (Sequence[int]): Number of locations of each group.
            batch_size (int): Number of locations in a batch.
            weights (Optional[Sequence[float]], optional): Weight of each location, of all groups
                one after another. Defaults to None: every location once an epoch.
        """
        self._group_sizes = list(group_sizes)
        self._batch_size = batch_size
        self._weights = weights

    def __iter__(self) -> Iterator[list[int]]:
        """
        Draw batches of an epoch.

        Yields:
            list[int]: Indices of the locations of a batch.
        """
        import torch

        batches = []
        for start, size in zip(self._starts(), self._sizes()):
            if size == 0:
                continue
            if self._weights is None:
                order = torch.randperm(size)
            else:
                weights = torch.tensor(self._weights[start : start + size], dtype=torch.double)
                order = torch.multinomial(weights, size, replacement=True)
            indices = (order + start).tolist()
            batches += [
                list(dict.fromkeys(indices[i : i + self._batch_size]))
                for i in range(0, size, self._batch_size)
            ]
        batches = [batch for batch in batches if len(batch) > 1]
        for i in torch.randperm(len(batches)).tolist():
            yield batches[i]

    def __len__(self) -> int:
        """
        Return the number of batches of an epoch.

        Returns:
            int: Number of batches.
        """
        return sum(
            size // self._batch_size + (size % self._batch_size > 1) for size in self._sizes()
        )

    def _starts(self) -> list[int]:
        return [sum(self._group_sizes[:i]) for i in range(len(self._group_sizes))]

    def _sizes(self) -> list[int]:
        """Group sizes, 0 for a group whose weights are all zero: no location of it is drawn."""
        if self._weights is None:
            return self._group_sizes
        return [
            size if any(self._weights[start : start + size]) else 0
            for start, size in zip(self._starts(), self._group_sizes)
        ]
