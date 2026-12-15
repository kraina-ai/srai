"""
Loc2VecDataset.

Tiles of locations that Loc2Vec [1] is trained on: an anchor and positives of each location,
rendered once and kept on disk.

References:
    1. https://sentiance.com/loc2vec-learning-location-embeddings-w-triplet-loss-networks
"""

from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Union

import numpy as np

from srai._optional import import_optional_dependencies
from srai.embedders.loc2vec.rendering import (
    TILE_SIZE,
    PixelEncoding,
    positive_views,
    render_tiles,
)
from srai.loaders.osm_loaders.filters import LOC2VEC_CHANNEL_GEOMETRY

if TYPE_CHECKING:  # pragma: no cover
    import torch

try:  # pragma: no cover
    from torch.utils.data import Dataset

except ImportError:
    from srai.embedders._pytorch_stubs import Dataset

_CHUNK = 256


def decode_tiles(tiles: np.ndarray, pixel_encoding: PixelEncoding) -> "torch.Tensor":
    """
    Turn stored tiles into the input of the model.

    Args:
        tiles (np.ndarray): Tiles of shape (..., tile_size, tile_size), or
            (..., tile_size, tile_size / 8) of `bits`.
        pixel_encoding (PixelEncoding): How the tiles are stored: `uint8` or `bits`.

    Returns:
        torch.Tensor: Tiles of shape (..., tile_size, tile_size) with values between 0 and 1.
    """
    import torch

    if pixel_encoding == "bits":
        return torch.from_numpy(np.unpackbits(tiles, axis=-1)).float()
    return torch.from_numpy(np.array(tiles)).float().div_(255)


def tile_occupancy(tiles: np.ndarray, pixel_encoding: PixelEncoding) -> np.ndarray:
    """
    Calculate the share of pixels of each tile that are drawn, over all channels.

    Args:
        tiles (np.ndarray): N stored tiles, of shape (N, channels, height, width).
        pixel_encoding (PixelEncoding): How the tiles are stored: `uint8` or `bits`.

    Returns:
        np.ndarray: Shares of pixels with a value of at least 128, or of set bits, of shape (N,).
    """
    occupancy = np.empty(len(tiles))
    for start in range(0, len(tiles), _CHUNK):
        chunk = tiles[start : start + _CHUNK]
        drawn = np.unpackbits(chunk, axis=-1) if pixel_encoding == "bits" else chunk >= 128
        occupancy[start : start + _CHUNK] = drawn.reshape(len(chunk), -1).mean(axis=1)
    return occupancy


def render_training_tiles(
    mbtiles_path: Union[str, Path],
    centers: np.ndarray,
    directory: Union[str, Path],
    positives_per_location: int = 20,
    max_shift_meters: float = 80.0,
    min_occupancy: Optional[float] = 0.0,
    seed: Optional[int] = None,
    **render_arguments: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Render an anchor of every location and positives of training locations into files.

    As in Loc2Vec, positives are rendered once, before training: the map is shifted and rotated
    before it is rasterized. Tiles are written to `anchors.npy` and `positives.npy` and stay on
    disk: the returned arrays are memory-mapped. A location takes 24 KiB per tile of 12 channels
    as `bits` (0.5 MB with 20 positives) and 8 times as much as `uint8`.

    Args:
        mbtiles_path (Union[str, Path]): MBTiles file made by `build_vector_tiles`.
        centers (np.ndarray): Longitudes and latitudes of N locations, of shape (N, 2).
        directory (Union[str, Path]): Directory of the files. Existing ones are replaced.
        positives_per_location (int, optional): Number of positives of a location.
            Defaults to 20.
        max_shift_meters (float, optional): The largest offset of a positive on an axis.
            Defaults to 80.
        min_occupancy (Optional[float], optional): Locations train only if a larger share of
            pixels of their anchor is drawn. Not in Loc2Vec, whose locations were places that
            people visit: an empty tile is no different from any other empty tile, which it
            would be pushed away from as a negative. Defaults to 0: empty tiles are left out.
            None keeps all.
        seed (Optional[int], optional): Seed of offsets and bearings. Defaults to None.
        **render_arguments (Any): Arguments of `render_tiles`: `channel_geometry`,
            `meters_per_pixel`, `tile_size`, `line_widths`, `dot_radius`, `pixel_encoding`,
            `processes`.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: Anchors of shape
            (N, channels, height, width), positives of M training locations of shape
            (M, positives_per_location, channels, height, width), indexes of training locations
            among all of shape (M,), and occupancy of anchors of shape (N,).
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    centers = np.asarray(centers, dtype=np.float64).reshape(-1, 2)
    pixel_encoding = render_arguments.get("pixel_encoding", "uint8")
    meters_per_pixel = render_arguments.pop("meters_per_pixel", None)
    resolution = {} if meters_per_pixel is None else {"meters_per_pixel": meters_per_pixel}
    size = render_arguments.get("tile_size", TILE_SIZE)
    tile = (
        len(render_arguments.get("channel_geometry", LOC2VEC_CHANNEL_GEOMETRY)),
        size,
        size // 8 if pixel_encoding == "bits" else size,
    )

    anchors = np.lib.format.open_memmap(
        directory / "anchors.npy", "w+", np.uint8, (len(centers), *tile)
    )
    render_tiles(mbtiles_path, centers, out=anchors, **resolution, **render_arguments)

    occupancy = tile_occupancy(anchors, pixel_encoding)
    locations = np.arange(len(centers))
    if min_occupancy is not None:
        locations = locations[occupancy > min_occupancy]
    if meters_per_pixel is not None and np.ndim(meters_per_pixel):
        resolution = {
            "meters_per_pixel": np.repeat(
                np.asarray(meters_per_pixel)[locations], positives_per_location
            )
        }

    positives = np.lib.format.open_memmap(
        directory / "positives.npy",
        "w+",
        np.uint8,
        (len(locations), positives_per_location, *tile),
    )
    views, bearings = positive_views(
        centers[locations], positives_per_location, max_shift_meters, seed
    )
    # A view of the file with positives of all locations in a row.
    render_tiles(
        mbtiles_path,
        views,
        bearings,
        out=positives.reshape(-1, *tile),
        **resolution,
        **render_arguments,
    )
    return anchors, positives, locations, occupancy


class Loc2VecDataset(Dataset["torch.Tensor"]):  # type: ignore
    """
    Dataset of tiles of locations.

    An item is a location: its anchor with a few of its positives, drawn at random each time, or
    its anchor alone if the dataset has no positives.
    """

    def __init__(
        self,
        anchors: np.ndarray,
        positives: Optional[np.ndarray] = None,
        locations: Optional[np.ndarray] = None,
        positives_per_item: int = 5,
        pixel_encoding: PixelEncoding = "bits",
    ):
        """
        Initialize the Loc2VecDataset.

        Tiles stay where they are, for example in memory-mapped files, and are decoded item by
        item: all of them as 32-bit floats would take 32 times the memory of `bits`.

        Args:
            anchors (np.ndarray): Stored anchors of shape (N, channels, height, width).
            positives (Optional[np.ndarray], optional): Stored positives of M locations of shape
                (M, positives, channels, height, width). Defaults to None: items are anchors.
            locations (Optional[np.ndarray], optional): Indexes of anchors of the M locations of
                the dataset. Defaults to None: all anchors, in order.
            positives_per_item (int, optional): Number of positives drawn of a location, without
                replacement. Loc2Vec draws 5 of 20. Defaults to 5.
            pixel_encoding (PixelEncoding, optional): How tiles are stored. Defaults to "bits".
        """
        import_optional_dependencies(dependency_group="torch", modules=["torch"])
        self._anchors = anchors
        self._positives = positives
        self._locations = np.arange(len(anchors)) if locations is None else locations
        self._positives_per_item = positives_per_item
        self._pixel_encoding = pixel_encoding
        if positives is not None and len(positives) != len(self._locations):
            raise ValueError(
                f"There must be positives of each of {len(self._locations)} locations,"
                f" not of {len(positives)}."
            )

    def __len__(self) -> int:
        """
        Return the number of locations.

        Returns:
            int: Number of locations.
        """
        return len(self._locations)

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

        anchor = decode_tiles(self._anchors[self._locations[index]], self._pixel_encoding)
        if self._positives is None:
            return anchor
        # ponytail: tiles are read in this process (DataLoader's default); with worker
        # processes the arrays would be pickled whole, pass paths and open them per worker then.
        drawn = torch.randperm(self._positives.shape[1])[: self._positives_per_item]
        positives = self._positives[index, np.sort(drawn.numpy())]
        return anchor, decode_tiles(positives, self._pixel_encoding)
