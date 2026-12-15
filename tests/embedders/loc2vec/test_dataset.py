"""Tests of stored tiles and the dataset of Loc2Vec, on made-up arrays."""

from pathlib import Path

import numpy as np
import pytest
import torch
from pytorch_lightning import seed_everything
from torch.utils.data import DataLoader

from srai.embedders.loc2vec.dataset import (
    Loc2VecDataset,
    decode_tiles,
    render_training_tiles,
    tile_occupancy,
)
from srai.embedders.loc2vec.rendering import positive_views
from tests.embedders.loc2vec.conftest import CENTER, meters, requires_renderer


def test_decode_tiles_and_occupancy() -> None:
    """Test if both encodings give the same input of the model and the same occupancy."""
    pixels = np.random.default_rng(0).integers(0, 2, (3, 12, 16, 16), dtype=np.uint8)
    pixels[1] = 0
    from_bits = decode_tiles(np.packbits(pixels, axis=-1), "bits")
    from_bytes = decode_tiles(pixels * 255, "uint8")

    assert from_bits.shape == (3, 12, 16, 16)
    assert from_bits.dtype == torch.float32
    assert torch.equal(from_bits, torch.from_numpy(pixels).float())
    assert torch.equal(from_bytes, from_bits)
    # Antialiased pixels keep their shade as bytes.
    assert decode_tiles(np.array([[51]], dtype=np.uint8), "uint8").item() == pytest.approx(0.2)

    occupancy = tile_occupancy(np.packbits(pixels, axis=-1), "bits")
    np.testing.assert_allclose(occupancy, pixels.reshape(3, -1).mean(axis=1))
    np.testing.assert_allclose(tile_occupancy(pixels * 255, "uint8"), occupancy)
    assert occupancy[1] == 0


def test_dataset() -> None:
    """Test if an item is the anchor of a location with a few of its own positives."""
    # Pixels of location i are i, and those of its positive k are 10 * i + k.
    anchors = np.arange(6, dtype=np.uint8)[:, None, None, None] * np.ones((1, 12, 16, 16), np.uint8)
    locations = np.array([1, 3, 4])
    positives = (10 * locations[:, None] + np.arange(20, dtype=np.uint8)[None, :])[
        :, :, None, None, None
    ] * np.ones((1, 1, 12, 16, 16), np.uint8)
    dataset = Loc2VecDataset(anchors, positives, locations, pixel_encoding="uint8")
    assert len(dataset) == 3

    seed_everything(0)
    draws = set()
    for _ in range(20):
        anchor, drawn = dataset[1]
        assert anchor.shape == (12, 16, 16)
        assert drawn.shape == (5, 12, 16, 16)
        assert anchor.dtype == drawn.dtype == torch.float32
        assert torch.equal(anchor, torch.full((12, 16, 16), 3 / 255))
        numbers = (drawn[:, 0, 0, 0] * 255).round().int().tolist()
        # Five different positives of location 3.
        assert len(set(numbers)) == 5
        assert all(30 <= number < 50 for number in numbers)
        draws.add(tuple(numbers))
    assert len(draws) > 10

    seed_everything(0)
    first = dataset[1][1]
    seed_everything(0)
    assert torch.equal(dataset[1][1], first)

    # A batch of Loc2Vec: 20 locations with 5 positives each would be 100 pairs.
    batch_anchors, batch_positives = next(iter(DataLoader(dataset, batch_size=3)))
    assert batch_anchors.shape == (3, 12, 16, 16)
    assert batch_positives.shape == (3, 5, 12, 16, 16)

    with pytest.raises(ValueError, match="positives of each"):
        Loc2VecDataset(anchors, positives[:2], locations)


def test_dataset_of_anchors_from_files(tmp_path: Path) -> None:
    """Test if memory-mapped tiles of bits are decoded, with or without positives."""
    pixels = np.random.default_rng(0).integers(0, 2, (4, 12, 16, 16), dtype=np.uint8)
    np.save(tmp_path / "anchors.npy", np.packbits(pixels, axis=-1))
    np.save(tmp_path / "positives.npy", np.packbits(np.stack([pixels] * 7, axis=1), axis=-1))
    anchors = np.load(tmp_path / "anchors.npy", mmap_mode="r")
    positives = np.load(tmp_path / "positives.npy", mmap_mode="r")

    dataset = Loc2VecDataset(anchors)
    assert len(dataset) == 4
    alone = dataset[2]
    assert isinstance(alone, torch.Tensor)
    assert torch.equal(alone, torch.from_numpy(pixels[2]).float())
    assert next(iter(DataLoader(dataset, batch_size=4))).shape == (4, 12, 16, 16)

    anchor, drawn = Loc2VecDataset(anchors, positives, positives_per_item=3)[2]
    assert drawn.shape == (3, 12, 16, 16)
    assert torch.equal(drawn[0], anchor)


def test_positive_views() -> None:
    """Test if positives are within 80 m on each axis of their location, at any bearing."""
    centers = np.array([[7.42, 43.73], [17.0, 51.1], [25.0, 68.0]])
    views, bearings = positive_views(centers, count=500, seed=0)
    assert views.shape == (1500, 2)
    assert bearings.shape == (1500,)
    assert bearings.min() >= 0
    assert bearings.max() < 360
    assert bearings.std() == pytest.approx(360 / 12**0.5, rel=0.1)

    own = np.repeat(centers, 500, axis=0)
    north = np.radians(views[:, 1] - own[:, 1]) * 6378137
    east = np.radians(views[:, 0] - own[:, 0]) * 6378137 * np.cos(np.radians(own[:, 1]))
    for offsets in (east, north):
        assert np.abs(offsets).max() <= 80 + 1e-6
        # Uniform between -80 and 80 m, at every latitude.
        for location in range(3):
            of_location = offsets[location * 500 : (location + 1) * 500]
            assert np.abs(of_location).max() > 75
            assert of_location.mean() == pytest.approx(0, abs=8)
            assert of_location.std() == pytest.approx(160 / 12**0.5, rel=0.1)

    again, _ = positive_views(centers, count=500, seed=0)
    np.testing.assert_array_equal(again, views)
    assert not np.array_equal(positive_views(centers, count=500, seed=1)[0], views)


@requires_renderer  # type: ignore
def test_render_training_tiles(mbtiles_path: Path, tmp_path: Path) -> None:
    """Test if anchors and positives of locations with anything drawn are stored in files."""
    centers = np.array([CENTER, meters(5000, 5000), meters(30, 0)])
    anchors, positives, locations, occupancy = render_training_tiles(
        mbtiles_path, centers, tmp_path, positives_per_location=4, seed=0, pixel_encoding="bits"
    )

    assert anchors.shape == (3, 12, 128, 16)
    assert positives.shape == (2, 4, 12, 128, 16)
    # Nothing is drawn 7 km away: the location does not train.
    assert locations.tolist() == [0, 2]
    assert occupancy[1] == 0
    assert occupancy[0] == pytest.approx(1406 / (12 * 128 * 128), rel=0.05)
    assert not anchors[1].any()

    # The files hold what was returned.
    np.testing.assert_array_equal(np.load(tmp_path / "anchors.npy"), anchors)
    np.testing.assert_array_equal(
        np.load(tmp_path / "positives.npy").reshape(positives.shape), positives
    )

    # Positives show the same place from elsewhere: something of it, never the same picture.
    for location in range(2):
        for positive in positives[location]:
            assert positive.any()
            assert not np.array_equal(positive, anchors[locations[location]])
    assert len({positive.tobytes() for positive in positives.reshape(8, -1)}) == 8

    # The same seed gives the same views, whatever the encoding.
    as_bytes = render_training_tiles(
        mbtiles_path, centers, tmp_path / "bytes", positives_per_location=4, seed=0
    )
    assert as_bytes[1].shape == (2, 4, 12, 128, 128)
    np.testing.assert_array_equal(np.packbits(as_bytes[1] >= 128, axis=-1), positives)
    np.testing.assert_allclose(as_bytes[3], occupancy)

    kept = render_training_tiles(
        mbtiles_path, centers, tmp_path, positives_per_location=4, seed=1, min_occupancy=None
    )
    assert kept[1].shape == (3, 4, 12, 128, 128)
    assert kept[2].tolist() == [0, 1, 2]
