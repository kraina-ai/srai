"""Tests of the dataset and positives of Loc2Vec, on made-up tiles."""

from itertools import chain

import numpy as np
import pytest
import torch
from pytorch_lightning import seed_everything
from torch.utils.data import DataLoader

from srai.embedders.loc2vec.dataset import GroupBatchSampler, Loc2VecDataset
from srai.embedders.loc2vec.rendering import encode_tile, positive_views


def _tile(value: int) -> bytes:
    return encode_tile(np.full((12, 16, 16), value, dtype=np.uint8))


def test_dataset() -> None:
    """Test if an item is the anchor of a location with a few of its own positives."""
    # Pixels of location i are i, and those of its positive k are 10 * i + k.
    tiles = [_tile(i) for i in range(3)]
    positives = [[_tile(10 * i + k) for k in range(20)] for i in range(3)]
    dataset = Loc2VecDataset(np.array(tiles, dtype=object), positives)
    assert len(dataset) == 3

    seed_everything(0)
    draws = set()
    for _ in range(20):
        anchor, drawn = dataset[1]
        assert anchor.shape == (12, 16, 16)
        assert drawn.shape == (5, 12, 16, 16)
        assert anchor.dtype == drawn.dtype == torch.float32
        assert torch.equal(anchor, torch.full((12, 16, 16), 1 / 255))
        numbers = (drawn[:, 0, 0, 0] * 255).round().int().tolist()
        # Five different positives of location 1, in order.
        assert numbers == sorted(set(numbers))
        assert len(numbers) == 5
        assert all(10 <= number < 30 for number in numbers)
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
        Loc2VecDataset(tiles, positives[:2])
    with pytest.raises(ValueError, match="needs 5 positives or more"):
        Loc2VecDataset(tiles, [own[:4] for own in positives])


def test_dataset_of_anchors() -> None:
    """Test if tiles of bits are decoded, with or without positives."""
    pixels = np.random.default_rng(0).integers(0, 2, (4, 12, 16, 16), dtype=np.uint8)
    tiles = [encode_tile(np.packbits(tile, axis=-1)) for tile in pixels]

    dataset = Loc2VecDataset(tiles)
    assert len(dataset) == 4
    alone = dataset[2]
    assert isinstance(alone, torch.Tensor)
    assert torch.equal(alone, torch.from_numpy(pixels[2]).float())
    assert next(iter(DataLoader(dataset, batch_size=4))).shape == (4, 12, 16, 16)

    anchor, drawn = Loc2VecDataset(tiles, [[tile] * 7 for tile in tiles], positives_per_item=3)[2]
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


def test_group_batch_sampler() -> None:
    """Test if every batch is of one group, and every location of a group comes once an epoch."""
    groups = [range(7), range(7, 10), range(10, 11)]  # the last group cannot make a batch
    sampler = GroupBatchSampler([len(g) for g in groups], batch_size=3)
    seed_everything(0)
    epochs = [list(sampler) for _ in range(2)]
    assert epochs[0] != epochs[1]  # a new order every epoch
    for batches in epochs:
        assert len(batches) == len(sampler) == 3  # 7 = 3 + 3 + 1 (left out), 3, 1 (left out)
        assert all(1 < len(b) <= 3 and any(set(b) <= set(g) for g in groups) for b in batches)
        drawn = list(chain.from_iterable(batches))
        # Each location once, but one of the first group, at random, and the last group alone.
        assert len(drawn) == len(set(drawn)) == 9
        assert {7, 8, 9} <= set(drawn) <= set(range(10))

    # With weights, locations of weight 0 are never drawn.
    weighted = GroupBatchSampler([7, 3, 1], batch_size=3, weights=[1] * 6 + [0] + [1] * 4)
    assert all(6 not in b for _ in range(20) for b in weighted)
    # Weighted draws repeat locations: a batch keeps each once, or it would be its own negative.
    skewed = GroupBatchSampler([4, 3], batch_size=4, weights=[100, 1, 1, 1, 0, 0, 0])
    batches = [b for _ in range(50) for b in skewed]
    assert batches and all(len(b) == len(set(b)) and set(b) <= {0, 1, 2, 3} for b in batches)
    assert len(skewed) == 1  # the group of zero weights makes no batch
