"""Tests for Hex2Vec model."""

from contextlib import nullcontext as does_not_raise
from typing import Any

import pytest

from srai.embedders.hex2vec.model import Hex2VecModel, _binary_f1


@pytest.mark.parametrize(  # type: ignore
    "layer_sizes,expectation",
    [
        ([], pytest.raises(ValueError)),
        ([15], pytest.raises(ValueError)),
        ([15, 10], does_not_raise()),
        ([15, 10, 5], does_not_raise()),
    ],
)
def test_model_raises_with_incorrect_layer_sizes(layer_sizes: list[int], expectation: Any) -> None:
    """Test if Hex2VecModel raises with incorrect layer_sizes."""
    with expectation:
        Hex2VecModel(layer_sizes=layer_sizes)


def test_layers_initialized_correctly() -> None:
    """Test if Hex2VecModel layers are initialized correctly."""
    layer_sizes = [15, 10, 5]

    model = Hex2VecModel(layer_sizes=layer_sizes)
    for i, layer in enumerate(model.encoder):
        if i % 2 == 0:
            assert layer.in_features == layer_sizes[i // 2]
            assert layer.out_features == layer_sizes[i // 2 + 1]


@pytest.mark.parametrize(  # type: ignore
    "scores,labels",
    [
        ([2.0, -1.0, 0.5, -3.0], [1, 0, 0, 1]),
        ([-2.0, -1.0], [1, 1]),  # nothing predicted a neighbour
        ([1.0, -1.0], [0, 0]),  # no neighbours
        ([0.0, 3.0], [1, 1]),  # score 0 is probability 0.5, not a neighbour
    ],
)
def test_binary_f1_matches_torchmetrics(scores: list[float], labels: list[int]) -> None:
    """The F1 logged in training equals torchmetrics' binary F1 of the probabilities."""
    import torch
    from torchmetrics.functional import f1_score

    s, y = torch.tensor(scores), torch.tensor(labels, dtype=torch.float32)
    expected = f1_score(torch.sigmoid(s), y.int(), task="binary")

    assert torch.isclose(_binary_f1(s, y), expected)
