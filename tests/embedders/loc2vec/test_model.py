"""Tests of the model and the loss of Loc2Vec, on made-up tensors."""

import math

import pytest
import torch
from pytorch_lightning import seed_everything
from torch import nn

from srai.embedders.loc2vec.model import Loc2VecModel, soft_pn_loss


def test_parameters_of_figure_12() -> None:
    """Test if the model has the 305,040 parameters of the post, as Keras counts them."""
    model = Loc2VecModel()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    statistics = sum(b.numel() for name, b in model.named_buffers() if "running" in name)

    assert trainable == 304_016
    assert statistics == 1_024
    assert trainable + statistics == 305_040


def test_layers_of_figure_12() -> None:
    """Test the layers, feature maps of 6x6 before the dense layer and Keras' defaults."""
    model = Loc2VecModel()
    convolutions = [layer for layer in model.encoder if isinstance(layer, torch.nn.Conv2d)]
    dense = [layer for layer in model.encoder if isinstance(layer, torch.nn.Linear)]

    assert isinstance(model.encoder[0], torch.nn.Dropout2d)
    assert model.encoder[0].p == 0.1
    assert [(c.out_channels, c.kernel_size[0]) for c in convolutions] == [
        (32, 3),
        (32, 3),
        (64, 3),
        (64, 3),
        (128, 3),
        (64, 1),
        (64, 1),
    ]
    assert sum(isinstance(layer, torch.nn.MaxPool2d) for layer in model.encoder) == 4
    assert [(d.in_features, d.out_features) for d in dense] == [(6 * 6 * 64, 64), (64, 16)]
    # The embedding is linear: nothing follows the last layer.
    assert model.encoder[-1] is dense[-1]

    normalizations = [layer for layer in model.encoder if "BatchNorm" in type(layer).__name__]
    assert len(normalizations) == 8
    assert {(n.momentum, n.eps) for n in normalizations} == {(0.01, 1e-3)}
    assert {
        layer.negative_slope for layer in model.encoder if isinstance(layer, torch.nn.LeakyReLU)
    } == {0.3}
    assert all(not convolution.bias.any() for convolution in convolutions)
    optimizer = model.configure_optimizers()
    assert isinstance(optimizer, torch.optim.Adam)
    assert optimizer.defaults["lr"] == 0.001
    assert optimizer.defaults["eps"] == 1e-7


def test_forward() -> None:
    """Test shapes of embeddings, also of other tiles than the default."""
    seed_everything(0)
    model = Loc2VecModel().eval()
    embeddings = model(torch.rand(3, 12, 128, 128))
    assert embeddings.shape == (3, 16)
    assert embeddings.isfinite().all()
    # Embeddings are not normalized.
    assert not torch.allclose(embeddings.norm(dim=-1), torch.ones(3))

    small = Loc2VecModel(in_channels=5, tile_size=64, embedding_size=8).eval()
    assert small(torch.rand(2, 5, 64, 64)).shape == (2, 8)
    with pytest.raises(ValueError, match="multiple of 16"):
        Loc2VecModel(tile_size=100)


def test_soft_pn_loss_formula() -> None:
    """Test the loss against the formula of PN-Net, triplet by triplet."""
    locations, per_location = 6, 5
    generator = torch.Generator().manual_seed(1)
    anchors = torch.randn(locations, 16, generator=generator)
    positives = anchors[:, None] + 0.7 * torch.randn(
        locations, per_location, 16, generator=generator
    )

    torch.manual_seed(2)
    loss, closer = soft_pn_loss(anchors, positives)
    # The same draw of negatives: a random other location of each pair.
    torch.manual_seed(2)
    shifts = torch.randint(1, locations, (locations, per_location))

    losses, in_order = [], []
    for i in range(locations):
        for k in range(per_location):
            negative = anchors[(i + int(shifts[i, k])) % locations]
            assert (i + int(shifts[i, k])) % locations != i
            d_positive = math.dist(anchors[i].tolist(), positives[i, k].tolist())
            d_star = min(
                math.dist(anchors[i].tolist(), negative.tolist()),
                math.dist(positives[i, k].tolist(), negative.tolist()),
            )
            total = math.exp(d_positive) + math.exp(d_star)
            losses.append((math.exp(d_positive) / total) ** 2 + (math.exp(d_star) / total - 1) ** 2)
            in_order.append(d_positive < d_star)

    assert loss.item() == pytest.approx(sum(losses) / len(losses), rel=1e-5)
    assert closer.item() == pytest.approx(sum(in_order) / len(in_order))


def test_soft_pn_loss_limits() -> None:
    """Test the loss of triplets in order, out of order, far away and of equal embeddings."""
    anchors = torch.tensor([[0.0, 0.0], [10.0, 0.0]])

    loss, closer = soft_pn_loss(anchors, anchors[:, None] + torch.tensor([0.0, 0.1]))
    assert loss.item() < 1e-6
    assert closer.item() == 1

    # Positives on top of the anchor of the other location: D(a, p) = 10 and D* = 0.
    loss, closer = soft_pn_loss(anchors, anchors.flip(0)[:, None])
    assert loss.item() == pytest.approx(2, abs=1e-3)
    assert closer.item() == 0

    # Distances whose exponents overflow.
    loss, _ = soft_pn_loss(1e4 * anchors, 1e4 * anchors.flip(0)[:, None])
    assert loss.item() == pytest.approx(2)

    # A collapsed model: all distances are zero, the loss is 0.5 and has a finite gradient.
    collapsed = torch.zeros(4, 16, requires_grad=True)
    loss, closer = soft_pn_loss(collapsed, collapsed[:, None].expand(4, 5, 16))
    loss.backward()
    assert loss.item() == pytest.approx(0.5)
    assert closer.item() == 0
    assert collapsed.grad is not None
    assert collapsed.grad.isfinite().all()

    with pytest.raises(ValueError, match="two or more"):
        soft_pn_loss(anchors[:1], anchors[:1, None])


def test_training_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test if a step is reproducible, has gradients and disables channels of positives only."""
    # There is no trainer to log to.
    monkeypatch.setattr(Loc2VecModel, "log", lambda *args, **kwargs: None)
    anchors, positives = torch.rand(4, 12, 128, 128), torch.rand(4, 5, 12, 128, 128)
    seen: list[torch.Tensor] = []

    def step(channel_dropout: float = 0.2, dropout: float = 0.1) -> tuple[float, Loc2VecModel]:
        seed_everything(0)
        model = Loc2VecModel(
            input_dropout=dropout, hidden_dropout=dropout, channel_dropout=channel_dropout
        )
        model.encoder.register_forward_pre_hook(lambda module, inputs: seen.append(inputs[0]))
        loss = model.training_step((anchors, positives), 0)
        loss.backward()
        return loss.item(), model

    loss, model = step()
    assert 0 < loss < 2
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert step()[0] == loss

    # Without other dropout the loss still changes with channels of positives disabled.
    assert step(channel_dropout=0.5, dropout=0.0)[0] != step(channel_dropout=0.0, dropout=0.0)[0]
    assert torch.equal(seen[-1], torch.cat([anchors, positives.flatten(0, 1)]))

    # With all channels of positives disabled, anchors are whole and positives are black.
    step(channel_dropout=1.0, dropout=0.0)
    assert torch.equal(seen[-1][:4], anchors)
    assert not seen[-1][4:].any()


def test_embedding_norm_penalty(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test if the penalty adds its weight times the mean squared norm of embeddings."""
    monkeypatch.setattr(Loc2VecModel, "log", lambda *args, **kwargs: None)
    batch = torch.rand(4, 12, 128, 128), torch.rand(4, 5, 12, 128, 128)
    embeddings: list[torch.Tensor] = []

    def step(penalty: float) -> float:
        seed_everything(0)
        model = Loc2VecModel(embedding_norm_penalty=penalty)
        model.encoder.register_forward_hook(
            lambda module, inputs, output: embeddings.append(output)
        )
        return float(model.training_step(batch, 0))

    plain, penalized = step(0.0), step(0.1)
    assert torch.equal(embeddings[0], embeddings[1])
    squared_norm = embeddings[0].pow(2).sum(dim=-1).mean().item()
    assert penalized - plain == pytest.approx(0.1 * squared_norm, rel=1e-4)


def test_normalize_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test if normalized embeddings have a length of 1 and distances are divided by temperature."""
    monkeypatch.setattr(Loc2VecModel, "log", lambda *args, **kwargs: None)
    tiles = torch.rand(6, 12, 128, 128)
    seed_everything(0)
    model = Loc2VecModel(normalize_embeddings=True, temperature=0.25).eval()
    seed_everything(0)
    plain = Loc2VecModel().eval()

    embeddings = model(tiles)
    torch.testing.assert_close(embeddings.norm(dim=-1), torch.ones(6))
    torch.testing.assert_close(embeddings, nn.functional.normalize(plain(tiles), dim=-1))

    anchors, positives = embeddings[:2], embeddings[2:].view(2, 2, -1)
    seed_everything(0)
    loss, closer = soft_pn_loss(anchors, positives, temperature=0.25)
    seed_everything(0)
    # Dividing distances by 0.25 is scaling embeddings by 4.
    torch.testing.assert_close(soft_pn_loss(4 * anchors, 4 * positives), (loss, closer))

    seed_everything(0)
    step = model.train().training_step((tiles[:2], tiles[2:].view(2, 2, 12, 128, 128)), 0)
    assert 0 < float(step) < 2

    with pytest.raises(ValueError, match="nothing to penalize"):
        Loc2VecModel(normalize_embeddings=True, embedding_norm_penalty=0.1)


def test_config() -> None:
    """Test if a model is rebuilt from its config."""
    model = Loc2VecModel(in_channels=3, tile_size=48, embedding_size=4, channel_dropout=0.3)
    config = model.get_config()
    assert config == {
        "in_channels": 3,
        "tile_size": 48,
        "embedding_size": 4,
        "input_dropout": 0.1,
        "hidden_dropout": 0.1,
        "channel_dropout": 0.3,
        "learning_rate": 0.001,
        "embedding_norm_penalty": 0.0,
        "normalize_embeddings": False,
        "temperature": 0.1,
    }
    assert Loc2VecModel(**config).get_config() == config
