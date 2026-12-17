"""
Loc2VecModel.

The convolutional network and the triplet loss of Loc2Vec [1].

References:
    1. https://sentiance.com/loc2vec-learning-location-embeddings-w-triplet-loss-networks
    2. Balntas et al., PN-Net: Conjoined Triple Deep Network for Learning Local Image
       Descriptors, https://arxiv.org/abs/1601.05030
"""

from typing import TYPE_CHECKING, Any, Optional

from srai._optional import import_optional_dependencies
from srai.embedders import Model

if TYPE_CHECKING:  # pragma: no cover
    import torch
    from torch import nn

try:  # pragma: no cover
    import torch  # noqa: F811
    from torch import nn  # noqa: F811

except ImportError:
    from srai.embedders._pytorch_stubs import nn, torch

# Loc2Vec was written in Keras and names none of these: they are the defaults of Keras of 2018.
_LEAKY_RELU_SLOPE = 0.3
_BATCH_NORM_MOMENTUM = 0.01  # Keras' 0.99: the share of the old statistics, not of the new
_BATCH_NORM_EPSILON = 1e-3
_ADAM_EPSILON = 1e-7


def soft_pn_loss(
    anchors: "torch.Tensor",
    positives: "torch.Tensor",
    temperature: float = 1.0,
    generator: Optional["torch.Generator"] = None,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """
    Calculate the SoftPN loss of triplets with random negatives of the batch.

    Every pair of an anchor and its positive gets one negative: the anchor of another location of
    the batch, drawn at random (Loc2Vec: "negatives are selected randomly within the mini-batch",
    a negative is the tile of another location). With Euclidean distances D and
    D* = min(D(a, n), D(p, n)), the loss of a triplet is

        (e^D(a,p) / (e^D(a,p) + e^D*))^2 + (e^D* / (e^D(a,p) + e^D*) - 1)^2,

    which equals 2 * sigmoid(D(a,p) - D*)^2 and is calculated so: exponents of distances overflow.

    Args:
        anchors (torch.Tensor): Embeddings of anchors of B locations, of shape (B, size).
        positives (torch.Tensor): Embeddings of K positives of each, of shape (B, K, size).
        temperature (float, optional): Distances are divided by it. Defaults to 1: Loc2Vec.
        generator (Optional[torch.Generator], optional): Generator of the CPU that draws the
            negatives, for the same negatives every time (validation). Defaults to None: the
            global generator of the device of the embeddings.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Mean loss of the B * K triplets, and the share of
            them whose positive is closer to the anchor than D*, which is not differentiable.

    Raises:
        ValueError: If there is one location: it has no negative.
    """
    locations, per_location = positives.shape[:2]
    if locations < 2:
        raise ValueError("Negatives are tiles of other locations: a batch needs two or more.")
    # Distances of all tiles to all anchors: negatives are anchors.
    tiles = torch.cat([anchors, positives.flatten(0, 1)])
    distances = (tiles[:, None] - anchors[None]).norm(dim=-1)
    of_anchors = distances[:locations]
    of_positives = distances[locations:].view(locations, per_location, locations)

    own = torch.arange(locations, device=anchors.device)[:, None]
    pair = torch.arange(per_location, device=anchors.device)[None]
    if generator is None:
        shift = torch.randint(1, locations, (locations, per_location), device=anchors.device)
    else:
        shift = torch.randint(1, locations, (locations, per_location), generator=generator)
        shift = shift.to(anchors.device)
    negative = (own + shift) % locations

    anchor_positive = of_positives[own, pair, own]
    closest_negative = torch.minimum(of_anchors[own, negative], of_positives[own, pair, negative])
    loss = 2 * torch.sigmoid((anchor_positive - closest_negative) / temperature) ** 2
    return loss.mean(), (anchor_positive < closest_negative).float().mean()


class Loc2VecModel(Model):
    """
    Loc2Vec model.

    The network of Figure 12 of [1]: dropout of whole channels of the input, five 3x3
    convolutions of 32, 32, 64, 64 and 128 filters, the first four each followed by 2x2 max
    pooling, two 1x1 convolutions of 64 filters, a dense layer of 64 units and a linear embedding
    layer. Batch normalization follows every convolution and the dense layer, activations are
    leaky ReLUs. With 12 channels of 128 pixels and an embedding of 16 numbers it has 304,016
    trainable parameters and 1,024 moving statistics of batch normalization: the 305,040
    parameters that the post reports, as Keras counts them.

    Implementation decisions, where the post is silent:

    - The first four 3x3 convolutions are padded and the fifth is not. Feature maps of 6x6 before
      the dense layer follow from the number of parameters; this and the opposite padding give
      them.
    - A block is a convolution, batch normalization, leaky ReLU, pooling and dropout, in this
      order. Dropout also follows the dense layer.
    - Leaky ReLU, batch normalization, initial weights (Glorot uniform) and Adam have the
      defaults of Keras, not of PyTorch.
    - Tiles have values between 0 and 1. The mean of losses of triplets is minimized.
    """

    def __init__(
        self,
        in_channels: int = 12,
        tile_size: int = 128,
        embedding_size: int = 16,
        input_dropout: float = 0.1,
        hidden_dropout: float = 0.1,
        channel_dropout: float = 0.2,
        learning_rate: float = 0.001,
        embedding_norm_penalty: float = 0.0,
        normalize_embeddings: bool = False,
        temperature: float = 0.1,
    ):
        """
        Initialize the Loc2VecModel.

        Args:
            in_channels (int, optional): Number of channels of a tile. Defaults to 12.
            tile_size (int, optional): Side of a tile in pixels, a multiple of 16 and 48 or more.
                Defaults to 128.
            embedding_size (int, optional): Size of the embedding. Defaults to 16.
            input_dropout (float, optional): Probability of zeroing a whole channel of any input
                tile ("Spatial dropout (p=0.1)" of Figure 12). Defaults to 0.1.
            hidden_dropout (float, optional): Probability of dropout in hidden layers. The post
                uses dropout but gives no rate: an implementation decision, the rate of the
                input. Defaults to 0.1.
            channel_dropout (float, optional): Probability of disabling a channel of a positive,
                which keeps the model from learning only shifts and rotations. The post disables
                random channels of positives but gives no rate: an implementation decision.
                Defaults to 0.2.
            learning_rate (float, optional): Learning rate of Adam. The post names the optimizer
                only: Keras' default. Defaults to 0.001.
            embedding_norm_penalty (float, optional): Weight of the mean squared norm of
                embeddings of a batch, added to the loss. Not in Loc2Vec. SoftPN depends on
                differences of distances only: once most triplets are in order, larger
                embeddings lower it, and they grow for as long as training lasts. The penalty
                makes their scale settle. Defaults to 0: no penalty, as in the post.
            normalize_embeddings (bool, optional): Scale embeddings to a length of 1, on the unit
                sphere, as AlphaEarth Foundations does. Not in Loc2Vec. Their scale is then fixed,
                and their lengths no longer tell anything apart. Defaults to False.
            temperature (float, optional): Divisor of distances of normalized embeddings in
                SoftPN. Distances on the unit sphere are 2 at most: undivided, a triplet could not
                lose less than 2 * sigmoid(-2)^2 = 0.028. An implementation decision: 0.1, the
                temperature of SimCLR's contrastive loss. Unused without normalize_embeddings.
                Defaults to 0.1.

        Raises:
            ValueError: If embeddings are both normalized and penalized: their norm is 1.
        """
        import_optional_dependencies(
            dependency_group="torch", modules=["torch", "pytorch_lightning"]
        )
        super().__init__()
        if normalize_embeddings and embedding_norm_penalty:
            raise ValueError(
                "Normalized embeddings have a norm of 1: there is nothing to penalize."
            )
        if tile_size % 16 or tile_size < 48:
            raise ValueError(f"tile_size must be a multiple of 16 and 48 or more, not {tile_size}.")
        self.in_channels = in_channels
        self.tile_size = tile_size
        self.embedding_size = embedding_size
        self.input_dropout = input_dropout
        self.hidden_dropout = hidden_dropout
        self.channel_dropout = channel_dropout
        self.learning_rate = learning_rate
        self.embedding_norm_penalty = embedding_norm_penalty
        self.normalize_embeddings = normalize_embeddings
        self.temperature = temperature

        def block(layer: "nn.Module", features: int, *, flat: bool = False) -> list["nn.Module"]:
            normalization = nn.BatchNorm1d if flat else nn.BatchNorm2d
            return [
                layer,
                normalization(features, eps=_BATCH_NORM_EPSILON, momentum=_BATCH_NORM_MOMENTUM),
                nn.LeakyReLU(_LEAKY_RELU_SLOPE),
            ]

        layers: list[nn.Module] = [nn.Dropout2d(input_dropout)]
        channels = in_channels
        for filters in (32, 32, 64, 64):
            layers += block(nn.Conv2d(channels, filters, 3, padding=1), filters)
            layers += [nn.MaxPool2d(2), nn.Dropout(hidden_dropout)]
            channels = filters
        layers += block(nn.Conv2d(64, 128, 3), 128) + [nn.Dropout(hidden_dropout)]
        layers += block(nn.Conv2d(128, 64, 1), 64) + [nn.Dropout(hidden_dropout)]
        layers += block(nn.Conv2d(64, 64, 1), 64) + [nn.Dropout(hidden_dropout)]
        side = tile_size // 16 - 2
        layers += [nn.Flatten()]
        layers += block(nn.Linear(side * side * 64, 64), 64, flat=True)
        layers += [nn.Dropout(hidden_dropout), nn.Linear(64, embedding_size)]
        self.encoder = nn.Sequential(*layers)

        for layer in self.encoder:
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, tiles: "torch.Tensor") -> "torch.Tensor":
        """
        Embed tiles.

        Args:
            tiles (torch.Tensor): Tiles of shape (N, in_channels, tile_size, tile_size) with
                values between 0 and 1.

        Returns:
            torch.Tensor: Embeddings of shape (N, embedding_size), of length 1 if normalized.
        """
        embeddings: torch.Tensor = self.encoder(tiles)
        if self.normalize_embeddings:  # not in Loc2Vec: see the argument
            embeddings = nn.functional.normalize(embeddings, dim=-1)
        return embeddings

    def training_step(
        self, batch: tuple["torch.Tensor", "torch.Tensor"], batch_idx: int
    ) -> "torch.Tensor":
        """
        Calculate the loss of a batch of locations.

        Args:
            batch (tuple[torch.Tensor, torch.Tensor]): Anchors of shape
                (B, in_channels, tile_size, tile_size) and their positives of shape
                (B, K, in_channels, tile_size, tile_size).
            batch_idx (int): Batch index.

        Returns:
            torch.Tensor: The SoftPN loss of B * K triplets, with the penalty if there is one.
        """
        anchors, positives = batch
        locations, per_location, channels = positives.shape[:3]
        enabled = (
            torch.rand(locations, per_location, channels, 1, 1, device=positives.device)
            >= self.channel_dropout
        )
        # Anchors and positives go through the network together: they share batch statistics.
        embeddings = self(torch.cat([anchors, (positives * enabled).flatten(0, 1)]))
        loss, closer = soft_pn_loss(
            embeddings[:locations],
            embeddings[locations:].view(locations, per_location, -1),
            self.temperature if self.normalize_embeddings else 1.0,
        )
        if self.embedding_norm_penalty:  # not in Loc2Vec: see the argument
            self.log("soft_pn_loss", loss, on_epoch=True)
            loss = loss + self.embedding_norm_penalty * embeddings.pow(2).sum(dim=-1).mean()
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        # The loss depends on differences of distances only, so the scale of embeddings is free:
        # their norm and the share of triplets that are already in order tell how training goes.
        self.log("embedding_norm", embeddings.detach().norm(dim=-1).mean(), on_epoch=True)
        self.log("positive_closer", closer, on_epoch=True)
        return loss

    def validation_step(
        self, batch: tuple["torch.Tensor", "torch.Tensor"], batch_idx: int
    ) -> "torch.Tensor":
        """
        Calculate the loss of a batch of validation locations.

        Positives are not disabled and negatives are drawn by a generator seeded with the number
        of the batch: with the same positives in every validation, the loss changes only with the
        model. Not in Loc2Vec, which does not describe a validation.

        Args:
            batch (tuple[torch.Tensor, torch.Tensor]): Anchors and positives, as in
                `training_step`.
            batch_idx (int): Batch index.

        Returns:
            torch.Tensor: The SoftPN loss of the batch.
        """
        anchors, positives = batch
        locations, per_location = positives.shape[:2]
        embeddings = self(torch.cat([anchors, positives.flatten(0, 1)]))
        loss, closer = soft_pn_loss(
            embeddings[:locations],
            embeddings[locations:].view(locations, per_location, -1),
            self.temperature if self.normalize_embeddings else 1.0,
            torch.Generator().manual_seed(batch_idx),
        )
        self.log("val_loss", loss, on_epoch=True, sync_dist=True)
        self.log("val_positive_closer", closer, on_epoch=True, sync_dist=True)
        return loss

    def configure_optimizers(self) -> "torch.optim.Optimizer":
        """
        Configure the optimizer. This is called by PyTorch Lightning.

        Returns:
            torch.optim.Optimizer: Adam.
        """
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate, eps=_ADAM_EPSILON)

    def get_config(self) -> dict[str, Any]:
        """
        Get the model configuration.

        Returns:
            dict[str, Any]: Arguments of the constructor.
        """
        return {
            "in_channels": self.in_channels,
            "tile_size": self.tile_size,
            "embedding_size": self.embedding_size,
            "input_dropout": self.input_dropout,
            "hidden_dropout": self.hidden_dropout,
            "channel_dropout": self.channel_dropout,
            "learning_rate": self.learning_rate,
            "embedding_norm_penalty": self.embedding_norm_penalty,
            "normalize_embeddings": self.normalize_embeddings,
            "temperature": self.temperature,
        }
