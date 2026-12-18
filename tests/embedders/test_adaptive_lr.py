"""Adaptive learning rate callback tests."""

from types import SimpleNamespace

import torch

from srai.embedders._base import adaptive_lr_callback


def test_restores_weights_of_best_validation() -> None:
    """The model ends with the weights of the epoch with the lowest validation loss."""
    module = torch.nn.Linear(2, 1)
    trainer = SimpleNamespace(
        sanity_checking=False,
        callback_metrics={},
        optimizers=[torch.optim.SGD(module.parameters(), lr=0.1)],
        should_stop=False,
    )
    callback = adaptive_lr_callback("val_loss")
    best = None
    for value, loss in [(1.0, 0.9), (2.0, 0.5), (3.0, 0.7), (4.0, 0.8)]:
        with torch.no_grad():
            module.weight.fill_(value)
        trainer.callback_metrics["val_loss"] = torch.tensor(loss)
        callback.on_validation_epoch_end(trainer, module)
        if loss == 0.5:
            best = module.weight.clone()

    callback.on_fit_end(trainer, module)

    assert torch.equal(module.weight, best)
