"""Early stopping stops after `patience` validations without improvement, whether or not the
best checkpoint is saved (save_best_epoch=False used to disable it silently).

Run:  python -m pytest tests/test_early_stopping.py -q
"""
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from src.utils.trainer import Trainer


def run_with_val_losses(val_losses, save_best_epoch, patience):
    """run_training with the epoch steps replaced by a fixed validation-loss sequence;
    returns the number of epochs trained"""
    cfg = OmegaConf.create(dict(epochs=len(val_losses), validate_freq=1, patience=patience,
                                save_best_epoch=save_best_epoch, save_freq=None))
    t = Trainer(torch.nn.Linear(1, 1), {}, cfg, exp_dir=".", device=torch.device("cpu"))
    t.epoch_train_losses, t.epoch_val_losses, t.best_val_loss = np.array([]), np.array([]), np.inf
    t.prepare_training = lambda: None
    t.save = lambda tag="": None
    seq = iter(val_losses)
    t.train_one_epoch = lambda: setattr(t, "epoch_train_losses", np.append(t.epoch_train_losses, 0.0))
    t.validate_one_epoch = lambda: setattr(t, "epoch_val_losses", np.append(t.epoch_val_losses, next(seq)))
    t.dataloaders = {"train": None}
    t.run_training()
    return len(t.epoch_val_losses)


@pytest.mark.parametrize("save_best_epoch", [True, False])
def test_stops_after_patience(save_best_epoch):
    # best at epoch 2 (0.5), then three epochs without improvement -> stop after epoch 5 of 10
    losses = [1.0, 0.5, 0.6, 0.7, 0.8, 0.4, 0.3, 0.2, 0.1, 0.0]
    assert run_with_val_losses(losses, save_best_epoch, patience=3) == 5


@pytest.mark.parametrize("save_best_epoch", [True, False])
def test_runs_all_epochs_while_improving(save_best_epoch):
    losses = [1.0, 0.9, 0.8, 0.7, 0.6]
    assert run_with_val_losses(losses, save_best_epoch, patience=2) == 5
