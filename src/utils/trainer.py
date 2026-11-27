import logging
import math
import numpy as np
import os
import sys
import time
import torch
import torch.distributed as dist
import torch.nn as nn
from omegaconf import DictConfig
from hydra.utils import instantiate
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from typing import Dict

log = logging.getLogger("Trainer")


def _format_time(seconds: float) -> str:
    """Format seconds into a human-readable time string."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        mins = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{mins}m{secs:02d}s"
    else:
        hours = int(seconds // 3600)
        mins = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours}h{mins:02d}m{secs:02d}s"


class _StatusBar:
    """A simple text-based status bar that updates in-place using carriage returns."""

    def __init__(self, description: str = "", total: int = 0, width: int = 40):
        self.description = description
        self.total = total
        self.width = width
        self.current = 0
        self.start_time = time.time()
        self.extra_info = ""

    def update(self, n: int = 1, extra: str = ""):
        self.current += n
        if self.extra_info != extra:
            self.extra_info = extra
            self._redraw()
        else:
            self._redraw()

    def set_total(self, total: int):
        self.total = total
        self._redraw()

    def _redraw(self):
        if self.total == 0:
            return
        elapsed = time.time() - self.start_time
        progress = self.current / self.total
        filled = int(self.width * progress)
        bar = "█" * filled + "░" * (self.width - filled)

        # Estimate time remaining
        if self.current > 0:
            eta = (elapsed / self.current) * (self.total - self.current) if self.current < self.total else 0
        else:
            eta = 0

        line = f"\r[{bar}] {progress*100:5.1f}% | {self.current}/{self.total} | ETA: {_format_time(eta)} | elapsed: {_format_time(elapsed)}"
        if self.extra_info:
            line += f" | {self.extra_info}"

        sys.stdout.write(line + " " * 5 + "\r")
        sys.stdout.flush()

    def close(self):
        elapsed = time.time() - self.start_time
        progress = self.current / self.total if self.total > 0 else 0
        filled = int(self.width * progress)
        bar = "█" * filled + "░" * (self.width - filled)
        line = f"\r[{bar}] {progress*100:5.1f}% | {self.current}/{self.total} | elapsed: {_format_time(elapsed)}"
        if self.extra_info:
            line += f" | {self.extra_info}"
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


class Trainer:

    def __init__(
        self,
        model: nn.Module,
        dataloaders: Dict[str, DataLoader],
        cfg: DictConfig,
        exp_dir: str,
        device: torch.device,
        use_amp=False,
        is_main: bool = True,
        world_size: int = 1,
    ):
        """
        model           -- a pytorch model to be trained. May be a plain
                            AUSSIE Model (single-GPU) or a
                            DistributedDataParallel-wrapped
                            DDPBatchLossWrapper (multi-GPU) -- see
                            self.compute_loss for how this is handled.
        dataloaders     -- a dictionary containing pytorch data loaders at keys 'train' and 'val'
        cfg             -- configuration dictionary
        exp_dir         -- directory to which training outputs will be saved
        is_main         -- whether this process is rank 0. Checkpoint
                            saving, TensorBoard writing, and console
                            status bars are all gated on this, so that
                            distributed training with world_size>1
                            doesn't have every rank racing to write the
                            same files.
        world_size      -- total number of distributed processes (1 for
                            single-GPU/CPU training).
        """

        self.model = model
        self.dataloaders = dataloaders
        self.cfg = cfg
        self.exp_dir = exp_dir
        self.device = device
        self.use_amp = use_amp
        self.is_main = is_main
        self.world_size = world_size
        self.distributed = world_size > 1

        self.start_epoch = 0
        self.patience_counter = 0

    def compute_loss(self, batch):
        """
        Route the batch through the model to get the training loss.

        Single-GPU: self.model IS the AUSSIE Model instance, which
        exposes batch_loss() as its training entry point.

        Distributed: self.model is a DistributedDataParallel-wrapped
        DDPBatchLossWrapper. DDP only synchronizes gradients for calls
        routed through its own forward(), so we MUST call self.model(batch)
        here (which resolves to DDPBatchLossWrapper.forward(batch) ->
        inner.batch_loss(batch)) rather than reaching into
        self.model.module.batch_loss(batch) directly -- the latter would
        silently skip DDP's gradient all-reduce hooks entirely.
        """
        if self.distributed:
            return self.model(batch)
        return self.model.batch_loss(batch)

    @property
    def raw_model(self):
        """The underlying AUSSIE Model, unwrapped from DDP/DDPBatchLossWrapper
        if present -- used for anything that needs the model's own
        attributes/methods beyond batch_loss (log_buffer, trainable_parameters,
        update(), net, etc.)."""
        if self.distributed:
            return self.model.module.inner
        return self.model

    def prepare_training(self):

        if self.is_main:
            log.info("Preparing model training")

        # init optimizer -- note: trainable_parameters must be read from
        # the RAW model, not the DDP wrapper, since DDPBatchLossWrapper
        # registers the AUSSIE model as a submodule named "inner"
        # (parameters are the same underlying tensors either way, but
        # raw_model.trainable_parameters applies the intended
        # requires_grad/numel filtering logic defined on the AUSSIE
        # Model base class)
        self.optimizer = instantiate(
            self.cfg.optimizer, params=self.raw_model.trainable_parameters, lr=self.cfg.lr
        )

        # init scaler
        self.scaler = torch.amp.GradScaler(enabled=self.use_amp)

        # init scheduler
        self.steps_per_epoch = len(self.dataloaders["train"])
        if self.cfg.scheduler:
            self.scheduler = self.init_scheduler()

        # set logging of metrics -- main process only
        if self.cfg.use_tensorboard and self.is_main:
            self.summarizer = SummaryWriter(self.exp_dir)
            log.info(f"Writing tensorboard summaries to dir {self.exp_dir}")
        elif self.is_main:
            log.info("`use_tensorboard` set to False. No summaries will be written")

        self.epoch_train_losses = np.array([])
        self.epoch_val_losses = np.array([])
        self.best_val_loss = np.inf

        if self.cfg.warm_start:
            checkpoint = f"model{self.cfg.warm_start_epoch or ''}.pt"
            path = os.path.join(self.exp_dir, checkpoint)
            self.load(path)
            # avoid overriding checkpoint
            if self.is_main:
                os.rename(path, path.replace(".pt", "_old.pt"))
            if self.is_main:
                log.info(f"Warm starting training from epoch {self.start_epoch}")

        # compile model (not with DDP: there forward() is the whole batch_loss, which dynamo cannot
        # trace (boolean event selections); single-GPU runs call batch_loss uncompiled anyway)
        if not self.distributed:
            self.model = torch.compile(self.model)

    def run_training(self):

        self.prepare_training()

        num_epochs = self.cfg.epochs - self.start_epoch
        if self.is_main:
            log.info(f"Beginning training loop with epochs set to {num_epochs}")
            if self.cfg.patience:
                log.info(f"Early stopping patience set to {self.cfg.patience}")

        t0_total = time.time()

        # Epoch-level status bar -- main process only
        epoch_bar = _StatusBar(description="Epochs", total=num_epochs) if self.is_main else None

        # Track epoch timing for estimation
        epoch_times = []

        for e in range(num_epochs):

            self.epoch = (self.start_epoch or 0) + e
            t0_epoch = time.time()

            # if using a DistributedSampler for the training split, set
            # its epoch so shuffling differs epoch to epoch (otherwise
            # every epoch would see the exact same per-rank shard order)
            train_sampler = getattr(self.dataloaders["train"], "sampler", None)
            if isinstance(train_sampler, DistributedSampler):
                train_sampler.set_epoch(self.epoch)

            # train with batch-level status bar
            self.train_one_epoch()

            t_epoch = time.time() - t0_epoch
            epoch_times.append(t_epoch)

            # validate at given frequency
            if (self.epoch + 1) % self.cfg.validate_freq == 0:

                self.validate_one_epoch()

                # check whether validation loss improved -- decided
                # identically on every rank (val loss is all-reduced/
                # averaged inside validate_one_epoch when distributed,
                # so this comparison is consistent across ranks even
                # though only rank 0 actually writes the checkpoint)
                # (the best loss is tracked whether or not the best checkpoint is
                # saved: early stopping counts the epochs since it improved)
                if (val_loss := self.epoch_val_losses[-1]) < self.best_val_loss:
                    self.patience_counter = 0
                    self.best_val_loss = val_loss

                    if self.cfg.save_best_epoch and self.is_main:  # save best checkpoint
                        self.save()

                elif self.cfg.patience:  # early stopping
                    self.patience_counter += 1
                    if self.patience_counter == self.cfg.patience:
                        if self.is_main and epoch_bar is not None:
                            epoch_bar.close()
                        if self.is_main:
                            log.info(f"Stopping training early at epoch {self.epoch}")
                        break

            # optionally save model at given frequency -- main process only
            if (save_freq := self.cfg.save_freq) and self.is_main:
                if (self.epoch + 1) % save_freq == 0 or self.epoch == 0:
                    self.save(tag=self.epoch)

            if self.is_main:
                # Build extra info string with loss and time estimate
                train_loss = self.epoch_train_losses[-1]
                extra_parts = [f"train_loss: {train_loss:.4f}"]

                # Estimate total training time using average of recent epochs
                if len(epoch_times) >= 2:
                    avg_epoch_time = np.mean(epoch_times[-min(5, len(epoch_times)):])
                    epochs_remaining = num_epochs - self.current_epoch - 1 if hasattr(self, 'current_epoch') else num_epochs - (e + 1)
                    eta_total = avg_epoch_time * epochs_remaining
                    extra_parts.append(f"ETA: {_format_time(eta_total)}")

                extra_info = " | ".join(extra_parts)
                epoch_bar.update(extra=extra_info)
            self.current_epoch = e

        if self.is_main and epoch_bar is not None:
            epoch_bar.close()

        traintime = time.time() - t0_total
        if self.is_main:
            log.info(
                f"Finished training {self.epoch + 1} epochs after {_format_time(traintime)}."
            )

        # save final model -- main process only
        if not self.cfg.save_best_epoch and self.is_main:
            log.info("Saving final model")
            self.save()

    def train_one_epoch(self):

        # set modules to training mode
        self.model.train()  # NOTE: Ensure frozen submodules are set to eval mode each batch!
        try:
            self.optimizer.train()
        except AttributeError:
            pass

        # create list to save loss per iteration
        train_losses = []

        # Batch-level status bar -- main process only
        steps_per_epoch = len(self.dataloaders["train"])
        batch_bar = (
            _StatusBar(description=f"Epoch {self.epoch+1}", total=steps_per_epoch, width=30)
            if self.is_main else None
        )

        # iterate batch wise over input
        for itr, batch in enumerate(self.dataloaders["train"]):

            batch = batch.to(self.device, non_blocking=True)

            # calculate batch loss
            with torch.autocast(self.device.type, enabled=self.use_amp):
                loss = self.compute_loss(batch)

            # update model parameters
            step = itr + self.epoch * self.steps_per_epoch
            total_steps = self.cfg.epochs * self.steps_per_epoch
            self.raw_model.update(
                loss,
                self.optimizer,
                self.scaler,
                step,
                total_steps,
                gradient_norm=self.cfg.gradient_norm,
            )

            # update learning rate
            if self.cfg.scheduler:
                self.scheduler.step()

            # track loss
            train_losses.append(loss.detach())

            # Update batch status bar periodically -- main process only
            if self.is_main and (itr % max(1, steps_per_epoch // 20) == 0 or itr == steps_per_epoch - 1):
                batch_loss_val = float(loss.detach().cpu())
                extra_info = f"loss: {batch_loss_val:.4f}"
                # advance by the number of batches since the last redraw
                # (the bar is only redrawn every ~1/20 epoch)
                batch_bar.update(n=itr + 1 - batch_bar.current, extra=extra_info)

            if (
                self.is_main
                and self.cfg.use_tensorboard
                and (not step % self.cfg.log_iters or not step)
            ):
                iter_loss = torch.stack(train_losses[-self.cfg.log_iters:])
                self.summarizer.add_scalar(
                    "iter_loss_train",
                    iter_loss.mean().cpu().numpy(),
                    step,
                )
                for k, v in self.raw_model.log_buffer.items():  # model scalars
                    self.summarizer.add_scalar(
                        k,
                        torch.stack(v).mean().cpu().numpy(),
                        step,
                    )
                self.raw_model.log_buffer.clear()
            elif self.raw_model.log_buffer:
                # non-main ranks (or tensorboard disabled) still need to
                # clear the buffer each interval to avoid unbounded growth
                if not step % self.cfg.log_iters or not step:
                    self.raw_model.log_buffer.clear()

        if self.is_main and batch_bar is not None:
            batch_bar.close()

        # track loss (average across this rank's batches only -- for a
        # fully rigorous distributed loss curve this should be
        # all-reduced across ranks, but since DDP already averages
        # GRADIENTS across ranks during backward(), the per-rank loss
        # values are already computed on comparably-sized, similarly-
        # distributed shards and reporting rank 0's own curve is a
        # standard, accepted simplification for logging purposes)
        self.epoch_train_losses = np.append(
            self.epoch_train_losses, torch.stack(train_losses).mean().cpu().numpy()
        )

        # optionally log to tensorboard -- main process only
        if self.is_main and self.cfg.use_tensorboard:
            self.summarizer.add_scalar(
                "epoch_loss_train", self.epoch_train_losses[-1], self.epoch
            )
            if self.cfg.scheduler:
                self.summarizer.add_scalar(
                    "learning_rate", self.scheduler.get_last_lr()[0], self.epoch
                )

    @torch.no_grad()
    def validate_one_epoch(self):

        # set modules to evaluation mode
        self.model.eval()
        try:
            self.optimizer.eval()
        except AttributeError:
            pass

        # calculate loss batchwise over input
        val_losses = []
        for batch in self.dataloaders["val"]:

            batch = batch.to(self.device, non_blocking=True)
            # calculate loss
            with torch.autocast(self.device.type, enabled=self.use_amp):
                loss = self.compute_loss(batch)
            val_losses.append(loss.detach())

        val_loss_local = torch.stack(val_losses).mean()

        # average the validation loss across all ranks, so early
        # stopping / best-checkpoint decisions are consistent regardless
        # of which rank's local validation shard happened to look best
        if self.distributed:
            dist.all_reduce(val_loss_local, op=dist.ReduceOp.SUM)
            val_loss_local = val_loss_local / self.world_size

        # track loss
        self.epoch_val_losses = np.append(
            self.epoch_val_losses, val_loss_local.cpu().numpy()
        )

        # optional logging to tensorboard -- main process only
        if self.is_main and self.cfg.use_tensorboard:
            self.summarizer.add_scalar(
                "epoch_loss_val", self.epoch_val_losses[-1], self.epoch
            )

    def save(self, tag=""):
        """Save the model along with the training state. Only ever
        called on the main process (guarded at call sites in
        run_training), but the guard is repeated here defensively."""

        if not self.is_main:
            return

        # set modules to evaluation mode
        self.model.eval()
        try:
            self.optimizer.eval()
        except AttributeError:
            pass

        model_dict = {
            k.replace("_orig_mod.", ""): v for k, v in self.raw_model.state_dict().items()
        }
        state_dicts = {
            "opt": self.optimizer.state_dict(),
            "model": model_dict,
            "train_losses": self.epoch_train_losses,
            "val_losses": self.epoch_val_losses,
            "epoch": self.epoch,
        }
        if self.cfg.scheduler:
            state_dicts["scheduler"] = self.scheduler.state_dict()
        torch.save(state_dicts, os.path.join(self.exp_dir, f"model{tag}.pt"))

    def load(self, path):
        """Load the model and training state"""

        state_dicts = torch.load(path, map_location=self.device, weights_only=False)
        self.raw_model.load_state_dict(state_dicts["model"])
        if "train_losses" in state_dicts:
            self.epoch_train_losses = state_dicts.get("train_losses", {})
        if "val_losses" in state_dicts:
            self.epoch_val_losses = state_dicts.get("val_losses", {})
            if len(self.epoch_val_losses) > 0:
                self.best_val_loss = self.epoch_val_losses.min()
        if "epoch" in state_dicts:
            self.start_epoch = state_dicts.get("epoch", 0) + 1
        if "opt" in state_dicts:
            self.optimizer.load_state_dict(state_dicts["opt"])
            # load_state_dict restores the checkpoint's learning rate; apply
            # the configured one instead, so warm starts can continue with
            # a different (e.g. lower) lr
            for group in self.optimizer.param_groups:
                group["lr"] = self.cfg.lr
        if "scheduler" in state_dicts:
            self.scheduler.load_state_dict(state_dicts["scheduler"])
        self.raw_model.net.to(self.device)

    def init_scheduler(self):
        scfg = self.cfg.scheduler
        name = scfg._target_
        total_steps = self.cfg.epochs * self.steps_per_epoch
        match name:
            case "torch.optim.lr_scheduler.OneCycleLR":
                return instantiate(
                    scfg,
                    optimizer=self.optimizer,
                    total_steps=total_steps,
                )
            case "torch.optim.lr_scheduler.StepLR":
                return instantiate(
                    scfg,
                    optimizer=self.optimizer,
                    step_size=self.steps_per_epoch * scfg.step_size,
                )
            case _:
                return instantiate(
                    scfg,
                    optimizer=self.optimizer,
                    # total_iters=total_steps,
                )