import gc
import torch
import torch.distributed as dist
import os
import numpy as np
from abc import abstractmethod
from hydra.utils import instantiate
from torch.utils.data import DataLoader, random_split, DistributedSampler

from src.experiments.base_experiment import BaseExperiment
from src.utils.weights import mean_logweight
from src.datasets import UnfoldingData
from src.utils.trainer import Trainer
from src.utils.replica import attach_replica_bootstrap
from src.utils.distributed import DDPBatchLossWrapper, truncate_to_common_length


class TrainingExperiment(BaseExperiment):

    def run(self):

        # preprocessing and observables
        self.process = instantiate(self.cfg.dataset.process)

        # replica-bootstrap config validation/logging, if present
        if (rcfg := self.cfg.get("replica_bootstrap", None)) is not None and rcfg.enabled:
            net_ensembled = self.cfg.model.net.get("ensembled", None)
            if net_ensembled != rcfg.n_replicas:
                raise ValueError(
                    f"replica_bootstrap.enabled=true requires "
                    f"model.net.ensembled ({net_ensembled}) to equal "
                    f"replica_bootstrap.n_replicas ({rcfg.n_replicas})."
                )
            if self.is_main:
                self.log.info(
                    f"Replica bootstrap ENABLED: n_replicas={rcfg.n_replicas}, "
                    f"seed={rcfg.seed}, distribution={rcfg.get('distribution', 'poisson')}. "
                    f"Training K={rcfg.n_replicas} ensemble members, each on an "
                    f"independent bootstrap draw of the data/pseudodata population."
                )
        elif (rcfg := self.cfg.get("replica_bootstrap", None)) is not None and not rcfg.enabled:
            if self.is_main:
                self.log.info(
                    "Replica bootstrap explicitly DISABLED -- if "
                    "model.net.ensembled > 1, this is a CONTROL ensemble "
                    "(all members see identical, unperturbed data; spread "
                    "reflects only initialization/optimization stochasticity)."
                )

        if self.cfg.train:

            # model
            if not hasattr(self, "model"):
                self.init_model()

            # initialize dataloaders in train mode
            if self.is_main:
                self.log.info("Creating dataLoaders")
            self.dataloaders = dict(
                zip(("train", "val", "test"), self.init_dataloader(training=True))
            )

        if self.cfg.train:

            # train model
            if self.is_main:
                self.log.info("Running training")

            trainer = Trainer(
                model=self.train_model,
                dataloaders=self.dataloaders,
                cfg=self.cfg.training,
                exp_dir=self.exp_dir,
                device=self.device,
                use_amp=self.cfg.use_amp,
                is_main=self.is_main,
                world_size=self.world_size,
            )
            trainer.run_training()

            # the trainer holds references to the dataloaders (and with on_gpu the whole dataset on
            # the GPU): release both before the evaluation loads the data again
            del self.dataloaders, trainer
            gc.collect()
            torch.cuda.empty_cache()

            if self.world_size > 1:
                dist.barrier()

        # evaluate model -- only on the main process. The trained,
        # UNWRAPPED model (self.model, not the DDP-wrapped
        # self.train_model) already has the fully-synchronized final
        # weights after DDP training (DDP keeps all ranks' parameters
        # identical via gradient all-reduce), so running inference on a
        # single rank with self.model is correct and avoids needing any
        # cross-rank gathering logic for predictions.
        if self.cfg.evaluate and self.is_main:

            # model
            if not hasattr(self, "model"):
                self.init_model()

            # initialize dataloaders (without drop_last)
            self.log.info("Creating dataLoaders")
            self.dataloaders = dict(
                zip(("train", "val", "test"), self.init_dataloader(training=False))
            )

            # load model state
            self.log.info(f"Loading model state from {self.exp_dir}.")
            self.model.load(self.exp_dir, self.device)
            self.model.eval()

            self.log.info("Running evaluation on test dataset")
            for k, d in self.dataloaders.items():
                predictions = self.evaluate(d)
                # save to disk
                savepath = os.path.join(self.exp_dir, f"predictions_{k}.npz")
                self.log.info(f"Saving {k} predictions to {savepath}")
                np.savez(savepath, **predictions)

            del self.dataloaders
            torch.cuda.empty_cache()

        # make plots -- main process only
        if self.cfg.plot and self.is_main:
            if not hasattr(self, "model"):
                self.init_model()
            self.log.info("Making plots")
            self.plot()

        # print memory usage -- main process only (per-rank memory stats
        # would otherwise be printed world_size times)
        if self.is_main:
            self.log_resources()

        if self.world_size > 1:
            dist.barrier()

    def init_model(self):
        if self.is_main:
            self.log.info("Initializing model")

        self.model = instantiate(self.cfg.model)
        self.model = self.model.to(self.device)

        # optionally transfer a pretrained backbone (see
        # src.experiments.pretraining.PretrainingExperiment /
        # src.models.pretrain) -- matches parameters by name AND shape,
        # silently skipping anything that doesn't match (typically just
        # the final output layer, since pretraining uses a different
        # dim_out than the downstream task).
        if (pp := self.cfg.get("pretrain_path", None)) is not None:
            from src.utils.pretrain import load_pretrained_backbone
            load_pretrained_backbone(
                self.model, pp, self.device, log=self.log,
                freeze=self.cfg.get("freeze_pretrained", False),
            )

        # wrap in DistributedDataParallel for multi-GPU training. DDP
        # wraps forward(), but this codebase's models expose
        # batch_loss() as their training entry point -- DDPBatchLossWrapper
        # bridges the two (see src.utils.distributed). self.model stays
        # the RAW, unwrapped model throughout (used for evaluate()/plot()/
        # checkpointing); self.train_model is what actually gets passed
        # to Trainer during distributed training.
        if self.world_size > 1:
            wrapped = DDPBatchLossWrapper(self.model).to(self.device)
            self.train_model = torch.nn.parallel.DistributedDataParallel(
                wrapped, device_ids=[self.device.index],
            )
        else:
            self.train_model = self.model

        if self.is_main:
            model_name = (
                f"{self.model.__class__.__name__}[{self.model.net.__class__.__name__}]"
            )
            num_params = sum(w.numel() for w in self.model.trainable_parameters)
            self.log.info(
                f"Model ({model_name}) has {num_params} trainable parameters"
                f"{f' -- distributed across {self.world_size} GPUs' if self.world_size > 1 else ''}"
            )

    def init_dataloader(self, training=False):

        dcfg = self.cfg.data
        tcfg = self.cfg.training

        # read data. With data.shard (multi-GPU training) every rank reads only its own shard of the
        # events, and the ranks read one after another to bound the host memory (the evaluation
        # after the training runs on the main process only, with its shard)
        shard = self.world_size > 1 and dcfg.get("shard", False)
        serial = shard and training
        if shard and self.cfg.prev_it_path is not None:
            # the previous iteration's predictions_*.npz cover rank 0's shard only (the evaluation
            # runs on the main process), not the events of the other ranks
            raise NotImplementedError("iterations (prev_it_path) are not supported with data.shard")
        for r in range(self.world_size if serial else 1):
            if not serial or r == self.rank:
                dset = self.read_dataset()

                # preprocess (on cpu)
                for transform in self.process.transforms:
                    dset = transform.forward(dset)
                if shard and dcfg.on_gpu and self.cfg.use_gpu:
                    dset = dset.to(self.device)
                    gc.collect()
            if serial:
                dist.barrier()

        # optionally attach per-replica bootstrap weights (data population
        # only) for K-way ensembled data statistical uncertainty -- BEFORE
        # the train/val/test split, so each split subset carries a
        # consistent, correctly-indexed slice of the (N, K) weight tensor.
        # Only attached if enabled=true; a control ensemble (enabled=false)
        # never calls this, leaving dset.replica_weights=None.
        if (rcfg := self.cfg.get("replica_bootstrap", None)) is not None and rcfg.enabled:
            dset = attach_replica_bootstrap(
                dset, rcfg.n_replicas, rcfg.seed, log=self.log if self.is_main else None,
                distribution=rcfg.get("distribution", "poisson"),
                lognormal_sigma=rcfg.get("lognormal_sigma", 1.0),
            )

        # optionally move dataset to gpu
        on_gpu = dcfg.on_gpu and self.cfg.use_gpu
        if on_gpu:
            dset = dset.to(self.device)

        # split dataset
        dsets = self.split_dataset(dset)
        if shard and training:  # the same number of training batches on every rank
            n_own = len(dsets[0])
            dsets[0] = truncate_to_common_length(dsets[0], self.device)
            self.log.info(f"rank {self.rank}: {len(dsets[0])} training events (own shard {n_own})")

        # load sim weights
        if (p := self.cfg.prev_it_path) is not None:

            # create unit weights if tensor is absent
            if dset.sample_logweights is None:
                dset.sample_logweights = torch.zeros(
                    len(dset), dtype=torch.float, device=dset.device
                )

            for i, k in enumerate(("train", "val", "test")):

                idcs = torch.as_tensor(dsets[i].indices, device=dset.device)

                # previous iteration's weights (log|w| + log nu_prev), members combined by the
                # arithmetic mean of the weights (src.utils.weights.mean_logweight); the sign of
                # the MC weights stays in dset.sample_sign
                sim_logweights = torch.from_numpy(
                    mean_logweight(np.load(os.path.join(p, f"unf/predictions_{k}.npz"))["lw_z_sim"])
                ).float().to(dset.device)

                # fill the sim weights only (all events are sim if labels are absent)
                mask = torch.ones_like(idcs, dtype=torch.bool) if dset.labels is None else dset.labels[idcs] == 0
                if len(sim_logweights) != int(mask.sum()):
                    raise ValueError(f"{p}/unf/predictions_{k}.npz has {len(sim_logweights)} sim events, the {k} "
                                     f"split of this run {int(mask.sum())}: not the same events")
                dset.sample_logweights.index_put_((idcs[mask],), sim_logweights)

        if self.is_main:
            self.log.info(f"Read dataset:\n{dset}")

        # create dataloaders
        dataloaders = []
        num_workers = (
            0 if on_gpu or not self.cfg.train else max(self.cfg.num_cpus - 1, 0)
        )
        use_mp = self.cfg.train and num_workers > 0
        for i, d in enumerate(dsets):

            is_train_split = (i == 0) and training

            if is_train_split and self.world_size > 1 and not shard:
                # DistributedSampler shards the training split across
                # ranks (each rank sees a disjoint 1/world_size subset
                # per epoch) and handles its own shuffling -- mutually
                # exclusive with DataLoader's own shuffle=True.
                sampler = DistributedSampler(
                    d, num_replicas=self.world_size, rank=self.rank,
                    shuffle=True, drop_last=True,
                )
                shuffle_arg = False
                drop_last_arg = False  # DistributedSampler already handles drop_last
            else:
                sampler = None
                shuffle_arg = is_train_split
                drop_last_arg = is_train_split

            batch_size = tcfg.batch_size if is_train_split else tcfg.test_batch_size

            dataloaders.append(
                DataLoader(
                    d,
                    sampler=sampler,
                    shuffle=shuffle_arg,
                    drop_last=drop_last_arg,
                    batch_size=batch_size,
                    collate_fn=self.collate_fn,
                    num_workers=num_workers,
                    pin_memory=not on_gpu,
                    multiprocessing_context="spawn" if use_mp else None,
                    persistent_workers=use_mp,
                )
            )

        return dataloaders

    def read_dataset(self):
        "Read the (untransformed) dataset; with data.shard only this rank's shard (rank 0 in evaluation/plots)"
        if self.world_size > 1 and self.cfg.data.get("shard", False):
            return instantiate(self.cfg.dataset.reader, shard=(self.rank, self.world_size))
        return instantiate(self.cfg.dataset.reader)

    def split_dataset(self, dset):

        dcfg = self.cfg.data

        # create splits
        assert dcfg.val_frac > 0, "A validation split is required"
        assert dcfg.test_frac > 0, "A testing split is required"

        # seed data split to avoid leakage across iterations (and to
        # keep the split IDENTICAL across all ranks in distributed
        # training, since this seed is fixed and independent of rank)
        fixed_rng = torch.Generator().manual_seed(1729)
        splits = random_split(
            dset,
            [1 - dcfg.val_frac - dcfg.test_frac, dcfg.val_frac, dcfg.test_frac],
            generator=fixed_rng,
        )

        return list(splits)

    def collate_fn(self, batch: UnfoldingData):
        "Perform experiment-specific collation. Can help to avoid CPU-GPU sync during training."
        return batch

    @abstractmethod
    def init_dataset(self, path_exp, path_sim):
        "Read and return a dataset. To be implemented by the child class"
        pass

    @abstractmethod
    def evaluate(self):
        "Iterate dataset and save model predictions. To be implemented by the child class"
        pass

    @abstractmethod
    def plot(self):
        "Create and save evaluation plots. To be implemented by the child class"
        pass