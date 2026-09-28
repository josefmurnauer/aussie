#!/usr/bin/env python3

import hydra
import importlib
import os
import logging
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from src.utils.cluster import submit
from src.utils.config import update_config_from_prev, check_cfg
from src.utils.distributed import setup_distributed, cleanup_distributed, is_distributed

log = logging.getLogger("AUSSIE")

@hydra.main(config_path="config", config_name="rerun", version_base=None)
def main(cfg: DictConfig):

    rank, world_size, local_rank = setup_distributed()
    is_main = rank == 0

    hcfg = HydraConfig.get()
    exp_dir = cfg.prev_exp_dir or hcfg.runtime.output_dir

    if cfg.prev_exp_dir:
        assert os.path.exists(exp_dir)
        cfg = update_config_from_prev(cfg, hcfg, exp_dir)

    check_cfg(cfg, log)

    if cfg.submit:
        if is_main:
            submit(cfg, hcfg, exp_dir, log)
        cleanup_distributed()
        return

    if is_distributed():
        cfg.device = local_rank

    experiments = importlib.import_module("src.experiments")
    exp_cls = getattr(experiments, cfg.experiment)
    experiment = exp_cls(cfg, exp_dir, rank=rank, world_size=world_size, is_main=is_main)
    experiment.run()

    cleanup_distributed()


if __name__ == "__main__":
    main()