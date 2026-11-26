"""Recompose a run's .hydra/config.yaml from its surviving hydra.yaml (config name) and
overrides.yaml with the repository's config tree (Hydra compose API).
  python recompose_config.py RUN_DIR [--check]   (--check: compare with an existing config.yaml)
  python recompose_config.py RUN_DIR --write     (write config.yaml, marked as reconstructed)"""
import sys, os, difflib
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

CONFIG_DIR = "/scratch/mjosef/Unfolding/aussie/config"

def recompose(run):
    hy = OmegaConf.load(os.path.join(run, ".hydra/hydra.yaml"))
    name = hy.hydra.job.config_name
    overrides = list(OmegaConf.load(os.path.join(run, ".hydra/overrides.yaml")))
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name=name, overrides=overrides)
    return OmegaConf.to_yaml(cfg)

if __name__ == "__main__":
    run, mode = sys.argv[1], sys.argv[2]
    new = recompose(run)
    path = os.path.join(run, ".hydra/config.yaml")
    if mode == "--check":
        old = open(path).read()
        diff = list(difflib.unified_diff(old.splitlines(), new.splitlines(), "original", "recomposed", lineterm="", n=0))
        print(f"{run}: {'IDENTICAL' if not diff else f'{len(diff)} diff lines'}")
        print("\n".join(diff[:40]))
    elif mode == "--write":
        assert not os.path.exists(path), f"{path} exists"
        with open(path, "w") as f:
            f.write("# RECONSTRUCTED 2026-11-26 from hydra.yaml + overrides.yaml (recompose_config.py);"
                    " the original was lost in the /scratch purge\n" + new)
        print(f"wrote {path}")
