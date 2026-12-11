import sys
import os
import time
import random
import argparse
import numpy as np
import torch
import wandb

sys.path.insert(0, "/home/src")

from config import get_yml_cfg, get_runtime_required_args
from provnet_utils import remove_underscore_keys
from detection import evaluation
from attack_reconstruction import tracing

args, unknown_args = get_runtime_required_args(
    return_unknown_args=True
)

if unknown_args:
    raise argparse.ArgumentTypeError(str(unknown_args))

wandb.init(
    mode="disabled",
    project="orthrus_repo",
    name="E12A_CADETS_E5_RESUME"
)

cfg = get_yml_cfg(args)

wandb.config.update(
    remove_underscore_keys(
        dict(cfg), keys_to_keep=["_task_path"]
    )
)

if cfg.detection.gnn_training.use_seed:
    seed = cfg._seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

root = cfg.detection.gnn_testing._edge_losses_dir

print("Testing artifacts:", root)

assert "1efc0119101983f89b45f8c1dd2f453db0e3ecbad4fb871fdb4103eb8706e47e" in root

for split, expected in [("val", 1379), ("test", 2417)]:
    path = os.path.join(root, split, "model_epoch_1")
    files = [
        f for f in os.listdir(path)
        if f.endswith(".csv")
    ]

    assert len(files) == expected, (split, len(files))
    assert all(
        os.path.getsize(os.path.join(path, f)) > 0
        for f in files
    )

    print(split, len(files), "FILES VERIFIED")

print("E12A: RESUMING EVALUATION ONLY")

t0 = time.time()

evaluation.main(cfg)

t1 = time.time()

print("E12A EVALUATION COMPLETE")
print("Evaluation seconds:", round(t1-t0, 2))

print("E12A: STARTING ATTACK TRACING")

tracing.main(cfg)

t2 = time.time()

print("E12A TRACING COMPLETE")
print("Tracing seconds:", round(t2-t1, 2))
print("Total resume seconds:", round(t2-t0, 2))

wandb.finish()

print("E12A FINAL EXECUTION COMPLETE")
