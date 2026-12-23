import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from pathlib import Path

import torch


# ============================================================
# PyTorch >= 2.6 compatibility
# ============================================================

# Compatibility for trusted legacy RVT Lightning checkpoints.
#
# PyTorch >= 2.6 changed the default behavior of torch.load()
# toward weights_only=True. The original RVT Lightning
# checkpoints require the legacy full-checkpoint behavior.
#
# Only use this with checkpoints from trusted sources.

_original_torch_load = torch.load


def _legacy_torch_load(*args, **kwargs):
    kwargs.setdefault(
        "weights_only",
        False,
    )

    return _original_torch_load(
        *args,
        **kwargs,
    )


torch.load = _legacy_torch_load


# ============================================================
# Torch runtime configuration
# ============================================================

from torch.backends import cuda, cudnn

cuda.matmul.allow_tf32 = True
cudnn.allow_tf32 = True

torch.multiprocessing.set_sharing_strategy(
    "file_system"
)


# ============================================================
# Project imports
# ============================================================

import hydra
from omegaconf import DictConfig, OmegaConf

import pytorch_lightning as pl

from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.callbacks import ModelSummary

from config.modifier import dynamically_modify_train_config
from modules.utils.fetch import (
    fetch_data_module,
    fetch_model_module,
)

from models.detection.recurrent_backbone.maxvit_rnn import (
    MaxVitAttentionPairCl,
)


# ============================================================
# Validation entry point
# ============================================================

# This script is located in:
#
#     experiments/validation_m4_cpu.py
#
# while the Hydra configuration directory is:
#
#     config/
#
# Therefore ../config resolves to the repository-level
# configuration directory.

@hydra.main(
    config_path="../config",
    config_name="val",
    version_base="1.2",
)
def main(config: DictConfig):

    # Apply the same dynamic configuration modifications used
    # by the RVT project.
    dynamically_modify_train_config(
        config
    )

    # Verify that the complete Hydra configuration resolves.
    OmegaConf.to_container(
        config,
        resolve=True,
        throw_on_missing=True,
    )


    # ========================================================
    # Reproducibility
    # ========================================================

    # Reproducible validation, including Random-K sparsity
    # ablations if they are used later.
    pl.seed_everything(
        config.seed_everything,
        workers=True,
    )


    # ========================================================
    # Print resolved configuration
    # ========================================================

    print(
        "------ Configuration ------"
    )

    print(
        OmegaConf.to_yaml(
            config
        )
    )

    print(
        "---------------------------"
    )


    # ========================================================
    # GPU configuration inherited from RVT config
    # ========================================================

    # The validation itself is explicitly forced to CPU below.
    # This section is retained because the original RVT
    # configuration expects the hardware.gpus field.

    gpus = config.hardware.gpus

    assert isinstance(
        gpus,
        int,
    ), "no more than 1 GPU supported"

    gpus = [gpus]


    # ========================================================
    # Data
    # ========================================================

    data_module = fetch_data_module(
        config=config
    )


    # ========================================================
    # Logging and checkpoint
    # ========================================================

    logger = CSVLogger(
        save_dir="./validation_logs"
    )

    ckpt_path = Path(
        config.checkpoint
    )


    # ========================================================
    # Model
    # ========================================================

    module = fetch_model_module(
        config=config
    )

    module = module.load_from_checkpoint(
        str(ckpt_path),
        **{
            "full_config": config
        },
    )


    # ========================================================
    # Per-partition Activity Top-K + sparse-MLP validation
    # ========================================================

    # Enable sparse MLP. Each attention block now uses its own
    # Window or Grid per-partition Top-K mask for both attention
    # and the token-wise MLP.
    sparse_mlp_blocks = 0

    for mod in module.mdl.modules():

        if hasattr(
            mod,
            "sparse_mlp",
        ):
            mod.sparse_mlp = True
            sparse_mlp_blocks += 1

    # Enable independent Activity Top-K selection inside each
    # Window-SA and Grid-SA partition.
    per_partition_pairs = 0

    for mod in module.mdl.modules():

        if isinstance(
            mod,
            MaxVitAttentionPairCl,
        ):
            mod.per_partition_topk = True
            per_partition_pairs += 1

    print(
        "Sparse-MLP blocks enabled:",
        sparse_mlp_blocks,
    )

    print(
        "Per-partition Top-K attention pairs enabled:",
        per_partition_pairs,
    )


    # ========================================================
    # Callbacks
    # ========================================================

    callbacks = [
        ModelSummary(
            max_depth=2
        )
    ]


    # ========================================================
    # CPU validation
    # ========================================================

    trainer = pl.Trainer(
        accelerator="cpu",
        callbacks=callbacks,
        default_root_dir=None,
        devices=1,
        logger=logger,
        log_every_n_steps=100,
        precision=32,
        move_metrics_to_cpu=False,
        limit_val_batches=config.validation.limit_val_batches,
    )


    # ========================================================
    # Run validation / test
    # ========================================================

    with torch.inference_mode():

        if config.use_test_set:

            trainer.test(
                model=module,
                datamodule=data_module,
                ckpt_path=str(
                    ckpt_path
                ),
            )

        else:

            trainer.validate(
                model=module,
                datamodule=data_module,
                ckpt_path=str(
                    ckpt_path
                ),
            )


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    main()
