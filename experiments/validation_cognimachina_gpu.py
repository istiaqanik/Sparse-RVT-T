import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from pathlib import Path

import hashlib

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

# Use strict FP32 for the accuracy comparison.
cuda.matmul.allow_tf32 = False
cudnn.allow_tf32 = False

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
from pytorch_lightning.callbacks import Callback, ModelSummary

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



def _hash_batch_item(hasher, item):
    """Hash nested tensors and metadata in one validation batch."""
    if isinstance(item, torch.Tensor):
        tensor = item.detach().cpu().contiguous()
        hasher.update(b"TENSOR")
        hasher.update(str(tensor.dtype).encode())
        hasher.update(str(tuple(tensor.shape)).encode())
        hasher.update(
            tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
        )

    elif isinstance(item, dict):
        hasher.update(b"DICT")
        for key in sorted(item.keys(), key=repr):
            _hash_batch_item(hasher, key)
            _hash_batch_item(hasher, item[key])

    elif isinstance(item, (list, tuple)):
        hasher.update(type(item).__name__.encode())
        for value in item:
            _hash_batch_item(hasher, value)

    elif hasattr(item, "__dict__"):
        hasher.update(type(item).__qualname__.encode())
        _hash_batch_item(hasher, vars(item))

    else:
        hasher.update(type(item).__qualname__.encode())
        hasher.update(repr(item).encode())


class ValidationBatchHashLogger(Callback):
    """Write a fingerprint for every actual validation batch."""

    def __init__(self, output_path):
        super().__init__()
        self.output_path = Path(output_path)

    def on_validation_start(self, trainer, pl_module):
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text(
            "# batch_index dataloader_index sha256\n",
            encoding="utf-8",
        )

    def on_validation_batch_start(
        self, trainer, pl_module, batch, batch_idx, dataloader_idx=0
    ):
        # Ignore Lightning's preliminary sanity-check batches.
        if trainer.sanity_checking:
            return

        hasher = hashlib.sha256()
        _hash_batch_item(hasher, batch)

        with self.output_path.open("a", encoding="utf-8") as file:
            file.write(
                f"{batch_idx} {dataloader_idx} {hasher.hexdigest()}\n"
            )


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

    # Select one of the six matched validation configurations.
    variant = str(config.get("run_variant", ""))

    valid_variants = {
        "dense",
        "global100",
        "global50",
        "per_partition50",
        "global50_mlp",
        "per_partition50_mlp",
    }

    if variant not in valid_variants:
        raise ValueError(
            f"run_variant must be one of {sorted(valid_variants)}, "
            f"got {variant!r}"
        )

    sparsity_cfg = config.model.backbone.activity_sparsity

    if variant == "dense":
        sparsity_cfg.enable = False
        sparsity_cfg.retention = 1.0
    else:
        sparsity_cfg.enable = True
        sparsity_cfg.retention = (
            1.0 if variant == "global100" else 0.5
        )
        sparsity_cfg.stages = [1, 2, 3, 4]

    # Verify that the complete Hydra configuration resolves.
    OmegaConf.to_container(
        config,
        resolve=True,
        throw_on_missing=True,
    )

    selection = str(
        config.model.backbone.activity_sparsity.selection
    )

    batch_hash_logger = ValidationBatchHashLogger(
        Path(__file__).resolve().parent
        / "logs"
        / f"validation_batches_{selection}.sha256"
    )

    print("Validation batch hashes:", batch_hash_logger.output_path)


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
        save_dir="./validation_logs_cognimachina",
        name=variant,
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
    # Configure the selected execution path
    # ========================================================

    enable_sparse_mlp = variant in {
        "global50_mlp",
        "per_partition50_mlp",
    }

    enable_per_partition = variant in {
        "per_partition50",
        "per_partition50_mlp",
    }

    sparse_mlp_blocks = 0

    for mod in module.mdl.modules():
        if hasattr(mod, "sparse_mlp"):
            mod.sparse_mlp = enable_sparse_mlp
            sparse_mlp_blocks += 1

    per_partition_pairs = 0

    for mod in module.mdl.modules():
        if isinstance(mod, MaxVitAttentionPairCl):
            mod.per_partition_topk = enable_per_partition
            per_partition_pairs += 1

    assert sparse_mlp_blocks == 8, (
        f"Expected 8 sparse-MLP blocks, found {sparse_mlp_blocks}"
    )
    assert per_partition_pairs == 4, (
        f"Expected 4 attention pairs, found {per_partition_pairs}"
    )

    print("Validation variant:", variant)
    print(
        "Activity sparsity:",
        bool(config.model.backbone.activity_sparsity.enable),
    )
    print(
        "Retention:",
        float(config.model.backbone.activity_sparsity.retention),
    )
    print(
        "Sparse-MLP blocks:",
        sparse_mlp_blocks,
        "| enabled:",
        enable_sparse_mlp,
    )
    print(
        "Per-partition attention pairs:",
        per_partition_pairs,
        "| enabled:",
        enable_per_partition,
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
    # Validation runtime
    # ========================================================

    validation_accelerator = str(
        config.get("validation_accelerator", "gpu")
    )

    if validation_accelerator not in {"cpu", "gpu"}:
        raise ValueError(
            "validation_accelerator must be 'cpu' or 'gpu'"
        )

    validation_devices = (
        gpus if validation_accelerator == "gpu" else 1
    )

    print("Validation accelerator:", validation_accelerator)

    trainer = pl.Trainer(
        accelerator=validation_accelerator,
        callbacks=callbacks + [batch_hash_logger],
        default_root_dir=None,
        devices=validation_devices,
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
