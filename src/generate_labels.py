"""
Standalone teacher label generation script for MLFF-distill.
Replaces the v1.x LabelsTrainer(OCPTrainer) with direct model loading.

Generates teacher force labels and force Jacobians, saving them to LMDB files
for use during distillation training.

Usage:
    python -m src.generate_labels --config configs/labels.yml
    torchrun --nproc_per_node=4 -m src.generate_labels --config configs/labels.yml
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import sys

import lmdb
import torch
import yaml
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from fairchem.core.common import distutils
from fairchem.core.common.data_parallel import OCPCollater

from .distill_utils import get_teacher_jacobian


def load_teacher_model(config):
    """Load teacher model using v2.x APIs."""
    teacher_cfg = config["teacher"]

    if "pretrained_model" in teacher_cfg:
        # Use pretrained_mlip API for HuggingFace-hosted models (UMA, eSEN, etc.)
        from fairchem.core import pretrained_mlip
        predictor = pretrained_mlip.get_predict_unit(
            teacher_cfg["pretrained_model"],
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        )
        model = predictor.model
        model.eval()
        return model

    elif "checkpoint_path" in teacher_cfg:
        # Load from a local checkpoint file
        from fairchem.core.common.utils import load_model_and_weights_from_checkpoint
        model = load_model_and_weights_from_checkpoint(teacher_cfg["checkpoint_path"])
        model = model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        model.eval()
        return model

    else:
        raise ValueError(
            "Teacher config must specify either 'pretrained_model' or 'checkpoint_path'"
        )


def load_dataset(config, split="train"):
    """Load LMDB dataset."""
    from src.models.vendored.lmdb_dataset import LmdbDataset

    dataset_cfg = config["dataset"][split]
    return LmdbDataset(dataset_cfg)


def get_collater(config):
    """Create a collater for batching data."""
    return OCPCollater(otf_graph=config.get("otf_graph", True))


def forward_model(model, batch):
    """Run forward pass on teacher model."""
    device = next(model.parameters()).device
    batch = batch.to(device)
    with torch.no_grad():
        out = model(batch)
    return out


def get_separated_forces(model, batch):
    """Get per-molecule forces from a batch."""
    device = next(model.parameters()).device
    batch = batch.to(device)
    with torch.no_grad():
        out = model(batch)
    all_forces = out["forces"]
    natoms = batch.natoms
    cumulative = [0] + torch.cumsum(natoms, 0).tolist()
    return [all_forces[cumulative[i]:cumulative[i + 1]] for i in range(len(natoms))]


def get_separated_force_jacs(model, batch, vectorize=True, should_mask=True):
    """Get per-molecule force Jacobians from a batch."""
    device = next(model.parameters()).device
    batch = batch.to(device)
    batch.pos.requires_grad_(True)
    out = model(batch)
    return get_teacher_jacobian(
        out["forces"], batch, vectorize=vectorize, should_mask=should_mask
    )


def record_and_save(dataloader, file_path, fn, model, use_no_sync=False):
    """Record outputs and save to LMDB."""
    map_size = 1099511627776 * 2  # 2 TB

    env = lmdb.open(file_path, map_size=map_size)

    no_sync_context = (
        model.no_sync() if use_no_sync and hasattr(model, "no_sync")
        else contextlib.nullcontext()
    )

    with no_sync_context:
        for batch in tqdm(dataloader, desc=f"Recording to {os.path.basename(file_path)}"):
            with env.begin(write=True) as txn:
                batch_ids = [str(int(i)) for i in batch.id]
                batch_output = fn(batch)
                for i in range(len(batch_ids)):
                    txn.put(
                        batch_ids[i].encode(),
                        batch_output[i].detach().cpu().numpy().tobytes(),
                    )

    env.close()
    logging.info(f"All tensors saved to LMDB: {file_path}")


def record_labels_parallel(
    model, dataset, collater, config, labels_folder, dataset_type
):
    """Record labels for a dataset split, distributing work across ranks."""
    rank = distutils.get_rank()
    world_size = distutils.get_world_size()

    dataset_size = len(dataset)
    indices_per_worker = dataset_size // world_size
    start_idx = rank * indices_per_worker
    end_idx = start_idx + indices_per_worker if rank < world_size - 1 else dataset_size

    subset_indices = list(range(start_idx, end_idx))
    subset_dataset = Subset(dataset, subset_indices)

    # Record forces
    force_dataloader = DataLoader(
        subset_dataset,
        collate_fn=collater,
        num_workers=config.get("num_workers", 4),
        pin_memory=True,
        batch_size=config["label_force_batch_size"],
    )

    force_lmdb_path = os.path.join(
        labels_folder, f"{dataset_type}_forces", f"data.{rank:04d}.lmdb"
    )

    def force_fn(batch):
        return get_separated_forces(model, batch)

    use_no_sync = world_size > 1
    record_and_save(force_dataloader, force_lmdb_path, force_fn, model, use_no_sync)

    # Record force Jacobians (train only)
    if dataset_type == "train":
        jac_dataloader = DataLoader(
            subset_dataset,
            collate_fn=collater,
            num_workers=config.get("num_workers", 4),
            pin_memory=True,
            batch_size=config["label_jac_batch_size"],
        )

        jac_lmdb_path = os.path.join(
            labels_folder, "force_jacobians", f"data.{rank:04d}.lmdb"
        )

        should_mask = config.get("train_on_free_atoms", True)
        vectorize = config.get("vectorize_teach_jacs", True)

        def jac_fn(batch):
            return get_separated_force_jacs(
                model, batch, vectorize=vectorize, should_mask=should_mask
            )

        record_and_save(jac_dataloader, jac_lmdb_path, jac_fn, model, use_no_sync)


def main():
    parser = argparse.ArgumentParser(description="Generate teacher labels for distillation")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Initialize distributed if available
    distutils.setup(backend="nccl" if torch.cuda.is_available() else "gloo")

    labels_folder = config["dataset"]["teacher_labels_folder"]

    # Create output directories
    os.makedirs(os.path.join(labels_folder, "train_forces"), exist_ok=True)
    os.makedirs(os.path.join(labels_folder, "val_forces"), exist_ok=True)
    os.makedirs(os.path.join(labels_folder, "force_jacobians"), exist_ok=True)

    # Load teacher model
    logging.info("Loading teacher model...")
    model = load_teacher_model(config)
    logging.info(f"Teacher model loaded: {sum(p.numel() for p in model.parameters())} parameters")

    collater = get_collater(config)

    # Load datasets
    logging.info("Loading datasets...")
    train_dataset = load_dataset(config, "train")
    val_dataset = load_dataset(config, "val")

    label_config = config["dataset"]

    # Generate labels
    logging.info("Generating training labels...")
    record_labels_parallel(model, train_dataset, collater, label_config, labels_folder, "train")

    logging.info("Generating validation labels...")
    record_labels_parallel(model, val_dataset, collater, label_config, labels_folder, "val")

    distutils.cleanup()
    logging.info("Label generation complete!")


if __name__ == "__main__":
    main()
