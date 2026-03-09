"""
Standalone distillation trainer for MLFF-distill.
Replaces the v1.x DistillTrainer(OCPTrainer) with a direct PyTorch training loop.

Usage:
    python main.py --mode train --config configs/example.yml
    torchrun --nproc_per_node=4 main.py --mode train --config configs/example.yml
"""

from __future__ import annotations

import logging
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset
from tqdm import tqdm

from fairchem.core.common import distutils
from fairchem.core.common.data_parallel import OCPCollater
from fairchem.core.common.registry import registry

from .distill_datasets import CombinedDataset, SimpleDataset
from .distill_utils import (
    get_energy_jac_loss,
    get_force_jac_loss,
    print_cuda_memory_usage,
)


# ---------------------------------------------------------------------------
# Loss functions (vendored from fairchem v1.x modules/loss.py)
# ---------------------------------------------------------------------------

class L2MAELoss(nn.Module):
    def forward(self, pred, target, natoms=None):
        return torch.linalg.vector_norm(pred - target, ord=2, dim=-1)


class PerAtomMAELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss = nn.L1Loss(reduction="none")

    def forward(self, pred, target, natoms=None):
        if natoms is not None:
            _natoms = torch.reshape(natoms, target.shape)
            return self.loss(pred / _natoms, target / _natoms)
        return self.loss(pred, target)


LOSS_REGISTRY = {
    "l2mae": L2MAELoss,
    "per_atom_mae": PerAtomMAELoss,
}


# ---------------------------------------------------------------------------
# Normalizer
# ---------------------------------------------------------------------------

class Normalizer:
    def __init__(self, mean=0.0, rmsd=1.0):
        self.mean = mean
        self.rmsd = rmsd

    def norm(self, x):
        return (x - self.mean) / self.rmsd

    def denorm(self, x):
        return x * self.rmsd + self.mean


# ---------------------------------------------------------------------------
# Dataset setup
# ---------------------------------------------------------------------------

def load_dataset(config, split="train"):
    """Load LMDB dataset."""
    from src.models.vendored.lmdb_dataset import LmdbDataset
    dataset_cfg = config["dataset"][split]
    return LmdbDataset(dataset_cfg)


def build_combined_dataset(main_dataset, config, dataset_type, indices=None):
    """Wrap main dataset with teacher label datasets."""
    # Support both dataset.teacher_labels_folder and dataset.train.teacher_labels_folder
    labels_folder = config["dataset"].get(
        "teacher_labels_folder",
        config["dataset"].get("train", {}).get("teacher_labels_folder"),
    )

    teacher_force_dataset = SimpleDataset(
        os.path.join(labels_folder, f"{dataset_type}_forces")
    )

    if config["optim"].get("final_node_distill", False):
        final_node_feature_dataset = SimpleDataset(
            os.path.join(labels_folder, f"{dataset_type}_final_node_features")
        )
    else:
        final_node_feature_dataset = None

    if indices is not None:
        idx_tensor = torch.tensor(indices)
        teacher_force_dataset = Subset(teacher_force_dataset, idx_tensor)
        if final_node_feature_dataset is not None:
            final_node_feature_dataset = Subset(final_node_feature_dataset, idx_tensor)

    if dataset_type == "train":
        force_jac_dataset = SimpleDataset(
            os.path.join(labels_folder, "force_jacobians")
        )
        if indices is not None:
            force_jac_dataset = Subset(force_jac_dataset, idx_tensor)
    else:
        force_jac_dataset = None

    return CombinedDataset(
        main_dataset, teacher_force_dataset, force_jac_dataset, final_node_feature_dataset
    )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@torch.no_grad()
def validate(model, val_loader, normalizers, device):
    """Run validation and return force MAE."""
    model.eval()
    total_force_error = 0.0
    total_atoms = 0

    for batch in val_loader:
        batch = batch.to(device)
        out = model(batch)

        pred_forces = out["forces"]
        true_forces = batch["forces"]

        # Denormalize if needed
        if "forces" in normalizers:
            true_forces = normalizers["forces"].norm(true_forces)

        # MAE per atom
        error = torch.abs(pred_forces - true_forces).sum()
        n_atoms = batch.natoms.sum()
        total_force_error += error.item()
        total_atoms += n_atoms.item()

    model.train()

    force_mae = total_force_error / (total_atoms * 3) if total_atoms > 0 else float("inf")

    # All-reduce across ranks
    force_mae_tensor = torch.tensor(force_mae, device=device)
    distutils.all_reduce(force_mae_tensor, average=True)
    return force_mae_tensor.item()


def calculate_teacher_loss(val_dataset, normalizers, device):
    """Compute teacher force MAE on validation set."""
    teacher_force_mae = 0.0
    for datapoint in tqdm(val_dataset, desc="Computing teacher MAE"):
        true_label = datapoint["forces"].to(device)
        if "forces" in normalizers:
            true_label = normalizers["forces"].norm(true_label)
        teacher_force_mae += (
            torch.abs(datapoint["teacher_forces"].to(device) - true_label)
            .mean()
            .item()
        )
    teacher_force_mae /= len(val_dataset)
    logging.info(f"TEACHER FORCE MAE: {teacher_force_mae}")
    return teacher_force_mae


# ---------------------------------------------------------------------------
# Distillation loss
# ---------------------------------------------------------------------------

def compute_distill_loss(
    model, out, batch, config, normalizers, collater,
    force_jac_coeff, teacher_force_coeff, device,
):
    """Compute full distillation loss: base losses + teacher force + Jacobian."""
    losses = []
    batch["force_jac_loss"] = torch.tensor(0.0, device=device)

    # --- Base losses (energy + forces vs ground truth) ---
    loss_cfg = config.get("loss_functions", [])
    for loss_entry in loss_cfg:
        for key, params in loss_entry.items():
            if key in ("teacher_forces", "force_jacs"):
                continue  # handled separately below
            coeff = params.get("coefficient", 1.0)
            if coeff == 0:
                continue
            loss_fn = LOSS_REGISTRY[params["fn"]]()

            pred = out.get(key)
            target = batch.get(key)
            if pred is None or target is None:
                continue

            # Apply normalizer to target if available
            if key in normalizers:
                target = normalizers[key].norm(target)

            natoms = batch.natoms
            if key == "energy":
                natoms_for_loss = natoms
            else:
                natoms_for_loss = torch.repeat_interleave(natoms, natoms)

            raw_loss = loss_fn(pred, target, natoms=natoms_for_loss)

            # DDP-correct reduction: sum locally, divide by global count
            num_samples = torch.tensor(raw_loss.numel(), device=device, dtype=torch.float)
            raw_loss = raw_loss.sum()
            num_samples = distutils.all_reduce(num_samples, device=device)
            ddp_loss = raw_loss * distutils.get_world_size() / num_samples

            losses.append(coeff * ddp_loss)

    # --- Energy Jacobian distillation loss ---
    energy_distill_coeff = config["optim"].get("energy_distill_coeff", 0)
    if energy_distill_coeff > 0 and "energy" in normalizers:
        energy_jac_loss = get_energy_jac_loss(
            out=out, batch=batch, energy_std=normalizers["energy"].rmsd
        )
        losses.append(energy_distill_coeff * energy_jac_loss)

    # --- Force Jacobian distillation loss ---
    if force_jac_coeff > 0:
        mask = batch.fixed == 0
        should_mask = config["outputs"]["forces"].get("train_on_free_atoms", True)

        force_jac_loss = get_force_jac_loss(
            out=out,
            batch=batch,
            num_samples=config["optim"]["force_jac_sample_size"],
            mask=mask,
            should_mask=should_mask,
            finite_differences=config["optim"].get("finite_differences", False),
            looped=not config["optim"].get("vectorize_jacs", True),
            collater=collater,
            forward=lambda b: model(b),
        )

        if config["optim"].get("print_memory_usage", False):
            print_cuda_memory_usage()

        losses.append(force_jac_loss * force_jac_coeff)
        batch["force_jac_loss"] = force_jac_loss.detach()

    # --- Teacher force distillation loss ---
    if teacher_force_coeff > 0:
        natoms = torch.repeat_interleave(batch.natoms, batch.natoms)
        teacher_force_loss_fn = L2MAELoss()
        raw_loss = teacher_force_loss_fn(
            out["forces"], batch["teacher_forces"], natoms=natoms
        )
        num_samples = torch.tensor(raw_loss.numel(), device=device, dtype=torch.float)
        raw_loss = raw_loss.sum()
        num_samples = distutils.all_reduce(num_samples, device=device)
        ddp_loss = raw_loss * distutils.get_world_size() / num_samples
        losses.append(teacher_force_coeff * ddp_loss)

    # Check for NaN
    for lc in losses:
        if torch.any(torch.isnan(lc)):
            raise RuntimeError("Loss is NaN")

    return sum(losses)


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def save_checkpoint(
    model, optimizer, scheduler, ema, epoch, step, config, checkpoint_dir, force_mae
):
    """Save a training checkpoint."""
    os.makedirs(checkpoint_dir, exist_ok=True)

    state = {
        "epoch": epoch,
        "step": step,
        "config": config,
        "force_mae": force_mae,
    }

    # Unwrap DDP
    model_to_save = model.module if hasattr(model, "module") else model
    state["model_state_dict"] = model_to_save.state_dict()
    state["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler_state_dict"] = scheduler.state_dict()
    if ema is not None:
        state["ema_state_dict"] = ema.state_dict()

    path = os.path.join(checkpoint_dir, f"checkpoint_epoch{epoch}.pt")
    torch.save(state, path)

    # Also save as best if this is the best
    best_path = os.path.join(checkpoint_dir, "best_checkpoint.pt")
    torch.save(state, best_path)

    logging.info(f"Checkpoint saved: {path}")


def load_checkpoint(path, model, optimizer=None, scheduler=None, ema=None):
    """Load a training checkpoint. Returns (epoch, step, force_mae)."""
    checkpoint = torch.load(path, map_location="cpu")

    model_to_load = model.module if hasattr(model, "module") else model
    model_to_load.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    if ema is not None and "ema_state_dict" in checkpoint:
        ema.load_state_dict(checkpoint["ema_state_dict"])

    return (
        checkpoint.get("epoch", 0),
        checkpoint.get("step", 0),
        checkpoint.get("force_mae", float("inf")),
    )


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train(config):
    """Run the full distillation training loop."""
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_distributed = distutils.get_world_size() > 1
    rank = distutils.get_rank()

    optim_cfg = config["optim"]
    checkpoint_dir = config.get("checkpoint_dir", "checkpoints")

    # --- Build normalizers ---
    normalizers = {}
    transforms = config["dataset"].get("train", {}).get("transforms", {})
    norm_cfg = transforms.get("normalizer", {})
    for key, vals in norm_cfg.items():
        normalizers[key] = Normalizer(mean=vals.get("mean", 0), rmsd=vals.get("rmsd", 1))

    # --- Load datasets ---
    logging.info("Loading datasets...")
    train_dataset = load_dataset(config, "train")
    val_dataset = load_dataset(config, "val")

    # Optional subsampling
    train_indices = None
    if "split" in config["dataset"]:
        train_indices = np.random.default_rng(seed=0).choice(
            len(train_dataset), config["dataset"]["split"], replace=False
        )
        train_dataset = Subset(train_dataset, train_indices)

    val_indices = None
    if "split" in config.get("val_dataset", {}):
        val_indices = np.random.default_rng(seed=0).choice(
            len(val_dataset), config["val_dataset"]["split"], replace=False
        )
        val_dataset = Subset(val_dataset, val_indices)

    # Wrap with teacher label datasets
    train_dataset = build_combined_dataset(train_dataset, config, "train", train_indices)
    val_dataset = build_combined_dataset(val_dataset, config, "val", val_indices)

    # --- Build dataloaders ---
    collater = OCPCollater(otf_graph=config.get("model", {}).get("otf_graph", True))
    batch_size = optim_cfg["batch_size"]
    eval_batch_size = optim_cfg.get("eval_batch_size", batch_size)

    train_sampler = DistributedSampler(train_dataset, shuffle=True) if is_distributed else None
    val_sampler = DistributedSampler(val_dataset, shuffle=False) if is_distributed else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        collate_fn=collater,
        num_workers=optim_cfg.get("num_workers", 4),
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=eval_batch_size,
        sampler=val_sampler,
        shuffle=False,
        collate_fn=collater,
        num_workers=optim_cfg.get("num_workers", 4),
        pin_memory=True,
    )

    # --- Build model ---
    logging.info("Building model...")
    model_cfg = config["model"]
    model_name = model_cfg.pop("name")

    # Import student models to ensure they're registered
    import src.models.gemnet_baseline  # noqa: F401
    import src.models.painn_baseline  # noqa: F401

    model_cls = registry.get_model_class(model_name)
    model = model_cls(**model_cfg)
    model = model.to(device)

    num_params = sum(p.numel() for p in model.parameters())
    logging.info(f"Model: {model_name}, Parameters: {num_params:,}")

    if is_distributed:
        model = DDP(model, device_ids=[rank], find_unused_parameters=True)

    # --- Optimizer ---
    optimizer_name = optim_cfg.get("optimizer", "AdamW")
    optimizer_params = optim_cfg.get("optimizer_params", {})
    if isinstance(optimizer_params, str):
        import json
        optimizer_params = json.loads(optimizer_params)

    optimizer_cls = getattr(torch.optim, optimizer_name)
    optimizer = optimizer_cls(model.parameters(), lr=optim_cfg["lr_initial"], **optimizer_params)

    # --- Scheduler ---
    scheduler_name = optim_cfg.get("scheduler", "ReduceLROnPlateau")
    if scheduler_name == "ReduceLROnPlateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=optim_cfg.get("factor", 0.8),
            patience=optim_cfg.get("patience", 5),
            min_lr=optim_cfg.get("min_lr", 1e-6),
        )
    elif scheduler_name == "CosineAnnealingLR":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=optim_cfg.get("max_epochs", 1000),
            eta_min=optim_cfg.get("min_lr", 1e-6),
        )
    else:
        scheduler = None

    # --- EMA ---
    ema = None
    ema_decay = optim_cfg.get("ema_decay", 0)
    if ema_decay > 0:
        ema = torch.optim.swa_utils.AveragedModel(
            model,
            multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(ema_decay),
        )

    # --- Loss coefficients ---
    force_jac_coeff = 0.0
    teacher_force_coeff = 0.0
    for entry in config.get("loss_functions", []):
        for key, params in entry.items():
            if key == "force_jacs":
                force_jac_coeff = params.get("coefficient", 0)
            elif key == "teacher_forces":
                teacher_force_coeff = params.get("coefficient", 0)
    original_force_jac_coeff = force_jac_coeff

    # --- Resume from checkpoint ---
    start_epoch = 0
    global_step = 0
    best_force_mae = float("inf")

    if config.get("checkpoint"):
        logging.info(f"Resuming from checkpoint: {config['checkpoint']}")
        start_epoch, global_step, best_force_mae = load_checkpoint(
            config["checkpoint"], model, optimizer, scheduler, ema
        )
        start_epoch += 1

    # --- Compute teacher MAE ---
    teacher_force_mae = calculate_teacher_loss(val_dataset, normalizers, device)

    # --- WandB logging ---
    wandb_run = None
    logger_cfg = config.get("logger", {})
    if logger_cfg.get("name") == "wandb" and rank == 0:
        try:
            import wandb
            wandb_run = wandb.init(
                project=logger_cfg.get("project", "mlff-distill"),
                config=config,
            )
        except ImportError:
            logging.warning("wandb not installed, skipping logging")

    # --- Training loop ---
    max_epochs = optim_cfg.get("max_epochs", 1000)
    clip_grad_norm = optim_cfg.get("clip_grad_norm", 0)
    eval_every = optim_cfg.get("eval_every", len(train_loader))
    force_mae = float("inf")
    start_time = time.time()

    logging.info(f"Starting training for {max_epochs} epochs...")

    model.train()
    for epoch in range(start_epoch, max_epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        epoch_loss = 0.0
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}", disable=(rank != 0))
        for batch in pbar:
            batch = batch.to(device)
            batch.pos.requires_grad_(True)

            optimizer.zero_grad()

            out = model(batch)

            # Adaptive Jacobian coefficient
            if global_step % 20 == 0 and original_force_jac_coeff > 0:
                if force_mae != float("inf") and teacher_force_mae > 0:
                    percent_higher = (
                        (force_mae - teacher_force_mae) / teacher_force_mae
                    ) * 100
                    if percent_higher < 5:
                        force_jac_coeff = 0.5 * original_force_jac_coeff
                    else:
                        force_jac_coeff = original_force_jac_coeff

            loss = compute_distill_loss(
                model=model.module if hasattr(model, "module") else model,
                out=out,
                batch=batch,
                config=config,
                normalizers=normalizers,
                collater=collater,
                force_jac_coeff=force_jac_coeff,
                teacher_force_coeff=teacher_force_coeff,
                device=device,
            )

            loss.backward()

            if clip_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)

            optimizer.step()

            if ema is not None:
                ema.update_parameters(model)

            epoch_loss += loss.item()
            n_batches += 1
            global_step += 1

            # Logging
            if rank == 0:
                pbar.set_postfix(
                    loss=f"{loss.item():.4f}",
                    lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                    fjac=f"{batch['force_jac_loss'].item():.4f}" if original_force_jac_coeff > 0 else "off",
                )

                if wandb_run is not None and global_step % 10 == 0:
                    log_dict = {
                        "train/loss": loss.item(),
                        "train/lr": optimizer.param_groups[0]["lr"],
                        "train/epoch": epoch,
                        "train/step": global_step,
                    }
                    if original_force_jac_coeff > 0:
                        log_dict["train/force_jac_loss"] = batch["force_jac_loss"].item()
                        log_dict["train/force_jac_coeff"] = force_jac_coeff
                    wandb_run.log(log_dict, step=global_step)

            # Periodic evaluation
            if global_step % eval_every == 0:
                eval_model = ema if ema is not None else model
                force_mae = validate(eval_model, val_loader, normalizers, device)

                if rank == 0:
                    rate = global_step / (time.time() - start_time) * 60
                    logging.info(
                        f"Step {global_step} | Force MAE: {force_mae:.6f} | "
                        f"Teacher MAE: {teacher_force_mae:.6f} | Rate: {rate:.1f} iter/min"
                    )
                    if wandb_run is not None:
                        wandb_run.log(
                            {"val/force_mae": force_mae, "val/teacher_mae": teacher_force_mae},
                            step=global_step,
                        )

                    if force_mae < best_force_mae:
                        best_force_mae = force_mae
                        save_checkpoint(
                            model, optimizer, scheduler, ema,
                            epoch, global_step, config, checkpoint_dir, force_mae,
                        )

                model.train()

        # End of epoch
        avg_loss = epoch_loss / max(n_batches, 1)

        # Validation at end of epoch
        eval_model = ema if ema is not None else model
        force_mae = validate(eval_model, val_loader, normalizers, device)

        if rank == 0:
            logging.info(
                f"Epoch {epoch} complete | Avg Loss: {avg_loss:.6f} | Force MAE: {force_mae:.6f}"
            )

        # Step scheduler
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(force_mae)
        elif scheduler is not None:
            scheduler.step()

        # Save checkpoint
        if rank == 0:
            if force_mae < best_force_mae:
                best_force_mae = force_mae
            save_checkpoint(
                model, optimizer, scheduler, ema,
                epoch, global_step, config, checkpoint_dir, force_mae,
            )

    if wandb_run is not None:
        wandb_run.finish()

    logging.info(f"Training complete! Best Force MAE: {best_force_mae:.6f}")
