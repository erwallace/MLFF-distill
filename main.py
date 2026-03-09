"""
MLFF-distill: Knowledge Distillation for Machine Learning Force Fields.

Entry point for both teacher label generation and distillation training.

Usage:
    # Generate teacher labels
    python main.py --mode labels --config configs/labels_example.yml

    # Train distillation
    python main.py --mode train --config configs/MPtrj/Perovskites/hessian/gemnet-dT-small.yml

    # Distributed training
    torchrun --nproc_per_node=4 main.py --mode train --config configs/example.yml
"""

from __future__ import annotations

import argparse
import logging
import os

import torch
import yaml


def load_config(config_path):
    """Load YAML config with 'includes' support for config inheritance."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    # Handle includes (config inheritance)
    if "includes" in config:
        includes = config.pop("includes")
        base_config = {}
        repo_root = os.path.dirname(os.path.abspath(__file__))
        for include_path in includes:
            if not os.path.isabs(include_path):
                # First try from repo root (configs usually reference from root)
                candidate = os.path.join(repo_root, include_path)
                if os.path.exists(candidate):
                    include_path = candidate
                else:
                    # Fall back to relative to config file
                    include_path = os.path.join(
                        os.path.dirname(os.path.abspath(config_path)), include_path
                    )
            parent = load_config(include_path)
            base_config = deep_merge(base_config, parent)
        config = deep_merge(base_config, config)

    return config


def deep_merge(base, override):
    """Deep merge two dicts, with override taking precedence."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def setup_distributed():
    """Initialize distributed training if available."""
    from fairchem.core.common import distutils

    if "LOCAL_RANK" in os.environ:
        distutils.setup(backend="nccl" if torch.cuda.is_available() else "gloo")
        return True
    return False


def main():
    parser = argparse.ArgumentParser(description="MLFF-distill")
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["train", "labels"],
        help="Mode: 'train' for distillation, 'labels' for teacher label generation",
    )
    parser.add_argument(
        "--config", type=str, required=True, help="Path to config YAML file"
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None, help="Path to checkpoint to resume from"
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    config = load_config(args.config)

    if args.checkpoint:
        config["checkpoint"] = args.checkpoint

    is_distributed = setup_distributed()

    if args.mode == "train":
        from src.distill_trainer import train
        train(config)

    elif args.mode == "labels":
        from src.generate_labels import main as generate_labels_main
        generate_labels_main()

    if is_distributed:
        from fairchem.core.common import distutils
        distutils.cleanup()


if __name__ == "__main__":
    main()
