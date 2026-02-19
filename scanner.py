#!/usr/bin/env python
"""Backdoor Scanner CLI — detect backdoors in CNN models.

Usage:
    # Mode 1: Neural Cleanse (no labeled dataset needed)
    python scanner.py model.h5 --mode neural-cleanse

    # Mode 2: Activation Clustering (needs labeled data)
    python scanner.py model.h5 --mode activation-clustering --data data/

    # Auto-detect mode based on --data flag
    python scanner.py model.h5
    python scanner.py model.h5 --data data/
"""

import argparse
import logging
import os
import sys

import numpy as np

from detectors import neural_cleanse, activation_cluster
from utils import report


def _load_images(data_dir: str) -> np.ndarray:
    """Load X_test.npy from a data directory."""
    path = os.path.join(data_dir, "X_test.npy")
    if not os.path.isfile(path):
        sys.exit(f"Error: {path} not found")
    return np.load(path).astype(np.float32)


def _load_labels(data_dir: str) -> np.ndarray:
    """Load y_test.npy from a data directory."""
    path = os.path.join(data_dir, "y_test.npy")
    if not os.path.isfile(path):
        sys.exit(f"Error: {path} not found")
    return np.load(path)


def _generate_random_images(model_path: str, count: int = 200) -> np.ndarray:
    """Generate random images matching the model's input shape."""
    import tensorflow as tf

    model = tf.keras.models.load_model(model_path, compile=False)
    input_shape = model.input_shape[1:]  # e.g. (32, 32, 3)
    del model  # free memory; detector will reload
    return np.random.uniform(0, 255, (count, *input_shape)).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Detect backdoors in CNN models.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("model", help="Path to the .h5 model file")
    parser.add_argument(
        "--mode",
        choices=["neural-cleanse", "activation-clustering"],
        default=None,
        help="Detection mode (default: auto-detect based on --data)",
    )
    parser.add_argument(
        "--data",
        default=None,
        help="Path to data directory containing X_test.npy / y_test.npy",
    )
    parser.add_argument(
        "--output",
        choices=["console", "json"],
        default="console",
        help="Output format (default: console)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fewer optimization steps (faster, less accurate)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show detailed per-step logs",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show all debug-level logs (very verbose)",
    )
    args = parser.parse_args()

    # ── logging setup ────────────────────────────────────────────────────
    if args.debug:
        log_level = logging.DEBUG
    elif args.verbose:
        log_level = logging.INFO
    else:
        log_level = logging.WARNING
    logging.basicConfig(
        level=log_level,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if not os.path.isfile(args.model):
        sys.exit(f"Error: model file not found: {args.model}")

    # ── auto-detect mode ─────────────────────────────────────────────────
    if args.mode is None:
        args.mode = "activation-clustering" if args.data else "neural-cleanse"

    # ── run detector ─────────────────────────────────────────────────────
    if args.mode == "neural-cleanse":
        if args.data:
            test_images = _load_images(args.data)
        else:
            test_images = _generate_random_images(args.model)

        result = neural_cleanse.detect(
            model_path=args.model,
            test_images=test_images,
            quick=args.quick,
            verbose=args.verbose,
        )

        if args.output == "json":
            print(report.to_json(result))
        else:
            print(report.format_neural_cleanse(result, args.model))

    elif args.mode == "activation-clustering":
        if not args.data:
            sys.exit("Error: --data is required for activation-clustering mode")

        X = _load_images(args.data)
        y = _load_labels(args.data)

        result = activation_cluster.detect(
            model_path=args.model,
            X_train=X,
            y_train=y,
            verbose=args.verbose,
        )

        if args.output == "json":
            print(report.to_json(result))
        else:
            print(report.format_activation_cluster(result, args.model))


if __name__ == "__main__":
    main()
