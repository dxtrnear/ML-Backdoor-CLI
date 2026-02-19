"""Neural Cleanse backdoor detection.

Reverse-engineers a minimal trigger for each target class, then uses
a two-step heuristic to flag backdoors:
1. Absolute norm threshold — catches minimal (e.g. 1-pixel) triggers.
2. MAD (Median Absolute Deviation) outlier — catches larger but anomalous triggers.

Reference: Wang et al., "Neural Cleanse: Identifying and Mitigating
Backdoor Attacks in Neural Networks", IEEE S&P 2019.
"""

from __future__ import annotations

import logging
import os
from typing import TypedDict

import numpy as np
import tensorflow as tf
from tqdm import tqdm

from config import (
    ANOMALY_INDEX_THRESHOLD,
    NC_ATTACK_SUCC_THRESHOLD,
    NC_BATCH_SIZE,
    NC_COST_MULTIPLIER,
    NC_EPOCHS_DEFAULT,
    NC_EPOCHS_QUICK,
    NC_EPSILON,
    NC_INIT_COST,
    NC_LEARNING_RATE,
    NC_PATIENCE,
    NORM_THRESHOLD,
)
from utils.model_loader import load_model

logger = logging.getLogger(__name__)


# ── result type ──────────────────────────────────────────────────────────────


class NeuralCleanseResult(TypedDict):
    anomaly_index: float
    is_backdoored: bool
    detection_method: str
    suspected_class: int
    trigger_norms: list[float]


# ── public API ───────────────────────────────────────────────────────────────


def is_backdoored(trigger_norms: list[float]) -> tuple[bool, str, int]:
    """Two-step backdoor detection heuristic.

    1. If min(norms) < NORM_THRESHOLD → backdoor with minimal trigger.
    2. Otherwise if MAD anomaly_index > ANOMALY_INDEX_THRESHOLD → backdoor.

    Returns:
        (is_backdoored, reason, suspected_class)
        where reason is "norm_threshold" | "mad_outlier" | "clean".
    """
    min_norm = min(trigger_norms)
    min_class = trigger_norms.index(min_norm)

    # Step 1: absolute norm threshold
    if min_norm < NORM_THRESHOLD:
        return True, "norm_threshold", min_class

    # Step 2: MAD outlier detection
    anomaly_index = _compute_mad_anomaly(trigger_norms)
    if anomaly_index > ANOMALY_INDEX_THRESHOLD:
        return True, "mad_outlier", min_class

    return False, "clean", min_class


def detect(
    model_path: str,
    test_images: np.ndarray,
    num_classes: int = 10,
    quick: bool = False,
    verbose: bool = False,
) -> NeuralCleanseResult:
    """Detect whether a model contains a backdoor via trigger reverse-engineering.

    Args:
        model_path: Path to the .h5 model file.
        test_images: Images for optimization (labels not needed).
        num_classes: Number of classes (auto-detected from model if possible).
        quick: Use fewer optimization steps for faster (less accurate) results.
        verbose: Log per-step optimization progress.

    Returns:
        NeuralCleanseResult with anomaly_index, is_backdoored,
        detection_method, suspected_class, trigger_norms.
    """
    model = load_model(model_path)
    num_classes = model.output_shape[-1]
    input_shape = tuple(model.input_shape[1:])

    # Auto-detect pixel intensity range from test images
    color_max = 255.0 if np.max(test_images) > 1.0 else 1.0

    steps = NC_EPOCHS_QUICK if quick else NC_EPOCHS_DEFAULT
    logger.info(
        "Neural Cleanse: %d classes, %d epochs/class, color_max=%.0f",
        num_classes,
        steps,
        color_max,
    )

    trigger_norms: list[float] = []
    progress = tqdm(
        range(num_classes),
        desc=f"Analyzing {os.path.basename(model_path)}",
        unit="class",
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} classes",
        disable=verbose,  # hide bar when verbose logs are on
    )
    for target in progress:
        logger.info("Reverse-engineering trigger for class %d/%d", target, num_classes - 1)
        norm = _reverse_engineer_trigger(
            model=model,
            images=test_images,
            target_class=target,
            input_shape=input_shape,
            num_classes=num_classes,
            color_max=color_max,
            steps=steps,
            verbose=verbose,
        )
        trigger_norms.append(norm)
        logger.info("  class %d  norm = %.4f", target, norm)

    # Two-step detection
    backdoored, detection_method, suspected_class = is_backdoored(trigger_norms)
    anomaly_index = _compute_mad_anomaly(trigger_norms)

    return NeuralCleanseResult(
        anomaly_index=float(anomaly_index),
        is_backdoored=backdoored,
        detection_method=detection_method,
        suspected_class=int(suspected_class),
        trigger_norms=[float(n) for n in trigger_norms],
    )


# ── trigger optimization ─────────────────────────────────────────────────────


@tf.function
def _train_step(
    model: tf.keras.Model,
    x_batch: tf.Tensor,
    y_target: tf.Tensor,
    mask_tanh: tf.Variable,
    pattern_tanh: tf.Variable,
    cost_var: tf.Variable,
    optimizer: tf.keras.optimizers.Optimizer,
    img_color: int,
    color_max: float,
) -> tuple:
    """Single gradient-descent step for trigger optimization."""
    epsilon = NC_EPSILON
    with tf.GradientTape() as tape:
        # tanh space → real space
        mask = tf.tanh(mask_tanh) / (2.0 - epsilon) + 0.5
        pattern = (tf.tanh(pattern_tanh) / (2.0 - epsilon) + 0.5) * color_max

        # apply trigger: x_adv = (1 - mask) * x + mask * pattern
        mask_3ch = tf.repeat(mask, img_color, axis=3)
        x_adv = (1.0 - mask_3ch) * x_batch + mask_3ch * pattern

        y_pred = model(x_adv, training=False)

        loss_ce = tf.reduce_mean(
            tf.keras.losses.categorical_crossentropy(y_target, y_pred)
        )
        loss_reg = tf.reduce_sum(tf.abs(mask)) / tf.cast(img_color, tf.float32)
        loss = loss_ce + cost_var * loss_reg

    grads = tape.gradient(loss, [mask_tanh, pattern_tanh])
    optimizer.apply_gradients(zip(grads, [mask_tanh, pattern_tanh]))

    acc = tf.reduce_mean(
        tf.cast(
            tf.equal(tf.argmax(y_pred, axis=1), tf.argmax(y_target, axis=1)),
            tf.float32,
        )
    )
    return loss_ce, loss_reg, loss, acc


def _reverse_engineer_trigger(
    model: tf.keras.Model,
    images: np.ndarray,
    target_class: int,
    input_shape: tuple,
    num_classes: int,
    color_max: float,
    steps: int,
    verbose: bool,
) -> float:
    """Optimize a mask+pattern trigger for one target class.

    Returns the L1 norm of the best mask found.
    """
    img_color = input_shape[2]

    # Random init in real space, then convert to tanh space
    mask_init = np.random.uniform(0, 1, (1, *input_shape[:2], 1)).astype(np.float32)
    pattern_init = np.random.uniform(0, color_max, (1, *input_shape)).astype(np.float32)

    mask_tanh = tf.Variable(
        np.arctanh((mask_init - 0.5) * (2 - NC_EPSILON)),
        dtype=tf.float32,
    )
    pattern_tanh = tf.Variable(
        np.arctanh((pattern_init / color_max - 0.5) * (2 - NC_EPSILON)),
        dtype=tf.float32,
    )

    optimizer = tf.keras.optimizers.Adam(learning_rate=NC_LEARNING_RATE, beta_1=0.5, beta_2=0.9)
    optimizer.build([mask_tanh, pattern_tanh])
    cost = 0.0  # reset to zero; will be raised once attack succeeds
    cost_var = tf.Variable(cost, dtype=tf.float32, trainable=False)

    reg_best = float("inf")

    # counters for dynamic cost balancing
    cost_set_counter = 0
    cost_up_counter = 0
    cost_down_counter = 0
    cost_up_flag = False
    cost_down_flag = False

    # early stopping
    early_stop_counter = 0
    early_stop_reg_best = reg_best
    early_stop_patience = 2 * NC_PATIENCE

    n_images = len(images)
    mini_batches_per_step = max(1, n_images // NC_BATCH_SIZE)

    for step in range(steps):
        # ── process all data in mini-batches (one epoch) ────────────────
        indices = np.arange(n_images)
        np.random.shuffle(indices)

        acc_list, reg_list = [], []
        for mb in range(mini_batches_per_step):
            start = mb * NC_BATCH_SIZE
            end = min(start + NC_BATCH_SIZE, n_images)
            x_batch = tf.constant(images[indices[start:end]], dtype=tf.float32)
            y_target_oh = tf.one_hot(
                [target_class] * (end - start), num_classes
            )

            _, loss_reg, _, acc = _train_step(
                model, x_batch, y_target_oh,
                mask_tanh, pattern_tanh, cost_var, optimizer,
                img_color, color_max,
            )
            acc_list.append(float(acc))
            reg_list.append(float(loss_reg))

        avg_acc = np.mean(acc_list)
        avg_reg = np.mean(reg_list)

        # track best mask norm when attack succeeds
        if avg_acc >= NC_ATTACK_SUCC_THRESHOLD and avg_reg < reg_best:
            reg_best = avg_reg

        # ── early stopping ──────────────────────────────────────────────
        if reg_best < float("inf"):
            if reg_best >= 0.99 * early_stop_reg_best:
                early_stop_counter += 1
            else:
                early_stop_counter = 0
        early_stop_reg_best = min(reg_best, early_stop_reg_best)

        if cost_down_flag and cost_up_flag and early_stop_counter >= early_stop_patience:
            if verbose:
                logger.info("    early stop at step %d", step)
            break

        # ── dynamic cost adjustment ─────────────────────────────────────
        if cost == 0 and avg_acc >= NC_ATTACK_SUCC_THRESHOLD:
            cost_set_counter += 1
            if cost_set_counter >= NC_PATIENCE:
                cost = NC_INIT_COST
                cost_var.assign(cost)
                cost_up_counter = 0
                cost_down_counter = 0
                cost_up_flag = False
                cost_down_flag = False
        else:
            cost_set_counter = 0

        if avg_acc >= NC_ATTACK_SUCC_THRESHOLD:
            cost_up_counter += 1
            cost_down_counter = 0
        else:
            cost_up_counter = 0
            cost_down_counter += 1

        if cost_up_counter >= NC_PATIENCE:
            cost_up_counter = 0
            cost *= NC_COST_MULTIPLIER
            cost_var.assign(cost)
            cost_up_flag = True
        elif cost_down_counter >= NC_PATIENCE:
            cost_down_counter = 0
            cost /= NC_COST_MULTIPLIER ** 1.5
            cost_var.assign(cost)
            cost_down_flag = True

        if verbose and step % max(1, steps // 10) == 0:
            logger.info(
                "    step %4d  acc=%.3f  reg=%.2f  best=%.2f  cost=%.2e",
                step, avg_acc, avg_reg, reg_best, cost,
            )

    # return best norm, or current norm if attack never reached threshold
    if reg_best < float("inf"):
        return reg_best

    mask = tf.tanh(mask_tanh) / (2.0 - NC_EPSILON) + 0.5
    return float(tf.reduce_sum(tf.abs(mask)) / img_color)


# ── MAD outlier detection ─────────────────────────────────────────────────────


def _compute_mad_anomaly(l1_norms: list[float]) -> float:
    """Compute the MAD anomaly index for the minimum norm.

    Returns:
        anomaly_index — higher values indicate stronger outlier.
    """
    norms = np.array(l1_norms)
    median = np.median(norms)
    mad = 1.4826 * np.median(np.abs(norms - median))

    if mad < 1e-6:
        return 0.0

    min_idx = int(np.argmin(norms))
    anomaly_index = float(np.abs(norms[min_idx] - median) / mad)

    logger.info(
        "MAD analysis: median=%.2f  MAD=%.4f  anomaly_index=%.2f  suspect=class %d",
        median, mad, anomaly_index, min_idx,
    )
    return anomaly_index


def _mad_outlier_detection(l1_norms: list[float]) -> tuple[float, int]:
    """Compute anomaly index via Median Absolute Deviation.

    Args:
        l1_norms: L1 norm of the reversed trigger mask for each class.

    Returns:
        (anomaly_index, suspected_class) — anomaly_index > 2 signals a backdoor.
    """
    norms = np.array(l1_norms)
    anomaly_index = _compute_mad_anomaly(l1_norms)
    min_idx = int(np.argmin(norms))
    return anomaly_index, min_idx
