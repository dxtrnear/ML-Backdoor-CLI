"""Neural Cleanse backdoor detection.

Reverse-engineers a minimal trigger for each target class, then uses
MAD (Median Absolute Deviation) to flag classes whose trigger is
anomalously small — a signature of backdoor injection.

Reference: Wang et al., "Neural Cleanse: Identifying and Mitigating
Backdoor Attacks in Neural Networks", IEEE S&P 2019.
"""

import logging

import numpy as np
import tensorflow as tf

from utils.model_loader import load_model

logger = logging.getLogger(__name__)

# ── public API ───────────────────────────────────────────────────────────────


def detect(
    model_path: str,
    test_images: np.ndarray,
    num_classes: int = 10,
    quick: bool = False,
    verbose: bool = False,
) -> dict:
    """Detect whether a model contains a backdoor via trigger reverse-engineering.

    Args:
        model_path: Path to the .h5 model file.
        test_images: Images for optimization (labels not needed).
        num_classes: Number of classes (auto-detected from model if possible).
        quick: Use fewer optimization steps for faster (less accurate) results.
        verbose: Log per-step optimization progress.

    Returns:
        Dict with anomaly_index, is_backdoored, suspected_class, trigger_norms.
    """
    model = load_model(model_path)
    num_classes = model.output_shape[-1]
    input_shape = tuple(model.input_shape[1:])

    # Auto-detect pixel intensity range from test images
    color_max = 255.0 if np.max(test_images) > 1.0 else 1.0

    steps = 50 if quick else 300
    logger.info(
        "Neural Cleanse: %d classes, %d epochs/class, color_max=%.0f",
        num_classes,
        steps,
        color_max,
    )

    trigger_norms: list[float] = []
    for target in range(num_classes):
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

    anomaly_index, suspected_class = _mad_outlier_detection(trigger_norms)

    return {
        "anomaly_index": float(anomaly_index),
        "is_backdoored": anomaly_index > 2.0,
        "suspected_class": int(suspected_class),
        "trigger_norms": [float(n) for n in trigger_norms],
    }


# ── trigger optimization ─────────────────────────────────────────────────────

# Hyperparameters matching the original Neural Cleanse paper
_LR = 0.1
_INIT_COST = 1e-3
_BATCH_SIZE = 32
_ATTACK_SUCC_THRESHOLD = 0.99
_PATIENCE = 5
_COST_MULTIPLIER = 2.0
_EPSILON = 1e-7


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
    epsilon = _EPSILON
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
        np.arctanh((mask_init - 0.5) * (2 - _EPSILON)),
        dtype=tf.float32,
    )
    pattern_tanh = tf.Variable(
        np.arctanh((pattern_init / color_max - 0.5) * (2 - _EPSILON)),
        dtype=tf.float32,
    )

    optimizer = tf.keras.optimizers.Adam(learning_rate=_LR, beta_1=0.5, beta_2=0.9)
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
    early_stop_patience = 2 * _PATIENCE

    n_images = len(images)
    mini_batches_per_step = max(1, n_images // _BATCH_SIZE)

    for step in range(steps):
        # ── process all data in mini-batches (one epoch) ────────────────
        indices = np.arange(n_images)
        np.random.shuffle(indices)

        acc_list, reg_list = [], []
        for mb in range(mini_batches_per_step):
            start = mb * _BATCH_SIZE
            end = min(start + _BATCH_SIZE, n_images)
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
        if avg_acc >= _ATTACK_SUCC_THRESHOLD and avg_reg < reg_best:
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
        if cost == 0 and avg_acc >= _ATTACK_SUCC_THRESHOLD:
            cost_set_counter += 1
            if cost_set_counter >= _PATIENCE:
                cost = _INIT_COST
                cost_var.assign(cost)
                cost_up_counter = 0
                cost_down_counter = 0
                cost_up_flag = False
                cost_down_flag = False
        else:
            cost_set_counter = 0

        if avg_acc >= _ATTACK_SUCC_THRESHOLD:
            cost_up_counter += 1
            cost_down_counter = 0
        else:
            cost_up_counter = 0
            cost_down_counter += 1

        if cost_up_counter >= _PATIENCE:
            cost_up_counter = 0
            cost *= _COST_MULTIPLIER
            cost_var.assign(cost)
            cost_up_flag = True
        elif cost_down_counter >= _PATIENCE:
            cost_down_counter = 0
            cost /= _COST_MULTIPLIER ** 1.5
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

    mask = tf.tanh(mask_tanh) / (2.0 - _EPSILON) + 0.5
    return float(tf.reduce_sum(tf.abs(mask)) / img_color)


# ── MAD outlier detection ─────────────────────────────────────────────────────


def _mad_outlier_detection(l1_norms: list[float]) -> tuple[float, int]:
    """Compute anomaly index via Median Absolute Deviation.

    Args:
        l1_norms: L1 norm of the reversed trigger mask for each class.

    Returns:
        (anomaly_index, suspected_class) — anomaly_index > 2 signals a backdoor.
    """
    norms = np.array(l1_norms)
    median = np.median(norms)
    mad = 1.4826 * np.median(np.abs(norms - median))

    # avoid division by zero
    if mad < 1e-6:
        return 0.0, int(np.argmin(norms))

    min_idx = int(np.argmin(norms))
    anomaly_index = np.abs(norms[min_idx] - median) / mad

    logger.info(
        "MAD analysis: median=%.2f  MAD=%.4f  anomaly_index=%.2f  suspect=class %d",
        median, mad, anomaly_index, min_idx,
    )
    return float(anomaly_index), min_idx
