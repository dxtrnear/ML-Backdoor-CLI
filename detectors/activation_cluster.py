"""Activation Clustering backdoor detection.

Extracts feature activations from the penultimate layer, then clusters
samples per class using K-means (k=2).  In a backdoored class the
poisoned samples form a small, distinct cluster separable from clean ones.

Reference: Chen et al., "Detecting Backdoor Attacks on Deep Neural
Networks by Activation Clustering", AAAI SafeAI Workshop 2019.
"""

import logging

import numpy as np
import tensorflow as tf
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from utils.model_loader import load_model

logger = logging.getLogger(__name__)

# Minority cluster ratio below this threshold is flagged as suspicious
_SUSPECT_RATIO_THRESHOLD = 0.35
# Minimum samples in a class to attempt clustering
_MIN_SAMPLES = 4
# PCA components for dimensionality reduction (None = auto)
_PCA_COMPONENTS = 10


def detect(
    model_path: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    verbose: bool = False,
) -> dict:
    """Detect suspect (potentially poisoned) samples via activation clustering.

    Args:
        model_path: Path to the .h5 model file.
        X_train: Training images.
        y_train: Training labels (integer or one-hot).
        verbose: Log per-class clustering details.

    Returns:
        Dict with suspect_indices, suspect_ratio, cluster_stats.
    """
    model = load_model(model_path)
    num_classes = model.output_shape[-1]

    # Build feature extractor from all layers except the final classification head
    feature_model = tf.keras.Sequential(model.layers[:-1])
    feature_model.build(model.input_shape)
    logger.info(
        "Feature extractor: up to layer '%s', output shape %s",
        model.layers[-2].name,
        feature_model.output_shape,
    )

    # Extract features
    features = feature_model.predict(X_train, batch_size=128, verbose=0)
    if features.ndim > 2:
        features = features.reshape(features.shape[0], -1)

    # Normalize labels to integers
    labels = np.argmax(y_train, axis=1) if y_train.ndim > 1 else y_train.astype(int)

    suspect_indices: list[int] = []
    cluster_stats: dict[str, dict] = {}

    for cls in range(num_classes):
        cls_mask = labels == cls
        cls_indices = np.where(cls_mask)[0]

        if len(cls_indices) < _MIN_SAMPLES:
            logger.info("Class %d: only %d samples, skipping", cls, len(cls_indices))
            continue

        cls_features = features[cls_mask]

        # Optional PCA to stabilize clustering on high-dimensional features
        if cls_features.shape[1] > _PCA_COMPONENTS:
            n_components = min(_PCA_COMPONENTS, len(cls_indices) - 1)
            cls_features = PCA(n_components=n_components).fit_transform(cls_features)

        cluster_labels = KMeans(
            n_clusters=2, random_state=42, n_init=10
        ).fit_predict(cls_features)

        count_0 = int(np.sum(cluster_labels == 0))
        count_1 = int(np.sum(cluster_labels == 1))

        # identify minority cluster
        if count_0 <= count_1:
            minority_label, minority_count = 0, count_0
        else:
            minority_label, minority_count = 1, count_1

        minority_ratio = minority_count / len(cls_indices)

        if verbose:
            logger.info(
                "Class %d: %d samples, clusters [%d, %d], minority_ratio=%.3f",
                cls, len(cls_indices), count_0, count_1, minority_ratio,
            )

        # flag minority cluster as suspicious if ratio is low enough
        if minority_ratio < _SUSPECT_RATIO_THRESHOLD and minority_count > 0:
            minority_mask = cluster_labels == minority_label
            suspect_in_class = cls_indices[minority_mask]
            suspect_indices.extend(suspect_in_class.tolist())

            cluster_stats[str(cls)] = {
                "total": len(cls_indices),
                "suspect_count": minority_count,
                "suspect_ratio": round(minority_ratio, 4),
            }

    total = len(y_train) if len(y_train) > 0 else 1
    suspect_ratio = len(suspect_indices) / total

    logger.info(
        "Activation Clustering: %d/%d samples flagged (%.2f%%)",
        len(suspect_indices), len(y_train), suspect_ratio * 100,
    )

    return {
        "suspect_indices": suspect_indices,
        "suspect_ratio": round(suspect_ratio, 4),
        "cluster_stats": cluster_stats,
    }
