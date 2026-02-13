import logging

import tensorflow as tf

logger = logging.getLogger(__name__)


def load_model(model_path: str) -> tf.keras.Model:
    """Load a Keras .h5 model from disk.

    Args:
        model_path: Path to the .h5 model file.

    Returns:
        The loaded Keras model.
    """
    logger.info("Loading model from %s", model_path)
    model = tf.keras.models.load_model(model_path, compile=False)
    logger.info(
        "  Input: %s  Output: %s  Params: %d",
        model.input_shape,
        model.output_shape,
        model.count_params(),
    )
    return model


def get_model_info(model: tf.keras.Model) -> dict:
    """Extract metadata from a loaded model.

    Args:
        model: A loaded Keras model.

    Returns:
        Dict with input_shape, num_classes, num_layers, total_params.
    """
    return {
        "input_shape": model.input_shape[1:],
        "num_classes": model.output_shape[-1],
        "num_layers": len(model.layers),
        "total_params": model.count_params(),
    }
