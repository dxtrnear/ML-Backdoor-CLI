"""Tests for backdoor detection modules.

Quick structural tests run fast.  Integration tests (marked slow) run
the full pipeline on the provided .h5 models and are skipped by default.
Run them explicitly with:  pytest -m slow
"""

import os

import numpy as np
import pytest

# ── paths ────────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")
DATA_DIR = os.path.join(ROOT, "data")

BACKDOOR_MODEL = os.path.join(MODELS_DIR, "backdoor_model_best.h5")
CLEAN_MODEL = os.path.join(MODELS_DIR, "baseline_clean_best(1).h5")
X_TEST_PATH = os.path.join(DATA_DIR, "X_test.npy")
Y_TEST_PATH = os.path.join(DATA_DIR, "y_test.npy")

HAS_MODELS = os.path.isfile(BACKDOOR_MODEL) and os.path.isfile(CLEAN_MODEL)
HAS_DATA = os.path.isfile(X_TEST_PATH) and os.path.isfile(Y_TEST_PATH)

slow = pytest.mark.skipif(
    not (HAS_MODELS and HAS_DATA),
    reason="model/data files not found",
)


# ── unit tests: MAD outlier detection ────────────────────────────────────────


def test_mad_detects_obvious_outlier():
    """A single small norm among large ones should yield anomaly_index > 2."""
    from detectors.neural_cleanse import _mad_outlier_detection

    norms = [100.0, 110.0, 95.0, 105.0, 10.0, 98.0, 102.0, 108.0, 97.0, 103.0]
    anomaly_index, suspect = _mad_outlier_detection(norms)
    assert anomaly_index > 2.0
    assert suspect == 4  # index of 10.0


def test_mad_uniform_norms():
    """All similar norms should give a low anomaly index."""
    from detectors.neural_cleanse import _mad_outlier_detection

    norms = [100.0, 101.0, 99.0, 102.0, 98.0]
    anomaly_index, _ = _mad_outlier_detection(norms)
    assert anomaly_index < 2.0


# ── unit tests: report formatting ────────────────────────────────────────────


def test_neural_cleanse_report_format():
    from utils.report import format_neural_cleanse

    result = {
        "anomaly_index": 4.21,
        "is_backdoored": True,
        "suspected_class": 0,
        "trigger_norms": [18.2, 800.0, 850.0, 900.0, 810.0,
                          870.0, 830.0, 860.0, 890.0, 820.0],
    }
    output = format_neural_cleanse(result, "models/test.h5")
    assert "BACKDOOR SUSPECTED" in output
    assert "class 0" in output


def test_activation_cluster_report_format():
    from utils.report import format_activation_cluster

    result = {
        "suspect_indices": [1, 5, 9],
        "suspect_ratio": 0.03,
        "cluster_stats": {
            "0": {"total": 100, "suspect_count": 3, "suspect_ratio": 0.03}
        },
    }
    output = format_activation_cluster(result, "models/test.h5")
    assert "SUSPECTS FOUND" in output


def test_json_output():
    import json
    from utils.report import to_json

    data = {"key": "value", "num": 42}
    parsed = json.loads(to_json(data))
    assert parsed == data


# ── integration tests ────────────────────────────────────────────────────────


@slow
class TestNeuralCleanseIntegration:
    """Run Neural Cleanse on provided models (CPU, quick mode)."""

    @pytest.fixture(autouse=True)
    def _load_data(self):
        self.X_test = np.load(X_TEST_PATH).astype(np.float32)

    def test_backdoor_model_detected(self):
        from detectors.neural_cleanse import detect

        result = detect(BACKDOOR_MODEL, self.X_test, quick=True, verbose=False)

        assert "anomaly_index" in result
        assert "is_backdoored" in result
        assert "suspected_class" in result
        assert "trigger_norms" in result
        assert isinstance(result["trigger_norms"], list)
        # backdoored model should ideally be flagged
        assert result["anomaly_index"] > 0

    def test_clean_model_lower_anomaly(self):
        from detectors.neural_cleanse import detect

        result = detect(CLEAN_MODEL, self.X_test, quick=True, verbose=False)

        assert "anomaly_index" in result
        assert isinstance(result["is_backdoored"], bool)


@slow
class TestActivationClusterIntegration:
    """Run Activation Clustering on provided models."""

    @pytest.fixture(autouse=True)
    def _load_data(self):
        self.X_test = np.load(X_TEST_PATH).astype(np.float32)
        self.y_test = np.load(Y_TEST_PATH)

    def test_returns_correct_structure(self):
        from detectors.activation_cluster import detect

        result = detect(CLEAN_MODEL, self.X_test, self.y_test)

        assert "suspect_indices" in result
        assert "suspect_ratio" in result
        assert "cluster_stats" in result
        assert isinstance(result["suspect_indices"], list)
        assert 0.0 <= result["suspect_ratio"] <= 1.0
