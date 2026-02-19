"""Centralized configuration constants for Backdoor Scanner."""

# ── Detection thresholds ─────────────────────────────────────────────────────
NORM_THRESHOLD = 1.0
ANOMALY_INDEX_THRESHOLD = 2.0

# ── Neural Cleanse hyperparameters ───────────────────────────────────────────
NC_LEARNING_RATE = 0.1
NC_INIT_COST = 1e-3
NC_EPOCHS_DEFAULT = 300
NC_EPOCHS_QUICK = 50
NC_BATCH_SIZE = 32
NC_ATTACK_SUCC_THRESHOLD = 0.99
NC_PATIENCE = 5
NC_COST_MULTIPLIER = 2.0
NC_EPSILON = 1e-7

# ── Activation Clustering ────────────────────────────────────────────────────
AC_SUSPECT_RATIO_THRESHOLD = 0.35
AC_PCA_COMPONENTS = 10
