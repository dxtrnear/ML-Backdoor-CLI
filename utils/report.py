"""Report formatting for console and JSON output."""

import json
import os

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def _class_name(class_idx: int, num_classes: int) -> str:
    if num_classes == 10 and class_idx < 10:
        return f"class {class_idx} ({CIFAR10_CLASSES[class_idx]})"
    return f"class {class_idx}"


def _box(lines: list[str], width: int = 55) -> str:
    """Wrap lines in a Unicode box."""
    top = "\u2554" + "\u2550" * width + "\u2557"
    mid = "\u2560" + "\u2550" * width + "\u2563"
    bot = "\u255a" + "\u2550" * width + "\u255d"

    rows = []
    rows.append(top)
    for i, line in enumerate(lines):
        rows.append("\u2551 " + line.ljust(width - 2) + " \u2551")
        # separator after the header block (first 2 lines)
        if i == 1:
            rows.append(mid)
    rows.append(bot)
    return "\n".join(rows)


def format_neural_cleanse(result: dict, model_path: str) -> str:
    """Pretty-print Neural Cleanse results to console."""
    num_classes = len(result["trigger_norms"])
    norms = result["trigger_norms"]
    median_norm = float(__import__("numpy").median(norms))
    suspect_norm = norms[result["suspected_class"]]

    status = "BACKDOOR SUSPECTED" if result["is_backdoored"] else "CLEAN"
    icon = "\u26a0\ufe0f " if result["is_backdoored"] else "\u2705"

    lines = [
        "BACKDOOR SCANNER v1.0".center(53),
        f"Model: {os.path.basename(model_path)}",
        f"Mode: Neural Cleanse",
        f"Anomaly Index: {result['anomaly_index']:.2f}",
        f"Status: {icon} {status}",
        f"Suspected Target: {_class_name(result['suspected_class'], num_classes)}",
        f"Trigger Norm: {suspect_norm:.1f} (median: {median_norm:.1f})",
    ]
    return _box(lines)


def format_activation_cluster(result: dict, model_path: str) -> str:
    """Pretty-print Activation Clustering results to console."""
    n_suspects = len(result["suspect_indices"])
    ratio_pct = result["suspect_ratio"] * 100

    has_suspects = n_suspects > 0
    status = "SUSPECTS FOUND" if has_suspects else "CLEAN"
    icon = "\u26a0\ufe0f " if has_suspects else "\u2705"

    lines = [
        "BACKDOOR SCANNER v1.0".center(53),
        f"Model: {os.path.basename(model_path)}",
        f"Mode: Activation Clustering",
        f"Suspect Samples: {n_suspects} ({ratio_pct:.1f}%)",
        f"Status: {icon} {status}",
    ]

    for cls_str, stats in result["cluster_stats"].items():
        lines.append(
            f"  Class {cls_str}: {stats['suspect_count']}/{stats['total']} "
            f"suspect ({stats['suspect_ratio']*100:.1f}%)"
        )

    return _box(lines)


def to_json(result: dict) -> str:
    """Serialize result dict to indented JSON string."""
    return json.dumps(result, indent=2)
