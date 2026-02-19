"""Report formatting for console and JSON output."""

from __future__ import annotations

import json
import os
import sys

import numpy as np

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

# ── ANSI colors (only when outputting to a real terminal) ────────────────────

_USE_COLOR = sys.stdout.isatty()


def _c(code: str, text: str) -> str:
    """Wrap *text* in ANSI color escape if stdout is a TTY."""
    if not _USE_COLOR:
        return text
    return f"\033[{code}m{text}\033[0m"


def _green(text: str) -> str:
    return _c("32", text)


def _yellow(text: str) -> str:
    return _c("33", text)


def _red(text: str) -> str:
    return _c("31", text)


def _cyan(text: str) -> str:
    return _c("36", text)


def _bold(text: str) -> str:
    return _c("1", text)


# ── helpers ──────────────────────────────────────────────────────────────────

_WIDTH = 57


def _class_name(class_idx: int, num_classes: int) -> str:
    if num_classes == 10 and class_idx < 10:
        return f"class {class_idx} ({CIFAR10_CLASSES[class_idx]})"
    return f"class {class_idx}"


def _box_top() -> str:
    return "\u250c" + "\u2500" * _WIDTH + "\u2510"


def _box_mid() -> str:
    return "\u251c" + "\u2500" * _WIDTH + "\u2524"


def _box_bot() -> str:
    return "\u2514" + "\u2500" * _WIDTH + "\u2518"


def _box_line(text: str) -> str:
    """Pad *text* inside box borders.  Handles ANSI escape width correctly."""
    # Visible length (strip ANSI escapes for padding)
    visible = text
    while "\033[" in visible:
        start = visible.index("\033[")
        end = visible.index("m", start) + 1
        visible = visible[:start] + visible[end:]
    padding = _WIDTH - 2 - len(visible)
    return "\u2502  " + text + " " * max(0, padding) + "  \u2502"


def _bar(value: float, max_value: float, bar_width: int = 10) -> str:
    """Render a tiny horizontal bar chart."""
    if max_value <= 0:
        return "\u2591" * bar_width
    filled = int(round(value / max_value * bar_width))
    filled = max(0, min(bar_width, filled))
    return "\u2588" * filled + "\u2591" * (bar_width - filled)


def _detection_method_label(method: str) -> str:
    labels = {
        "norm_threshold": "Norm Threshold",
        "mad_outlier": "MAD Outlier",
        "clean": "Clean",
    }
    return labels.get(method, method)


# ── Neural Cleanse report ────────────────────────────────────────────────────


def format_neural_cleanse(result: dict, model_path: str) -> str:
    """Pretty-print Neural Cleanse results to console."""
    norms = result["trigger_norms"]
    num_classes = len(norms)
    suspected = result["suspected_class"]
    suspect_norm = norms[suspected]
    anomaly = result["anomaly_index"]
    method = result.get("detection_method", "mad_outlier" if result["is_backdoored"] else "clean")
    max_norm = max(norms) if norms else 1.0

    rows: list[str] = []
    rows.append(_box_top())

    # Header
    rows.append(_box_line(_bold("BACKDOOR SCANNER v1.0")))
    rows.append(_box_mid())
    rows.append(_box_line(f"Model    : {_cyan(os.path.basename(model_path))}"))
    rows.append(_box_line(f"Mode     : Neural Cleanse"))
    rows.append(_box_line(f"Classes  : {num_classes}"))
    rows.append(_box_mid())

    # Analysis results
    rows.append(_box_line(_bold("ANALYSIS RESULTS")))
    rows.append(_box_line(""))
    rows.append(_box_line(
        f"Min Trigger Norm  : {suspect_norm:.2f} "
        f"({_class_name(suspected, num_classes)})"
    ))
    rows.append(_box_line(f"Anomaly Index     : {anomaly:.2f}"))
    rows.append(_box_line(f"Detection Method  : {_detection_method_label(method)}"))
    rows.append(_box_line(""))

    # Status inner box
    if result["is_backdoored"]:
        tag = _yellow("\u26a0  BACKDOOR SUSPECTED")
        detail = f"Target: {_class_name(suspected, num_classes)}"
        inner_w = _WIDTH - 6
        rows.append(_box_line(
            "\u250c" + "\u2500" * inner_w + "\u2510"
        ))
        rows.append(_box_line(
            "\u2502  " + tag + " " * max(0, inner_w - 2 - len("\u26a0  BACKDOOR SUSPECTED")) + "\u2502"
        ))
        rows.append(_box_line(
            "\u2502  " + detail + " " * max(0, inner_w - 2 - len(detail)) + "\u2502"
        ))
        rows.append(_box_line(
            "\u2514" + "\u2500" * inner_w + "\u2518"
        ))
    else:
        tag = _green("\u2705 MODEL CLEAN")
        inner_w = _WIDTH - 6
        rows.append(_box_line(
            "\u250c" + "\u2500" * inner_w + "\u2510"
        ))
        rows.append(_box_line(
            "\u2502  " + tag + " " * max(0, inner_w - 2 - len("\u2705 MODEL CLEAN")) + "\u2502"
        ))
        rows.append(_box_line(
            "\u2514" + "\u2500" * inner_w + "\u2518"
        ))

    rows.append(_box_line(""))

    # Trigger norms bar chart (two columns)
    rows.append(_box_line(_bold("Trigger Norms by Class:")))
    half = (num_classes + 1) // 2
    for i in range(half):
        left_idx = i
        right_idx = i + half

        left_bar = _bar(norms[left_idx], max_norm)
        left_mark = " \u2190 suspect" if left_idx == suspected else ""
        left = f"{left_idx}: {left_bar} {norms[left_idx]:>5.2f}{left_mark}"

        if right_idx < num_classes:
            right_bar = _bar(norms[right_idx], max_norm)
            right_mark = " \u2190 suspect" if right_idx == suspected else ""
            right = f"{right_idx}: {right_bar} {norms[right_idx]:>5.2f}{right_mark}"
        else:
            right = ""

        # Combine left and right columns
        combined = f"{left:<27s}{right}"
        rows.append(_box_line(combined))

    rows.append(_box_bot())
    return "\n".join(rows)


# ── Activation Clustering report ─────────────────────────────────────────────


def format_activation_cluster(result: dict, model_path: str) -> str:
    """Pretty-print Activation Clustering results to console."""
    n_suspects = len(result["suspect_indices"])
    ratio_pct = result["suspect_ratio"] * 100

    rows: list[str] = []
    rows.append(_box_top())

    rows.append(_box_line(_bold("BACKDOOR SCANNER v1.0")))
    rows.append(_box_mid())
    rows.append(_box_line(f"Model : {_cyan(os.path.basename(model_path))}"))
    rows.append(_box_line(f"Mode  : Activation Clustering"))
    rows.append(_box_mid())

    rows.append(_box_line(_bold("ANALYSIS RESULTS")))
    rows.append(_box_line(""))
    rows.append(_box_line(f"Suspect Samples : {n_suspects} ({ratio_pct:.1f}%)"))

    if n_suspects > 0:
        status = _yellow(f"\u26a0  SUSPECTS FOUND ({n_suspects})")
    else:
        status = _green("\u2705 MODEL CLEAN")
    rows.append(_box_line(f"Status : {status}"))
    rows.append(_box_line(""))

    for cls_str, stats in result["cluster_stats"].items():
        pct = stats["suspect_ratio"] * 100
        rows.append(_box_line(
            f"  Class {cls_str}: {stats['suspect_count']}/{stats['total']} "
            f"suspect ({pct:.1f}%)"
        ))

    rows.append(_box_bot())
    return "\n".join(rows)


# ── JSON output ──────────────────────────────────────────────────────────────


def to_json(result: dict) -> str:
    """Serialize result dict to indented JSON string."""
    return json.dumps(result, indent=2)
