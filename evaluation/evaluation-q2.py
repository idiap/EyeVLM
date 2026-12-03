# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

"""This script evaluates the performance of different models on a given dataset.

Models evaluated:
- Qwen
- Qwen-ft

Accepts separate GT and prediction files for inout and gaze point:
  - Inout GT/pred format:  [{"inout": 1.0}]
  - Gaze GT/pred format:   [{"gaze_point": [x, y]}]

GT files are in sharegpt format (JSON array of conversation objects with metadata).
Prediction files are in JSONL format with a "predict" field.

Dataset:
- GazeFollow
- VAT
- ChildPlay

Metrics:
- Avg.Dis. / Min.Dis. (GazeFollow)
- Ang.Err.
- AP (inout)
"""

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from tqdm import tqdm


CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from config_utils import ConfigError, parse_args_with_optional_yaml  # noqa: F401 (re-exported for callers)
from evaluation_visualization import (
    build_gaze_only_visualization_records,
    build_visualization_records,
    default_visualization_dir,
    resolve_gt_image_path,
    save_visualizations,
)


VALID_CONFIG_KEYS = {
    "inout_gt_json",
    "inout_pred_jsonl",
    "gaze_gt_json",
    "gaze_pred_jsonl",
    "dataset",
    "output",
    "vis_dir",
    "num_vis",
}
DEFAULT_INOUT_THRESHOLD = 0.5


# ---------------------------------------------------------------------------
# Prediction text parsers
# ---------------------------------------------------------------------------


def _load_prediction_json(text: str) -> list | dict:
    """Load prediction JSON, retrying after removing whitespace artifacts.

    Some model outputs insert spaces between every character, e.g.
    ``{" ga ze _ point ": [ 0 . 2 8 9 , 0 . 3 6 ]}``. We first try the raw
    text, then compact all whitespace and retry so downstream parsers can
    recover the intended JSON payload.
    """
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0]

    normalized_text = text.strip()
    try:
        return json.loads(normalized_text)
    except json.JSONDecodeError:
        compact_text = re.sub(r"\s+", "", normalized_text)
        if compact_text == normalized_text:
            raise
        return json.loads(compact_text)


def parse_inout_from_text(text: str) -> Optional[float]:
    """Parse inout score from model output text.

    Expected format (may be wrapped in ```json ... ```):
        [{"inout": 0.9}]

    Returns:
        Clipped inout score in [0, 1], or None on failure.
    """
    try:
        data = _load_prediction_json(text)
        for item in data:
            if "inout" in item:
                return float(min(max(item["inout"], 0.0), 1.0))
    except Exception as e:
        print(f"Error parsing inout text: {e}")
        print(f"Text: {text[:200]}...")
    return None


def parse_gaze_from_text(text: str) -> Optional[list[float]]:
    """Parse gaze point from model output text.

    Expected format (may be wrapped in ```json ... ```):
        [{"gaze_point": [x, y]}]

    Returns:
        [x, y] list, or None on failure.
    """
    try:
        data = _load_prediction_json(text)
        for item in data:
            if "gaze_point" in item:
                x, y = item["gaze_point"]
                return [float(x), float(y)]
    except Exception as e:
        print(f"Error parsing gaze text: {e}")
        print(f"Text: {text[:200]}...")
    return None


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def compute_angular_error(pred_point: np.ndarray, gt_point: np.ndarray, head_center: np.ndarray) -> float:
    """Compute angular error (degrees) between predicted and GT gaze vectors."""
    vec_pred = pred_point - head_center
    vec_gt = gt_point - head_center
    vec_pred_norm = vec_pred / (np.linalg.norm(vec_pred) + 1e-8)
    vec_gt_norm = vec_gt / (np.linalg.norm(vec_gt) + 1e-8)
    cos_angle = np.clip(np.dot(vec_pred_norm, vec_gt_norm), -1.0, 1.0)
    return np.arccos(cos_angle) * (180.0 / np.pi)


def compute_average_precision(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """Compute Average Precision for binary classification."""
    if len(y_true) == 0:
        return 0.0
    try:
        return float(average_precision_score(y_true, y_scores))
    except Exception as e:
        print(f"Error computing AP: {e}")
        return 0.0


def compute_thresholded_f1(
    y_true: np.ndarray, y_scores: np.ndarray, threshold: float = DEFAULT_INOUT_THRESHOLD
) -> float:
    """Binary F1 at a fixed threshold; returns -1 for empty input."""
    if len(y_true) == 0:
        print("[WARNING] F1 is undefined because no valid inout labels are available. Returning -1.0.")
        return -1.0

    # As in the other evaluation scripts, positives are strictly > threshold.
    y_pred = (y_scores > threshold).astype(np.int32)
    try:
        return float(f1_score(y_true, y_pred, zero_division=0))
    except Exception as e:
        print(f"Error computing F1: {e}")
        return -1.0


# ---------------------------------------------------------------------------
# GT loaders
# ---------------------------------------------------------------------------


def _align_lengths(pred_list: list, gt_list: list, label: str) -> tuple[list, list]:
    """Truncate the longer list to match the shorter one, with a warning."""
    CYAN, RESET = "\033[96m", "\033[0m"
    n_pred, n_gt = len(pred_list), len(gt_list)
    if n_pred < n_gt:
        print(f"{CYAN}[WARNING] {label}: predictions ({n_pred}) < GT ({n_gt}). Truncating GT.{RESET}")
        gt_list = gt_list[:n_pred]
    elif n_pred > n_gt:
        print(f"{CYAN}[WARNING] {label}: predictions ({n_pred}) > GT ({n_gt}). Truncating predictions.{RESET}")
        pred_list = pred_list[:n_gt]
    return pred_list, gt_list


def load_inout_gt(gt_json_path: str) -> tuple[list[np.ndarray], list[float]]:
    """Load inout GT from a sharegpt-format JSON file.

    Returns:
        (head_bboxes, gt_inouts)  – both lists have the same length.
    """
    with open(gt_json_path) as f:
        data = json.load(f)

    head_bboxes: list[np.ndarray] = []
    gt_inouts: list[float] = []

    for item in data:
        metadata = item.get("metadata", {})
        head_bboxes.append(np.array(metadata.get("head_bbox", [0, 0, 0, 0])))
        gt_inouts.append(float(metadata.get("inout", -1)))

    return head_bboxes, gt_inouts


def load_gaze_gt(gt_json_path: str) -> tuple[list[str], list[np.ndarray], list[np.ndarray], list[float]]:
    """Load gaze-point GT from a sharegpt-format JSON file.

    Gaze points in the file are in Qwen [0, 1000] coordinate space and are
    scaled to [0, 1] here.  If ``multi_gaze_points`` is present in metadata
    (GazeFollow), those are used directly (already in [0, 1]).

    Returns:
        (image_paths, head_bboxes, gt_gaze_points, gt_inouts)
        - gt_gaze_points[i]: np.ndarray of shape [N, 2] (N ≥ 1)
    """
    with open(gt_json_path) as f:
        data = json.load(f)

    image_paths: list[str] = []
    head_bboxes: list[np.ndarray] = []
    gt_gaze_points: list[np.ndarray] = []
    gt_inouts: list[float] = []

    for item in data:
        metadata = item.get("metadata", {})
        image_paths.append(
            resolve_gt_image_path(item.get("images", [""])[0] if item.get("images") else "", gt_json_path)
        )
        head_bboxes.append(np.array(metadata.get("head_bbox", [0, 0, 0, 0])))
        gt_inouts.append(float(metadata.get("inout", 1)))

        if "multi_gaze_points" in metadata and metadata["multi_gaze_points"]:
            gt_gaze_points.append(np.array(metadata["multi_gaze_points"], dtype=float))
        else:
            # Parse from conversation response; coords are in [0, 1000] → scale to [0, 1]
            gpt_value = item["conversations"][1]["value"]
            try:
                gpt_data = json.loads(gpt_value)
                raw = gpt_data[0].get("gaze_point", [0, 0]) if gpt_data else [0, 0]
                gaze_point = [raw[0] / 1000.0, raw[1] / 1000.0]
            except Exception:
                gaze_point = [0.0, 0.0]
            gt_gaze_points.append(np.array([gaze_point], dtype=float))

    return image_paths, head_bboxes, gt_gaze_points, gt_inouts


# ---------------------------------------------------------------------------
# Prediction loaders
# ---------------------------------------------------------------------------


def load_inout_predictions(pred_jsonl_path: str) -> list[float]:
    r"""Parse inout predictions from a JSONL file.

    Each line: {"predict": "[{\"inout\": 0.9}]", ...}

    Returns:
        List of predicted inout scores (defaults to 0.5 on parse failure).
    """
    pred_inouts: list[float] = []
    with open(pred_jsonl_path) as f:
        for line in tqdm(f, desc="Parsing inout predictions"):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                val = parse_inout_from_text(item.get("predict", ""))
                pred_inouts.append(val if val is not None else 0.5)
            except Exception as e:
                print(f"Error parsing line: {e}")
                pred_inouts.append(0.5)
    return pred_inouts


def infer_prediction_coordinate_scale_for_point(
    raw_gaze_point: Optional[np.ndarray], pred_json_path: str
) -> tuple[float, str]:
    """Infer one prediction's coordinate scale."""
    if raw_gaze_point is None:
        return 1.0, "missing gaze point; defaulting to normalized coordinates"

    point_array = np.asarray(raw_gaze_point, dtype=np.float32).reshape(-1)
    if point_array.size < 2 or not np.isfinite(point_array[:2]).all():
        return 1.0, "invalid gaze point; defaulting to normalized coordinates"

    max_abs_coord = float(np.max(np.abs(point_array[:2])))
    if max_abs_coord > 10.0:
        return 1000.0, f"detected Qwen-style coordinates from prediction values (max={max_abs_coord:.1f})"

    if max_abs_coord <= 2.0:
        return 1.0, f"predictions already look normalized (max={max_abs_coord:.3f})"

    if "qwen" in pred_json_path.lower():
        return 1000.0, f"ambiguous coordinate range; falling back to Qwen hint from path: {pred_json_path}"

    return 1.0, f"ambiguous coordinate range; defaulting to normalized coordinates (max={max_abs_coord:.3f})"


def load_gaze_predictions(pred_jsonl_path: str) -> tuple[list[np.ndarray], list[float]]:
    r"""Parse gaze-point predictions from a JSONL file.

    Each line: {"predict": "[{\"gaze_point\": [x, y]}]", ...}

    Coordinates are normalized into [0, 1]. Scale inference is performed per
    sample so that a few stray Qwen-style predictions do not force the whole
    file to be divided by 1000.

    Returns:
        Tuple of (predicted gaze points, per-sample coordinate scales).
        Invalid or missing gaze predictions default to [0.5, 0.5].
    """
    raw_gaze_points: list[Optional[np.ndarray]] = []
    with open(pred_jsonl_path) as f:
        for line in tqdm(f, desc="Parsing gaze predictions"):
            line = line.strip()

            if not line:
                continue
            try:
                item = json.loads(line)
                pt = parse_gaze_from_text(item.get("predict", ""))
                if pt is not None:
                    raw_gaze_points.append(np.array(pt, dtype=np.float32))
                else:
                    raw_gaze_points.append(None)
            except Exception as e:
                print(f"Error parsing line: {e}")
                raw_gaze_points.append(None)

    pred_gaze_points: list[np.ndarray] = []
    coord_scales: list[float] = []
    for raw_gaze_point in raw_gaze_points:
        if raw_gaze_point is None:
            pred_gaze_points.append(np.array([0.5, 0.5], dtype=np.float32))
            coord_scales.append(1.0)
            continue

        coord_scale, _ = infer_prediction_coordinate_scale_for_point(raw_gaze_point, pred_jsonl_path)
        gaze_point = np.clip(raw_gaze_point / coord_scale, 0.0, 1.0)
        pred_gaze_points.append(gaze_point.astype(np.float32))
        coord_scales.append(coord_scale)

    scale_counts = Counter(coord_scales)
    scale_summary = ", ".join(f"{int(scale)}:{count}" for scale, count in sorted(scale_counts.items()))
    print(f"Gaze prediction scales per sample: {{{scale_summary}}}")

    return pred_gaze_points, coord_scales


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------


def compute_inout_metrics(gt_inouts: list[float], pred_inouts: list[float]) -> dict[str, float]:
    """With inside as positive, return P/R/F1 at a fixed threshold, AP and confusion counts."""
    # Keep only valid binary labels; drop invalid ones such as -1.
    valid_pairs = [(int(gt), float(pred)) for gt, pred in zip(gt_inouts, pred_inouts) if int(gt) in (0, 1)]
    if valid_pairs:
        y_true = np.array([gt for gt, _ in valid_pairs], dtype=np.int32)
        y_scores = np.array([pred for _, pred in valid_pairs], dtype=np.float32)
    else:
        y_true = np.array([], dtype=np.int32)
        y_scores = np.array([], dtype=np.float32)

    ap = compute_average_precision(y_true, y_scores)
    f1 = compute_thresholded_f1(y_true, y_scores, DEFAULT_INOUT_THRESHOLD)
    # Same strict >0.5 rule as the existing F1; 0.5 (incl. the parse-failure fallback) counts as outside.
    y_pred = (y_scores > DEFAULT_INOUT_THRESHOLD).astype(np.int32)
    precision = float(precision_score(y_true, y_pred, zero_division=0)) if len(y_true) else -1.0
    recall = float(recall_score(y_true, y_pred, zero_division=0)) if len(y_true) else -1.0
    return {
        "ap": ap,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "threshold": float(DEFAULT_INOUT_THRESHOLD),
        "num_samples": len(y_true),
        "num_inside": int(np.sum(y_true == 1)),
        "num_outside": int(np.sum(y_true == 0)),
        "tp": int(np.sum((y_true == 1) & (y_pred == 1))),
        "fp": int(np.sum((y_true == 0) & (y_pred == 1))),
        "tn": int(np.sum((y_true == 0) & (y_pred == 0))),
        "fn": int(np.sum((y_true == 1) & (y_pred == 0))),
    }


def compute_gazefollow_metrics(
    pred_points: list[np.ndarray], gt_points_list: list[np.ndarray], head_centers: list[np.ndarray]
) -> dict[str, float]:
    """Compute GazeFollow metrics: dist_to_avg, avg_dist, min_dist, ang_err."""
    sum_dist_to_avg = sum_avg_dist = sum_min_dist = sum_ang_err = 0.0
    num_samples = 0

    for pred, gt_points, hc in zip(pred_points, gt_points_list, head_centers):
        valid_gt = gt_points[~((gt_points[:, 0] == -1) & (gt_points[:, 1] == -1))]
        if len(valid_gt) == 0:
            continue

        gt_avg = valid_gt.mean(axis=0)
        dists = np.linalg.norm(valid_gt - pred, axis=1)

        sum_dist_to_avg += np.linalg.norm(gt_avg - pred)
        sum_avg_dist += dists.mean()
        sum_min_dist += dists.min()
        sum_ang_err += compute_angular_error(pred, gt_avg, hc)
        num_samples += 1

    if num_samples == 0:
        return {"dist_to_avg": -1.0, "avg_dist": -1.0, "min_dist": -1.0, "ang_err": -1.0}

    return {
        "dist_to_avg": sum_dist_to_avg / num_samples,
        "avg_dist": sum_avg_dist / num_samples,
        "min_dist": sum_min_dist / num_samples,
        "ang_err": sum_ang_err / num_samples,
    }


def compute_vat_childplay_gaze_metrics(
    pred_points: list[np.ndarray], gt_points: list[np.ndarray], gt_inouts: list[float], head_centers: list[np.ndarray]
) -> dict[str, float]:
    """Compute VAT/ChildPlay gaze metrics (dist, ang_err) for inside-only samples."""
    sum_dist = sum_ang_err = 0.0
    num_inside = 0

    for pred, gt, gt_inout, hc in zip(pred_points, gt_points, gt_inouts, head_centers):
        if gt_inout != 1:
            continue
        sum_dist += np.linalg.norm(gt - pred)
        sum_ang_err += compute_angular_error(pred, gt, hc)
        num_inside += 1

    if num_inside == 0:
        return {"dist": -1.0, "ang_err": -1.0}

    return {"dist": sum_dist / num_inside, "ang_err": sum_ang_err / num_inside}


# ---------------------------------------------------------------------------
# Top-level evaluate functions
# ---------------------------------------------------------------------------


def evaluate_inout(inout_gt_json: str, inout_pred_jsonl: str) -> dict[str, float]:
    """Evaluate inout AP.

    Args:
        inout_gt_json: Path to inout GT sharegpt JSON file.
        inout_pred_jsonl: Path to inout prediction JSONL file.

    Returns:
        {"ap": float}
    """
    print(f"Loading inout GT from {inout_gt_json}...")
    _, gt_inouts = load_inout_gt(inout_gt_json)

    print(f"Loading inout predictions from {inout_pred_jsonl}...")
    pred_inouts = load_inout_predictions(inout_pred_jsonl)

    pred_inouts, gt_inouts = _align_lengths(pred_inouts, gt_inouts, "inout")
    print(f"Evaluating inout AP on {len(gt_inouts)} samples...")
    return compute_inout_metrics(gt_inouts, pred_inouts)


def evaluate_gaze(gaze_gt_json: str, gaze_pred_jsonl: str, dataset: str = "gazefollow") -> dict[str, float]:
    """Evaluate gaze-point metrics (dist, ang_err, and min_dist for GazeFollow).

    Prediction coordinates are normalized to [0, 1] by auto-detecting whether
    the raw predictions already use normalized coordinates or Qwen [0, 1000].

    Args:
        gaze_gt_json: Path to gaze-point GT sharegpt JSON file.
        gaze_pred_jsonl: Path to gaze-point prediction JSONL file.
        dataset: One of 'gazefollow', 'vat', 'childplay'.

    Returns:
        Dictionary of metric names → values.
    """
    print(f"Loading gaze GT from {gaze_gt_json}...")
    _, head_bboxes, gt_gaze_points, gt_inouts = load_gaze_gt(gaze_gt_json)

    print(f"Loading gaze predictions from {gaze_pred_jsonl}...")
    pred_gaze_points, _ = load_gaze_predictions(gaze_pred_jsonl)

    pred_gaze_points, gt_gaze_points = _align_lengths(pred_gaze_points, gt_gaze_points, "gaze")
    # align auxiliary lists too
    gt_inouts = gt_inouts[: len(gt_gaze_points)]
    head_bboxes = head_bboxes[: len(gt_gaze_points)]

    head_centers = [np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]) for b in head_bboxes]

    print(f"Evaluating gaze metrics on {len(pred_gaze_points)} samples...")

    if dataset.lower() == "gazefollow":
        return compute_gazefollow_metrics(pred_gaze_points, gt_gaze_points, head_centers)
    else:
        gt_gaze_single = [gt[0] if len(gt) > 0 else np.array([0.0, 0.0]) for gt in gt_gaze_points]
        return compute_vat_childplay_gaze_metrics(pred_gaze_points, gt_gaze_single, gt_inouts, head_centers)


def save_evaluation_visualizations(
    gaze_gt_json: str,
    gaze_pred_jsonl: str,
    inout_pred_jsonl: str,
    output_path: str | None,
    vis_dir: str | None,
    num_vis: int,
) -> None:
    """Render evenly-spaced annotated samples for FT evaluation."""
    print(f"Preparing visualization data from {gaze_gt_json}...")
    image_paths, head_bboxes, gt_gaze_points, gt_inouts = load_gaze_gt(gaze_gt_json)

    print(f"Loading visualization gaze predictions from {gaze_pred_jsonl}...")
    pred_gaze_points, _ = load_gaze_predictions(gaze_pred_jsonl)

    print(f"Loading visualization inout predictions from {inout_pred_jsonl}...")
    pred_inouts = load_inout_predictions(inout_pred_jsonl)

    total = min(
        len(image_paths),
        len(head_bboxes),
        len(gt_gaze_points),
        len(gt_inouts),
        len(pred_gaze_points),
        len(pred_inouts),
    )
    if total == 0:
        print("[WARNING] No aligned samples are available for visualization.")
        return

    vis_records = build_visualization_records(
        image_paths[:total],
        head_bboxes[:total],
        gt_gaze_points[:total],
        pred_gaze_points[:total],
        gt_inouts[:total],
        pred_inouts[:total],
    )
    resolved_vis_dir = vis_dir or default_visualization_dir(output_path, gaze_pred_jsonl)
    saved_count = save_visualizations(vis_records, resolved_vis_dir, num_vis)
    print(f"Saved {saved_count} visualization images to {resolved_vis_dir}")


def save_gaze_only_visualizations(
    gaze_gt_json: str,
    gaze_pred_jsonl: str,
    output_path: str | None,
    vis_dir: str | None,
    num_vis: int,
) -> None:
    """Render evenly-spaced annotated samples for gaze-only evaluation."""
    print(f"Preparing gaze-only visualization data from {gaze_gt_json}...")
    image_paths, head_bboxes, gt_gaze_points, _ = load_gaze_gt(gaze_gt_json)

    print(f"Loading gaze-only visualization predictions from {gaze_pred_jsonl}...")
    pred_gaze_points, _ = load_gaze_predictions(gaze_pred_jsonl)

    total = min(
        len(image_paths),
        len(head_bboxes),
        len(gt_gaze_points),
        len(pred_gaze_points),
    )
    if total == 0:
        print("[WARNING] No aligned gaze-only samples are available for visualization.")
        return

    vis_records = build_gaze_only_visualization_records(
        image_paths[:total],
        head_bboxes[:total],
        gt_gaze_points[:total],
        pred_gaze_points[:total],
    )
    resolved_vis_dir = vis_dir or default_visualization_dir(output_path, gaze_pred_jsonl)
    saved_count = save_visualizations(
        vis_records,
        resolved_vis_dir,
        num_vis,
        show_inout_labels=False,
    )
    print(f"Saved {saved_count} gaze-only visualization images to {resolved_vis_dir}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI args or a single YAML config path."""
    parser = argparse.ArgumentParser(
        description="Evaluate gaze prediction models with separate inout and gaze-point files."
    )
    # Inout evaluation
    parser.add_argument(
        "--inout_gt_json", type=str, default=None, help="GT sharegpt JSON file for inout (e.g. *_inout_sharegpt.json)"
    )
    parser.add_argument(
        "--inout_pred_jsonl",
        type=str,
        default=None,
        help="Prediction JSONL file for inout (each line has a 'predict' field)",
    )
    # Gaze evaluation
    parser.add_argument(
        "--gaze_gt_json",
        type=str,
        default=None,
        help="GT sharegpt JSON file for gaze point (e.g. *_gaze_sharegpt.json)",
    )
    parser.add_argument(
        "--gaze_pred_jsonl",
        type=str,
        default=None,
        help="Prediction JSONL file for gaze point (each line has a 'predict' field)",
    )
    # Common
    parser.add_argument(
        "--dataset",
        type=str,
        default="gazefollow",
        choices=["gazefollow", "vat", "childplay"],
        help="Dataset name (used to select metric computation)",
    )
    parser.add_argument("--output", type=str, default=None, help="Path to save evaluation results as JSON")
    parser.add_argument("--vis_dir", type=str, default=None, help="Directory to save annotated evaluation images")
    parser.add_argument("--num_vis", type=int, default=100, help="Number of evenly distributed samples to visualize")

    args = parse_args_with_optional_yaml(parser, VALID_CONFIG_KEYS, argv)

    has_inout = args.inout_gt_json and args.inout_pred_jsonl
    has_gaze = args.gaze_gt_json and args.gaze_pred_jsonl
    if not has_inout and not has_gaze:
        parser.error(
            "Provide at least one pair: (--inout_gt_json + --inout_pred_jsonl) "
            "or (--gaze_gt_json + --gaze_pred_jsonl)."
        )

    return args


def main():
    """Print the final config, run the selected tasks and save the metrics."""
    args = parse_args()
    print("Final evaluation config:\n" + json.dumps(vars(args), ensure_ascii=False, indent=2))
    has_inout = args.inout_gt_json and args.inout_pred_jsonl
    has_gaze = args.gaze_gt_json and args.gaze_pred_jsonl

    all_metrics: dict[str, float] = {}

    if has_inout:
        inout_metrics = evaluate_inout(args.inout_gt_json, args.inout_pred_jsonl)
        all_metrics.update(inout_metrics)

    if has_gaze:
        gaze_metrics = evaluate_gaze(args.gaze_gt_json, args.gaze_pred_jsonl, args.dataset)
        all_metrics.update(gaze_metrics)

    if has_inout and has_gaze:
        save_evaluation_visualizations(
            args.gaze_gt_json,
            args.gaze_pred_jsonl,
            args.inout_pred_jsonl,
            args.output,
            args.vis_dir,
            args.num_vis,
        )
    elif has_gaze and args.vis_dir:
        save_gaze_only_visualizations(
            args.gaze_gt_json,
            args.gaze_pred_jsonl,
            args.output,
            args.vis_dir,
            args.num_vis,
        )
    elif has_gaze:
        print(
            "[WARNING] Skipping visualization because inout predictions were not provided and --vis_dir was not set."
        )

    # Print results
    print("\n" + "=" * 50)
    print("Evaluation Results")
    print("=" * 50)
    for metric_name, value in all_metrics.items():
        print(f"  {metric_name}: {value:.4f}")
    print("=" * 50)

    # Save results
    if args.output:
        out_dir = os.path.dirname(args.output)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(all_metrics, f, indent=4)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
