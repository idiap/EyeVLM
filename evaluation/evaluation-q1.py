# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

"""This script evaluates the performance of different models on a given dataset.

Models evaluated:
- Qwen
- Qwen-ft
The output of the models keeps the same format as following:
<some text>
### Gaze Point ###
```json
[
  {"gaze_point": [0.61, 0.88]}
]
```

Dataset:
- GazeFollow
- VAT
- ChildPlay

Metrics:
- Avg.Dis.
- Min.Dis. (for GazeFollow)
- Ang.Err.
- AP
"""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.metrics import average_precision_score, f1_score
from tqdm import tqdm


CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from config_utils import ConfigError, parse_args_with_optional_yaml  # noqa: F401 (re-exported for callers)
from evaluation_visualization import (
    build_visualization_records,
    default_visualization_dir,
    resolve_gt_image_path,
    save_visualizations,
)


VALID_CONFIG_KEYS = {
    "gt_json",
    "pred_json",
    "dataset",
    "output",
    "vis_dir",
    "num_vis",
    "exclude_parse_failures",
    "prediction_coord_scale",
}
DEFAULT_INOUT_THRESHOLD = 0.5


def parse_gaze_point_from_text(text: str) -> tuple[list[float], list[list[float]]]:
    """Parse gaze point and inout from model output text.

    Args:
        text: Model output text containing JSON with gaze_point and optionally inout

    Returns:
        Tuple of (inout_list, gaze_points_list)
    """
    try:
        # Clean markdown markers
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0]

        # Parse JSON
        data = json.loads(text)
        inouts = []
        gaze_points = []

        for item in data:
            if "inout" in item:
                inout = item["inout"]
                inout = min(max(inout, 0.0), 1.0)  # clip to [0, 1]
                inouts.append(inout)
            if "gaze_point" in item:
                x, y = item["gaze_point"]
                gaze_points.append([x, y])

        return inouts, gaze_points
    except Exception as e:
        print(f"Error parsing text: {e}")
        print(f"Text: {text[:200]}...")
        return [], []


def _normalize_inout_value(value: object, default: float = -1.0) -> float:
    """Normalize an inout label/score to [-1] U [0, 1]."""
    try:
        if value is None:
            return default
        inout = float(value)
        if inout == -1:
            return -1.0
        return float(np.clip(inout, 0.0, 1.0))
    except (TypeError, ValueError):
        return default


def _to_json_serializable(value: object) -> object:
    """Convert numpy values and containers into JSON-serializable Python objects."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _to_json_serializable(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_to_json_serializable(item) for item in value]
    if isinstance(value, tuple):
        return [_to_json_serializable(item) for item in value]
    return value


def _parse_qwen_gaze_point(value: object, model: str) -> list[float]:
    """Parse gaze point from raw field and scale Qwen coordinates to [0, 1]."""
    if (
        isinstance(value, list)
        and len(value) == 2
        and isinstance(value[0], (int, float))
        and isinstance(value[1], (int, float))
    ):
        x, y = float(value[0]), float(value[1])
    else:
        x, y = 0.0, 0.0

    if model.lower() == "qwen":
        x, y = x / 1000.0, y / 1000.0

    return [x, y]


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


def load_predictions(
    pred_json_path: str, prediction_coord_scale: float | None = None
) -> tuple[list[np.ndarray], list[float], list[float], list[bool]]:
    """Load predictions from JSONL and normalize gaze points into [0, 1].

    Without prediction_coord_scale the scale is inferred per sample; pass it when the model's scale is known.

    Returns:
        Tuple of (pred_gaze_points, pred_inouts, coord_scales, parse_success)
        where parse_success[i] is True iff sample i was parsed successfully.
    """
    # Fix the scale when known, so predictions near the origin are not misjudged by value or file name.
    if prediction_coord_scale is not None and prediction_coord_scale not in (1.0, 1000.0):
        raise ValueError("prediction_coord_scale must be 1, 1000 or None (auto-detect)")
    raw_gaze_points: list[Optional[np.ndarray]] = []
    pred_inouts: list[float] = []
    parse_success: list[bool] = []

    with open(pred_json_path) as f:
        for line in tqdm(f, desc="Parsing predictions"):
            try:
                item = json.loads(line.strip())
                predict_str = item.get("predict", "")
                inouts, gaze_pts = parse_gaze_point_from_text(predict_str)

                if len(gaze_pts) > 0:
                    raw_gaze_points.append(np.array(gaze_pts[0], dtype=np.float32))
                    parse_success.append(True)
                else:
                    raw_gaze_points.append(None)
                    parse_success.append(False)

                if len(inouts) > 0:
                    pred_inouts.append(inouts[0])
                else:
                    pred_inouts.append(0.5)
            except Exception as e:
                print(f"Error parsing line: {e}")
                raw_gaze_points.append(None)
                pred_inouts.append(0.5)
                parse_success.append(False)

    pred_gaze_points: list[np.ndarray] = []
    coord_scales: list[float] = []
    for raw_gaze_point in raw_gaze_points:
        if raw_gaze_point is None:
            pred_gaze_points.append(np.array([0.5, 0.5], dtype=np.float32))
            coord_scales.append(1.0)
            continue

        if prediction_coord_scale is None:
            coord_scale, _ = infer_prediction_coordinate_scale_for_point(raw_gaze_point, pred_json_path)
        else:
            coord_scale = prediction_coord_scale
        gaze_point = np.clip(raw_gaze_point / coord_scale, 0.0, 1.0)
        pred_gaze_points.append(gaze_point.astype(np.float32))
        coord_scales.append(coord_scale)

    scale_counts = Counter(coord_scales)
    scale_summary = ", ".join(f"{int(scale)}:{count}" for scale, count in sorted(scale_counts.items()))
    print(f"Prediction coordinate scales per sample: {{{scale_summary}}}")

    num_failed = parse_success.count(False)
    if num_failed > 0:
        print(f"Parse failures: {num_failed}/{len(parse_success)} samples failed to parse.")

    return pred_gaze_points, pred_inouts, coord_scales, parse_success


def compute_angular_error(pred_point: np.ndarray, gt_point: np.ndarray, head_center: np.ndarray) -> float:
    """Compute angular error between predicted and ground truth gaze points.

    Args:
        pred_point: Predicted gaze point (x, y)
        gt_point: Ground truth gaze point (x, y)
        head_center: Head center point (x, y)

    Returns:
        Angular error in degrees
    """
    vec_pred = pred_point - head_center
    vec_gt = gt_point - head_center

    # Normalize vectors
    vec_pred_norm = vec_pred / (np.linalg.norm(vec_pred) + 1e-8)
    vec_gt_norm = vec_gt / (np.linalg.norm(vec_gt) + 1e-8)

    # Compute angle
    cos_angle = np.clip(np.dot(vec_pred_norm, vec_gt_norm), -1.0, 1.0)
    angle = np.arccos(cos_angle) * (180.0 / np.pi)

    return angle


def compute_gazefollow_metrics(
    pred_points: list[np.ndarray], gt_points_list: list[np.ndarray], head_centers: list[np.ndarray]
) -> dict[str, float]:
    """Compute GazeFollow metrics: dist_to_avg, avg_dist, min_dist, ang_err.

    Args:
        pred_points: List of predicted gaze points
        gt_points_list: List of ground truth gaze point arrays (can have multiple GT points per sample)
        head_centers: List of head center points

    Returns:
        Dictionary of metrics
    """
    sum_dist_to_avg = 0.0
    sum_avg_dist = 0.0
    sum_min_dist = 0.0
    sum_ang_err = 0.0
    num_samples = 0

    for pred, gt_points, hc in zip(pred_points, gt_points_list, head_centers):
        # Filter out invalid GT points (-1, -1)
        valid_gt = gt_points[~((gt_points[:, 0] == -1) & (gt_points[:, 1] == -1))]

        if len(valid_gt) == 0:
            continue

        # Compute average GT point
        gt_avg = valid_gt.mean(axis=0)

        # Distance to average
        dist_to_avg = np.linalg.norm(gt_avg - pred)
        sum_dist_to_avg += dist_to_avg

        # Average distance
        dists = np.linalg.norm(valid_gt - pred, axis=1)
        avg_dist = dists.mean()
        sum_avg_dist += avg_dist

        # Min distance
        min_dist = dists.min()
        sum_min_dist += min_dist

        # Angular error
        ang_err = compute_angular_error(pred, gt_avg, hc)
        sum_ang_err += ang_err

        num_samples += 1

    if num_samples == 0:
        return {"dist_to_avg": -1.0, "avg_dist": -1.0, "min_dist": -1.0, "ang_err": -1.0}

    return {
        "dist_to_avg": sum_dist_to_avg / num_samples,
        "avg_dist": sum_avg_dist / num_samples,
        "min_dist": sum_min_dist / num_samples,
        "ang_err": sum_ang_err / num_samples,
    }


def compute_vat_childplay_metrics(
    pred_points: list[np.ndarray],
    gt_points: list[np.ndarray],
    gt_inouts: list[float],
    pred_inouts: list[float],
    head_centers: list[np.ndarray],
) -> dict[str, float]:
    """Compute VAT/ChildPlay metrics: dist, ang_err, AP.

    Args:
        pred_points: List of predicted gaze points
        gt_points: List of ground truth gaze points
        gt_inouts: List of ground truth inout values
        pred_inouts: List of predicted inout values
        head_centers: List of head center points

    Returns:
        Dictionary of metrics
    """
    sum_dist = 0.0
    sum_ang_err = 0.0
    num_inside = 0

    # For AP calculation
    y_true = []
    y_scores = []

    for i, (pred, gt, gt_inout, hc) in enumerate(zip(pred_points, gt_points, gt_inouts, head_centers)):
        # Skip if inout annotation is -1 (invalid)
        if gt_inout == -1:
            continue

        # Add for AP calculation
        y_true.append(int(gt_inout))
        if i < len(pred_inouts):
            y_scores.append(pred_inouts[i])
        else:
            y_scores.append(0.5)  # Default if no prediction

        # Only compute distance metrics for inside gazes
        if gt_inout == 1:
            dist = np.linalg.norm(gt - pred)
            sum_dist += dist

            ang_err = compute_angular_error(pred, gt, hc)
            sum_ang_err += ang_err

            num_inside += 1

    y_true_array = np.array(y_true, dtype=np.int32)
    y_scores_array = np.array(y_scores, dtype=np.float32)

    # In/out metrics report AP and F1@0.5 by default.
    ap = compute_average_precision(y_true_array, y_scores_array)
    f1 = compute_thresholded_f1(y_true_array, y_scores_array, DEFAULT_INOUT_THRESHOLD)

    metrics = {
        "ap": ap,
        "f1": f1,
        "threshold": float(DEFAULT_INOUT_THRESHOLD),
    }

    if num_inside > 0:
        metrics["dist"] = sum_dist / num_inside
        metrics["ang_err"] = sum_ang_err / num_inside
    else:
        metrics["dist"] = -1.0
        metrics["ang_err"] = -1.0

    return metrics


def compute_average_precision(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """Compute Average Precision for binary classification.

    Args:
        y_true: Ground truth binary labels
        y_scores: Predicted scores

    Returns:
        Average Precision score
    """
    if len(y_true) == 0:
        print("[WARNING] AP is undefined because no valid inout labels are available. Returning -1.0.")
        return -1.0

    unique_labels = np.unique(y_true)
    if len(unique_labels) < 2:
        num_pos = int(np.sum(y_true == 1))
        num_neg = int(np.sum(y_true == 0))
        print(
            "[WARNING] AP is undefined because GT inout has a single class "
            f"(pos={num_pos}, neg={num_neg}). Returning -1.0."
        )
        return -1.0

    try:
        ap = average_precision_score(y_true, y_scores)
        return ap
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


def load_gt_data(
    gt_json_path: str, model: str = "other"
) -> tuple[list[str], list[np.ndarray], list[np.ndarray], list[float]]:
    """Load ground truth data from JSON file.

    For GazeFollow dataset, handles multiple GT points per sample using multi_gaze_points from metadata.

    Args:
        gt_json_path: Path to ground truth JSON file
        model: Model name ('qwen' or other). If 'qwen', gaze points are scaled from [0, 1000] to [0, 1]

    Returns:
        Tuple of (image_paths, gaze_points, head_bboxes, inouts)
        - For GazeFollow with multi_gaze_points: gaze_points will be a list of 2D arrays (shape [N, 2])
        - For other datasets: gaze_points will be a list of 1D arrays (shape [2,])
    """
    with open(gt_json_path) as f:
        data = json.load(f)

    image_paths = []
    gaze_points = []
    head_bboxes = []
    inouts = []

    for item in data:
        metadata = item.get("metadata", {})
        image_paths.append(
            resolve_gt_image_path(item.get("images", [""])[0] if item.get("images") else "", gt_json_path)
        )
        metadata_inout = _normalize_inout_value(metadata.get("inout", None), default=-1.0)

        # Check if multi_gaze_points exists in metadata (GazeFollow specific)
        if "multi_gaze_points" in metadata and metadata["multi_gaze_points"]:
            # Use multiple gaze points from metadata
            multi_gaze = np.array(metadata["multi_gaze_points"])
            gaze_points.append(multi_gaze)
            inout = metadata_inout
        else:
            # Extract single gaze point from gpt response
            gpt_value = item["conversations"][1]["value"]
            conv_inout = -1.0
            gaze_point = [0.0, 0.0]
            try:
                gpt_data = json.loads(gpt_value)
                if isinstance(gpt_data, list) and len(gpt_data) > 0:
                    first_item = gpt_data[0] if isinstance(gpt_data[0], dict) else {}
                    gaze_point = _parse_qwen_gaze_point(first_item.get("gaze_point", [0.0, 0.0]), model)
                    conv_inout = _normalize_inout_value(first_item.get("inout", None), default=-1.0)
            except Exception as e:
                print(f"[WARNING] Failed to parse GT answer JSON: {e}")
                conv_inout = -1.0

            # Wrap single gaze point in array for consistency with multi-point format
            gaze_points.append(np.array([gaze_point], dtype=np.float32))
            inout = metadata_inout if metadata_inout != -1.0 else conv_inout
            if inout == -1.0:
                print("[WARNING] Missing GT inout label; this sample will be excluded from AP.")

        head_bboxes.append(np.array(metadata.get("head_bbox", [0, 0, 0, 0])))
        inouts.append(inout)

    return image_paths, gaze_points, head_bboxes, inouts


def evaluate(
    gt_json_path: str,
    pred_json_path: str,
    dataset: str = "gazefollow",
    output_path: str | None = None,
    vis_dir: str | None = None,
    num_vis: int = 100,
    exclude_parse_failures: bool = False,
    prediction_coord_scale: float | None = None,
) -> dict[str, float]:
    """Evaluate model predictions against ground truth.

    Args:
        gt_json_path: Path to ground truth JSON file
        pred_json_path: Path to prediction JSON file
        dataset: Dataset name ('gazefollow', 'vat', or 'childplay')
        output_path: Metric output path used to derive the default vis directory
        vis_dir: Directory to save annotated images
        num_vis: Number of evenly distributed visualization samples
        exclude_parse_failures: If True, exclude samples where prediction parsing failed
        prediction_coord_scale: Explicit prediction scale (1 or 1000); None keeps per-sample auto-detection.

    Returns:
        Dictionary of metrics
    """
    # Load ground truth
    print(f"Loading ground truth from {gt_json_path}...")
    # todo: all data is under qwen model, do not use model parameter here
    image_paths, gt_gaze_points, gt_head_bboxes, gt_inouts = load_gt_data(gt_json_path, "qwen")

    # Load predictions
    print(f"Loading predictions from {pred_json_path}...")
    pred_gaze_points, pred_inouts, _, parse_success = load_predictions(pred_json_path, prediction_coord_scale)

    # Compute head centers from bboxes
    head_centers = []
    for bbox in gt_head_bboxes:
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        head_centers.append(np.array([cx, cy]))

    # Align lengths
    num_pred = len(pred_gaze_points)
    num_gt = len(gt_gaze_points)
    CYAN = "\033[96m"
    RESET = "\033[0m"
    print(
        f"pred: {num_pred}, gt: {num_gt}, head_centers: {len(head_centers)}, gt_inouts: {len(gt_inouts)}, pred_inouts: {len(pred_inouts)}"
    )
    if num_pred < num_gt:
        print(
            f"{CYAN}[WARNING] Number of predictions ({num_pred}) is less than ground truth ({num_gt}). "
            f"Truncating ground truth to match predictions. "
            f"This is expected for small-scale experiments.{RESET}"
        )
        image_paths = image_paths[:num_pred]
        gt_gaze_points = gt_gaze_points[:num_pred]
        gt_head_bboxes = gt_head_bboxes[:num_pred]
        head_centers = head_centers[:num_pred]
        gt_inouts = gt_inouts[:num_pred]
    elif num_pred > num_gt:
        print(
            f"{CYAN}[WARNING] Number of predictions ({num_pred}) is greater than ground truth ({num_gt}). "
            f"Truncating predictions to match ground truth.{RESET}"
        )
        pred_gaze_points = pred_gaze_points[:num_gt]
        pred_inouts = pred_inouts[:num_gt]
        parse_success = parse_success[:num_gt]
        head_centers = head_centers[:num_gt]

    assert len(pred_gaze_points) == len(gt_gaze_points) == len(head_centers) == len(gt_inouts) == len(pred_inouts), (
        "Length of predictions and ground truth must match"
    )

    # Optionally exclude samples where prediction parsing failed
    if exclude_parse_failures:
        n_before = len(pred_gaze_points)
        mask = list(parse_success[:n_before])
        n_failed = mask.count(False)
        print(
            f"{CYAN}[INFO] exclude_parse_failures=True: excluding {n_failed}/{n_before} samples that failed to parse.{RESET}"
        )
        image_paths = [x for x, ok in zip(image_paths, mask) if ok]
        gt_gaze_points = [x for x, ok in zip(gt_gaze_points, mask) if ok]
        gt_head_bboxes = [x for x, ok in zip(gt_head_bboxes, mask) if ok]
        head_centers = [x for x, ok in zip(head_centers, mask) if ok]
        gt_inouts = [x for x, ok in zip(gt_inouts, mask) if ok]
        pred_gaze_points = [x for x, ok in zip(pred_gaze_points, mask) if ok]
        pred_inouts = [x for x, ok in zip(pred_inouts, mask) if ok]

    print(f"Evaluating {len(pred_gaze_points)} samples...")

    resolved_vis_dir = vis_dir or default_visualization_dir(output_path, pred_json_path)
    vis_records = build_visualization_records(
        image_paths,
        gt_head_bboxes,
        gt_gaze_points,
        pred_gaze_points,
        gt_inouts,
        pred_inouts,
    )
    saved_count = save_visualizations(vis_records, resolved_vis_dir, num_vis)
    print(f"Saved {saved_count} visualization images to {resolved_vis_dir}")

    # Compute metrics based on dataset
    if dataset.lower() == "gazefollow":
        # For GazeFollow, gt_gaze_points already contains arrays of multiple GT points per sample
        # Each element in gt_gaze_points is a 2D array of shape [N, 2] where N is number of annotations
        metrics = compute_gazefollow_metrics(pred_gaze_points, gt_gaze_points, head_centers)
    else:  # vat or childplay
        # For other datasets, unwrap single GT point from array
        gt_gaze_single = [gt[0] if len(gt) > 0 else np.array([0, 0]) for gt in gt_gaze_points]
        metrics = compute_vat_childplay_metrics(pred_gaze_points, gt_gaze_single, gt_inouts, pred_inouts, head_centers)

    return metrics


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI args or a single YAML config path."""
    parser = argparse.ArgumentParser(description="Evaluate gaze prediction models")
    parser.add_argument("--gt_json", type=str, required=True, help="Path to ground truth JSON file (sharegpt format)")
    parser.add_argument("--pred_json", type=str, required=True, help="Path to prediction file (JSON or JSONL format)")
    parser.add_argument(
        "--dataset", type=str, default="gazefollow", choices=["gazefollow", "vat", "childplay"], help="Dataset name"
    )
    parser.add_argument("--output", type=str, default=None, help="Path to save evaluation results")
    parser.add_argument("--vis_dir", type=str, default=None, help="Directory to save annotated evaluation images")
    parser.add_argument("--num_vis", type=int, default=100, help="Number of evenly distributed samples to visualize")
    parser.add_argument(
        "--exclude_parse_failures",
        action="store_true",
        default=False,
        help="Exclude samples where prediction parsing failed before computing metrics",
    )
    parser.add_argument(
        "--prediction_coord_scale",
        type=float,
        choices=[1.0, 1000.0],
        default=None,
        help="Prediction coordinate scale; inferred per sample if omitted",
    )

    return parse_args_with_optional_yaml(parser, VALID_CONFIG_KEYS, argv)


def main():
    """Print the merged evaluation config, then compute and save metrics."""
    args = parse_args()
    print("Final evaluation config:\n" + json.dumps(vars(args), ensure_ascii=False, indent=2))

    # Evaluate
    metrics = evaluate(
        args.gt_json,
        args.pred_json,
        args.dataset,
        args.output,
        args.vis_dir,
        args.num_vis,
        exclude_parse_failures=getattr(args, "exclude_parse_failures", False),
        prediction_coord_scale=args.prediction_coord_scale,
    )

    # Print results
    print("\n" + "=" * 50)
    print("Evaluation Results")
    print("=" * 50)
    for metric_name, value in metrics.items():
        print(f"{metric_name}: {value:.4f}")
    print("=" * 50)

    # Save results if output path is provided
    if args.output:
        out_dir = os.path.dirname(args.output)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(_to_json_serializable(metrics), f, indent=4)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
