# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

"""This script evaluates pairwise relation predictions on VAT and ChildPlay.

Tasks:
- LAEO
- LAH
- SA

Ground truth files are sharegpt-format JSON arrays.
Prediction files are JSONL files with a `predict` field that contains
`[{"label": score}]`, optionally wrapped in markdown code fences.

Metrics:
- precision
- recall
- f1
- AP
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from tqdm import tqdm


CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from config_utils import parse_args_with_optional_yaml
from evaluation_pair_visualization import (
    build_pair_visualization_records,
    save_pair_visualizations,
)
from evaluation_visualization import resolve_gt_image_path


DATASET_NAMES = ("vat", "childplay")
TASK_NAMES = ("laeo", "lah", "sa")
DEFAULT_THRESHOLD = 0.5
BBOX_PATTERN = re.compile(
    r"\[\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\]"
)
LABEL_SCORE_PATTERN = re.compile(
    r'(?:"?label"?)\s*[:=]\s*"?('
    r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?"
    r')"?',
    re.IGNORECASE,
)
WHITESPACE_PATTERN = re.compile(r"\s+")
VALID_CONFIG_KEYS = {
    "pred_dir",
    "gt_dir",
    "gt_split",
    "gt_suffix",
    "output_dir",
    "vis_dir",
    "num_vis",
    "datasets",
    "tasks",
}


def normalize_selection(
    values: str | list[str] | tuple[str, ...] | None,
    allowed_values: tuple[str, ...],
    option_name: str,
) -> tuple[str, ...]:
    """Normalize optional dataset/task selections from CLI or YAML input."""
    if values is None:
        return allowed_values

    if isinstance(values, str):
        raw_items = [values]
    else:
        raw_items = list(values)

    normalized: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        for part in str(item).split(","):
            candidate = part.strip()
            if not candidate:
                continue
            if candidate not in allowed_values:
                raise ValueError(
                    f"Unsupported {option_name}: {candidate}. Supported values: {', '.join(allowed_values)}"
                )
            if candidate not in seen:
                normalized.append(candidate)
                seen.add(candidate)

    if not normalized:
        raise ValueError(f"No valid {option_name} were provided.")

    return tuple(normalized)


def strip_code_fence(text: str) -> str:
    """Remove an optional fenced code block wrapper from text."""
    match = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if match is not None:
        return match.group(1).strip()
    return text.strip()


def normalize_prediction_text(text: str) -> str:
    """Compact whitespace artifacts commonly seen in model JSON outputs."""
    stripped_text = strip_code_fence(text)
    return WHITESPACE_PATTERN.sub("", stripped_text.replace("▁", ""))


def load_prediction_json(text: str) -> list[Any] | dict[str, Any]:
    """Load prediction JSON, retrying after removing tokenization whitespace."""
    stripped_text = strip_code_fence(text)
    try:
        return json.loads(stripped_text)
    except json.JSONDecodeError:
        compact_text = normalize_prediction_text(stripped_text)
        if compact_text == stripped_text:
            raise
        return json.loads(compact_text)


def clip_probability(value: object) -> float:
    """Clip a numeric score into the [0, 1] range."""
    return float(np.clip(float(value), 0.0, 1.0))


def to_json_serializable(value: object) -> object:
    """Convert numpy values and containers into JSON-serializable Python objects."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: to_json_serializable(val) for key, val in value.items()}
    if isinstance(value, list):
        return [to_json_serializable(item) for item in value]
    if isinstance(value, tuple):
        return [to_json_serializable(item) for item in value]
    return value


def extract_unique_head_bboxes(text: str, sample_index: int, source_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Extract the first two unique head boxes from a prompt."""
    unique_boxes: list[np.ndarray] = []
    seen_boxes: set[tuple[float, float, float, float]] = set()

    for raw_bbox in BBOX_PATTERN.findall(text):
        coords = tuple(float(part.strip()) for part in raw_bbox.strip("[]").split(","))
        if coords in seen_boxes:
            continue
        seen_boxes.add(coords)
        unique_boxes.append(np.asarray(coords, dtype=np.float32))
        if len(unique_boxes) == 2:
            break

    if len(unique_boxes) < 2:
        raise ValueError(
            f"Expected at least two unique head boxes in {source_path} sample {sample_index}, "
            f"but found {len(unique_boxes)}. Prompt: {text}"
        )

    return unique_boxes[0], unique_boxes[1]


def infer_bbox_coordinate_scale(raw_bboxes: list[np.ndarray], source_path: str) -> tuple[float, str]:
    """Infer whether prompt bboxes use normalized [0, 1] or Qwen [0, 1000] coordinates."""
    valid_boxes = []
    for bbox in raw_bboxes:
        bbox_array = np.asarray(bbox, dtype=np.float32).reshape(-1)
        if bbox_array.size < 4 or not np.isfinite(bbox_array[:4]).all():
            continue
        valid_boxes.append(bbox_array[:4])

    if not valid_boxes:
        return 1.0, "no valid head bboxes found; defaulting to normalized coordinates"

    max_abs_coord = max(float(np.max(np.abs(bbox))) for bbox in valid_boxes)
    if max_abs_coord > 10.0:
        return 1000.0, f"detected Qwen-style bbox coordinates from prompt values (max={max_abs_coord:.1f})"

    if max_abs_coord <= 2.0:
        return 1.0, f"head bboxes already look normalized (max={max_abs_coord:.3f})"

    if "qwen" in source_path.lower():
        return 1000.0, f"ambiguous bbox range; falling back to Qwen hint from path: {source_path}"

    return 1.0, f"ambiguous bbox range; defaulting to normalized coordinates (max={max_abs_coord:.3f})"


def normalize_bbox(raw_bbox: np.ndarray, coord_scale: float) -> np.ndarray:
    """Convert a raw prompt bbox into normalized [0, 1] coordinates."""
    bbox = np.asarray(raw_bbox, dtype=np.float32).copy()
    if coord_scale != 1.0:
        bbox /= float(coord_scale)

    bbox[0::2] = np.clip(bbox[0::2], 0.0, 1.0)
    bbox[1::2] = np.clip(bbox[1::2], 0.0, 1.0)
    return bbox


def parse_gt_label(text: str, sample_index: int, source_path: str) -> int:
    """Parse a binary ground-truth label from the assistant response."""
    cleaned = strip_code_fence(text)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse GT label JSON in {source_path} sample {sample_index}: {exc}") from exc

    if isinstance(data, list) and data:
        first_item = data[0]
    elif isinstance(data, dict):
        first_item = data
    else:
        raise ValueError(f"Unsupported GT label format in {source_path} sample {sample_index}: {cleaned}")

    if not isinstance(first_item, dict) or "label" not in first_item:
        raise ValueError(f"Missing `label` in {source_path} sample {sample_index}: {cleaned}")

    return int(round(clip_probability(first_item["label"])))


def parse_prediction_score(text: str) -> float | None:
    """Parse a prediction score from model output text."""
    try:
        data = load_prediction_json(text)
        if isinstance(data, list) and data:
            first_item = data[0]
        elif isinstance(data, dict):
            first_item = data
        else:
            first_item = None

        if isinstance(first_item, dict):
            for key, value in first_item.items():
                if str(key).strip() == "label":
                    return clip_probability(value)
    except Exception:
        pass

    return parse_explicit_label_score(text)


def parse_explicit_label_score(text: str) -> float | None:
    """Parse only an explicit `label: <score>` fallback, never arbitrary free-text numbers."""
    candidates = [normalize_prediction_text(text), strip_code_fence(text)]
    for candidate in candidates:
        matches = list(LABEL_SCORE_PATTERN.finditer(candidate))
        for match in reversed(matches):
            try:
                return clip_probability(match.group(1))
            except (TypeError, ValueError):
                continue
    return None


def load_ground_truth(gt_json_path: str | Path) -> tuple[list[str], list[np.ndarray], list[np.ndarray], list[int]]:
    """Load pairwise relation ground truth from a sharegpt-format JSON file."""
    with open(gt_json_path, encoding="utf-8") as file:
        data = json.load(file)

    image_paths: list[str] = []
    raw_head1_bboxes: list[np.ndarray] = []
    raw_head2_bboxes: list[np.ndarray] = []
    gt_labels: list[int] = []

    for sample_index, item in enumerate(data):
        conversations = item.get("conversations") or []
        if len(conversations) < 2:
            raise ValueError(f"Sample {sample_index} in {gt_json_path} is missing conversations: {item}")

        prompt = conversations[0].get("value", "")
        answer = conversations[1].get("value", "")
        head1_bbox, head2_bbox = extract_unique_head_bboxes(prompt, sample_index, str(gt_json_path))
        gt_label = parse_gt_label(answer, sample_index, str(gt_json_path))

        images = item.get("images") or [""]
        image_paths.append(resolve_gt_image_path(images[0] if images else "", gt_json_path))
        raw_head1_bboxes.append(head1_bbox)
        raw_head2_bboxes.append(head2_bbox)
        gt_labels.append(gt_label)

    coord_scale, coord_reason = infer_bbox_coordinate_scale(raw_head1_bboxes + raw_head2_bboxes, str(gt_json_path))
    print(f"Ground-truth bbox scale for {gt_json_path}: {coord_scale} ({coord_reason})")

    head1_bboxes = [normalize_bbox(bbox, coord_scale) for bbox in raw_head1_bboxes]
    head2_bboxes = [normalize_bbox(bbox, coord_scale) for bbox in raw_head2_bboxes]
    return image_paths, head1_bboxes, head2_bboxes, gt_labels


def load_prediction_scores(pred_json_path: str | Path) -> list[float]:
    """Load prediction scores from a JSONL file."""
    pred_scores: list[float] = []

    with open(pred_json_path, encoding="utf-8") as file:
        for line_number, line in enumerate(tqdm(file, desc=f"Parsing {Path(pred_json_path).name}"), start=1):
            raw_line = line.strip()
            if not raw_line:
                print(f"[WARNING] Blank prediction line {line_number} in {pred_json_path}; defaulting to 0.5.")
                pred_scores.append(DEFAULT_THRESHOLD)
                continue

            try:
                item = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                print(
                    f"[WARNING] Failed to parse JSONL line {line_number} in {pred_json_path}: {exc}. Defaulting to 0.5."
                )
                pred_scores.append(DEFAULT_THRESHOLD)
                continue

            score = parse_prediction_score(item.get("predict", ""))
            if score is None:
                print(
                    f"[WARNING] Failed to parse prediction score at line {line_number} in {pred_json_path}; defaulting to 0.5."
                )
                pred_scores.append(DEFAULT_THRESHOLD)
            else:
                pred_scores.append(score)

    return pred_scores


def compute_average_precision(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """Compute AP for binary classification, or -1.0 if it is undefined."""
    if len(y_true) == 0:
        print("[WARNING] AP is undefined because no samples are available. Returning -1.0.")
        return -1.0

    unique_labels = np.unique(y_true)
    if len(unique_labels) < 2:
        num_pos = int(np.sum(y_true == 1))
        num_neg = int(np.sum(y_true == 0))
        print(
            "[WARNING] AP is undefined because GT labels contain a single class "
            f"(pos={num_pos}, neg={num_neg}). Returning -1.0."
        )
        return -1.0

    try:
        return float(average_precision_score(y_true, y_scores))
    except Exception as exc:
        print(f"[WARNING] Failed to compute AP: {exc}. Returning -1.0.")
        return -1.0


def compute_binary_metrics(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, float]:
    """Compute thresholded and ranking metrics for binary classification."""
    y_pred = (y_scores > threshold).astype(np.int32)
    metrics: dict[str, float] = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "ap": compute_average_precision(y_true, y_scores),
        "num_samples": int(len(y_true)),
        "num_pos": int(np.sum(y_true == 1)),
        "num_neg": int(np.sum(y_true == 0)),
        "threshold": float(threshold),
    }
    return metrics


def discover_prediction_file(pred_dir: str | Path, dataset_name: str, task_name: str) -> Path:
    """Find the unique prediction JSONL file for one dataset/task pair."""
    pred_root = Path(pred_dir)
    if not pred_root.exists():
        raise FileNotFoundError(f"Prediction directory does not exist: {pred_root}")

    exact_names = {
        f"{dataset_name}_{task_name}.jsonl",
        f"{dataset_name}_test_{task_name}_qwen_sharegpt.jsonl",
        f"{dataset_name}_val_{task_name}_qwen_sharegpt.jsonl",
    }
    suffixes = {
        f"_{dataset_name}_{task_name}.jsonl",
        f"_{dataset_name}_test_{task_name}_qwen_sharegpt.jsonl",
        f"_{dataset_name}_val_{task_name}_qwen_sharegpt.jsonl",
    }

    matches = [
        path
        for path in sorted(pred_root.rglob("*.jsonl"))
        if path.name in exact_names or any(path.name.endswith(suffix) for suffix in suffixes)
    ]

    if len(matches) == 1:
        return matches[0]

    candidate_lines = "\n".join(f"- {path}" for path in matches) if matches else "- <none>"
    raise FileNotFoundError(
        f"Expected exactly one prediction file for {dataset_name}_{task_name} in {pred_root}, "
        f"but found {len(matches)} candidates:\n{candidate_lines}"
    )


def truncate_aligned_lists(values: list[list[Any]], target_len: int) -> list[list[Any]]:
    """Truncate multiple aligned lists to the same target length."""
    return [value[:target_len] for value in values]


def evaluate_task(
    *,
    dataset_name: str,
    task_name: str,
    gt_json_path: Path,
    pred_json_path: Path,
    vis_dir: Path,
    num_vis: int,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Evaluate one dataset/task pair."""
    print(f"Loading ground truth from {gt_json_path}...")
    image_paths, head1_bboxes, head2_bboxes, gt_labels = load_ground_truth(gt_json_path)

    print(f"Loading predictions from {pred_json_path}...")
    pred_scores = load_prediction_scores(pred_json_path)

    num_gt = len(gt_labels)
    num_pred = len(pred_scores)
    if num_pred < num_gt:
        print(
            f"[WARNING] {dataset_name}_{task_name}: predictions ({num_pred}) < GT ({num_gt}). "
            "Truncating GT to match predictions."
        )
        image_paths, head1_bboxes, head2_bboxes, gt_labels = truncate_aligned_lists(
            [image_paths, head1_bboxes, head2_bboxes, gt_labels],
            num_pred,
        )
    elif num_pred > num_gt:
        print(
            f"[WARNING] {dataset_name}_{task_name}: predictions ({num_pred}) > GT ({num_gt}). "
            "Truncating predictions to match GT."
        )
        pred_scores = pred_scores[:num_gt]

    y_true = np.asarray(gt_labels, dtype=np.int32)
    y_scores = np.asarray(pred_scores, dtype=np.float32)

    task_metrics = compute_binary_metrics(y_true, y_scores)
    records = build_pair_visualization_records(
        image_paths,
        head1_bboxes,
        head2_bboxes,
        pred_scores,
        gt_labels,
        task_name,
    )
    saved_count = save_pair_visualizations(records, str(vis_dir), num_vis)

    task_result: dict[str, Any] = {
        "dataset": dataset_name,
        "task": task_name,
        "gt_json": str(gt_json_path),
        "pred_json": str(pred_json_path),
        "visualization_dir": str(vis_dir),
        "num_visualizations_saved": saved_count,
        **task_metrics,
    }
    return task_result, y_true, y_scores


def compute_macro_metrics(per_task_results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute macro averages across all evaluated tasks."""
    macro: dict[str, Any] = {"num_tasks": len(per_task_results), "threshold": float(DEFAULT_THRESHOLD)}
    for metric_name in ("precision", "recall", "f1", "ap"):
        metric_values = [
            float(result[metric_name])
            for result in per_task_results.values()
            if metric_name != "ap" or float(result[metric_name]) >= 0.0
        ]
        macro[metric_name] = float(np.mean(metric_values)) if metric_values else -1.0

    return macro


def evaluate_all(
    *,
    pred_dir: str | Path,
    gt_dir: str | Path = "data",
    gt_split: str = "test",
    gt_suffix: str = "",
    output_dir: str | Path | None = None,
    vis_dir: str | Path | None = None,
    num_vis: int = 100,
    datasets: str | list[str] | tuple[str, ...] | None = None,
    tasks: str | list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Evaluate all VAT/ChildPlay pairwise relation tasks in one batch."""
    pred_root = Path(pred_dir)
    gt_root = Path(gt_dir)
    output_root = Path(output_dir) if output_dir is not None else pred_root / "metrics_pair"
    vis_root = Path(vis_dir) if vis_dir is not None else output_root / "vis"
    output_root.mkdir(parents=True, exist_ok=True)
    vis_root.mkdir(parents=True, exist_ok=True)

    selected_datasets = normalize_selection(datasets, DATASET_NAMES, "datasets")
    selected_tasks = normalize_selection(tasks, TASK_NAMES, "tasks")
    task_keys = tuple((dataset_name, task_name) for dataset_name in selected_datasets for task_name in selected_tasks)
    if gt_split not in {"test", "val"}:
        raise ValueError(f"Unsupported gt_split: {gt_split}. Supported values: test, val")

    per_task_results: dict[str, dict[str, Any]] = {}
    all_y_true: list[np.ndarray] = []
    all_y_scores: list[np.ndarray] = []

    for dataset_name, task_name in task_keys:
        gt_json_path = gt_root / f"{dataset_name}_{gt_split}_{task_name}_qwen_sharegpt{gt_suffix}.json"
        if not gt_json_path.exists():
            raise FileNotFoundError(f"Ground-truth file not found: {gt_json_path}")

        pred_json_path = discover_prediction_file(pred_root, dataset_name, task_name)
        task_key = f"{dataset_name}_{task_name}"
        task_vis_dir = vis_root / task_key
        task_result, y_true, y_scores = evaluate_task(
            dataset_name=dataset_name,
            task_name=task_name,
            gt_json_path=gt_json_path,
            pred_json_path=pred_json_path,
            vis_dir=task_vis_dir,
            num_vis=num_vis,
        )
        per_task_results[task_key] = task_result
        all_y_true.append(y_true)
        all_y_scores.append(y_scores)

        task_output_path = output_root / f"{task_key}.json"
        with open(task_output_path, "w", encoding="utf-8") as file:
            json.dump(to_json_serializable(task_result), file, indent=4)
        print(f"Saved metrics to {task_output_path}")

    micro_y_true = np.concatenate(all_y_true) if all_y_true else np.asarray([], dtype=np.int32)
    micro_y_scores = np.concatenate(all_y_scores) if all_y_scores else np.asarray([], dtype=np.float32)
    summary: dict[str, Any] = {
        "datasets": list(selected_datasets),
        "tasks": list(selected_tasks),
        "gt_split": gt_split,
        "gt_suffix": gt_suffix,
        "per_task": per_task_results,
        "overall_micro": compute_binary_metrics(micro_y_true, micro_y_scores),
        "overall_macro": compute_macro_metrics(per_task_results),
    }

    summary_path = output_root / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(to_json_serializable(summary), file, indent=4)
    print(f"Saved summary to {summary_path}")

    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI args or a single YAML config path."""
    parser = argparse.ArgumentParser(description="Evaluate VAT/ChildPlay pairwise relation predictions")
    parser.add_argument("--pred_dir", type=str, required=True, help="Directory containing prediction JSONL files")
    parser.add_argument("--gt_dir", type=str, default="data", help="Directory containing GT JSON files")
    parser.add_argument("--gt_split", type=str, default="test", choices=["test", "val"], help="GT split prefix")
    parser.add_argument("--gt_suffix", type=str, default="", help="Optional GT file suffix such as '_meta'")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory used to save metric JSON files")
    parser.add_argument("--vis_dir", type=str, default=None, help="Directory used to save visualization images")
    parser.add_argument("--num_vis", type=int, default=100, help="Number of evenly distributed samples to visualize")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Optional dataset filter. Accepts values from {vat, childplay} and comma-separated input.",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=None,
        help="Optional task filter. Accepts values from {laeo, lah, sa} and comma-separated input.",
    )
    args = parse_args_with_optional_yaml(parser, VALID_CONFIG_KEYS, argv)
    args.datasets = (
        list(normalize_selection(args.datasets, DATASET_NAMES, "datasets")) if args.datasets is not None else None
    )
    args.tasks = list(normalize_selection(args.tasks, TASK_NAMES, "tasks")) if args.tasks is not None else None
    return args


def main() -> None:
    args = parse_args()

    summary = evaluate_all(
        pred_dir=args.pred_dir,
        gt_dir=args.gt_dir,
        gt_split=args.gt_split,
        gt_suffix=args.gt_suffix,
        output_dir=args.output_dir,
        vis_dir=args.vis_dir,
        num_vis=args.num_vis,
        datasets=args.datasets,
        tasks=args.tasks,
    )

    print("\n" + "=" * 50)
    print("Pairwise Evaluation Summary")
    print("=" * 50)
    for task_key, metrics in summary["per_task"].items():
        print(
            f"{task_key}: "
            f"precision={metrics['precision']:.4f}, "
            f"recall={metrics['recall']:.4f}, "
            f"f1={metrics['f1']:.4f}, "
            f"ap={metrics['ap']:.4f}"
        )
    print("-" * 50)
    print(
        "overall_micro: "
        f"precision={summary['overall_micro']['precision']:.4f}, "
        f"recall={summary['overall_micro']['recall']:.4f}, "
        f"f1={summary['overall_micro']['f1']:.4f}, "
        f"ap={summary['overall_micro']['ap']:.4f}"
    )
    print(
        "overall_macro: "
        f"precision={summary['overall_macro']['precision']:.4f}, "
        f"recall={summary['overall_macro']['recall']:.4f}, "
        f"f1={summary['overall_macro']['f1']:.4f}, "
        f"ap={summary['overall_macro']['ap']:.4f}"
    )
    print("=" * 50)


if __name__ == "__main__":
    main()
