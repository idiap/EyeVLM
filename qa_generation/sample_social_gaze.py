# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Sample the balanced social gaze subset from raw VSGaze annotations.

Writes ``{dataset}_{split}_{task}_sampled.h5``. The released EyeVLM-Data ``Balanced-Subset/`` holds the same tables
as Parquet; ``generate_social_gaze_qa.py`` reads either format.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm


DATASETS = ("vat", "childplay")
SPLITS = ("train", "val", "test")
TASKS = ("lah", "laeo", "coatt")
TASK_ALIASES = {
    "lah": "lah",
    "laeo": "laeo",
    "coatt": "coatt",
    "sa": "coatt",
}
TASK_TO_LABEL_COLUMN = {
    "lah": "lah_pairs",
    "laeo": "laeo_pairs",
    "coatt": "coatt_pairs",
}
LABEL_COLUMNS = ("lah_pairs", "laeo_pairs", "coatt_pairs")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the sampling script."""
    parser = argparse.ArgumentParser(description="Sample social gaze HDF5 annotations for QA generation.")
    parser.add_argument(
        "--ann_root",
        type=Path,
        default=Path(os.environ.get("GAZE_ANN_ROOT", "data/raw/annotations")),
        help="Root directory containing raw {dataset}_{split}.h5 annotations.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("outputs/balanced_subset"),
        help="Directory used to save the sampled *_sampled.h5 files.",
    )
    parser.add_argument("--dataset", nargs="+", default=["all"], choices=[*DATASETS, "all"])
    parser.add_argument("--split", nargs="+", default=["all"], choices=[*SPLITS, "all"])
    parser.add_argument("--task", nargs="+", default=["all"], choices=[*TASKS, "sa", "all"])
    parser.add_argument("--frame_stride", type=int, default=3, help="Keep one frame every N rows.")
    parser.add_argument(
        "--small_head_threshold",
        type=float,
        default=0.05,
        help="Drop pairs whose participant head box width or height is below this threshold.",
    )
    parser.add_argument(
        "--seed",
        default="none",
        help=(
            "Random seed for negative downsampling. The default `none` keeps NumPy's current RNG state"
            "; pass an integer such as 42 for reproducible sampling."
        ),
    )
    parser.add_argument("--max_rows", type=int, default=None, help="Optional maximum rows after frame sampling.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing sampled HDF5 files.")
    parser.add_argument("--dry_run", action="store_true", help="Print planned work without writing files.")
    return parser.parse_args()


def expand_choices(raw_values: Sequence[str], valid_values: Sequence[str]) -> list[str]:
    """Expand `all` and deduplicate while keeping input order."""
    if "all" in raw_values:
        return list(valid_values)

    values: list[str] = []
    seen: set[str] = set()
    for raw_value in raw_values:
        if raw_value not in valid_values:
            raise ValueError(f"Unsupported choice: {raw_value}. Expected one of: {', '.join(valid_values)}")
        if raw_value not in seen:
            values.append(raw_value)
            seen.add(raw_value)
    return values


def expand_tasks(raw_values: Sequence[str]) -> list[str]:
    """Expand the task list and map `sa` to the HDF5 name `coatt`."""
    if "all" in raw_values:
        return list(TASKS)

    tasks: list[str] = []
    seen: set[str] = set()
    for raw_value in raw_values:
        task = TASK_ALIASES[raw_value]
        if task not in seen:
            tasks.append(task)
            seen.add(task)
    return tasks


def resolve_seed(raw_seed: str) -> int | None:
    """Convert the CLI seed to an int; `none` keeps the non-deterministic NumPy state."""
    if raw_seed.lower() in {"none", "null", "random"}:
        return None
    return int(raw_seed)


def print_config(
    args: argparse.Namespace,
    datasets: Sequence[str],
    splits: Sequence[str],
    tasks: Sequence[str],
) -> None:
    """Print the effective configuration for reproducibility."""
    payload = {
        "ann_root": str(args.ann_root),
        "output_dir": str(args.output_dir),
        "dataset": list(datasets),
        "split": list(splits),
        "task": list(tasks),
        "frame_stride": args.frame_stride,
        "small_head_threshold": args.small_head_threshold,
        "seed": args.seed,
        "max_rows": args.max_rows,
        "overwrite": args.overwrite,
        "dry_run": args.dry_run,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def load_annotations(ann_root: Path, dataset: str, split: str) -> pd.DataFrame:
    """Read raw VSGaze HDF5 annotations for one dataset/split."""
    ann_path = ann_root / f"{dataset}_{split}.h5"
    if not ann_path.exists():
        raise FileNotFoundError(f"Annotation file not found: {ann_path}")
    try:
        return pd.read_hdf(ann_path, key="data")
    except ImportError as exc:
        raise RuntimeError(
            "Reading HDF5 with pandas requires PyTables. Install it with `pip install tables`."
        ) from exc


def normalize_pairs(pairs: Any) -> np.ndarray:
    """Convert a pair container into a 2D NumPy array for uniform indexing."""
    pair_array = np.asarray(pairs)
    if pair_array.ndim == 1 and len(pair_array) == 0:
        return pair_array.reshape(0, 2)
    if pair_array.ndim == 1:
        return pair_array.reshape(1, -1)
    return pair_array


def reassign_lah_label(df_sampled: pd.DataFrame) -> pd.DataFrame:
    """Mark LAH pairs with invalid pids as unlabeled."""
    df_sampled = df_sampled.copy()
    lah_labels: list[np.ndarray] = []

    for _, row in tqdm(df_sampled.iterrows(), total=len(df_sampled), desc="reassign-lah"):
        pairs = normalize_pairs(row["pairs"])
        labels = np.asarray(row["lah_pairs"]).copy()
        for pair_index, (pid_a, pid_b) in enumerate(pairs):
            if int(pid_a) == -1 or int(pid_b) == -1:
                labels[pair_index] = -1
        lah_labels.append(labels)

    df_sampled["lah_pairs"] = lah_labels
    return df_sampled


def identify_small_heads(person_ids: Sequence[int], head_bboxes: Any, threshold: float) -> set[int]:
    """Find person ids whose head bbox width or height is below the threshold."""
    small_head_pids: set[int] = set()
    boxes = np.asarray(head_bboxes, dtype=float)
    if boxes.ndim == 1:
        boxes = boxes.reshape(1, -1)

    for pid, box in zip(person_ids, boxes):
        pid_int = int(pid)
        if pid_int == -1:
            continue
        x1, y1, x2, y2 = box
        if x2 - x1 < threshold or y2 - y1 < threshold:
            small_head_pids.add(pid_int)

    return small_head_pids


def remove_small_heads(df_sampled: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Mark all social gaze pairs involving a person with a small head box as unlabeled."""
    df_sampled = df_sampled.copy()
    cleaned_columns: dict[str, list[np.ndarray]] = {column: [] for column in LABEL_COLUMNS}

    for _, row in tqdm(df_sampled.iterrows(), total=len(df_sampled), desc="remove-small-heads"):
        pairs = normalize_pairs(row["pairs"])
        small_head_pids = identify_small_heads(row["person_ids"], row["head_bboxes"], threshold)
        row_labels = {column: np.asarray(row[column]).copy() for column in LABEL_COLUMNS}

        for pair_index, (pid_a, pid_b) in enumerate(pairs):
            if int(pid_a) in small_head_pids or int(pid_b) in small_head_pids:
                for column in LABEL_COLUMNS:
                    row_labels[column][pair_index] = -1

        for column in LABEL_COLUMNS:
            cleaned_columns[column].append(row_labels[column])

    for column, values in cleaned_columns.items():
        df_sampled[column] = values
    return df_sampled


def get_pos_neg_stats(df_sampled: pd.DataFrame, task: str) -> tuple[int, int]:
    """Count the positive and negative pairs kept for a task."""
    label_column = TASK_TO_LABEL_COLUMN[task]
    num_positive = 0
    num_negative = 0
    for _, row in df_sampled.iterrows():
        labels = np.asarray(row[label_column])
        num_positive += int((labels == 1).sum())
        num_negative += int((labels == 0).sum())
    return num_positive, num_negative


def balance_pairs(df_sampled: pd.DataFrame, task: str, seed: int | None) -> pd.DataFrame:
    """Downsample negatives to the number of positives."""
    label_column = TASK_TO_LABEL_COLUMN[task]
    num_positive, num_negative = get_pos_neg_stats(df_sampled, task)
    if num_negative < num_positive:
        raise ValueError(
            f"Cannot balance {task}: negatives ({num_negative}) are fewer than positives ({num_positive})."
        )

    rng = np.random if seed is None else np.random.RandomState(seed)
    sampled_neg_indices = rng.choice(np.arange(num_negative), size=num_positive, replace=False).tolist()
    sampled_neg_indices.sort(reverse=True)

    df_balanced = df_sampled.copy()
    balanced_labels: list[np.ndarray] = []
    current_num_neg = 0

    for _, row in tqdm(df_sampled.iterrows(), total=len(df_sampled), desc=f"balance-{task}"):
        labels = np.asarray(row[label_column]).copy()
        neg_indices = np.where(labels == 0)[0]
        num_row_neg = len(neg_indices)
        frame_neg_indices: list[int] = []

        while sampled_neg_indices and sampled_neg_indices[-1] < current_num_neg + num_row_neg:
            sampled_global_index = sampled_neg_indices.pop()
            frame_neg_indices.append(int(neg_indices[sampled_global_index - current_num_neg]))

        current_num_neg += num_row_neg
        unselected_neg_indices = {int(index) for index in neg_indices} - set(frame_neg_indices)
        for neg_index in unselected_neg_indices:
            labels[neg_index] = -1
        balanced_labels.append(labels)

    df_balanced[label_column] = balanced_labels
    return df_balanced


def remove_unlabelled_pairs(df_sampled: pd.DataFrame, task: str) -> pd.DataFrame:
    """Drop pairs labeled `-1` for a task and trim all pair-level fields accordingly."""
    df_sampled = df_sampled.copy()
    cleaned_pairs: list[np.ndarray] = []
    cleaned_columns: dict[str, list[np.ndarray]] = {column: [] for column in LABEL_COLUMNS}
    label_column = TASK_TO_LABEL_COLUMN[task]

    for _, row in tqdm(df_sampled.iterrows(), total=len(df_sampled), desc=f"drop-unlabelled-{task}"):
        pairs = normalize_pairs(row["pairs"])
        task_labels = np.asarray(row[label_column])
        keep_indices = [index for index, label in enumerate(task_labels) if int(label) != -1]

        cleaned_pairs.append(pairs[keep_indices])
        for column in LABEL_COLUMNS:
            cleaned_columns[column].append(np.asarray(row[column])[keep_indices])

    df_sampled["pairs"] = cleaned_pairs
    for column, values in cleaned_columns.items():
        df_sampled[column] = values
    return df_sampled


def remove_empty_rows(df_sampled: pd.DataFrame) -> pd.DataFrame:
    """Drop image rows whose pair-level fields are empty."""
    keep_indices = [row_index for row_index, row in df_sampled.iterrows() if len(normalize_pairs(row["pairs"])) > 0]
    return df_sampled.iloc[keep_indices, :].reset_index(drop=True)


def prepare_base_sample(df: pd.DataFrame, frame_stride: int, max_rows: int | None, threshold: float) -> pd.DataFrame:
    """Apply the frame-stride sampling and basic cleaning shared by all tasks."""
    if frame_stride < 1:
        raise ValueError("--frame_stride must be >= 1.")
    df_sampled = df.iloc[::frame_stride, :].reset_index(drop=True)
    if max_rows is not None:
        df_sampled = df_sampled.head(max_rows).reset_index(drop=True)
    df_sampled = reassign_lah_label(df_sampled)
    return remove_small_heads(df_sampled, threshold=threshold)


def sample_task(df_base: pd.DataFrame, task: str, seed: int | None) -> pd.DataFrame:
    """Build the balanced sampled DataFrame for one social gaze task."""
    df_balanced = balance_pairs(df_base, task=task, seed=seed)
    df_balanced = remove_unlabelled_pairs(df_balanced, task=task)
    return remove_empty_rows(df_balanced)


def output_path_for(output_dir: Path, dataset: str, split: str, task: str) -> Path:
    """Build the sampled HDF5 output path."""
    return output_dir / f"{dataset}_{split}_{task}_sampled.h5"


def summarize_task(df_sampled: pd.DataFrame, task: str) -> dict[str, int]:
    """Summarize row, pair, positive and negative counts of an output file."""
    positive, negative = get_pos_neg_stats(df_sampled, task)
    return {
        "rows": int(len(df_sampled)),
        "pairs": int(sum(len(normalize_pairs(row["pairs"])) for _, row in df_sampled.iterrows())),
        "positive": int(positive),
        "negative": int(negative),
    }


def save_hdf(path: Path, df_sampled: pd.DataFrame, overwrite: bool) -> None:
    """Save the sampled DataFrame; existing files are not overwritten by default."""
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {path}. Pass --overwrite to replace it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    df_sampled.to_hdf(path, key="data")


def run_sampling(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Run sampling for every dataset/split/task combination."""
    datasets = expand_choices(args.dataset, DATASETS)
    splits = expand_choices(args.split, SPLITS)
    tasks = expand_tasks(args.task)
    seed = resolve_seed(args.seed)
    print_config(args, datasets=datasets, splits=splits, tasks=tasks)

    summaries: list[dict[str, Any]] = []
    for dataset in datasets:
        for split in splits:
            df = load_annotations(args.ann_root, dataset=dataset, split=split)
            df_base = prepare_base_sample(
                df,
                frame_stride=args.frame_stride,
                max_rows=args.max_rows,
                threshold=args.small_head_threshold,
            )
            for task in tasks:
                output_path = output_path_for(args.output_dir, dataset=dataset, split=split, task=task)
                if args.dry_run:
                    print(f"[DRY RUN] {dataset}_{split}_{task}: rows={len(df_base)} -> {output_path}")
                    continue

                df_task = sample_task(df_base, task=task, seed=seed)
                summary = {
                    "dataset": dataset,
                    "split": split,
                    "task": task,
                    "output": str(output_path),
                    **summarize_task(df_task, task),
                }
                save_hdf(output_path, df_task, overwrite=args.overwrite)
                summaries.append(summary)
                print(json.dumps(summary, ensure_ascii=False, indent=2))

    return summaries


def main() -> int:
    """Command-line entry point."""
    args = parse_args()
    try:
        run_sampling(args)
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
