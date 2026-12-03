# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Generate ShareGPT QA files from the balanced social gaze subset (EyeVLM-Data ``Balanced-Subset/``).

Reads ``{dataset}_{split}_{task}_sampled.parquet`` (released) or ``.h5`` (written by ``sample_social_gaze.py``).
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm


DATASETS = ("vat", "childplay")
SPLITS = ("train", "val", "test")
TASKS = ("laeo", "lah", "sa")
TASK_ALIASES = {
    "laeo": "laeo",
    "lah": "lah",
    "sa": "sa",
    "coatt": "sa",
}
TASK_TO_ANN_NAME = {
    "laeo": "laeo",
    "lah": "lah",
    "sa": "coatt",
}
# Balanced-Subset Parquet columns stored as nested lists -> (numpy dtype, width of each row; None for 1-D cells).
ANNOTATION_ARRAY_COLUMNS = {
    "head_bboxes": ("float32", 4),
    "person_ids": ("int32", None),
    "gaze_points": ("float32", 2),
    "inout": ("float32", None),
    "pairs": ("int32", 2),
    "lah_pairs": ("int32", None),
    "laeo_pairs": ("int32", None),
    "coatt_pairs": ("int32", None),
}
TASK_TO_LABEL_COLUMN = {
    "laeo": "laeo_pairs",
    "lah": "lah_pairs",
    "sa": "coatt_pairs",
}

PERSON_EXPRESSIONS = ("person", "subject", "individual", "human")
PERSONS_EXPRESSIONS = ("people", "subjects", "individuals", "humans")

TWO_PERSON_TEMPLATES = (
    "<persons> whose heads are within the bounding boxes {box1_fmt} and {box2_fmt}",
    "<persons> located at {box1_fmt} and {box2_fmt}",
    "<persons> whose heads are enclosed by the bounding boxes {box1_fmt} and {box2_fmt}",
    "<persons> whose heads are bounded by {box1_fmt} and {box2_fmt}",
    "<persons> whose heads are identified in the regions {box1_fmt} and {box2_fmt}",
)

ONE_PERSON_TEMPLATES = (
    "the <person> whose head is within the bounding box {box_fmt}",
    "the <person> located at {box_fmt}",
    "the <person> whose head is enclosed by the bounding box {box_fmt}",
    "the <person> whose head is bounded by {box_fmt}",
    "the <person> whose head is identified in the region {box_fmt}",
)

LAEO_PROMPT_TEMPLATES = (
    "Are the {people_prompt} in the image looking at each other?",
    "Is there eye contact between the {people_prompt}?",
    "There are {people_prompt} in the image. Do {pair_reference} appear to be making eye contact?",
    "We can see {people_prompt} in the image. Are their gazes directed toward one another?",
    "Are the {people_prompt} mutually looking at each other?",
    "Estimate the probability that the {people_prompt} are engaged in eye contact.",
    "What is the chance that {person1_prompt} and {person2_prompt} are looking at each other?",
    "Is there eye contact between {person1_prompt} and {person2_prompt}?",
    "Do the {people_prompt} appear to be looking at each other?",
    "Would you say the {people_prompt} are making eye contact?",
)

SA_PROMPT_TEMPLATES = (
    "Are the {people_prompt} sharing attention?",
    "Is there shared attention between the {people_prompt}?",
    "There are {people_prompt} in the image. Do {pair_reference} appear to be sharing attention?",
    "We can see {people_prompt} in the image. Are they attending to the same target?",
    "Are the {people_prompt} engaged in shared attention?",
    "Estimate the probability that the {people_prompt} are sharing attention.",
    "What is the chance that {person1_prompt} and {person2_prompt} are sharing attention?",
    "Is there shared attention between {person1_prompt} and {person2_prompt}?",
    "Do the {people_prompt} appear to share attention toward the same object or person?",
    "Would you say the {people_prompt} are sharing attention?",
)

LAH_PROMPT_TEMPLATES = (
    "Is {person1_prompt} looking at {person2_prompt}?",
    "There are {people_prompt} in the image. Does {person1_prompt} appear to be looking at {person2_prompt}?",
    "We can see {people_prompt} in the image. Is {person1_prompt} looking at {person2_prompt}?",
    "Estimate the probability that {person1_prompt} is looking at {person2_prompt}.",
    "What is the chance that {person1_prompt} is looking at {person2_prompt}?",
    "Does {person1_prompt} seem to be looking toward {person2_prompt}?",
    "How likely is it that {person1_prompt} is looking at {person2_prompt}?",
    "Give a probability that {person1_prompt} is looking at {person2_prompt}.",
    "There are {people_prompt} visible in the image. Does {person1_prompt} seem to be looking at {person2_prompt}?",
    "Would you say {person1_prompt} is looking at {person2_prompt}?",
)

TASK_TO_PROMPT_TEMPLATES = {
    "laeo": LAEO_PROMPT_TEMPLATES,
    "lah": LAH_PROMPT_TEMPLATES,
    "sa": SA_PROMPT_TEMPLATES,
}


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the QA generation script."""
    parser = argparse.ArgumentParser(description="Generate social gaze ShareGPT JSON files from the balanced subset.")
    parser.add_argument(
        "--ann_root",
        type=Path,
        default=Path("data/EyeVLM-Data/Balanced-Subset"),
        help="Directory containing the *_sampled.parquet (or *_sampled.h5) files.",
    )
    parser.add_argument("--output_dir", type=Path, default=Path("data"), help="Directory for generated JSON files.")
    parser.add_argument("--dataset", nargs="+", default=["all"], choices=[*DATASETS, "all"])
    parser.add_argument("--split", nargs="+", default=["all"], choices=[*SPLITS, "all"])
    parser.add_argument("--task", nargs="+", default=["all"], choices=[*TASKS, "coatt", "all"])
    parser.add_argument("--vat_image_root", type=str, default="", help="Optional VAT image root.")
    parser.add_argument("--childplay_image_root", type=str, default="", help="Optional ChildPlay image root.")
    parser.add_argument("--max_rows", type=int, default=None, help="Optional maximum annotation rows per output file.")
    parser.add_argument(
        "--max_samples", type=int, default=None, help="Optional maximum conversations per output file."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for prompt template sampling.")
    parser.add_argument(
        "--coatt_output_name",
        choices=["sa", "coatt"],
        default="sa",
        help="Output task name used when reading coatt annotations.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing JSON files.")
    parser.add_argument("--dry_run", action="store_true", help="Print planned outputs without writing files.")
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


def expand_tasks(raw_values: Sequence[str], coatt_output_name: str) -> list[str]:
    """Expand the task list, treating `coatt` and `sa` as the same task."""
    if "all" in raw_values:
        return list(TASKS)

    tasks: list[str] = []
    seen: set[str] = set()
    for raw_value in raw_values:
        task = TASK_ALIASES[raw_value]
        if raw_value == "coatt":
            task = coatt_output_name
        if task not in seen:
            tasks.append(task)
            seen.add(task)
    return tasks


def print_config(
    args: argparse.Namespace, datasets: Sequence[str], splits: Sequence[str], tasks: Sequence[str]
) -> None:
    """Print the full effective configuration, not only the overrides."""
    payload = {
        "ann_root": str(args.ann_root),
        "output_dir": str(args.output_dir),
        "dataset": list(datasets),
        "split": list(splits),
        "task": list(tasks),
        "vat_image_root": args.vat_image_root,
        "childplay_image_root": args.childplay_image_root,
        "max_rows": args.max_rows,
        "max_samples": args.max_samples,
        "seed": args.seed,
        "coatt_output_name": args.coatt_output_name,
        "overwrite": args.overwrite,
        "dry_run": args.dry_run,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def annotation_task_name(task: str) -> str:
    """Return the task name used in the annotation file names (coatt for SA)."""
    return TASK_TO_ANN_NAME["sa" if task == "coatt" else task]


def label_column_for(task: str) -> str:
    """Return the pair-level label column for a task."""
    return TASK_TO_LABEL_COLUMN["sa" if task == "coatt" else task]


def prompt_task_name(task: str) -> str:
    """Return the task name used by prompt templates."""
    return "sa" if task == "coatt" else task


def annotation_path(ann_root: Path, dataset: str, split: str, task: str) -> Path:
    """Return the annotation file of one dataset, split and task: the Parquet table, else the HDF5 file."""
    stem = f"{dataset}_{split}_{annotation_task_name(task)}_sampled"
    for suffix in (".parquet", ".h5"):
        if (ann_root / f"{stem}{suffix}").exists():
            return ann_root / f"{stem}{suffix}"
    raise FileNotFoundError(f"Annotation file not found: {ann_root / stem}.parquet (or .h5)")


def _cell_to_array(value: Any, dtype: str, width: int | None) -> np.ndarray:
    """Convert one nested-list Parquet cell to the numpy array stored in the HDF5 files."""
    if width is None:
        return np.asarray(value, dtype=dtype)
    rows = [np.asarray(item, dtype=dtype) for item in value]
    return np.stack(rows) if rows else np.zeros((0, width), dtype=dtype)


def read_parquet_annotations(path: Path) -> pd.DataFrame:
    """Read a Balanced-Subset Parquet table with the same cell types as the HDF5 files (numpy arrays)."""
    df = pd.read_parquet(path)
    for column, (dtype, width) in ANNOTATION_ARRAY_COLUMNS.items():
        if column in df.columns:
            df[column] = [_cell_to_array(value, dtype, width) for value in df[column]]
    return df


def load_annotations(ann_root: Path, dataset: str, split: str, task: str) -> pd.DataFrame:
    """Read one balanced-subset annotation file (Parquet or HDF5)."""
    ann_path = annotation_path(ann_root, dataset, split, task)
    if ann_path.suffix == ".parquet":
        return read_parquet_annotations(ann_path)
    try:
        return pd.read_hdf(ann_path, key="data")
    except ImportError as exc:
        raise RuntimeError(
            "Reading HDF5 with pandas requires PyTables. Install it with `pip install tables`."
        ) from exc


def sanitize_head_bboxes(head_bboxes: Any) -> np.ndarray:
    """Convert head bboxes to a 2D array clipped to the normalized range."""
    boxes = np.asarray(head_bboxes, dtype=float)
    if boxes.ndim == 1:
        boxes = boxes.reshape(1, -1)
    if boxes.shape[-1] != 4:
        raise ValueError(f"Expected head_bboxes with 4 columns, got shape {boxes.shape}.")
    return np.clip(boxes, 0.0, 1.0)


def normalize_pairs(pairs: Any) -> np.ndarray:
    """Convert a pair container into a 2D array."""
    pair_array = np.asarray(pairs)
    if pair_array.ndim == 1 and len(pair_array) == 0:
        return pair_array.reshape(0, 2)
    if pair_array.ndim == 1:
        return pair_array.reshape(1, -1)
    return pair_array


def round_box(box: Sequence[float]) -> list[float]:
    """Return the normalized bbox with 6 decimals for metadata."""
    return [round(float(value), 6) for value in np.asarray(box, dtype=float).tolist()]


def format_box_qwen(box: Sequence[float]) -> list[int]:
    """Return the Qwen 0-1000 bbox for metadata."""
    return [int(round(float(value) * 1000)) for value in np.asarray(box, dtype=float).tolist()]


def format_box_for_prompt(box: Sequence[float]) -> list[int]:
    """Return Qwen coordinates for the prompt, rounded as in the paper data."""
    return [int(float(value) * 1000) for value in np.asarray(box, dtype=float).tolist()]


def find_box_for_pid(head_bboxes: np.ndarray, person_ids: np.ndarray, pid: int) -> np.ndarray:
    """Look up the head bbox for a person id."""
    matched_indices = np.where(person_ids == pid)[0]
    if len(matched_indices) == 0:
        raise ValueError(f"Cannot find head bbox for person id {pid}.")
    return head_bboxes[int(matched_indices[0])]


def build_pair_records(row: pd.Series, task: str) -> list[dict[str, Any]]:
    """Flatten an image-level row into pair-level records."""
    person_ids = np.asarray(row["person_ids"])
    pairs = normalize_pairs(row["pairs"])
    head_bboxes = sanitize_head_bboxes(row["head_bboxes"])

    records: list[dict[str, Any]] = []
    for pair_index, (pid_a, pid_b) in enumerate(pairs):
        box_a = find_box_for_pid(head_bboxes, person_ids, int(pid_a))
        box_b = find_box_for_pid(head_bboxes, person_ids, int(pid_b))

        # LAH labels are source->target; keep the direction convention of the paper data.
        if prompt_task_name(task) == "lah":
            pair_person_ids = [int(pid_b), int(pid_a)]
            pair_boxes = [round_box(box_b), round_box(box_a)]
        else:
            pair_person_ids = [int(pid_a), int(pid_b)]
            pair_boxes = [round_box(box_a), round_box(box_b)]

        records.append(
            {
                "pair_index": int(pair_index),
                "pair_person_ids": pair_person_ids,
                "pair_boxes": pair_boxes,
                "pair_boxes_qwen": [format_box_qwen(pair_boxes[0]), format_box_qwen(pair_boxes[1])],
            }
        )

    return records


def choose_template(rng: random.Random, items: Sequence[str]) -> tuple[int, str]:
    """Pick a template with the local RNG and return its index."""
    index = int(rng.randrange(len(items)))
    return index, items[index]


def replace_entity_placeholders(template: str, *, person_word: str | None, persons_word: str | None) -> str:
    """Replace person placeholders in a template."""
    if "<persons>" in template:
        template = template.replace("<persons>", persons_word or "people")
    if "<person>" in template:
        template = template.replace("<person>", person_word or "person")
    return template


def render_template(
    template: str,
    *,
    person_word: str | None = None,
    persons_word: str | None = None,
    **fields: str | list[int],
) -> str:
    """Render a prompt template, handling person/persons placeholders."""
    rendered = template.format(**fields)
    return replace_entity_placeholders(rendered, person_word=person_word, persons_word=persons_word)


def render_people_prompt(
    box1: Sequence[float],
    box2: Sequence[float],
    *,
    rng: random.Random,
    persons_word: str,
) -> tuple[str, int]:
    """Render the joint description of two people."""
    template_index, template = choose_template(rng, TWO_PERSON_TEMPLATES)
    prompt = render_template(
        template,
        box1_fmt=format_box_for_prompt(box1),
        box2_fmt=format_box_for_prompt(box2),
        persons_word=persons_word,
    )
    return prompt, template_index


def render_person_prompt(box: Sequence[float], *, rng: random.Random, person_word: str) -> tuple[str, int]:
    """Render the description of one person."""
    template_index, template = choose_template(rng, ONE_PERSON_TEMPLATES)
    prompt = render_template(template, box_fmt=format_box_for_prompt(box), person_word=person_word)
    return prompt, template_index


def render_social_prompt(
    task: str,
    box1: Sequence[float],
    box2: Sequence[float],
    *,
    rng: random.Random,
) -> tuple[str, dict[str, Any]]:
    """Build the question and template metadata for one social gaze pair."""
    prompt_task = prompt_task_name(task)
    if prompt_task not in TASK_TO_PROMPT_TEMPLATES:
        raise ValueError(f"Unsupported social gaze task: {task}")

    _, persons_word = choose_template(rng, PERSONS_EXPRESSIONS)
    _, person1_word = choose_template(rng, PERSON_EXPRESSIONS)
    _, person2_word = choose_template(rng, PERSON_EXPRESSIONS)
    people_prompt, people_template_index = render_people_prompt(box1, box2, rng=rng, persons_word=persons_word)
    person1_prompt, person1_template_index = render_person_prompt(box1, rng=rng, person_word=person1_word)
    person2_prompt, person2_template_index = render_person_prompt(box2, rng=rng, person_word=person2_word)
    question_template_index, question_template = choose_template(rng, TASK_TO_PROMPT_TEMPLATES[prompt_task])

    prompt = render_template(
        question_template,
        people_prompt=people_prompt,
        pair_reference=f"these two {persons_word}",
        person1_prompt=person1_prompt,
        person2_prompt=person2_prompt,
    )
    question_metadata = {
        "question_template_index": question_template_index,
        "people_template_index": people_template_index,
        "person1_template_index": person1_template_index,
        "person2_template_index": person2_template_index,
        "persons_word": persons_word,
        "person1_word": person1_word,
        "person2_word": person2_word,
        "pair_direction": "source->target" if prompt_task == "lah" else "bidirectional",
    }
    return prompt, question_metadata


def build_metadata(
    dataset: str,
    split: str,
    task: str,
    pair_record: dict[str, Any],
    label: int,
    question_metadata: dict[str, Any],
) -> dict[str, Any]:
    """Build ShareGPT sample metadata."""
    return {
        "mode": "social_pair",
        "dataset": dataset,
        "split": split,
        "task": task,
        "label": int(label),
        "pair_index": int(pair_record["pair_index"]),
        "pair_person_ids": pair_record["pair_person_ids"],
        "pair_boxes": pair_record["pair_boxes"],
        "pair_boxes_qwen": pair_record["pair_boxes_qwen"],
        "question_metadata": question_metadata,
    }


def build_image_path(dataset: str, row_path: str, image_roots: dict[str, str]) -> str:
    """Resolve the final image path with the optional image root."""
    image_root = image_roots.get(dataset, "")
    if image_root:
        return str(Path(image_root) / row_path)
    return row_path


def generate_conversation(img_path: str, question: str, label: int, metadata: dict[str, Any]) -> dict[str, Any]:
    """Build one ShareGPT conversation."""
    return {
        "conversations": [
            {
                "from": "human",
                "value": f"<image>{question}",
            },
            {
                "from": "gpt",
                "value": f'[{{"label": {int(label)}}}]',
            },
        ],
        "images": [img_path],
        "metadata": metadata,
    }


def iter_rows(df: pd.DataFrame, max_rows: int | None) -> Iterable[tuple[int, pd.Series]]:
    """Optionally limit the number of annotation rows (for smoke tests)."""
    if max_rows is not None:
        df = df.head(max_rows)
    return df.iterrows()


def generate_samples_for_table(
    df: pd.DataFrame,
    *,
    dataset: str,
    split: str,
    task: str,
    image_roots: dict[str, str],
    rng: random.Random,
    max_rows: int | None,
    max_samples: int | None,
) -> list[dict[str, Any]]:
    """Generate all QA samples for the current dataset/split/task from the sampled DataFrame."""
    label_column = label_column_for(task)
    conversations: list[dict[str, Any]] = []
    total_rows = min(len(df), max_rows or len(df))

    for _, row in tqdm(iter_rows(df, max_rows), total=total_rows, desc=f"{dataset}-{split}-{task}"):
        img_path = build_image_path(dataset, str(row["path"]), image_roots)
        pair_records = build_pair_records(row, task=task)
        labels = np.asarray(row[label_column]).tolist()

        if len(pair_records) != len(labels):
            raise ValueError(
                f"Pair/label length mismatch for {dataset}-{split}-{task}: "
                f"{len(pair_records)} pairs vs {len(labels)} labels."
            )

        for pair_record, raw_label in zip(pair_records, labels):
            label = int(float(raw_label))
            question, question_metadata = render_social_prompt(
                task,
                pair_record["pair_boxes"][0],
                pair_record["pair_boxes"][1],
                rng=rng,
            )
            metadata = build_metadata(
                dataset=dataset,
                split=split,
                task=task,
                pair_record=pair_record,
                label=label,
                question_metadata=question_metadata,
            )
            conversations.append(generate_conversation(img_path, question, label, metadata))

            if max_samples is not None and len(conversations) >= max_samples:
                return conversations

    return conversations


def output_path_for(output_dir: Path, dataset: str, split: str, task: str) -> Path:
    """Build the ShareGPT JSON output path."""
    return output_dir / f"{dataset}_{split}_{task}_qwen_sharegpt_meta.json"


def save_json(path: Path, data: list[dict[str, Any]], overwrite: bool) -> None:
    """Save the JSON file; existing outputs are not overwritten by default."""
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {path}. Pass --overwrite to replace it.")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


def run_generation(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Run QA generation for every dataset/split/task combination."""
    datasets = expand_choices(args.dataset, DATASETS)
    splits = expand_choices(args.split, SPLITS)
    tasks = expand_tasks(args.task, coatt_output_name=args.coatt_output_name)
    rng = random.Random(args.seed)
    image_roots = {
        "vat": args.vat_image_root,
        "childplay": args.childplay_image_root,
    }
    print_config(args, datasets=datasets, splits=splits, tasks=tasks)

    summaries: list[dict[str, Any]] = []
    for dataset in datasets:
        for split in splits:
            for task in tasks:
                df = load_annotations(args.ann_root, dataset=dataset, split=split, task=task)
                output_path = output_path_for(args.output_dir, dataset=dataset, split=split, task=task)

                if args.dry_run:
                    print(
                        f"[DRY RUN] {dataset}_{split}_{task}: "
                        f"read {annotation_path(args.ann_root, dataset, split, task)} "
                        f"rows={len(df)} -> {output_path}"
                    )
                    continue

                samples = generate_samples_for_table(
                    df,
                    dataset=dataset,
                    split=split,
                    task=task,
                    image_roots=image_roots,
                    rng=rng,
                    max_rows=args.max_rows,
                    max_samples=args.max_samples,
                )
                save_json(output_path, samples, overwrite=args.overwrite)
                summary = {
                    "dataset": dataset,
                    "split": split,
                    "task": task,
                    "samples": len(samples),
                    "output": str(output_path),
                }
                summaries.append(summary)
                print(json.dumps(summary, ensure_ascii=False, indent=2))

    return summaries


def main() -> int:
    """Command-line entry point."""
    args = parse_args()
    try:
        run_generation(args)
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
