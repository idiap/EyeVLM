#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

r"""Evaluate full-test predictions on the Table 4 1K subsets.

Table 4 compares every model on 1,000 samples: the first 1,000 GazeFollow test samples, and for VAT social gaze
500 positive + 500 negative pairs per task (index files for both in EyeVLM-Data, ``data/EyeVLM-Data/VQA/1k_subsets/``). Open and fine-tuned
models were run on the full test sets; this script restricts their predictions to the subset and scores them with the repository
evaluators. API models were run on the subsets directly (see REPRODUCE.md).

Examples:
    # zero-shot gaze following (one query, evaluation-q1.py)
    python evaluation/evaluate_1k_subset.py --type q1 --gt data/gazefollow_test_coord_qwen_sharegpt.json \\
        --pred outputs/<run>.jsonl
    # fine-tuned gaze point query (evaluation-q2.py)
    python evaluation/evaluate_1k_subset.py --type q2_gaze --gt data/gazefollow_test_coord_qwen_gaze_sharegpt.json \\
        --pred outputs/<run>.jsonl
    # social gaze, one task
    python evaluation/evaluate_1k_subset.py --type sg_pair --task lah --gt data/vat_test_lah_qwen_sharegpt_meta.json \\
        --pred outputs/<run>/vat_test_lah_qwen_sharegpt.jsonl
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = REPO_ROOT / "evaluation"
SUBSETS_DIR = REPO_ROOT / "data/EyeVLM-Data/VQA/1k_subsets"
SG_THRESHOLD = 0.5


def load_eval_module(filename: str) -> Any:
    """Import an evaluation script by file name (several use hyphens)."""
    if str(EVAL_DIR) not in sys.path:
        sys.path.insert(0, str(EVAL_DIR))
    module_name = "subset_eval_" + Path(filename).stem.replace("-", "_")
    spec = importlib.util.spec_from_file_location(module_name, EVAL_DIR / filename)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {filename}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def write_head_jsonl(source: Path, target: Path, max_rows: int) -> Path:
    """Copy the first ``max_rows`` JSONL rows of ``source`` to ``target``."""
    with source.open(encoding="utf-8") as reader, target.open("w", encoding="utf-8") as writer:
        for index, line in enumerate(reader):
            if index >= max_rows:
                break
            writer.write(line)
    return target


def write_subset_files(gt: Path, pred: Path, indices: list[int], workdir: Path) -> tuple[Path, Path]:
    """Write GT/prediction files restricted to ``indices`` (in the given order)."""
    gt_rows = json.loads(gt.read_text(encoding="utf-8"))
    pred_rows = pred.read_text(encoding="utf-8").splitlines()
    gt_subset = workdir / f"subset_gt_{gt.stem}.json"
    pred_subset = workdir / f"subset_pred_{pred.stem}.jsonl"
    gt_subset.write_text(json.dumps([gt_rows[i] for i in indices]), encoding="utf-8")
    pred_subset.write_text("\n".join(pred_rows[i] for i in indices) + "\n", encoding="utf-8")
    return gt_subset, pred_subset


def evaluate_q1(spec: dict[str, Any], workdir: Path) -> dict[str, float]:
    """Zero-shot gaze following (``evaluation-q1.py``) on the first N samples."""
    q1 = load_eval_module("evaluation-q1.py")
    pred = write_head_jsonl(Path(spec["pred"]), workdir / f"head_{Path(spec['pred']).name}", spec["max_samples"])
    metrics = q1.evaluate(spec["gt"], str(pred), dataset=spec["dataset"], vis_dir=str(workdir / "q1_vis"), num_vis=0)
    return {key: float(value) for key, value in metrics.items()}


def evaluate_q2_gaze(spec: dict[str, Any], workdir: Path) -> dict[str, float]:
    """Fine-tuned gaze-point query (``evaluation-q2.py`` ``evaluate_gaze``) on the first N samples."""
    q2 = load_eval_module("evaluation-q2.py")
    pred = write_head_jsonl(Path(spec["pred"]), workdir / f"head_{Path(spec['pred']).name}", spec["max_samples"])
    metrics = q2.evaluate_gaze(spec["gt"], str(pred), dataset=spec["dataset"])
    return {key: float(value) for key, value in metrics.items()}


def evaluate_sg_pair(spec: dict[str, Any], workdir: Path) -> dict[str, float]:
    """Social gaze pair classification (``evaluation-SG-pair.py`` ``evaluate_task``) on an index subset."""
    sg = load_eval_module("evaluation-SG-pair.py")
    indices = json.loads(Path(spec["indices"]).read_text(encoding="utf-8"))["source_indices"]
    gt, pred = write_subset_files(Path(spec["gt"]), Path(spec["pred"]), indices, workdir)
    task_result, _, y_scores = sg.evaluate_task(
        dataset_name=spec["dataset"],
        task_name=spec["task"],
        gt_json_path=gt,
        pred_json_path=pred,
        vis_dir=workdir / "sg_vis",
        num_vis=0,
    )
    metrics = {key: float(task_result[key]) for key in ("precision", "recall", "f1", "ap")}
    metrics["positive_rate"] = float(np.mean(y_scores > SG_THRESHOLD)) if len(y_scores) else -1.0
    metrics["num_pos"] = float(task_result["num_pos"])
    metrics["num_neg"] = float(task_result["num_neg"])
    return metrics


EVALUATORS = {"q1": evaluate_q1, "q2_gaze": evaluate_q2_gaze, "sg_pair": evaluate_sg_pair}


def build_spec(args: argparse.Namespace) -> dict:
    """Collect the evaluation inputs from the CLI arguments (paths relative to the working directory)."""
    spec = {"type": args.type, "dataset": args.dataset, "gt": args.gt, "pred": args.pred}
    if args.type == "sg_pair":
        if not args.task:
            raise SystemExit("--task is required for --type sg_pair")
        spec["task"] = args.task
        spec["indices"] = args.indices or str(SUBSETS_DIR / f"vat_sg_random_pos500_neg500_seed42_{args.task}.json")
    else:
        spec["max_samples"] = args.first
    return spec


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--type", choices=sorted(EVALUATORS), required=True)
    parser.add_argument("--gt", required=True, help="Full test-set ground-truth JSON.")
    parser.add_argument("--pred", required=True, help="Full test-set prediction JSONL (same row order as --gt).")
    parser.add_argument("--dataset", default=None, help="gazefollow (default for q1/q2_gaze) or vat (sg_pair).")
    parser.add_argument("--task", choices=("lah", "laeo", "sa"), help="Social gaze task (sg_pair only).")
    parser.add_argument("--first", type=int, default=1000, help="Gaze following: evaluate the first N samples.")
    parser.add_argument("--indices", help="Social gaze: index file (default: the paper split of --task).")
    args = parser.parse_args(argv)
    if args.dataset is None:
        args.dataset = "vat" if args.type == "sg_pair" else "gazefollow"
    spec = build_spec(args)
    print("Final configuration:", json.dumps({**vars(args), "spec": spec}, indent=2))
    with tempfile.TemporaryDirectory(prefix="eyevlm_1k_") as workdir:
        metrics = EVALUATORS[args.type](spec, Path(workdir))
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
