#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Aggregate repeated stochastic GazeFollow predictions (paper Table 8: Best-of-N / Average-of-N).

Run ``r`` of the same model is sampled with temperature > 0. For each prefix ``N`` of the run list
(``1 = [r01]``, ``2 = [r01, r02]``, ...), two per-sample aggregations are evaluated:

* ``best``: keep the prediction closest to the averaged GT gaze point (oracle upper bound).
* ``average``: average the predicted coordinates of the first ``N`` runs.

Loading and metrics reuse ``evaluation/evaluation-q1.py`` so the numbers follow the paper protocol.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np


EVAL_DIR = Path(__file__).resolve().parent
AGGREGATION_MODES = ("best", "average")


def _load_q1_module():
    """Import ``evaluation-q1.py`` (hyphenated file name) as a module."""
    if str(EVAL_DIR) not in sys.path:
        sys.path.insert(0, str(EVAL_DIR))
    spec = importlib.util.spec_from_file_location("evaluation_q1", EVAL_DIR / "evaluation-q1.py")
    if spec is None or spec.loader is None:
        raise ImportError("Failed to load evaluation-q1.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def valid_gt_mean(gt_points: np.ndarray) -> np.ndarray | None:
    """Return the mean of valid GT points, ignoring (-1, -1) placeholders, or None if none are valid."""
    valid = gt_points[~((gt_points[:, 0] == -1) & (gt_points[:, 1] == -1))]
    if len(valid) == 0:
        return None
    return valid.mean(axis=0)


def aggregate_predictions(
    run_points: Sequence[Sequence[np.ndarray]],
    gt_points_list: Sequence[np.ndarray],
    mode: str,
) -> list[np.ndarray]:
    """Combine per-run predictions into one prediction per sample.

    Args:
        run_points: ``run_points[r][i]`` is the predicted point of run ``r`` for sample ``i``.
        gt_points_list: GT points per sample, shape ``[K, 2]`` each.
        mode: ``"best"`` (closest to averaged GT) or ``"average"`` (coordinate mean).

    Returns:
        One aggregated prediction per sample.
    """
    if mode not in AGGREGATION_MODES:
        raise ValueError(f"Unsupported mode: {mode}. Choose from {AGGREGATION_MODES}.")
    num_samples = len(gt_points_list)
    if any(len(points) != num_samples for points in run_points):
        raise ValueError("Every run must have one prediction per GT sample.")

    aggregated: list[np.ndarray] = []
    for index in range(num_samples):
        candidates = np.stack([np.asarray(points[index], dtype=np.float64) for points in run_points])
        if mode == "average":
            aggregated.append(candidates.mean(axis=0))
            continue
        gt_avg = valid_gt_mean(gt_points_list[index])
        if gt_avg is None:
            aggregated.append(candidates[0])
            continue
        distances = np.linalg.norm(candidates - gt_avg, axis=1)
        aggregated.append(candidates[int(np.argmin(distances))])
    return aggregated


def evaluate_sampling(gt_json: str, pred_jsonls: Sequence[str], num_runs: int, mode: str) -> dict[str, float]:
    """Evaluate the first ``num_runs`` prediction files with the given aggregation mode."""
    if num_runs < 1 or num_runs > len(pred_jsonls):
        raise ValueError(f"num_runs must be in [1, {len(pred_jsonls)}], got {num_runs}.")
    q1 = _load_q1_module()
    with contextlib.redirect_stdout(io.StringIO()):
        _, gt_points_list, gt_head_bboxes, _ = q1.load_gt_data(gt_json, "qwen")
        run_points = [q1.load_predictions(path)[0] for path in pred_jsonls[:num_runs]]
    head_centers = [np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]) for b in gt_head_bboxes]
    aggregated = aggregate_predictions(run_points, gt_points_list, mode)
    return q1.compute_gazefollow_metrics(aggregated, gt_points_list, head_centers)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gt_json", required=True, help="GazeFollow test GT (sharegpt JSON).")
    parser.add_argument("--pred_jsonl", nargs="+", required=True, help="Run prediction files in run order.")
    parser.add_argument("--num_runs", type=int, nargs="+", default=[1, 2, 4, 8, 16], help="Prefix sizes N.")
    parser.add_argument("--modes", nargs="+", default=list(AGGREGATION_MODES), choices=AGGREGATION_MODES)
    parser.add_argument("--output", default=None, help="Optional JSON file for the results.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run the aggregation and print (and optionally save) the metrics."""
    args = parse_args(argv)
    print("Final configuration:")
    print(json.dumps(vars(args), indent=2))
    results = {
        mode: {str(n): evaluate_sampling(args.gt_json, args.pred_jsonl, n, mode) for n in args.num_runs}
        for mode in args.modes
    }
    print(json.dumps(results, indent=2))
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
