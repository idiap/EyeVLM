# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

from .gazefollow_grid_models import GridCell, GridSize, GroundTruthSample, Point, SampleErrors


def sample_errors(prediction: Point, sample: GroundTruthSample) -> SampleErrors:
    distances = [math.hypot(prediction.x - point.x, prediction.y - point.y) for point in sample.points]
    pred_x = prediction.x - sample.head_center.x
    pred_y = prediction.y - sample.head_center.y
    gt_x = sample.mean_point.x - sample.head_center.x
    gt_y = sample.mean_point.y - sample.head_center.y
    denominator = math.hypot(pred_x, pred_y) * math.hypot(gt_x, gt_y)
    cosine = 0.0 if denominator == 0.0 else min(1.0, max(-1.0, (pred_x * gt_x + pred_y * gt_y) / denominator))
    return SampleErrors(
        dist_to_avg=math.hypot(prediction.x - sample.mean_point.x, prediction.y - sample.mean_point.y),
        avg_dist=sum(distances) / len(distances),
        min_dist=min(distances),
        ang_err=math.degrees(math.acos(cosine)),
    )


def mean_errors(errors: Sequence[SampleErrors]) -> SampleErrors | None:
    if not errors:
        return None
    count = len(errors)
    return SampleErrors(
        dist_to_avg=sum(item.dist_to_avg for item in errors) / count,
        avg_dist=sum(item.avg_dist for item in errors) / count,
        min_dist=sum(item.min_dist for item in errors) / count,
        ang_err=sum(item.ang_err for item in errors) / count,
    )


def modal_cells(cells: Sequence[GridCell]) -> frozenset[GridCell]:
    counts = Counter(cells)
    maximum = max(counts.values())
    return frozenset(cell for cell, count in counts.items() if count == maximum)


def adjacent_cell_count(target: GridCell, grid_size: GridSize) -> int:
    size = int(grid_size)
    rows = 1 + int(target.row > 0) + int(target.row < size - 1)
    columns = 1 + int(target.column > 0) + int(target.column < size - 1)
    return rows * columns
