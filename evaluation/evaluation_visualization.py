# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

import math
import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont


PRED_COLOR = (255, 0, 0)
GT_COLOR = (0, 170, 0)
LABEL_BG_COLOR = (0, 0, 0)


@dataclass(slots=True)
class VisualizationRecord:
    sample_index: int
    image_path: str
    head_bbox: np.ndarray
    pred_gaze_point: Optional[np.ndarray]
    gt_gaze_point: Optional[np.ndarray]
    pred_inout: float
    gt_inout: float


def resolve_gt_image_path(image_path: str, gt_json_path: str | os.PathLike[str]) -> str:
    """Resolve a GT image path; released data stores paths relative to the data directory (the GT file's folder)."""
    if not image_path or os.path.isabs(image_path):
        return image_path
    candidate = os.path.join(os.path.dirname(os.path.abspath(str(gt_json_path))), image_path)
    return candidate if os.path.isfile(candidate) else image_path


def default_visualization_dir(output_path: str | None, fallback_path: str) -> str:
    """Build the default directory used to save evaluation visualizations."""
    base_path = output_path or fallback_path
    stem, _ = os.path.splitext(base_path)
    return f"{stem}_vis"


def evenly_spaced_indices(total_count: int, num_samples: int) -> list[int]:
    """Sample indices that are evenly distributed over the full dataset."""
    if total_count <= 0 or num_samples <= 0:
        return []

    if total_count <= num_samples:
        return list(range(total_count))

    return [((2 * i + 1) * total_count) // (2 * num_samples) for i in range(num_samples)]


def reduce_visualization_point(point_or_points: object) -> Optional[np.ndarray]:
    """Convert a single point or multiple GT points into one normalized point."""
    if point_or_points is None:
        return None

    points = np.asarray(point_or_points, dtype=np.float32)
    if points.ndim == 1:
        if points.shape[0] < 2:
            return None
        return np.clip(points[:2], 0.0, 1.0)

    if points.ndim == 2 and points.shape[1] >= 2:
        valid_points = points[~((points[:, 0] == -1) & (points[:, 1] == -1))]
        if len(valid_points) == 0:
            return None
        return np.clip(valid_points.mean(axis=0), 0.0, 1.0)

    return None


def build_visualization_records(
    image_paths: Sequence[str],
    head_bboxes: Sequence[np.ndarray],
    gt_gaze_points: Sequence[object],
    pred_gaze_points: Sequence[np.ndarray],
    gt_inouts: Sequence[float],
    pred_inouts: Sequence[float],
) -> list[VisualizationRecord]:
    """Bundle aligned evaluation outputs into drawable records."""
    total = min(
        len(image_paths),
        len(head_bboxes),
        len(gt_gaze_points),
        len(pred_gaze_points),
        len(gt_inouts),
        len(pred_inouts),
    )
    records: list[VisualizationRecord] = []
    for idx in range(total):
        records.append(
            VisualizationRecord(
                sample_index=idx,
                image_path=image_paths[idx],
                head_bbox=np.asarray(head_bboxes[idx], dtype=np.float32),
                pred_gaze_point=reduce_visualization_point(pred_gaze_points[idx]),
                gt_gaze_point=reduce_visualization_point(gt_gaze_points[idx]),
                pred_inout=float(pred_inouts[idx]),
                gt_inout=float(gt_inouts[idx]),
            )
        )

    return records


def build_gaze_only_visualization_records(
    image_paths: Sequence[str],
    head_bboxes: Sequence[np.ndarray],
    gt_gaze_points: Sequence[object],
    pred_gaze_points: Sequence[np.ndarray],
) -> list[VisualizationRecord]:
    """Bundle aligned gaze-only outputs into drawable records."""
    total = min(
        len(image_paths),
        len(head_bboxes),
        len(gt_gaze_points),
        len(pred_gaze_points),
    )
    records: list[VisualizationRecord] = []
    for idx in range(total):
        records.append(
            VisualizationRecord(
                sample_index=idx,
                image_path=image_paths[idx],
                head_bbox=np.asarray(head_bboxes[idx], dtype=np.float32),
                pred_gaze_point=reduce_visualization_point(pred_gaze_points[idx]),
                gt_gaze_point=reduce_visualization_point(gt_gaze_points[idx]),
                pred_inout=0.0,
                gt_inout=0.0,
            )
        )

    return records


def save_visualizations(
    records: Sequence[VisualizationRecord],
    output_dir: str,
    num_samples: int = 100,
    show_inout_labels: bool = True,
) -> int:
    """Render evaluation samples and save them to disk."""
    indices = evenly_spaced_indices(len(records), num_samples)
    if not indices:
        return 0

    _reset_output_dir(output_dir)

    saved_count = 0
    for rank, record_idx in enumerate(indices):
        record = records[record_idx]
        if not record.image_path or not os.path.exists(record.image_path):
            print(f"[WARNING] Visualization image not found: {record.image_path}")
            continue

        with Image.open(record.image_path) as source_image:
            original_image = source_image.convert("RGB")

        width, height = original_image.size
        line_width = max(3, min(width, height) // 180)
        arrow_size = max(12, min(width, height) // 25)

        head_bbox = np.clip(record.head_bbox.astype(np.float32), 0.0, 1.0)
        x1 = int(round(head_bbox[0] * width))
        y1 = int(round(head_bbox[1] * height))
        x2 = int(round(head_bbox[2] * width))
        y2 = int(round(head_bbox[3] * height))
        original_draw = ImageDraw.Draw(original_image)
        original_draw.rectangle((x1, y1, x2, y2), outline=PRED_COLOR, width=line_width)

        annotated_image = original_image.copy()
        draw = ImageDraw.Draw(annotated_image)
        draw.rectangle((x1, y1, x2, y2), outline=PRED_COLOR, width=line_width)

        head_center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        if record.gt_gaze_point is not None:
            _draw_arrow(
                draw,
                head_center,
                _normalized_to_pixel(record.gt_gaze_point, width, height),
                GT_COLOR,
                line_width,
                arrow_size,
            )

        if record.pred_gaze_point is not None:
            _draw_arrow(
                draw,
                head_center,
                _normalized_to_pixel(record.pred_gaze_point, width, height),
                PRED_COLOR,
                line_width,
                arrow_size,
            )

        if show_inout_labels:
            _draw_corner_label(
                draw, annotated_image.size, str(_to_binary_label(record.pred_inout)), PRED_COLOR, "left"
            )
            _draw_corner_label(draw, annotated_image.size, str(_to_binary_label(record.gt_inout)), GT_COLOR, "right")

        merged_image = Image.new("RGB", (width * 2, height))
        merged_image.paste(original_image, (0, 0))
        merged_image.paste(annotated_image, (width, 0))

        image_stem = os.path.splitext(os.path.basename(record.image_path))[0]
        output_path = os.path.join(output_dir, f"{rank:03d}_idx_{record.sample_index:05d}_{image_stem}.png")
        merged_image.save(output_path)
        saved_count += 1

    return saved_count


def _reset_output_dir(output_dir: str) -> None:
    """Ensure the visualization directory exists and only contains current outputs."""
    if os.path.isdir(output_dir):
        for entry in os.scandir(output_dir):
            path = entry.path
            if entry.is_dir(follow_symlinks=False):
                shutil.rmtree(path)
            else:
                os.unlink(path)
        return

    if os.path.exists(output_dir):
        os.unlink(output_dir)

    os.makedirs(output_dir, exist_ok=True)


def _normalized_to_pixel(point: np.ndarray, width: int, height: int) -> tuple[float, float]:
    clipped_point = np.clip(np.asarray(point, dtype=np.float32), 0.0, 1.0)
    return float(clipped_point[0] * width), float(clipped_point[1] * height)


def _to_binary_label(value: float) -> int:
    clipped_value = float(np.clip(value, 0.0, 1.0))
    return int(clipped_value > 0.5)


def _load_font(font_size: int) -> ImageFont.ImageFont:
    font_candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
        "DejaVuSans-Bold.ttf",
    )
    for font_path in font_candidates:
        try:
            return ImageFont.truetype(font_path, font_size)
        except OSError:
            continue

    return ImageFont.load_default()


def _draw_corner_label(
    draw: ImageDraw.ImageDraw,
    image_size: tuple[int, int],
    text: str,
    color: tuple[int, int, int],
    side: str,
) -> None:
    width, height = image_size
    font = _load_corner_label_font(text, height)
    stroke_width = max(1, _font_size(font) // 18)
    margin = 12
    padding_x = max(8, _font_size(font) // 5)
    padding_y = max(4, _font_size(font) // 8)
    text_bbox = draw.textbbox((0, 0), text, font=font)
    text_width = text_bbox[2] - text_bbox[0]
    text_height = text_bbox[3] - text_bbox[1]
    rect_width = text_width + 2 * padding_x
    rect_height = text_height + 2 * padding_y

    if side == "right":
        rect_x1 = width - margin - rect_width
    else:
        rect_x1 = margin

    rect_y1 = margin
    rect_x2 = rect_x1 + rect_width
    rect_y2 = rect_y1 + rect_height
    draw.rectangle((rect_x1, rect_y1, rect_x2, rect_y2), fill=LABEL_BG_COLOR)
    draw.text(
        (rect_x1 + padding_x, rect_y1 + padding_y),
        text,
        fill=color,
        font=font,
        stroke_width=stroke_width,
        stroke_fill=color,
    )


def _load_corner_label_font(text: str, image_height: int) -> ImageFont.ImageFont:
    """Scale the corner-label font so the rendered digit is about 1/10 of image height."""
    target_height = max(18, round(image_height * 0.1))
    low = 12
    high = max(24, image_height)
    best_font = _load_font(low)
    best_diff = abs(_measure_text_height(best_font, text) - target_height)

    while low <= high:
        mid = (low + high) // 2
        font = _load_font(mid)
        text_height = _measure_text_height(font, text)
        diff = abs(text_height - target_height)
        if diff <= best_diff:
            best_font = font
            best_diff = diff

        if text_height < target_height:
            low = mid + 1
        else:
            high = mid - 1

    return best_font


def _measure_text_height(font: ImageFont.ImageFont, text: str) -> int:
    text_bbox = font.getbbox(text)
    return text_bbox[3] - text_bbox[1]


def _font_size(font: ImageFont.ImageFont) -> int:
    return int(getattr(font, "size", 18))


def _draw_arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    end: tuple[float, float],
    color: tuple[int, int, int],
    line_width: int,
    arrow_size: int,
) -> None:
    start_x, start_y = start
    end_x, end_y = end
    draw.line((start_x, start_y, end_x, end_y), fill=color, width=line_width)

    dx = end_x - start_x
    dy = end_y - start_y
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        radius = max(2, line_width)
        draw.ellipse((end_x - radius, end_y - radius, end_x + radius, end_y + radius), fill=color, outline=color)
        return

    angle = math.atan2(dy, dx)
    left = (
        end_x - arrow_size * math.cos(angle - math.pi / 6),
        end_y - arrow_size * math.sin(angle - math.pi / 6),
    )
    right = (
        end_x - arrow_size * math.cos(angle + math.pi / 6),
        end_y - arrow_size * math.sin(angle + math.pi / 6),
    )
    draw.polygon((end, left, right), fill=color)
