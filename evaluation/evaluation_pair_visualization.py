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

import numpy as np
from PIL import Image, ImageDraw, ImageFont


BOX_COLOR = (255, 0, 0)
GT_COLOR = (0, 170, 0)
LABEL_BG_COLOR = (0, 0, 0)


@dataclass(slots=True)
class PairVisualizationRecord:
    sample_index: int
    image_path: str
    head1_bbox: np.ndarray
    head2_bbox: np.ndarray
    pred_score: float
    gt_label: int
    task_name: str


def build_pair_visualization_records(
    image_paths: Sequence[str],
    head1_bboxes: Sequence[np.ndarray],
    head2_bboxes: Sequence[np.ndarray],
    pred_scores: Sequence[float],
    gt_labels: Sequence[int],
    task_name: str,
) -> list[PairVisualizationRecord]:
    """Bundle aligned pairwise evaluation outputs into drawable records."""
    total = min(
        len(image_paths),
        len(head1_bboxes),
        len(head2_bboxes),
        len(pred_scores),
        len(gt_labels),
    )

    records: list[PairVisualizationRecord] = []
    for idx in range(total):
        records.append(
            PairVisualizationRecord(
                sample_index=idx,
                image_path=image_paths[idx],
                head1_bbox=np.asarray(head1_bboxes[idx], dtype=np.float32),
                head2_bbox=np.asarray(head2_bboxes[idx], dtype=np.float32),
                pred_score=float(pred_scores[idx]),
                gt_label=int(gt_labels[idx]),
                task_name=task_name,
            )
        )

    return records


def save_pair_visualizations(
    records: Sequence[PairVisualizationRecord],
    output_dir: str,
    num_samples: int = 100,
) -> int:
    """Render evenly spaced pairwise evaluation samples and save them to disk."""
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

        original_draw = ImageDraw.Draw(original_image)
        _draw_bbox(original_draw, record.head1_bbox, width, height, BOX_COLOR, line_width)
        _draw_bbox(original_draw, record.head2_bbox, width, height, BOX_COLOR, line_width)

        annotated_image = original_image.copy()
        draw = ImageDraw.Draw(annotated_image)
        _draw_bbox(draw, record.head1_bbox, width, height, BOX_COLOR, line_width)
        _draw_bbox(draw, record.head2_bbox, width, height, BOX_COLOR, line_width)

        if record.task_name.lower() == "lah":
            start = _bbox_center(record.head1_bbox, width, height)
            end = _bbox_center(record.head2_bbox, width, height)
            _draw_arrow(draw, start, end, BOX_COLOR, line_width, arrow_size)

        _draw_corner_label(draw, annotated_image.size, _format_pred_score(record.pred_score), BOX_COLOR, "left")
        _draw_corner_label(draw, annotated_image.size, str(int(record.gt_label)), GT_COLOR, "right")

        merged_image = Image.new("RGB", (width * 2, height))
        merged_image.paste(original_image, (0, 0))
        merged_image.paste(annotated_image, (width, 0))

        image_stem = os.path.splitext(os.path.basename(record.image_path))[0]
        output_path = os.path.join(output_dir, f"{rank:03d}_idx_{record.sample_index:05d}_{image_stem}.png")
        merged_image.save(output_path)
        saved_count += 1

    return saved_count


def evenly_spaced_indices(total_count: int, num_samples: int) -> list[int]:
    """Sample indices that are evenly distributed over the full dataset."""
    if total_count <= 0 or num_samples <= 0:
        return []

    if total_count <= num_samples:
        return list(range(total_count))

    return [((2 * i + 1) * total_count) // (2 * num_samples) for i in range(num_samples)]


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


def _draw_bbox(
    draw: ImageDraw.ImageDraw,
    bbox: np.ndarray,
    width: int,
    height: int,
    color: tuple[int, int, int],
    line_width: int,
) -> None:
    x1, y1, x2, y2 = _clip_bbox_to_image(bbox, width, height)
    draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)


def _clip_bbox_to_image(bbox: np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    clipped = np.asarray(bbox, dtype=np.float32).copy()
    clipped[0::2] = np.clip(clipped[0::2], 0.0, 1.0)
    clipped[1::2] = np.clip(clipped[1::2], 0.0, 1.0)
    clipped[0::2] *= max(width - 1, 0)
    clipped[1::2] *= max(height - 1, 0)

    x1, y1, x2, y2 = clipped.tolist()
    left = int(round(min(x1, x2)))
    right = int(round(max(x1, x2)))
    top = int(round(min(y1, y2)))
    bottom = int(round(max(y1, y2)))
    return left, top, right, bottom


def _bbox_center(bbox: np.ndarray, width: int, height: int) -> tuple[float, float]:
    left, top, right, bottom = _clip_bbox_to_image(bbox, width, height)
    return (left + right) / 2.0, (top + bottom) / 2.0


def _format_pred_score(score: float) -> str:
    rounded = round(float(score))
    if abs(float(score) - rounded) < 1e-8 and rounded in (0, 1):
        return str(int(rounded))
    return f"{float(score):.3f}"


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
    """Scale the corner-label font so the rendered label is about 1/10 of image height."""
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
