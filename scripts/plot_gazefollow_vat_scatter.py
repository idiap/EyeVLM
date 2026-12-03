#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Plot paper Figure 1: GazeFollow Avg L2 vs. VAT social gaze mean F1 (data from Table 4)."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path


def ensure_writable_mpl_config_dir() -> None:
    """Set a writable matplotlib cache dir to avoid warnings under a read-only home."""
    if not os.environ.get("XDG_CACHE_HOME"):
        xdg_cache_dir = Path(tempfile.gettempdir()) / "eyevlm-cache"
        xdg_cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["XDG_CACHE_HOME"] = str(xdg_cache_dir)

    if os.environ.get("MPLCONFIGDIR"):
        return

    default_config_dir = Path.home() / ".config" / "matplotlib"
    if default_config_dir.exists() and os.access(default_config_dir, os.W_OK):
        return

    fallback_dir = Path(tempfile.gettempdir()) / "matplotlib"
    fallback_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(fallback_dir)


ensure_writable_mpl_config_dir()

import matplotlib


matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch


@dataclass(frozen=True, slots=True)
class ModelMetric:
    """Metrics of one model on GazeFollow and VAT."""

    method_name: str
    gaze_avg_l2: float
    f1_lah: float
    f1_laeo: float
    f1_sa: float

    @property
    def macro_f1(self) -> float:
        """Macro F1 as the mean F1 over the three VAT tasks."""
        return (self.f1_lah + self.f1_laeo + self.f1_sa) / 3.0


DEFAULT_MODEL_METRICS: tuple[ModelMetric, ...] = (
    # MTGS SG metrics match paper Table 4: LAH/LAEO from postprocess, SA from the decoder.
    ModelMetric(method_name="MTGS-DINO-static", gaze_avg_l2=0.096, f1_lah=0.847, f1_laeo=0.902, f1_sa=0.817),
    ModelMetric(
        method_name="ChatGPT-5.4-Thinking",
        gaze_avg_l2=0.164,
        f1_lah=0.769,
        f1_laeo=0.879,
        f1_sa=0.717,
    ),
    ModelMetric(
        method_name="Gemini-3.1-Pro-Preview",
        gaze_avg_l2=0.131,
        f1_lah=0.802,
        f1_laeo=0.850,
        f1_sa=0.726,
    ),
    ModelMetric(method_name="InternVL3.5-38B", gaze_avg_l2=0.183, f1_lah=0.694, f1_laeo=0.767, f1_sa=0.655),
    ModelMetric(
        method_name="Qwen3-VL-32B-Instruct",
        gaze_avg_l2=0.175,
        f1_lah=0.690,
        f1_laeo=0.832,
        f1_sa=0.685,
    ),
    ModelMetric(
        method_name="Qwen3-VL-8B-Instruct",
        gaze_avg_l2=0.211,
        f1_lah=0.706,
        f1_laeo=0.804,
        f1_sa=0.628,
    ),
    ModelMetric(method_name="Qwen3-VL-8B-Instruct†", gaze_avg_l2=0.109, f1_lah=0.802, f1_laeo=0.883, f1_sa=0.716),
)

DEFAULT_OUTPUT_PREFIX = "outputs/figures/fig1_gazefollow_vat_scatter"

X_AXIS_LABEL = "GFo Distance Error ↓"
Y_AXIS_LABEL = "SG Average F1 Score ↑"
ZERO_SHOT_NAME = "Qwen3-VL-8B-Instruct"
FINETUNED_NAME = "Qwen3-VL-8B-Instruct†"
# Data coordinates (start -> end) of the "better" arrow, pointing to the upper left.
BETTER_ARROW_START = (0.215, 0.800)
BETTER_ARROW_END = (0.180, 0.848)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Scatter plot of GazeFollow Avg L2 vs. VAT Macro F1.")
    parser.add_argument(
        "--records_json",
        type=str,
        default=None,
        help=(
            "Optional JSON file path; content must be "
            "[{'method_name': str, 'gaze_avg_l2': float, 'f1_lah': float, 'f1_laeo': float, 'f1_sa': float}, ...]."
        ),
    )
    parser.add_argument(
        "--output_prefix",
        type=str,
        default=DEFAULT_OUTPUT_PREFIX,
        help="Output prefix without extension; PNG, PDF and JSON are written.",
    )
    parser.add_argument(
        "--title",
        type=str,
        default="",
        help="Optional figure title. Usually empty for the paper (the LaTeX caption explains it).",
    )
    return parser.parse_args()


def load_model_metrics(records_json: str | None) -> list[ModelMetric]:
    """Load the default data or an external JSON file."""
    if records_json is None:
        return list(DEFAULT_MODEL_METRICS)

    records_path = Path(records_json)
    with records_path.open("r", encoding="utf-8") as handle:
        raw_records = json.load(handle)

    metrics: list[ModelMetric] = []
    for item in raw_records:
        metrics.append(
            ModelMetric(
                method_name=str(item["method_name"]),
                gaze_avg_l2=float(item["gaze_avg_l2"]),
                f1_lah=float(item["f1_lah"]),
                f1_laeo=float(item["f1_laeo"]),
                f1_sa=float(item["f1_sa"]),
            )
        )
    return metrics


def configure_academic_plot_style() -> None:
    """Set a plotting style suited to paper figures."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
            "axes.titlesize": 13,
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 9.5,
            "axes.linewidth": 1.1,
            "grid.linewidth": 0.7,
            "grid.alpha": 0.35,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
        }
    )


def metric_to_serializable_dict(record: ModelMetric) -> dict[str, float | str]:
    """Convert metric records into JSON records that include macro F1."""
    serialized = asdict(record)
    # Macro F1 is derived; write it to the JSON so it need not be recomputed by hand.
    serialized["macro_f1"] = record.macro_f1
    return serialized


def get_display_model_name(record: ModelMetric) -> str:
    """Return the model name shown in the figure, leaving the underlying data name unchanged."""
    if record.method_name == "Qwen3-VL-8B-Instruct†":
        return "Qwen3-VL-8B-Instruct†\n(FT)"
    return record.method_name


def annotate_model_name(
    axis: plt.Axes,
    record: ModelMetric,
    offset: tuple[float, float],
    horizontal_alignment: str,
) -> None:
    """Label a point with its model name, vertically centered on the point."""
    axis.annotate(
        get_display_model_name(record),
        xy=(record.gaze_avg_l2, record.macro_f1),
        xytext=offset,
        textcoords="offset points",
        ha=horizontal_alignment,
        va="center",
        multialignment="center",
        fontsize=9.5,
        color="#111827",
        bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none", "alpha": 0.86},
        clip_on=True,
    )


def add_finetune_trend_arrow(axis: plt.Axes, records: Sequence[ModelMetric]) -> None:
    """Draw a dashed arc from zero-shot to fine-tuned Qwen3-VL-8B, only if both are present."""
    by_name = {record.method_name: record for record in records}
    if ZERO_SHOT_NAME not in by_name or FINETUNED_NAME not in by_name:
        return
    start = by_name[ZERO_SHOT_NAME]
    end = by_name[FINETUNED_NAME]
    axis.add_patch(
        FancyArrowPatch(
            (start.gaze_avg_l2, start.macro_f1),
            (end.gaze_avg_l2, end.macro_f1),
            connectionstyle="arc3,rad=-0.2",
            arrowstyle="-|>",
            mutation_scale=14,
            linestyle=(0, (4, 3)),
            linewidth=1.4,
            color="#111827",
            shrinkA=7,
            shrinkB=7,
            zorder=2,
        )
    )


def add_better_direction_arrow(axis: plt.Axes) -> None:
    """Draw the arrow pointing to the upper left (lower error, higher F1)."""
    axis.add_patch(
        FancyArrowPatch(
            BETTER_ARROW_START,
            BETTER_ARROW_END,
            arrowstyle="-|>",
            mutation_scale=18,
            linewidth=1.8,
            color="#17a2b8",
            zorder=2,
        )
    )


def plot_gazefollow_vat_scatter(
    records: Sequence[ModelMetric],
    title: str = "",
) -> tuple[plt.Figure, plt.Axes]:
    """Draw the scatter plot with Avg L2 on x and Macro F1 on y."""
    if not records:
        raise ValueError("No data to plot; check the input records.")

    configure_academic_plot_style()

    avg_l2_values = [record.gaze_avg_l2 for record in records]
    macro_f1_values = [record.macro_f1 for record in records]
    colors = ["#1f4e79", "#7b3294", "#008837", "#b2182b", "#1b9e77", "#7570b3", "#d95f02"]

    figure, axis = plt.subplots(figsize=(7.6, 4.3))
    axis.scatter(
        avg_l2_values,
        macro_f1_values,
        s=68,
        c=colors[: len(records)],
        marker="o",
        edgecolors="#111827",
        linewidths=0.9,
        zorder=3,
    )

    # Manually offset nearby labels so they do not cover points or axes.
    label_layout = {
        "MTGS-DINO-static": {"offset": (8, 0), "ha": "left"},
        "ChatGPT-5.4-Thinking": {"offset": (8, -10), "ha": "left"},
        "Gemini-3.1-Pro-Preview": {"offset": (8, 12), "ha": "left"},
        "InternVL3.5-38B": {"offset": (-8, 0), "ha": "right"},
        "Qwen3-VL-32B-Instruct": {"offset": (8, 0), "ha": "left"},
        "Qwen3-VL-8B-Instruct": {"offset": (0, -18), "ha": "center"},
        "Qwen3-VL-8B-Instruct†": {"offset": (2, 18), "ha": "center"},
    }
    for record in records:
        layout = label_layout.get(record.method_name, {"offset": (8, 0), "ha": "left"})
        annotate_model_name(
            axis=axis,
            record=record,
            offset=layout["offset"],
            horizontal_alignment=layout["ha"],
        )

    add_finetune_trend_arrow(axis, records)
    add_better_direction_arrow(axis)

    axis.set_xlabel(X_AXIS_LABEL)
    axis.set_ylabel(Y_AXIS_LABEL)
    axis.grid(True, axis="both", linestyle="--")

    # Keep Avg L2 on the x axis with 0.230 as the upper bound.
    x_range = max(avg_l2_values) - min(avg_l2_values)
    left_x_padding = x_range * 0.10
    y_padding = (max(macro_f1_values) - min(macro_f1_values)) * 0.14
    axis.set_xlim(min(avg_l2_values) - left_x_padding, 0.230)
    axis.set_ylim(min(macro_f1_values) - y_padding, max(macro_f1_values) + y_padding)

    axis.spines["top"].set_visible(True)
    axis.spines["right"].set_visible(True)
    axis.margins(x=0.02, y=0.04)

    if title:
        axis.set_title(title)

    figure.tight_layout()
    return figure, axis


def save_outputs(
    records: Sequence[ModelMetric],
    figure: plt.Figure,
    output_prefix: str,
) -> dict[str, str]:
    """Save the figure together with the data used, for reproducibility."""
    output_prefix_path = Path(output_prefix)
    output_prefix_path.parent.mkdir(parents=True, exist_ok=True)

    png_path = output_prefix_path.with_suffix(".png")
    pdf_path = output_prefix_path.with_suffix(".pdf")
    json_path = output_prefix_path.with_suffix(".json")

    figure.savefig(png_path, dpi=400)
    figure.savefig(pdf_path, dpi=400)
    json_path.write_text(
        json.dumps(
            {
                "records": [metric_to_serializable_dict(record) for record in records],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "png_path": str(png_path),
        "pdf_path": str(pdf_path),
        "json_path": str(json_path),
    }


def print_final_configuration(args: argparse.Namespace, records: Sequence[ModelMetric]) -> None:
    """Print the effective configuration so the figure can be reproduced from logs."""
    print("Final plot configuration:")
    print(
        json.dumps(
            {
                "records_json": args.records_json,
                "output_prefix": args.output_prefix,
                "title": args.title,
                "records": [metric_to_serializable_dict(record) for record in records],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def main() -> None:
    """Run the script."""
    args = parse_args()
    records = load_model_metrics(args.records_json)
    print_final_configuration(args, records)

    figure, _ = plot_gazefollow_vat_scatter(
        records,
        title=args.title,
    )
    output_paths = save_outputs(
        records,
        figure,
        args.output_prefix,
    )
    plt.close(figure)

    print("Saved files:")
    print(json.dumps(output_paths, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
