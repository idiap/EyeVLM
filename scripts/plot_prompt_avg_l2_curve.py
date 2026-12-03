#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Plot paper-style dual-axis curves of prompt variants on GF and SG metrics."""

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


@dataclass(frozen=True, slots=True)
class PromptMetric:
    """GF and SG metrics of one prompt."""

    prompt_name: str
    gaze_avg_l2: float
    f1_lah: float
    f1_laeo: float
    f1_sa: float


DEFAULT_PROMPT_METRICS: tuple[PromptMetric, ...] = (
    PromptMetric(prompt_name="PrBase", gaze_avg_l2=0.326, f1_lah=0.699, f1_laeo=0.794, f1_sa=0.630),
    PromptMetric(prompt_name="PrCoTBase", gaze_avg_l2=0.261, f1_lah=0.691, f1_laeo=0.749, f1_sa=0.608),
    PromptMetric(prompt_name="PrCoTStruct", gaze_avg_l2=0.229, f1_lah=0.695, f1_laeo=0.768, f1_sa=0.633),
    PromptMetric(prompt_name="PrInContext-CoT", gaze_avg_l2=0.215, f1_lah=0.643, f1_laeo=0.756, f1_sa=0.538),
)

# GF Avg L2 values: final Table 1 (reproducible rerun); SG F1 values unchanged.
DEFAULT_OUTPUT_PREFIX = "outputs/figures/prompt_avg_l2_curve"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Paper-style dual-axis plot of prompt name vs. GF/SG metrics.")
    parser.add_argument(
        "--records_json",
        type=str,
        default=None,
        help=(
            "Optional JSON file path; content must be "
            "[{'prompt_name': str, 'gaze_avg_l2': float, 'f1_lah': float, 'f1_laeo': float, 'f1_sa': float}, ...]."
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


def load_prompt_metrics(records_json: str | None) -> list[PromptMetric]:
    """Load the default data or an external JSON file."""
    if records_json is None:
        return list(DEFAULT_PROMPT_METRICS)

    records_path = Path(records_json)
    with records_path.open("r", encoding="utf-8") as handle:
        raw_records = json.load(handle)

    metrics: list[PromptMetric] = []
    for item in raw_records:
        metrics.append(
            PromptMetric(
                prompt_name=str(item["prompt_name"]),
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
            "axes.titlesize": 14,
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


def add_grouped_legend(left_axis: plt.Axes, left_line: object, right_lines: Sequence[object]) -> None:
    """Split the legend into two columns: Distance Error on the left, the three F1 metrics on the right."""
    avg_l2_legend = left_axis.legend(
        [left_line],
        [left_line.get_label()],
        loc="upper center",
        bbox_to_anchor=(0.36, 0.965),
        frameon=False,
        handlelength=2.4,
    )
    left_axis.add_artist(avg_l2_legend)

    left_axis.legend(
        right_lines,
        [line.get_label() for line in right_lines],
        loc="upper center",
        bbox_to_anchor=(0.64, 1.02),
        ncol=1,
        frameon=False,
        handlelength=2.4,
        labelspacing=0.45,
    )


def plot_prompt_gf_sg_metrics(
    records: Sequence[PromptMetric],
    title: str = "",
) -> tuple[plt.Figure, plt.Axes, plt.Axes]:
    """Draw GF distance error and SG F1 on two y axes."""
    if not records:
        raise ValueError("No data to plot; check the filters.")

    configure_academic_plot_style()

    prompt_names = [record.prompt_name for record in records]
    gaze_avg_l2_values = [record.gaze_avg_l2 for record in records]
    social_gaze_series = {
        r"$\mathrm{F1}_{\mathrm{LAH}}$": {
            "values": [record.f1_lah for record in records],
            "color": "#1B9E77",
            "marker": "s",
        },
        r"$\mathrm{F1}_{\mathrm{LAEO}}$": {
            "values": [record.f1_laeo for record in records],
            "color": "#66A61E",
            "marker": "D",
        },
        r"$\mathrm{F1}_{\mathrm{SA}}$": {
            "values": [record.f1_sa for record in records],
            "color": "#A6D854",
            "marker": "^",
        },
    }
    x_positions = list(range(len(records)))

    figure, left_axis = plt.subplots(figsize=(7.6, 4.3))
    right_axis = left_axis.twinx()

    left_line = left_axis.plot(
        x_positions,
        gaze_avg_l2_values,
        color="#1f4e79",
        linewidth=2.2,
        marker="o",
        markersize=7.0,
        markerfacecolor="white",
        markeredgecolor="#1f4e79",
        markeredgewidth=1.8,
        label="Distance Error",
    )[0]

    right_lines = []
    for series_name, series_config in social_gaze_series.items():
        series_values = series_config["values"]
        line = right_axis.plot(
            x_positions,
            series_values,
            color=series_config["color"],
            linewidth=1.9,
            marker=series_config["marker"],
            markersize=6.2,
            markerfacecolor="white",
            markeredgecolor=series_config["color"],
            markeredgewidth=1.5,
            label=series_name,
        )[0]
        right_lines.append(line)

    left_axis.set_xticks(x_positions)
    left_axis.set_xticklabels(prompt_names, rotation=0, ha="center")
    left_axis.set_xlabel("Prompt Variant")
    left_axis.set_ylabel("Distance Error ↓")
    right_axis.set_ylabel("F1 Score ↑")

    left_axis.set_ylim(min(gaze_avg_l2_values) - 0.02, max(gaze_avg_l2_values) + 0.035)
    all_f1_values = [value for series_config in social_gaze_series.values() for value in series_config["values"]]
    right_axis.set_ylim(min(all_f1_values) - 0.035, max(all_f1_values) + 0.055)

    left_axis.grid(True, axis="y", linestyle="--")
    right_axis.grid(False)

    left_axis.spines["top"].set_visible(True)
    right_axis.spines["top"].set_visible(True)
    left_axis.spines["right"].set_visible(False)
    right_axis.spines["right"].set_visible(True)
    right_axis.spines["left"].set_visible(False)
    left_axis.margins(x=0.05)
    right_axis.margins(x=0.05)

    add_grouped_legend(left_axis, left_line, right_lines)

    if title:
        left_axis.set_title(title)

    figure.tight_layout()
    return figure, left_axis, right_axis


def save_outputs(
    records: Sequence[PromptMetric],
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
                "records": [asdict(record) for record in records],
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


def main() -> None:
    """Run the script."""
    args = parse_args()
    records = load_prompt_metrics(args.records_json)
    figure, _, _ = plot_prompt_gf_sg_metrics(
        records,
        title=args.title,
    )
    output_paths = save_outputs(
        records,
        figure,
        args.output_prefix,
    )
    plt.close(figure)

    print("Final plot configuration:")
    print(
        json.dumps(
            {
                "records": [asdict(record) for record in records],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    print("Saved files:")
    print(json.dumps(output_paths, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
