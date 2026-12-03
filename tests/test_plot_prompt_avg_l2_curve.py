# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib


matplotlib.use("Agg")
from matplotlib.legend import Legend


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

MODULE_PATH = REPO_ROOT / "scripts" / "plot_prompt_avg_l2_curve.py"
MODULE_SPEC = importlib.util.spec_from_file_location("plot_prompt_avg_l2_curve", MODULE_PATH)
assert MODULE_SPEC is not None and MODULE_SPEC.loader is not None
plot_script = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = plot_script
MODULE_SPEC.loader.exec_module(plot_script)


def test_default_prompt_metrics_match_table_rows() -> None:
    records = list(plot_script.DEFAULT_PROMPT_METRICS)

    assert [record.prompt_name for record in records] == [
        "PrBase",
        "PrCoTBase",
        "PrCoTStruct",
        "PrInContext-CoT",
    ]
    assert [record.gaze_avg_l2 for record in records] == [0.326, 0.261, 0.229, 0.215]
    assert [record.f1_lah for record in records] == [0.699, 0.691, 0.695, 0.643]
    assert [record.f1_laeo for record in records] == [0.794, 0.749, 0.768, 0.756]
    assert [record.f1_sa for record in records] == [0.630, 0.608, 0.633, 0.538]


def test_save_outputs_creates_png_pdf_and_json(tmp_path: Path) -> None:
    records = [
        plot_script.PromptMetric(prompt_name="PrBase", gaze_avg_l2=0.332, f1_lah=0.699, f1_laeo=0.794, f1_sa=0.630),
        plot_script.PromptMetric(prompt_name="PrCoTBase", gaze_avg_l2=0.244, f1_lah=0.691, f1_laeo=0.749, f1_sa=0.608),
        plot_script.PromptMetric(
            prompt_name="PrInContext-CoT", gaze_avg_l2=0.215, f1_lah=0.643, f1_laeo=0.756, f1_sa=0.538
        ),
    ]

    figure, left_axis, right_axis = plot_script.plot_prompt_gf_sg_metrics(
        records,
        title="",
    )
    output_prefix = tmp_path / "paper_curve"
    output_paths = plot_script.save_outputs(
        records,
        figure,
        str(output_prefix),
    )
    figure.canvas.draw()

    assert Path(output_paths["png_path"]).exists()
    assert Path(output_paths["pdf_path"]).exists()
    assert Path(output_paths["json_path"]).exists()
    assert left_axis.get_xlabel() == "Prompt Variant"
    assert left_axis.get_ylabel() == "Distance Error ↓"
    assert right_axis.get_ylabel() == "F1 Score ↑"
    assert left_axis.spines["top"].get_visible() is True
    assert right_axis.spines["right"].get_visible() is True
    assert [tick.get_text() for tick in left_axis.get_xticklabels()] == [
        "PrBase",
        "PrCoTBase",
        "PrInContext-CoT",
    ]
    assert all(tick.get_rotation() == 0 for tick in left_axis.get_xticklabels())
    assert all(tick.get_ha() == "center" for tick in left_axis.get_xticklabels())
    assert len(left_axis.lines) == 1
    assert len(right_axis.lines) == 3
    legends = [child for child in left_axis.get_children() if isinstance(child, Legend)]
    legend_groups = [[text.get_text() for text in legend.get_texts()] for legend in legends]
    assert ["Distance Error"] in legend_groups
    assert [
        r"$\mathrm{F1}_{\mathrm{LAH}}$",
        r"$\mathrm{F1}_{\mathrm{LAEO}}$",
        r"$\mathrm{F1}_{\mathrm{SA}}$",
    ] in legend_groups
    legend_labels = [label for group in legend_groups for label in group]
    assert "Qwen3-VL-32B-Instruct" not in legend_labels
    assert "Qwen3-VL-8B-FT" not in legend_labels
    assert len(left_axis.texts) == 0
    assert len(right_axis.texts) == 0

    saved_json = json.loads(Path(output_paths["json_path"]).read_text(encoding="utf-8"))
    assert saved_json["records"][0] == {
        "prompt_name": "PrBase",
        "gaze_avg_l2": 0.332,
        "f1_lah": 0.699,
        "f1_laeo": 0.794,
        "f1_sa": 0.630,
    }
