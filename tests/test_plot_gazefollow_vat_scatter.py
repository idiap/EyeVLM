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

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

MODULE_PATH = REPO_ROOT / "scripts" / "plot_gazefollow_vat_scatter.py"
MODULE_SPEC = importlib.util.spec_from_file_location("plot_gazefollow_vat_scatter", MODULE_PATH)
assert MODULE_SPEC is not None and MODULE_SPEC.loader is not None
plot_script = importlib.util.module_from_spec(MODULE_SPEC)
sys.modules[MODULE_SPEC.name] = plot_script
MODULE_SPEC.loader.exec_module(plot_script)


def test_default_model_metrics_match_merged_table() -> None:
    records = list(plot_script.DEFAULT_MODEL_METRICS)

    assert [record.method_name for record in records] == [
        "MTGS-DINO-static",
        "ChatGPT-5.4-Thinking",
        "Gemini-3.1-Pro-Preview",
        "InternVL3.5-38B",
        "Qwen3-VL-32B-Instruct",
        "Qwen3-VL-8B-Instruct",
        "Qwen3-VL-8B-Instruct†",
    ]
    assert [record.gaze_avg_l2 for record in records] == [0.096, 0.164, 0.131, 0.183, 0.175, 0.211, 0.109]
    assert (records[-1].f1_lah, records[-1].f1_laeo, records[-1].f1_sa) == (0.802, 0.883, 0.716)
    assert (records[0].f1_lah, records[0].f1_laeo, records[0].f1_sa) == (0.847, 0.902, 0.817)
    assert [round(record.macro_f1, 3) for record in records] == [0.855, 0.788, 0.793, 0.705, 0.736, 0.713, 0.800]


def test_load_model_metrics_from_json_and_save_outputs(tmp_path: Path) -> None:
    records_json = tmp_path / "records.json"
    records_json.write_text(
        json.dumps(
            [
                {
                    "method_name": "MTGS-DINO-static",
                    "gaze_avg_l2": 0.096,
                    "f1_lah": 0.847,
                    "f1_laeo": 0.902,
                    "f1_sa": 0.817,
                },
                {
                    "method_name": "Qwen3-VL-8B-Instruct†",
                    "gaze_avg_l2": 0.109,
                    "f1_lah": 0.802,
                    "f1_laeo": 0.883,
                    "f1_sa": 0.716,
                },
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    records = plot_script.load_model_metrics(str(records_json))
    figure, axis = plot_script.plot_gazefollow_vat_scatter(records, title="")
    output_paths = plot_script.save_outputs(records, figure, str(tmp_path / "scatter"))
    figure.canvas.draw()

    assert Path(output_paths["png_path"]).exists()
    assert Path(output_paths["pdf_path"]).exists()
    assert Path(output_paths["json_path"]).exists()
    assert axis.get_xlabel() == "GFo Distance Error ↓"
    assert axis.get_ylabel() == "SG Average F1 Score ↑"
    assert axis.get_title() == ""
    assert axis.spines["top"].get_visible() is True
    assert axis.spines["right"].get_visible() is True
    assert [text.get_text() for text in axis.texts] == ["MTGS-DINO-static", "Qwen3-VL-8B-Instruct†\n(FT)"]
    assert axis.texts[1]._get_multialignment() == "center"
    assert round(axis.get_xlim()[1], 3) == 0.230
    scatter_offsets = axis.collections[0].get_offsets()
    assert round(float(scatter_offsets[0][0]), 3) == 0.096
    assert round(float(scatter_offsets[0][1]), 3) == 0.855

    saved_json = json.loads(Path(output_paths["json_path"]).read_text(encoding="utf-8"))
    assert saved_json["records"][0]["method_name"] == "MTGS-DINO-static"
    assert round(saved_json["records"][0]["macro_f1"], 3) == 0.855
    assert round(saved_json["records"][1]["macro_f1"], 3) == 0.800


def test_default_plot_draws_finetune_trend_and_better_arrows() -> None:
    records = list(plot_script.DEFAULT_MODEL_METRICS)
    figure, axis = plot_script.plot_gazefollow_vat_scatter(records, title="")
    figure.canvas.draw()

    # Two arrows: the dashed zero-shot -> fine-tuned arrow, and the "better" direction arrow.
    assert len(axis.patches) == 2
    assert len(axis.texts) == len(records)


def test_trend_arrow_skipped_without_both_qwen8b_records() -> None:
    records = [record for record in plot_script.DEFAULT_MODEL_METRICS if record.method_name != "Qwen3-VL-8B-Instruct"]
    figure, axis = plot_script.plot_gazefollow_vat_scatter(records, title="")

    assert len(axis.patches) == 1
