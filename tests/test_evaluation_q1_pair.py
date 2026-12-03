# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

MODULE_PATH = REPO_ROOT / "evaluation" / "evaluation-SG-pair.py"
MODULE_SPEC = importlib.util.spec_from_file_location("evaluation_sg_pair", MODULE_PATH)
assert MODULE_SPEC is not None and MODULE_SPEC.loader is not None
evaluation_sg_pair = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(evaluation_sg_pair)

VIS_MODULE_PATH = REPO_ROOT / "evaluation" / "evaluation_pair_visualization.py"
VIS_MODULE_SPEC = importlib.util.spec_from_file_location("evaluation_pair_visualization_module", VIS_MODULE_PATH)
assert VIS_MODULE_SPEC is not None and VIS_MODULE_SPEC.loader is not None
evaluation_pair_visualization = importlib.util.module_from_spec(VIS_MODULE_SPEC)
VIS_MODULE_SPEC.loader.exec_module(evaluation_pair_visualization)


def _write_gt_json(path: Path, image_path: Path, task_name: str, labels: list[int]) -> None:
    records = []
    for idx, label in enumerate(labels):
        head1 = [100 + idx, 100, 300 + idx, 300]
        head2 = [600, 600 + idx, 800, 800 + idx]
        if task_name == "lah":
            prompt = (
                f"<image>There are people at {head1} and {head2}. "
                f"Does the person at {head1} look at the person at {head2}?"
            )
        elif task_name == "laeo":
            prompt = f"<image>Are the people at {head1} and {head2} looking at each other?"
        else:
            prompt = f"<image>Are the people at {head1} and {head2} sharing attention?"

        records.append(
            {
                "conversations": [
                    {"from": "human", "value": prompt},
                    {"from": "gpt", "value": json.dumps([{"label": label}])},
                ],
                "images": [str(image_path)],
            }
        )

    path.write_text(json.dumps(records), encoding="utf-8")


def _write_prediction_jsonl(path: Path, labels: list[float]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for idx, label in enumerate(labels):
            if idx % 2 == 0:
                predict = json.dumps([{"label": label}])
            else:
                predict = f"```json\n{json.dumps([{'label': label}])}\n```"
            file.write(json.dumps({"predict": predict}) + "\n")


def test_extract_unique_head_bboxes_deduplicates_repeated_boxes() -> None:
    prompt = (
        "<image>There are individuals at [110, 124, 232, 342] and [754, 121, 869, 324]. "
        "Does the subject whose head is enclosed by the bounding box [110, 124, 232, 342] "
        "appear to be looking at the subject whose head is enclosed by the bounding box [754, 121, 869, 324]?"
    )

    head1, head2 = evaluation_sg_pair.extract_unique_head_bboxes(prompt, 0, "dummy.json")

    assert np.allclose(head1, np.array([110, 124, 232, 342], dtype=np.float32))
    assert np.allclose(head2, np.array([754, 121, 869, 324], dtype=np.float32))


def test_load_ground_truth_normalizes_qwen_bboxes(tmp_path: Path) -> None:
    image_path = tmp_path / "sample.png"
    Image.new("RGB", (100, 100), (255, 255, 255)).save(image_path)

    gt_path = tmp_path / "childplay_test_laeo_qwen_sharegpt.json"
    gt_path.write_text(
        json.dumps(
            [
                {
                    "conversations": [
                        {
                            "from": "human",
                            "value": (
                                "<image>Are the people at [100, 200, 300, 400] and "
                                "[-50, 0, 500, 1000] looking at each other?"
                            ),
                        },
                        {"from": "gpt", "value": json.dumps([{"label": 1}])},
                    ],
                    "images": [str(image_path)],
                }
            ]
        ),
        encoding="utf-8",
    )

    _, head1_bboxes, head2_bboxes, gt_labels = evaluation_sg_pair.load_ground_truth(gt_path)

    assert np.allclose(head1_bboxes[0], np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32))
    assert np.allclose(head2_bboxes[0], np.array([0.0, 0.0, 0.5, 1.0], dtype=np.float32))
    assert gt_labels == [1]


def test_infer_bbox_coordinate_scale_detects_qwen_values_without_filename_hint() -> None:
    raw_bboxes = [
        np.array([100, 200, 300, 400], dtype=np.float32),
        np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32),
    ]

    coord_scale, reason = evaluation_sg_pair.infer_bbox_coordinate_scale(raw_bboxes, "predictions.json")

    assert coord_scale == 1000.0
    assert "Qwen-style" in reason


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (' [ {" label ": 1 }]', 1.0),
        (' [ {" label ": 0 . 9 9 }]', 0.99),
        ('```json\n [ {" label ": ▁ 0 }]\n```', 0.0),
        (' [ {" label ": 1 . 5 }]', 1.0),
    ],
)
def test_parse_prediction_score_normalizes_llava_whitespace_artifacts(text: str, expected: float) -> None:
    assert evaluation_sg_pair.parse_prediction_score(text) == pytest.approx(expected)


def test_parse_prediction_score_does_not_use_bbox_numbers_from_free_text() -> None:
    """Bbox numbers in explanation text are not parsed as the probability."""
    text = (
        "Based on the visual analysis, the woman on the left "
        "(bounding box [0.363, 0.037, 0.593, 0.445]) is looking at the man. "
        "### Social Gaze Label ###\n```"
    )

    assert evaluation_sg_pair.parse_prediction_score(text) is None


def test_parse_prediction_score_accepts_explicit_label_fallback() -> None:
    """Non-JSON output with an explicit label field is still parsed."""
    assert evaluation_sg_pair.parse_prediction_score("Social gaze label: 0.87") == pytest.approx(0.87)


def test_save_pair_visualizations_adds_arrow_only_for_lah(tmp_path: Path) -> None:
    image_path = tmp_path / "sample.png"
    Image.new("RGB", (100, 100), (255, 255, 255)).save(image_path)

    lah_record = evaluation_pair_visualization.PairVisualizationRecord(
        sample_index=0,
        image_path=str(image_path),
        head1_bbox=np.array([0.10, 0.10, 0.20, 0.20], dtype=np.float32),
        head2_bbox=np.array([0.80, 0.80, 0.90, 0.90], dtype=np.float32),
        pred_score=1.0,
        gt_label=1,
        task_name="lah",
    )
    sa_record = evaluation_pair_visualization.PairVisualizationRecord(
        sample_index=0,
        image_path=str(image_path),
        head1_bbox=np.array([0.10, 0.10, 0.20, 0.20], dtype=np.float32),
        head2_bbox=np.array([0.80, 0.80, 0.90, 0.90], dtype=np.float32),
        pred_score=1.0,
        gt_label=1,
        task_name="sa",
    )

    lah_dir = tmp_path / "lah_vis"
    sa_dir = tmp_path / "sa_vis"
    evaluation_pair_visualization.save_pair_visualizations([lah_record], str(lah_dir), num_samples=1)
    evaluation_pair_visualization.save_pair_visualizations([sa_record], str(sa_dir), num_samples=1)

    lah_image = Image.open(next(lah_dir.glob("*.png")))
    sa_image = Image.open(next(sa_dir.glob("*.png")))
    width, _ = lah_image.size
    right_panel_x = width // 2 + 50
    midpoint_y = 50

    assert lah_image.getpixel((right_panel_x, midpoint_y)) == (255, 0, 0)
    assert sa_image.getpixel((right_panel_x, midpoint_y)) == (255, 255, 255)


def test_evaluate_all_smoke(tmp_path: Path) -> None:
    gt_dir = tmp_path / "gt"
    pred_dir = tmp_path / "pred"
    output_dir = tmp_path / "metrics"
    vis_dir = tmp_path / "vis"
    gt_dir.mkdir()
    pred_dir.mkdir()

    image_path = tmp_path / "frame.png"
    Image.new("RGB", (128, 96), (255, 255, 255)).save(image_path)

    labels = [0, 1, 0, 1]
    for dataset_name in ("vat", "childplay"):
        for task_name in ("laeo", "lah", "sa"):
            gt_path = gt_dir / f"{dataset_name}_test_{task_name}_qwen_sharegpt.json"
            pred_path = pred_dir / f"experiment_{dataset_name}_{task_name}.jsonl"
            _write_gt_json(gt_path, image_path, task_name, labels)
            _write_prediction_jsonl(pred_path, [float(label) for label in labels])

    summary = evaluation_sg_pair.evaluate_all(
        pred_dir=pred_dir,
        gt_dir=gt_dir,
        output_dir=output_dir,
        vis_dir=vis_dir,
        num_vis=2,
    )

    for dataset_name in ("vat", "childplay"):
        for task_name in ("laeo", "lah", "sa"):
            task_key = f"{dataset_name}_{task_name}"
            metrics = summary["per_task"][task_key]
            assert metrics["precision"] == 1.0
            assert metrics["recall"] == 1.0
            assert metrics["f1"] == 1.0
            assert metrics["ap"] == 1.0
            assert metrics["num_visualizations_saved"] == 2
            assert (output_dir / f"{task_key}.json").exists()
            assert len(list((vis_dir / task_key).glob("*.png"))) == 2

    assert summary["overall_micro"]["precision"] == 1.0
    assert summary["overall_micro"]["recall"] == 1.0
    assert summary["overall_micro"]["f1"] == 1.0
    assert summary["overall_micro"]["ap"] == 1.0
    assert summary["overall_macro"]["precision"] == 1.0
    assert summary["overall_macro"]["recall"] == 1.0
    assert summary["overall_macro"]["f1"] == 1.0
    assert summary["overall_macro"]["ap"] == 1.0
    assert (output_dir / "summary.json").exists()


def test_evaluate_all_supports_dataset_and_task_filters(tmp_path: Path) -> None:
    gt_dir = tmp_path / "gt"
    pred_dir = tmp_path / "pred"
    output_dir = tmp_path / "metrics"
    vis_dir = tmp_path / "vis"
    gt_dir.mkdir()
    pred_dir.mkdir()

    image_path = tmp_path / "frame.png"
    Image.new("RGB", (128, 96), (255, 255, 255)).save(image_path)

    labels = [0, 1, 0, 1]
    for dataset_name in ("vat", "childplay"):
        for task_name in ("laeo", "lah", "sa"):
            gt_path = gt_dir / f"{dataset_name}_test_{task_name}_qwen_sharegpt.json"
            pred_path = pred_dir / f"experiment_{dataset_name}_{task_name}.jsonl"
            _write_gt_json(gt_path, image_path, task_name, labels)
            _write_prediction_jsonl(pred_path, [float(label) for label in labels])

    summary = evaluation_sg_pair.evaluate_all(
        pred_dir=pred_dir,
        gt_dir=gt_dir,
        output_dir=output_dir,
        vis_dir=vis_dir,
        num_vis=1,
        datasets=["vat"],
        tasks=["laeo", "sa"],
    )

    assert summary["datasets"] == ["vat"]
    assert summary["tasks"] == ["laeo", "sa"]
    assert set(summary["per_task"]) == {"vat_laeo", "vat_sa"}
    assert (output_dir / "vat_laeo.json").exists()
    assert (output_dir / "vat_sa.json").exists()
    assert not (output_dir / "childplay_laeo.json").exists()
    assert len(list((vis_dir / "vat_laeo").glob("*.png"))) == 1
    assert len(list((vis_dir / "vat_sa").glob("*.png"))) == 1


def test_evaluate_all_supports_gt_suffix(tmp_path: Path) -> None:
    gt_dir = tmp_path / "gt"
    pred_dir = tmp_path / "pred"
    output_dir = tmp_path / "metrics"
    vis_dir = tmp_path / "vis"
    gt_dir.mkdir()
    pred_dir.mkdir()

    image_path = tmp_path / "frame.png"
    Image.new("RGB", (128, 96), (255, 255, 255)).save(image_path)

    base_labels = [0, 0, 1, 1]
    meta_labels = [1, 1, 0, 0]
    _write_gt_json(gt_dir / "vat_test_laeo_qwen_sharegpt.json", image_path, "laeo", base_labels)
    _write_gt_json(gt_dir / "vat_test_laeo_qwen_sharegpt_meta.json", image_path, "laeo", meta_labels)
    _write_prediction_jsonl(pred_dir / "experiment_vat_laeo.jsonl", [float(label) for label in meta_labels])

    summary = evaluation_sg_pair.evaluate_all(
        pred_dir=pred_dir,
        gt_dir=gt_dir,
        gt_suffix="_meta",
        output_dir=output_dir,
        vis_dir=vis_dir,
        num_vis=2,
        datasets=["vat"],
        tasks=["laeo"],
    )

    metrics = summary["per_task"]["vat_laeo"]
    assert metrics["gt_json"].endswith("vat_test_laeo_qwen_sharegpt_meta.json")
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["ap"] == 1.0
    assert summary["gt_suffix"] == "_meta"


def test_evaluate_all_supports_gt_split_val(tmp_path: Path) -> None:
    gt_dir = tmp_path / "gt"
    pred_dir = tmp_path / "pred"
    output_dir = tmp_path / "metrics"
    vis_dir = tmp_path / "vis"
    gt_dir.mkdir()
    pred_dir.mkdir()

    image_path = tmp_path / "frame.png"
    Image.new("RGB", (128, 96), (255, 255, 255)).save(image_path)

    labels = [1, 0, 1, 0]
    _write_gt_json(gt_dir / "vat_val_laeo_qwen_sharegpt_meta.json", image_path, "laeo", labels)
    _write_prediction_jsonl(
        pred_dir / "experiment_vat_val_laeo_qwen_sharegpt.jsonl", [float(label) for label in labels]
    )

    summary = evaluation_sg_pair.evaluate_all(
        pred_dir=pred_dir,
        gt_dir=gt_dir,
        gt_split="val",
        gt_suffix="_meta",
        output_dir=output_dir,
        vis_dir=vis_dir,
        num_vis=1,
        datasets=["vat"],
        tasks=["laeo"],
    )

    metrics = summary["per_task"]["vat_laeo"]
    assert metrics["gt_json"].endswith("vat_val_laeo_qwen_sharegpt_meta.json")
    assert metrics["pred_json"].endswith("experiment_vat_val_laeo_qwen_sharegpt.jsonl")
    assert metrics["f1"] == 1.0
    assert summary["gt_split"] == "val"
    assert summary["gt_suffix"] == "_meta"


def test_parse_args_accepts_comma_separated_filters() -> None:
    args = evaluation_sg_pair.parse_args(
        [
            "--pred_dir",
            "outputs/evaluation/sg_pair_predictions",
            "--datasets",
            "vat,childplay",
            "--tasks",
            "laeo,sa",
        ]
    )

    assert args.datasets == ["vat", "childplay"]
    assert args.tasks == ["laeo", "sa"]


def test_parse_args_accepts_gt_suffix() -> None:
    args = evaluation_sg_pair.parse_args(
        [
            "--pred_dir",
            "outputs/evaluation/sg_pair_predictions",
            "--gt_suffix",
            "_meta",
        ]
    )

    assert args.gt_suffix == "_meta"


def test_parse_args_accepts_gt_split_val() -> None:
    args = evaluation_sg_pair.parse_args(
        [
            "--pred_dir",
            "outputs/evaluation/sg_pair_predictions",
            "--gt_split",
            "val",
        ]
    )

    assert args.gt_split == "val"
