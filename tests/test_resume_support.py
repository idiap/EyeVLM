# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from inference.common import (
    count_existing_predictions,
    flush_batch_predictions,
    open_prediction_file,
    setup_resume,
)


class TestCountExistingPredictions:
    def test_nonexistent_file(self, tmp_path: Path) -> None:
        assert count_existing_predictions(str(tmp_path / "no_such_file.jsonl")) == 0

    def test_empty_file(self, tmp_path: Path) -> None:
        f = tmp_path / "empty.jsonl"
        f.write_text("")
        assert count_existing_predictions(str(f)) == 0

    def test_counts_non_empty_lines(self, tmp_path: Path) -> None:
        f = tmp_path / "preds.jsonl"
        rows = [
            json.dumps({"prompt": "p1", "predict": "a1", "label": "l1"}),
            json.dumps({"prompt": "p2", "predict": "a2", "label": "l2"}),
            json.dumps({"prompt": "p3", "predict": "a3", "label": "l3"}),
        ]
        f.write_text("\n".join(rows) + "\n")
        assert count_existing_predictions(str(f)) == 3

    def test_ignores_blank_lines(self, tmp_path: Path) -> None:
        f = tmp_path / "preds.jsonl"
        f.write_text('{"a":1}\n\n{"b":2}\n  \n')
        assert count_existing_predictions(str(f)) == 2


class TestSetupResume:
    def test_fresh_start(self, tmp_path: Path) -> None:
        save = str(tmp_path / "new.jsonl")
        assert setup_resume(save, 100) == 0

    def test_partial_resume(self, tmp_path: Path) -> None:
        f = tmp_path / "partial.jsonl"
        lines = [json.dumps({"prompt": f"p{i}", "predict": f"a{i}", "label": f"l{i}"}) for i in range(30)]
        f.write_text("\n".join(lines) + "\n")
        result = setup_resume(str(f), 100)
        assert result == 30

    def test_all_complete(self, tmp_path: Path) -> None:
        f = tmp_path / "done.jsonl"
        lines = [json.dumps({"prompt": f"p{i}", "predict": f"a{i}", "label": f"l{i}"}) for i in range(50)]
        f.write_text("\n".join(lines) + "\n")
        result = setup_resume(str(f), 50)
        assert result == 50

    def test_more_than_total(self, tmp_path: Path) -> None:
        """If file has more lines than total_samples, clamp to total_samples."""
        f = tmp_path / "extra.jsonl"
        lines = [json.dumps({"prompt": f"p{i}", "predict": f"a{i}", "label": f"l{i}"}) for i in range(60)]
        f.write_text("\n".join(lines) + "\n")
        result = setup_resume(str(f), 50)
        assert result == 50


class TestOpenPredictionFile:
    def test_write_mode_when_fresh(self, tmp_path: Path) -> None:
        save = str(tmp_path / "out.jsonl")
        fh = open_prediction_file(save, resume_from=0)
        fh.write("line1\n")
        fh.close()
        assert Path(save).read_text() == "line1\n"

    def test_write_mode_truncates(self, tmp_path: Path) -> None:
        save = str(tmp_path / "out.jsonl")
        Path(save).write_text("old_data\n")
        fh = open_prediction_file(save, resume_from=0)
        fh.write("new_data\n")
        fh.close()
        assert Path(save).read_text() == "new_data\n"

    def test_append_mode_when_resuming(self, tmp_path: Path) -> None:
        save = str(tmp_path / "out.jsonl")
        Path(save).write_text("existing\n")
        fh = open_prediction_file(save, resume_from=5)
        fh.write("appended\n")
        fh.close()
        assert Path(save).read_text() == "existing\nappended\n"


class TestFlushBatchPredictions:
    def test_writes_correct_jsonl(self, tmp_path: Path) -> None:
        save = str(tmp_path / "out.jsonl")
        fh = open(save, "w", encoding="utf-8")
        flush_batch_predictions(
            fh,
            prompts=["p1", "p2"],
            preds=["a1", "a2"],
            labels=["l1", "l2"],
            metadata_list=[{"head_bbox": [0, 0, 1, 1]}, None],
        )
        fh.close()
        lines = Path(save).read_text().strip().split("\n")
        assert len(lines) == 2
        row1 = json.loads(lines[0])
        assert row1["prompt"] == "p1"
        assert row1["predict"] == "a1"
        assert row1["label"] == "l1"
        assert row1["head_bbox"] == [0, 0, 1, 1]
        row2 = json.loads(lines[1])
        assert "head_bbox" not in row2

    def test_with_prompt_field_value(self, tmp_path: Path) -> None:
        save = str(tmp_path / "out.jsonl")
        fh = open(save, "w", encoding="utf-8")
        flush_batch_predictions(
            fh,
            prompts=["original_prompt"],
            preds=["a1"],
            labels=["l1"],
            metadata_list=[None],
            prompt_field_value="system_prompt_name",
        )
        fh.close()
        row = json.loads(Path(save).read_text().strip())
        assert row["prompt"] == "system_prompt_name"

    def test_multiple_flushes_append(self, tmp_path: Path) -> None:
        save = str(tmp_path / "out.jsonl")
        fh = open(save, "w", encoding="utf-8")
        flush_batch_predictions(
            fh,
            prompts=["p1"],
            preds=["a1"],
            labels=["l1"],
            metadata_list=[None],
        )
        flush_batch_predictions(
            fh,
            prompts=["p2"],
            preds=["a2"],
            labels=["l2"],
            metadata_list=[None],
        )
        fh.close()
        lines = Path(save).read_text().strip().split("\n")
        assert len(lines) == 2


class TestResumeIntegration:
    """Test the full resume workflow: write partial → resume → complete."""

    def test_resume_workflow(self, tmp_path: Path) -> None:
        save = str(tmp_path / "predictions.jsonl")
        total = 10

        # First run: write 4 predictions
        resume_from = setup_resume(save, total)
        assert resume_from == 0
        fh = open_prediction_file(save, resume_from=resume_from)
        for i in range(4):
            flush_batch_predictions(
                fh,
                prompts=[f"prompt_{i}"],
                preds=[f"pred_{i}"],
                labels=[f"label_{i}"],
                metadata_list=[None],
            )
        fh.close()
        assert count_existing_predictions(save) == 4

        # Second run: resume from 4
        resume_from = setup_resume(save, total)
        assert resume_from == 4
        fh = open_prediction_file(save, resume_from=resume_from)
        for i in range(4, total):
            flush_batch_predictions(
                fh,
                prompts=[f"prompt_{i}"],
                preds=[f"pred_{i}"],
                labels=[f"label_{i}"],
                metadata_list=[None],
            )
        fh.close()
        assert count_existing_predictions(save) == total

        # Third run: should skip all
        resume_from = setup_resume(save, total)
        assert resume_from == total

        # Verify content integrity
        with open(save, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        assert len(rows) == total
        for i, row in enumerate(rows):
            assert row["prompt"] == f"prompt_{i}"
            assert row["predict"] == f"pred_{i}"
            assert row["label"] == f"label_{i}"
