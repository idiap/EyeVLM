# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Dataset files behind the paper results: registry consistency (fast) and content hashes (slow)."""

import hashlib
import json
import os
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_MANIFEST = json.loads((REPO_ROOT / "data" / "data_manifest.json").read_text(encoding="utf-8"))
DATASET_INFO = json.loads((REPO_ROOT / "data" / "dataset_info.json").read_text(encoding="utf-8"))
ARTIFACT_ROOT = Path(os.environ.get("EYEVLM_ARTIFACT_ROOT", "artifacts"))
ROWS = DATA_MANIFEST["datasets"]


def test_data_manifest_matches_dataset_info() -> None:
    assert len({row["dataset"] for row in ROWS}) == len(ROWS)
    for row in ROWS:
        assert DATASET_INFO[row["dataset"]] == row["dataset_info"], row["dataset"]
        assert row["dataset_info"]["file_name"] == row["file"]
        assert row["split"] in {"train", "val", "test"}


def test_social_gaze_test_counts_match_table5() -> None:
    rows = {row["dataset"]: row["rows"] for row in ROWS}
    # Table 5 lists ordered positive/negative pairs; the test files hold both, so rows = 2 x positives.
    expected = {"vat": {"lah": 4736, "laeo": 1874, "sa": 1958}, "childplay": {"lah": 2198, "laeo": 426, "sa": 538}}
    for dataset, tasks in expected.items():
        for task, positives in tasks.items():
            assert rows[f"{dataset}_test_{task}_qwen_sharegpt_meta"] == 2 * positives


@pytest.mark.slow
@pytest.mark.parametrize("row", ROWS, ids=[row["dataset"] for row in ROWS])
def test_dataset_file_hash(row: dict) -> None:
    path = ARTIFACT_ROOT / "data" / row["file"]
    if not path.exists():
        pytest.skip(f"not reachable: {path}")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
