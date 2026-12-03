# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Build the Table 4 VAT social gaze 1K test files (500 positive + 500 negative pairs per task).

    python scripts/prepare_1k_subset_data.py --output_dir <dir> [--data_dir data] [--tasks laeo lah sa]

For each task, the rows of data/vat_test_<task>_qwen_sharegpt_meta.json listed in
data/EyeVLM-Data/VQA/1k_subsets/vat_sg_random_pos500_neg500_seed42_<task>.json (EyeVLM-Data) are written, in the split's order, to
--output_dir as vat_test_<task>_qwen_sharegpt_meta_1k.json together with their dataset_info.json. Each row keeps its
row number in the full test file as metadata.source_index; image paths are made absolute (they are relative to
--data_dir in the source files).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


SPLITS_DIR = Path(__file__).resolve().parents[1] / "data/EyeVLM-Data/VQA/1k_subsets"


def subset_rows(rows: list[dict], indices: list[int], data_dir: Path) -> list[dict]:
    """Rows of ``rows`` at ``indices`` (in that order), with ``metadata.source_index`` set and absolute image paths."""
    out = []
    for index in indices:
        row = dict(rows[index])
        row["metadata"] = {**(row.get("metadata") or {}), "source_index": index}
        row["images"] = [str((data_dir / path).resolve()) for path in row.get("images") or []]
        out.append(row)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--splits_dir", default=str(SPLITS_DIR))
    parser.add_argument("--tasks", nargs="+", default=["laeo", "lah", "sa"])
    args = parser.parse_args()
    print("Final configuration:", json.dumps(vars(args), indent=2))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_info = {}
    for task in args.tasks:
        source = Path(args.data_dir) / f"vat_test_{task}_qwen_sharegpt_meta.json"
        split = json.loads((Path(args.splits_dir) / f"vat_sg_random_pos500_neg500_seed42_{task}.json").read_text())
        rows = subset_rows(
            json.loads(source.read_text(encoding="utf-8")), split["source_indices"], Path(args.data_dir)
        )
        name = f"{source.stem}_1k"
        (output_dir / f"{name}.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        dataset_info[name] = {
            "file_name": f"{name}.json",
            "formatting": "sharegpt",
            "columns": {"messages": "conversations", "images": "images"},
        }
        print(f"{source} -> {output_dir / (name + '.json')} ({len(rows)} rows)")
    (output_dir / "dataset_info.json").write_text(json.dumps(dataset_info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
