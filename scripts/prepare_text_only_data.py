# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Build the text-only social gaze test files of the blind baselines (Table 11).

    python scripts/prepare_text_only_data.py --output_dir <dir> [--data_dir data] [--dataset vat] [--tasks laeo lah sa]

For each task, data/<dataset>_test_<task>_qwen_sharegpt_meta.json is copied without its images: the `images` field is
removed and the leading <image> token of the user turns is dropped. The files and their dataset_info.json are
written to --output_dir as <dataset>_test_<task>_qwen_sharegpt_meta_text_only.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def text_only_rows(rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        row = {k: v for k, v in row.items() if k != "images"}
        row["conversations"] = [
            {**turn, "value": turn["value"].removeprefix("<image>")} if turn.get("from") == "human" else turn
            for turn in row["conversations"]
        ]
        out.append(row)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--dataset", default="vat")
    parser.add_argument("--tasks", nargs="+", default=["laeo", "lah", "sa"])
    args = parser.parse_args()
    print("Final configuration:", json.dumps(vars(args), indent=2))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_info = {}
    for task in args.tasks:
        source = Path(args.data_dir) / f"{args.dataset}_test_{task}_qwen_sharegpt_meta.json"
        name = f"{source.stem}_text_only"
        rows = text_only_rows(json.loads(source.read_text(encoding="utf-8")))
        assert all("images" not in r and not r["conversations"][0]["value"].startswith("<image>") for r in rows)
        (output_dir / f"{name}.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        dataset_info[name] = {
            "file_name": f"{name}.json",
            "formatting": "sharegpt",
            "columns": {"messages": "conversations"},
        }
        print(f"{source} -> {output_dir / (name + '.json')} ({len(rows)} rows)")
    (output_dir / "dataset_info.json").write_text(json.dumps(dataset_info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
