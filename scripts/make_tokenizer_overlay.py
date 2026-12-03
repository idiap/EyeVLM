# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Make a model directory that uses another tokenizer_config.json, without copying the weights.

    python scripts/make_tokenizer_overlay.py --model saves/Qwen/<model>/merged/<run> \
        --tokenizer_config external_refs/Qwen/Qwen3-VL-8B-Instruct/tokenizer_config.json --output <dir>

The output directory links every file of the model directory except tokenizer_config.json, which is copied from
--tokenizer_config. The fine-tuned GazeFollow models were evaluated this way (Tables 2, 4, 7, 9): their merged
checkpoints carry a different tokenizer configuration than the base model, and evaluating them without the base
configuration gives different numbers. An existing output directory made by this script is replaced.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


MARKER = ".tokenizer_overlay"


def make_overlay(model: str, tokenizer_config: str, output: str) -> Path:
    source = Path(model).resolve()
    override = Path(tokenizer_config)
    target = Path(output)
    if not source.is_dir():
        raise SystemExit(f"ERROR: model directory not found: {model}")
    if not override.is_file():
        raise SystemExit(f"ERROR: tokenizer config not found: {tokenizer_config}")
    if target.exists():
        if not (target / MARKER).exists():
            raise SystemExit(f"ERROR: {output} exists and was not made by this script; not replacing it")
        shutil.rmtree(target)
    target.mkdir(parents=True)
    for entry in sorted(source.iterdir()):
        if entry.name != "tokenizer_config.json":
            (target / entry.name).symlink_to(entry)
    shutil.copyfile(override, target / "tokenizer_config.json")
    (target / MARKER).write_text(json.dumps({"model": str(source), "tokenizer_config": str(override)}) + "\n")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, help="model directory (merged checkpoint)")
    parser.add_argument("--tokenizer_config", required=True, help="tokenizer_config.json to use instead")
    parser.add_argument("--output", required=True, help="directory to create")
    args = parser.parse_args()
    print("Final configuration:", json.dumps(vars(args), indent=2))
    target = make_overlay(args.model, args.tokenizer_config, args.output)
    print(
        f"Model overlay: {target} -> {Path(args.model).resolve()} (tokenizer_config.json from {args.tokenizer_config})"
    )


if __name__ == "__main__":
    main()
