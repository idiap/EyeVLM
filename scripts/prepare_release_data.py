#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

r"""Package the paper's dataset JSON files for release with image paths relative to the data directory.

The working copies store absolute image paths. LLaMA-Factory joins each image path with ``media_dir`` (default:
``dataset_dir``, i.e. ``data/``), so the released files store paths such as
``raw/gazefollow_extended/test2/...`` that resolve to ``data/raw/...`` once the raw datasets are placed there
(see README > Data). Only the ``images`` field changes; everything else is copied unchanged.

Example (lab paths given on the command line, never stored in the repository):

    python scripts/prepare_release_data.py --src_dir <dir with the working JSONs> --out_dir <EyeVLM-Data>/VQA \\
        --map /path/to/gazefollow_extended/=raw/gazefollow_extended/ \\
        --map /path/to/VideoAttentionTarget/images/=raw/videoattentiontarget/images/ \\
        --map /path/to/ChildPlay/images/=raw/childplay/images/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_maps(values: list[str]) -> list[tuple[str, str]]:
    """Parse ``OLD=NEW`` prefix mappings; longer prefixes are tried first."""
    maps = []
    for value in values:
        old, sep, new = value.partition("=")
        if not sep or not old or not new or Path(new).is_absolute():
            raise ValueError(f"--map must look like /abs/old/prefix/=relative/new/prefix/, got {value!r}")
        maps.append((old, new))
    return sorted(maps, key=lambda item: len(item[0]), reverse=True)


def rewrite_path(path: str, maps: list[tuple[str, str]]) -> str:
    """Rewrite one image path; absolute paths without a mapping are an error."""
    for old, new in maps:
        if path.startswith(old):
            return new + path[len(old) :]
    if Path(path).is_absolute():
        raise ValueError(f"No --map prefix matches image path {path!r}")
    return path


def rewrite_rows(rows: list[dict], maps: list[tuple[str, str]]) -> list[dict]:
    """Return rows with only the ``images`` entries rewritten."""
    out = []
    for row in rows:
        if row.get("images"):
            row = {**row, "images": [rewrite_path(p, maps) for p in row["images"]]}
        out.append(row)
    return out


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", default=str(REPO_ROOT / "data" / "data_manifest.json"))
    parser.add_argument("--src_dir", required=True, help="Directory with the working (absolute-path) JSON files.")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--map", dest="maps", action="append", default=[], help="OLD_PREFIX=NEW_RELATIVE_PREFIX")
    args = parser.parse_args(argv)
    maps = parse_maps(args.maps)
    print("Final configuration:", json.dumps({**vars(args), "maps": maps}, indent=2))

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    src_dir, out_dir = Path(args.src_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_info, release_rows = {}, []
    for entry in manifest["datasets"]:
        source = src_dir / entry["file"]
        if sha256_of(source) != entry["sha256"]:
            raise ValueError(f"{source} does not match the paper data manifest hash")
        rows = rewrite_rows(json.loads(source.read_text(encoding="utf-8")), maps)
        target = out_dir / entry["file"]
        target.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        dataset_info[entry["dataset"]] = entry["dataset_info"]
        release_rows.append(
            {
                "dataset": entry["dataset"],
                "file": entry["file"],
                "rows": len(rows),
                "sha256": sha256_of(target),
                "source_sha256": entry["sha256"],
            }
        )
        print(f"{entry['file']}: {len(rows)} rows")
    (out_dir / "dataset_info.json").write_text(json.dumps(dataset_info, indent=2) + "\n", encoding="utf-8")
    (out_dir / "release_manifest.json").write_text(
        json.dumps(
            {
                "image_paths": "relative to the data directory (LLaMA-Factory media_dir)",
                "image_prefixes": sorted({new for _, new in maps}),
                "datasets": release_rows,
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(release_rows)} files to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
