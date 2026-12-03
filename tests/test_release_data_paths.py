# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Released data files store image paths relative to the data directory; every reader must resolve them."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "evaluation"))


def _load(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / relative)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


prepare = _load("prepare_release_data", "scripts/prepare_release_data.py")


@pytest.fixture()
def data_dir(tmp_path: Path) -> Path:
    image = tmp_path / "raw" / "gazefollow_extended" / "test2" / "a.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"jpg")
    return tmp_path


def test_rewrite_maps_prefixes_and_rejects_unmapped_absolute_paths() -> None:
    maps = prepare.parse_maps(["/lab/gf/=raw/gazefollow_extended/", "/lab/=raw/other/"])
    assert prepare.rewrite_path("/lab/gf/test2/a.jpg", maps) == "raw/gazefollow_extended/test2/a.jpg"  # longest first
    assert prepare.rewrite_path("raw/x.jpg", maps) == "raw/x.jpg"
    with pytest.raises(ValueError):
        prepare.rewrite_path("/elsewhere/a.jpg", maps)
    with pytest.raises(ValueError):
        prepare.parse_maps(["/lab/=/abs/target/"])
    rows = prepare.rewrite_rows([{"images": ["/lab/gf/b.jpg"], "metadata": {"k": 1}}], maps)
    assert rows == [{"images": ["raw/gazefollow_extended/b.jpg"], "metadata": {"k": 1}}]


def test_evaluators_resolve_relative_gt_images(data_dir: Path) -> None:
    vis = _load("evaluation_visualization_release", "evaluation/evaluation_visualization.py")
    gt_json = data_dir / "gt.json"
    resolved = vis.resolve_gt_image_path("raw/gazefollow_extended/test2/a.jpg", gt_json)
    assert resolved == str(data_dir / "raw/gazefollow_extended/test2/a.jpg")
    assert vis.resolve_gt_image_path("/abs/a.jpg", gt_json) == "/abs/a.jpg"
    assert vis.resolve_gt_image_path("missing.jpg", gt_json) == "missing.jpg"


def test_inference_loaders_resolve_relative_images(data_dir: Path) -> None:
    common = pytest.importorskip("inference.common")
    (data_dir / "dataset_info.json").write_text(json.dumps({"toy": {"file_name": "toy.json"}}), encoding="utf-8")
    (data_dir / "toy.json").write_text(
        json.dumps([{"images": ["raw/gazefollow_extended/test2/a.jpg"]}]), encoding="utf-8"
    )
    items = common.load_raw_dataset("toy", str(data_dir))
    assert items[0]["images"] == [str(data_dir / "raw/gazefollow_extended/test2/a.jpg")]
    head = common.load_dataset_head(str(data_dir / "toy.json"), 1)
    assert head[0]["images"] == [str(data_dir / "raw/gazefollow_extended/test2/a.jpg")]
    assert common.resolve_media_path("/abs/a.jpg", str(data_dir)) == "/abs/a.jpg"
