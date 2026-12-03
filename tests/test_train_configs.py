# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

"""The paper's LoRA settings (Appendix A) must hold for every training config behind a paper result."""

from pathlib import Path

import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_TRAIN_CONFIGS = sorted(
    [
        *(REPO_ROOT / "configs" / "train").glob("*.yaml"),
    ]
)


def test_rebuilt_configs_exist() -> None:
    names = {path.name for path in PAPER_TRAIN_CONFIGS}
    for size in ("2B", "4B", "8B"):
        assert f"qwen3vl{size.lower()}_ftspec_gazefollow.yaml" in names
    assert "qwen3vl8b_alld_gfo.yaml" in names
    assert "qwen3vl8b_alld_gfosg.yaml" in names


@pytest.mark.parametrize("path", PAPER_TRAIN_CONFIGS, ids=lambda path: path.name)
def test_paper_lora_settings(path: Path) -> None:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert config["finetuning_type"] == "lora"
    assert config["lora_rank"] == 8
    assert config["lora_target"] == "all"
    assert float(config["learning_rate"]) == pytest.approx(4.0e-4)
    assert config["per_device_train_batch_size"] * config["gradient_accumulation_steps"] == 64
    assert float(config["num_train_epochs"]) == 2.0
    assert config["lr_scheduler_type"] == "cosine"
    assert config["image_max_pixels"] == 200704
    assert config["gaze_augment"] is True
    assert config["template"] == "qwen3_vl_nothink"
    assert config.get("seed", 42) == 42
    assert Path(config["output_dir"]).name == path.stem


def test_configs_train_has_every_paper_training_run() -> None:
    assert len(PAPER_TRAIN_CONFIGS) == 14
