# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Helpers for loading evaluation CLI arguments from YAML configs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml


YAML_SUFFIXES = (".yaml", ".yml")


class ConfigError(ValueError):
    """Raised when an evaluation YAML config is invalid."""


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML config file and ensure it is a mapping."""
    resolved_path = Path(config_path)
    with resolved_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    if not isinstance(config, dict):
        raise ConfigError(f"Config file must contain a YAML mapping: {resolved_path}")

    return config


def validate_keys(config: dict[str, Any], valid_keys: set[str], config_path: str | Path) -> None:
    """Reject unsupported keys before passing arguments to argparse."""
    unknown_keys = sorted(set(config) - valid_keys)
    if unknown_keys:
        raise ConfigError(f"Unknown keys in {config_path}: {', '.join(unknown_keys)}")


def config_to_argv(config: dict[str, Any]) -> list[str]:
    """Convert a YAML mapping into argparse-style CLI arguments."""
    argv: list[str] = []
    for key, value in config.items():
        if value is None:
            continue

        flag = f"--{key}"
        if isinstance(value, bool):
            if value:
                argv.append(flag)
            continue

        if isinstance(value, list):
            argv.append(flag)
            argv.extend(str(item) for item in value)
            continue

        argv.extend([flag, str(value)])

    return argv


def parse_args_with_optional_yaml(
    parser: argparse.ArgumentParser,
    valid_keys: set[str],
    argv: list[str] | None = None,
) -> argparse.Namespace:
    """Parse regular CLI args, or load them from a single YAML path."""
    raw_argv = sys.argv[1:] if argv is None else argv

    if len(raw_argv) == 1 and raw_argv[0].endswith(YAML_SUFFIXES):
        config_path = raw_argv[0]
        config = load_yaml_config(config_path)
        validate_keys(config, valid_keys, config_path)
        return parser.parse_args(config_to_argv(config))

    return parser.parse_args(raw_argv)
