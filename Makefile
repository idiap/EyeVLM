# SPDX-FileCopyrightText: 2025 the LlamaFactory team
# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
# Modified by Idiap Research Institute for EyeVLM.
#
# SPDX-License-Identifier: Apache-2.0

.PHONY: build license quality style test

check_dirs := scripts src tests inference evaluation qa_generation

RUN := $(shell command -v uv >/dev/null 2>&1 && echo "uv run" || echo "")
BUILD := $(shell command -v uv >/dev/null 2>&1 && echo "uv build" || echo "python -m build")
TOOL := $(shell command -v uv >/dev/null 2>&1 && echo "uvx" || echo "")

build:
	$(BUILD)

license:
	$(TOOL) reuse lint

quality:
	$(TOOL) ruff check $(check_dirs)
	$(TOOL) ruff format --check $(check_dirs)

style:
	$(TOOL) ruff check $(check_dirs) --fix
	$(TOOL) ruff format $(check_dirs)

test:
	WANDB_DISABLED=true $(RUN) pytest -vv --import-mode=importlib tests/
