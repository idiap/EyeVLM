<!--
SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>

SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>

SPDX-License-Identifier: GPL-3.0-only
-->

# Third-party software, models and data

EyeVLM is released under `GPL-3.0-only`. This file lists the third-party material it includes or uses and their
licences. Each file of the repository states its own copyright and licence (SPDX header or `REUSE.toml`); the
licence texts are in `LICENSES/`.

## Code included in this repository

| Code | Licence | URL | Where |
|---|---|---|---|
| LLaMA-Factory | Apache-2.0 | https://github.com/hiyouga/LLaMA-Factory | `src/llamafactory/`, and the inference scripts in `inference/` derived from its `scripts/vllm_infer.py`; the files EyeVLM modified carry an Idiap copyright line |
| Code adapted inside LLaMA-Factory from Hugging Face Transformers, TRL, PEFT and Optimum, FastChat, Axolotl, LongLoRA, Unsloth, ChatGLM-6B and Moonlight | Apache-2.0 | named in the header of each file | `src/llamafactory/` |
| Muon optimizer | MIT | https://github.com/KellerJordan/Muon | `src/llamafactory/third_party/muon/muon.py` |
| Functionary packing | MIT | https://github.com/MeetKai/functionary | `src/llamafactory/model/model_utils/packing.py` |
| Qwen3-VL tokenizer configuration | Apache-2.0 | https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct | `external_refs/Qwen/Qwen3-VL-8B-Instruct/tokenizer_config.json` |

## Python dependencies (installed, not included)

Direct dependencies of the code (versions: `environment/`).

| Package | Licence | URL |
|---|---|---|
| torch, torchvision, torchaudio | BSD-3-Clause | https://pytorch.org/ |
| torchdata | BSD-3-Clause | https://github.com/pytorch/data |
| transformers | Apache-2.0 | https://github.com/huggingface/transformers |
| datasets | Apache-2.0 | https://github.com/huggingface/datasets |
| accelerate | Apache-2.0 | https://github.com/huggingface/accelerate |
| peft | Apache-2.0 | https://github.com/huggingface/peft |
| trl | Apache-2.0 | https://github.com/huggingface/trl |
| huggingface_hub | Apache-2.0 | https://github.com/huggingface/huggingface_hub |
| safetensors | Apache-2.0 | https://github.com/huggingface/safetensors |
| hf-transfer | Apache-2.0 | https://github.com/huggingface/hf_transfer |
| vllm | Apache-2.0 | https://github.com/vllm-project/vllm |
| openai | Apache-2.0 | https://github.com/openai/openai-python |
| modelscope | Apache-2.0 | https://github.com/modelscope/modelscope |
| sentencepiece | Apache-2.0 | https://github.com/google/sentencepiece |
| tiktoken | MIT | https://github.com/openai/tiktoken |
| numpy | BSD-3-Clause | https://numpy.org/ |
| scipy | BSD-3-Clause | https://scipy.org/ |
| pandas | BSD-3-Clause | https://pandas.pydata.org/ |
| scikit-learn | BSD-3-Clause | https://scikit-learn.org/ |
| pyarrow | Apache-2.0 | https://arrow.apache.org/ |
| tables (PyTables) | BSD-3-Clause | https://www.pytables.org/ |
| h5py | BSD-3-Clause | https://www.h5py.org/ |
| matplotlib | PSF-based (Matplotlib licence) | https://matplotlib.org/ |
| pillow | MIT-CMU | https://python-pillow.org/ |
| av (PyAV) | BSD-3-Clause | https://github.com/PyAV-Org/PyAV |
| einops | MIT | https://github.com/arogozhnikov/einops |
| pydantic | MIT | https://github.com/pydantic/pydantic |
| typer | MIT | https://github.com/fastapi/typer |
| fire | Apache-2.0 | https://github.com/google/python-fire |
| tyro | MIT | https://github.com/brentyi/tyro |
| omegaconf | BSD-3-Clause | https://github.com/omry/omegaconf |
| pyyaml | MIT | https://github.com/yaml/pyyaml |
| protobuf | BSD-3-Clause | https://github.com/protocolbuffers/protobuf |
| packaging | Apache-2.0 OR BSD-2-Clause | https://github.com/pypa/packaging |
| fsspec | BSD-3-Clause | https://github.com/fsspec/filesystem_spec |
| requests | Apache-2.0 | https://github.com/psf/requests |
| tqdm | MPL-2.0 AND MIT | https://github.com/tqdm/tqdm |
| nltk | Apache-2.0 | https://github.com/nltk/nltk |
| jieba | MIT | https://github.com/fxsjy/jieba |
| rouge-chinese | Apache-2.0 | https://github.com/Isaac-JL-Chen/rouge_chinese |
| ray (optional) | Apache-2.0 | https://github.com/ray-project/ray |
| pytest (tests only) | MIT | https://github.com/pytest-dev/pytest |

LLaMA-Factory also imports optional packages (DeepSpeed, bitsandbytes, Liger Kernel, Unsloth, SwanLab, W&B, ...) for
features EyeVLM does not use; they are not needed to run the experiments.

## Models (downloaded, not included)

| Model | Licence | URL |
|---|---|---|
| Qwen3-VL-2B / 4B / 8B / 32B-Instruct | Apache-2.0 | https://huggingface.co/collections/Qwen/qwen3-vl |
| Qwen3-8B (text-only baseline) | Apache-2.0 | https://huggingface.co/Qwen/Qwen3-8B |
| InternVL3.5-38B-HF | Apache-2.0 | https://huggingface.co/OpenGVLab/InternVL3_5-38B-HF |
| GPT-5.4, Gemini 3.1 Pro (through OpenRouter) | Provider terms of service | https://openrouter.ai/ |

## Data

The datasets are not included. Obtain them from their providers under their own terms (GazeFollow: academic research
and education only; VideoAttentionTarget: non-commercial research licence, no redistribution; ChildPlay:
CC-BY-NC-4.0). The in-context examples in `prompts/` only name the frames they use; the images are read from the
user's copy of the datasets.

| Dataset | URL |
|---|---|
| EyeVLM-Data (QA files and balanced social gaze subsets of this paper; CC-BY-NC-4.0, DOI 10.34777/v1rg-4m54) | https://www.idiap.ch/en/dataset/eyevlm-data |
| GazeFollow | http://gazefollow.csail.mit.edu/ |
| VideoAttentionTarget | https://github.com/ejcgt/attention-target-detection |
| ChildPlay | https://www.idiap.ch/en/scientific-research/data/childplay-gaze |
| VSGaze | https://www.idiap.ch/dataset/vsgaze |
