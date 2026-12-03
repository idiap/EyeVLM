<!--
SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>

SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>

SPDX-License-Identifier: GPL-3.0-only
-->

# Data

All datasets are ShareGPT-style JSON files registered in `dataset_info.json`. Head boxes and gaze points use Qwen3-VL's 0–1000 integer coordinates in the text, and normalized 0–1 values in `metadata`. `data_manifest.json` lists the 31 files behind the paper results with their row counts and SHA-256 hashes.

Download EyeVLM-Data from [www.idiap.ch/en/dataset/eyevlm-data](https://www.idiap.ch/en/dataset/eyevlm-data) (Zenodo, DOI [10.34777/v1rg-4m54](https://doi.org/10.34777/v1rg-4m54): `EyeVLM-Data.tar.gz`, MD5 `6ae794e01deed2b4b4a3e0f1683ee17b`; CC-BY-NC-4.0) and extract it into `data/EyeVLM-Data/`, then run `bash scripts/setup_site.sh` (set `EYEVLM_DATA_DIR` in `configs/site.env` when it is elsewhere). It contains:

- `VQA/`: the 31 QA files below (`*.json`), `dataset_info.json`, `release_manifest.json` (row counts and SHA-256 of every file) and `1k_subsets/` (the Table 4 subset indices). `setup_site.sh` links each QA file to `data/<file>.json`, where the experiments read it;
- `Balanced-Subset/{vat,childplay}_{train,val,test}_{lah,laeo,coatt}_sampled.parquet`: the balanced social gaze subsets of VideoAttentionTarget and ChildPlay that the social gaze QA files were generated from (`coatt` = SA), also read by the MTGS post-processing; `MD5SUMS`;
- `README.md` (the dataset card) and `croissant.json` (Croissant metadata).

The MTGS-DINO-static predictions (`data/mtgs_predictions/mtgs_dino_static_predictions.pkl`, input of `configs/experiments/mtgs_baseline.yaml`) are not part of EyeVLM-Data; they come from the official MTGS repository (https://github.com/idiap/MTGS).

Raw images are not included; see the README for the GazeFollow, VideoAttentionTarget, ChildPlay and VSGaze downloads. `configs/site.env` sets where they live, and `bash scripts/setup_site.sh` links them here.

The released JSON files store image paths relative to this directory (`raw/gazefollow_extended/...`, `raw/videoattentiontarget/images/...`, `raw/childplay/images/...`). Place or link the raw datasets under `data/raw/` with these names; LLaMA-Factory and the scripts resolve the paths against `data/` (`media_dir`).

| Files | Built by | Used for |
|---|---|---|
| `{gazefollow,vat,childplay}_test_coord_qwen_sharegpt.json` | `qa_generation/QA_pairs_q1.py --mode coord --target_model qwen` | Zero-shot gaze following (the answer holds `inout` and `gaze_point`) |
| `{gazefollow,vat,childplay}_{train,test}_coord_qwen_gaze_sharegpt.json` | `qa_generation/QA_pairs_q2.py --mode coord --target_model qwen` | Fine-tuning and evaluating the gaze-point query |
| `{vat,childplay}_{train,test}_coord_qwen_inout_sharegpt.json` | same | Fine-tuning and evaluating the in/out query |
| `{vat,childplay}_{train,val,test}_{laeo,lah,sa}_qwen_sharegpt_meta.json` | `qa_generation/sample_social_gaze.py` (VSGaze → balanced subset, HDF5; released as Parquet in EyeVLM-Data `Balanced-Subset/`) then `qa_generation/generate_social_gaze_qa.py` | Social gaze training, checkpoint selection (`val`) and evaluation (`test`) |

## Provided files and regenerating them

The generated question-answer files are provided in EyeVLM-Data, and the experiments read those. They can also be generated from the source annotations: `bash scripts/generate_qa_data.sh` runs the three generators above with the paper's settings (`--mode coord --target_model qwen`, jittered head boxes in the train questions, social gaze from `Balanced-Subset/`) and writes the 31 files under the released names to `outputs/qa_data/` (`OUT=<dir>`, `SEED=<int>`, default 42). It reads the frames and the VSGaze annotation files from `GAZEFOLLOW_ROOT`, `VAT_IMAGE_ROOT`, `CHILDPLAY_ROOT` and `GAZE_ANN_ROOT` in `configs/site.env`, and checks the row count of every file against `data_manifest.json`.

The regenerated files match the released ones in rows, images, metadata and answers. What is drawn at random differs: the question wording, `metadata.head_bbox_jittered` (train files) and `metadata.question_metadata` (social gaze). Training does not depend on these, but the evaluation of the fine-tuned models sends the stored questions, so use the released test files to reproduce the paper's numbers exactly. `qa_generation/sample_social_gaze.py` rebuilds the balanced subset itself from the raw VSGaze annotations (HDF5; `generate_social_gaze_qa.py` reads HDF5 and Parquet).

## Notes

- Zero-shot inference does not send the question text stored in the files. For gaze following the user message is the image and the head box coordinates (0–1000 for Qwen3-VL, 0–1 for other models); for social gaze it is one fixed sentence per task built from `metadata.pair_boxes`. The task and output format come from the system prompt (`prompts/sys_prompts.yaml`; social gaze: `inference/social_gaze_prompts.py`).
- The question templates (paper Appendix N) are re-sampled at training time from `metadata` (`src/llamafactory/data/gaze_augmentation.py`), so the wording stored in the training files does not affect training.
- The 1K evaluation subsets of Table 4 are the index files in `EyeVLM-Data/VQA/1k_subsets/`: `gazefollow_test_first1000.json` (the first 1,000 GazeFollow test rows) and `vat_sg_random_pos500_neg500_seed42_{lah,laeo,sa}.json` (VAT social gaze).
- `scripts/prepare_text_only_data.py` (step `data` of `configs/experiments/blind_baselines.yaml`) derives the text-only VAT files of Table 11 from the test files above.
