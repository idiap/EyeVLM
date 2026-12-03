<!--
SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>

SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>

SPDX-License-Identifier: GPL-3.0-only
-->

# Reproducing the paper

Every result is a run of an experiment file in `configs/experiments/`, started with `run.py`
(`configs/experiments/README.md` describes the format):

```bash
python run.py configs/experiments/<experiment>.yaml --list               # runs
python run.py configs/experiments/<experiment>.yaml [RUN ...]            # dry run: full configuration and job script
python run.py configs/experiments/<experiment>.yaml [RUN ...] --submit   # one SLURM job per run
python run.py configs/experiments/<experiment>.yaml RUN --local          # run now on a GPU machine
```

RUN accepts glob patterns (`'gf_*'`). A run writes its predictions, metrics and configuration to
`outputs/<experiment>/<run>/`.

Conventions:

- **Hardware**: one H100 or an H100 MIG `3g.40gb` slice per job, two H100 for InternVL3.5-38B, as in the paper runs.
  `configs/site.env` maps these to the cluster's GPU names (README > Site configuration).
- **Decoding**: vLLM, greedy (temperature 0), seed 42, images resized to 200,704 pixels; Table 8 is the only sampled
  run. vLLM compiles the model with `torch.compile`, and kernels compiled on a new machine can differ in the last bits;
  with greedy decoding this changes some predicted coordinates by a few units on the 0–1000 scale, so expect metrics
  to match the paper closely rather than every prediction to match exactly.
- **Coordinates**: Qwen3-VL models read and write 0–1000 integers; other models use 0–1 floats. The chat template of
  a run sets the format.
- **Before a full run**: `bash scripts/setup_site.sh` checks the site settings and links the data;
  `MODE=submit bash scripts/smoke_test.sh` runs one job of each kind on 16 samples (training: 2 steps) and
  `MODE=status bash scripts/smoke_test.sh` reports them.
- **Checkpoints**: the runs read the fine-tuned models from `saves/Qwen/<model>/{lora,merged}/<config>` (README >
  Checkpoints); `training.yaml` below trains and merges them at these paths.

## Table 1: prompting strategies (Qwen3-VL-8B, zero-shot)

```bash
python run.py configs/experiments/zero_shot_prompts.yaml 'gf_*' --submit                  # PrBase / PrCoTBase / PrCoTStruct, GazeFollow
python run.py configs/experiments/zero_shot_benchmark.yaml gf_qwen8b_gazefollow --submit  # PrInContext-CoT
python run.py configs/experiments/zero_shot_prompts.yaml 'sg_*' --submit                  # 4 prompts x LAEO / LAH / SA, VAT
```

The prompts keep the paper's names (PrBase, PrCoTBase, PrCoTStruct, PrInContext-CoT): gaze following reads them from
`prompts/sys_prompts.yaml` (`sys_prompt_name`), social gaze builds them in `inference/social_gaze_prompts.py`
(`social_prompt`). The grid prompts of Table 12 are `PrBase-Grid{2,4,8,10,16,32}` in
`prompts/gazefollow_grid_prbase.yaml`.

> The final Table 1 reports the reproducible values of the first three prompts (Avg L2 0.326 / 0.261 / 0.229).
> The submitted version printed 0.332 / 0.244 / 0.224, from runs that cannot be reproduced with the released code.

## Tables 2, 6 and 13: zero-shot VLMs on gaze following

```bash
python run.py configs/experiments/zero_shot_benchmark.yaml 'gf_*' --submit
```

Runs `gf_<model>_<dataset>` with `qwen8b`, `qwen32b`, `internvl38b` and `gazefollow`, `vat`, `childplay`;
`gf_qwen32b_gazefollow_text2` and `_full1` are the Table 13 in-context ablations (text-only examples; one example).
Specialist baselines (Gaze-LLE ViT-B/L, MTGS) were re-evaluated with their official code.

## Table 3: social gaze

```bash
python run.py configs/experiments/zero_shot_benchmark.yaml 'sg_*' --submit   # zero-shot PrBase, VAT and ChildPlay
python run.py configs/experiments/finetuned.yaml 'sg_*_test' --submit        # fine-tuned (after training.yaml)
```

- The Qwen3-VL-8B VAT row is the PrBase run of Table 1 (`zero_shot_prompts.yaml`, `sg_qwen8b_vat_prbase_*`).
- Fine-tuned: FTspec at checkpoint-500, AllD/GFo+SG at checkpoint-5000. The `sg_*_val` runs evaluate the validation
  splits used to pick these checkpoints.
- MTGS rows: LAH and LAEO use the MTGS post-processing, SA the MTGS decoder output (same protocol for every MTGS row).
  `python run.py configs/experiments/mtgs_baseline.yaml --local` runs the post-processing on the MTGS prediction
  pickle (from the official MTGS repository, https://github.com/idiap/MTGS; `MTGS_PREDICTIONS_DIR`, checked by SHA-256) and the frame lists of the
  EyeVLM-Data `Balanced-Subset/` test tables.

## Table 4: 1,000-sample comparison with API models

Subsets: the first 1,000 GazeFollow test samples, and per social gaze task 500 positive + 500 negative VAT test pairs
(row indices in EyeVLM-Data `VQA/1k_subsets/`, linked as `data/EyeVLM-Data/VQA/1k_subsets/`).

API models (OpenAI-compatible API, here OpenRouter). The key is read from the file named by `EYEVLM_API_ENV_FILE` in
`configs/site.env`, which holds `OPENROUTER_API_KEY=...`:

```bash
python run.py configs/experiments/api_models.yaml 'gf_*' --submit   # GPT-5.4, Gemini 3.1 Pro; gaze following
python run.py configs/experiments/api_models.yaml 'sg_*' --submit   # social gaze, one model x task per job (CPU)
```

- `sg_*`: step `data` writes the 1K subset of the task (`data/EyeVLM-Data/VQA/1k_subsets/`), `infer` sends its 1,000 pairs
  (`max_new_tokens=2048`) and `eval` scores them. API answers can vary from one run to the next.

Open and fine-tuned models were run on the full test sets (Tables 2, 3 and below); restrict their predictions to the
subsets with:

```bash
python evaluation/evaluate_1k_subset.py --type q1 --gt data/gazefollow_test_coord_qwen_sharegpt.json \
  --pred outputs/zero_shot_benchmark/gf_qwen8b_gazefollow/predictions.jsonl
python evaluation/evaluate_1k_subset.py --type q2_gaze --gt data/gazefollow_test_coord_qwen_gaze_sharegpt.json \
  --pred outputs/finetuned/gf_qwen8b_ftspec_gazefollow/predictions.jsonl
python evaluation/evaluate_1k_subset.py --type sg_pair --task lah --gt data/vat_test_lah_qwen_sharegpt_meta.json \
  --pred outputs/finetuned/sg_qwen8b_ftspec_vat_test/vat_test_lah_qwen_sharegpt.jsonl
```

## Fine-tuning (Tables 2, 3, 4, 6, 7, 9, 10)

```bash
python run.py configs/experiments/training.yaml --list
python run.py configs/experiments/training.yaml train_gf_qwen8b --submit
python run.py configs/experiments/training.yaml merge_gf_qwen8b --submit     # after training
python run.py configs/experiments/training.yaml 'train_ftspec_*' --submit    # FTspec stage 2, on the merged model
```

The training settings are in `configs/train/<config>.yaml` (`configs/train/README.md` maps each config to its paper
rows); adapters are written to `saves/Qwen/<model>/lora/<config>` and merged models to `.../merged/<config>`.
FTspec stage 2 (VAT, ChildPlay and their social gaze variants) trains a new LoRA on the merged stage-1 model, so
`merge_gf_qwen8b` comes first. Merge `train_gf_qwen{2b,4b}` and `train_alld_*` before evaluating them.

## Evaluating the fine-tuned models

| Result | Runs |
|---|---|
| GazeFollow test: FTspec, AllD, 2B / 4B (Tables 2, 4, 9) | `finetuned.yaml`: `gf_qwen{8b,4b,2b}_ftspec_gazefollow`, `gf_qwen8b_alld_{gfo,gfosg}_gazefollow` |
| GazeFollow-only models on VAT / ChildPlay (Tables 7, 9) | `finetuned.yaml`: `gf_qwen{8b,4b,2b}_ftspec_{vat,childplay}` |
| VAT / ChildPlay gaze following and in/out (Tables 2, 6) | `finetuned.yaml`: `vatcp_qwen8b_{ftspec,alld_gfo,alld_gfosg}_{vat,childplay}` |
| Social gaze (Tables 3, 4) | `finetuned.yaml`: `sg_qwen8b_{ftspec,alld_gfosg}_{vat,childplay}_{test,val}` |
| Data scale (Table 10) | `data_scale.yaml`: `qwen8b_n{1000,3000,5000,10000,50000}` ("Full" is `gf_qwen8b_ftspec_gazefollow`) |

The merged GazeFollow models are evaluated with the base model's `tokenizer_config.json`
(`external_refs/Qwen/Qwen3-VL-8B-Instruct/`): the `overlay` step of the `gf_*` runs links the merged model with this
file (`scripts/make_tokenizer_overlay.py`). Evaluated without it, the merged checkpoints give different numbers.

> The paper's cross-dataset predictions (Tables 7, 9, VAT / ChildPlay columns) came from an earlier setting
> (4 GPUs, tensor parallel 4, batch 8); the runs use the GazeFollow evaluation setting (1 GPU, batch 1).

## Other results

- **Table 5** (social gaze test statistics): `pytest tests/test_paper_data_manifest.py` counts the positive /
  negative pairs of the released test files.
- **Table 8** (sampling, temperature 0.7, 16 runs of the FTspec GazeFollow model):
  `python run.py configs/experiments/sampling.yaml 'qwen8b_t07_*' --submit`, then
  `python run.py configs/experiments/sampling.yaml aggregate --submit` for Best-of-N / Average-of-N.
- **Table 11** (blind baselines, VAT social gaze, PrBase):
  `python run.py configs/experiments/blind_baselines.yaml 'text_*' --submit` builds the text-only test files (images
  removed) and runs Qwen3-VL-8B and Qwen3-8B on them; the `image_*` runs evaluate the Table 1 PrBase predictions.
- **Table 12** (grid localization, 2×2 to 32×32): `python run.py configs/experiments/grid.yaml --submit`.
- **Table 14 / Figure 3** (head-box localization sensitivity) were run outside this repository.
- **Figure 1**: `python scripts/plot_gazefollow_vat_scatter.py` (values from Table 4; writes `outputs/figures/`). The Table 1
  prompt comparison can be drawn with `python scripts/plot_prompt_avg_l2_curve.py`.
