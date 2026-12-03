<!--
SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>

SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>

SPDX-License-Identifier: GPL-3.0-only
-->

# Experiments

One YAML file per experiment of the paper; `run.py` (repository root) runs them. Each run of a file is one job: its
steps (for example `infer` then `eval`) run in order, and everything it writes goes to
`<output-root>/<experiment>/<run>/` (default `outputs/`).

```bash
python run.py configs/experiments/finetuned.yaml --list                     # the runs
python run.py configs/experiments/finetuned.yaml 'gf_qwen8b_*'              # dry run: full config and job script
python run.py configs/experiments/finetuned.yaml 'gf_qwen8b_*' --submit     # one SLURM job per run
python run.py configs/experiments/finetuned.yaml gf_qwen8b_ftspec_gazefollow --local   # run now on this GPU machine
python run.py configs/experiments/grid.yaml qwen8b_grid4 --smoke 16 --submit  # 16 samples, outputs/smoke/
```

| File | Paper | Runs |
|---|---|---|
| `zero_shot_prompts.yaml` | Tab. 1 | Qwen3-VL-8B, four prompts, GazeFollow and VAT social gaze |
| `zero_shot_benchmark.yaml` | Tab. 1–4, 6, 13 | Qwen3-VL-8B / 32B, InternVL3.5-38B: PrInContext-CoT gaze following, PrBase social gaze |
| `api_models.yaml` | Tab. 4 | GPT-5.4 and Gemini 3.1 Pro through OpenRouter (CPU, paid requests) |
| `training.yaml` | Tab. 2–4, 6, 7, 9, 10 | LoRA training (`configs/train/`) and merging |
| `finetuned.yaml` | Tab. 2–4, 6, 7, 9 | Evaluation of the fine-tuned models |
| `data_scale.yaml` | Tab. 10 | GazeFollow models trained on the first N rows |
| `sampling.yaml` | Tab. 8 | 16 sampled runs and Best/Average-of-N |
| `blind_baselines.yaml` | Tab. 11 | Text-only social gaze |
| `grid.yaml` | Tab. 12 | Grid localization |
| `mtgs_baseline.yaml` | Tab. 3, 4 | MTGS social gaze post-processing (CPU) |

The comment at the top of each file says which run gives which table cell. The settings are those of the paper runs:
`tests/test_experiments.py` checks every run against the scripts it calls.

## Outputs of a run

```
outputs/<experiment>/<run>/
  run.yaml           resolved configuration (written by --submit)
  job.sh             SLURM job script (--submit)
  configs/<step>.yaml  arguments passed to each step
  predictions.jsonl, metrics.json, ...   whatever the steps write ({out} in the file)
```

SLURM logs go to `logs/<job id>_<job name>.out`. The inference scripts resume: a run whose prediction file already
exists continues it, so use a new `--output-root` (or delete the run directory) to start over.

## File format

```yaml
name: grid                        # must match the file name
paper: Table 12
slurm: {gpus: "mig:1", time: "08:00:00", cpus: 16, mem: 64G}   # defaults for every run
vars: {...}                       # variables for every run
steps:                            # default steps (or per template)
  infer:
    script: inference/vllm_infer_with_system_prompt.py
    vllm: true
    args: {model_name_or_path: Qwen/Qwen3-VL-8B-Instruct, save_name: "{out}/predictions.jsonl", ...}
  eval:
    module: evaluation.gazefollow_grid
    style: cli
    env: train
    args: {pred-json: "{out}/predictions.jsonl", grid-size: "{n}", ...}
templates:                        # optional: named sets of slurm / vars / steps that a run can start from
  gf: {slurm: ..., steps: ...}
smoke:                            # optional: overrides applied with --smoke (existing steps only)
  steps: {train: {args: {max_steps: 2}}}
runs:
  - name: "qwen8b_grid{n}"
    template: gf                  # optional
    matrix:                       # optional: one run per combination of the axis values
      n: {"2": {}, "4": {}, "8": {slurm: {time: "04:00:00"}}}   # value: overrides for that value
    exclude: [{n: "8"}]           # optional: combinations to skip
    vars: {...}                   # the run's own slurm / vars / steps override everything above
```

A run is built as: file defaults ← template ← matrix value overrides ← the run's own keys. Dictionaries merge
recursively, and a `null` value removes a key. Each matrix axis becomes a variable (its value is the key, e.g.
`n: "4"`), and the run name is formatted with them.

**Placeholders.** `{var}` takes a variable from `vars`, the matrix axes, or the built-ins `{run}`, `{experiment}`,
`{out}` (`<output-root>/<experiment>/<run>`) and `{root}` (the output root). A value that is exactly one `{var}`
keeps the variable's type (number, boolean, list). `${NAME}` takes a setting from `configs/site.env`. An undefined
`{var}` is an error.

**Steps.** One of:

| Key | Command |
|---|---|
| `script: path.py` | `python path.py <out>/configs/<step>.yaml` (`style: yaml`, the default: the script reads its arguments from the YAML file) |
| `module: a.b` | `python -m a.b ...` |
| `command: [prog, arg, ...]` | the command as given, followed by the arguments |

`style` sets how `args` are passed: `yaml` (above), `cli` (`--key value`; lists expand to several values, `true` is a
bare flag, `false` / `null` are left out) or `kv` (`key=value`, for `llamafactory-cli train`). Other step keys:

| Key | Meaning |
|---|---|
| `vllm: true` | vLLM environment: keeps the datasets cache (`EYEVLM_VLLM_OVERWRITE_CACHE=0`), sets the H100 MIG patch on `mig:` GPUs, and resolves `model_name_or_path` to its local snapshot |
| `env: train` | run in `EYEVLM_TRAIN_ENV` (default: `EYEVLM_VLLM_ENV`) |
| `env_file: path` | read the `*_KEY` variables of this file (API keys; never printed) |

**Resources.** `slurm.gpus` is `h100:<n>`, `mig:<n>` (an H100 MIG slice, `EYEVLM_GPU_MIG_TYPE`; a full GPU where the
site has no slices) or `null` (CPU job). Every job requests one node (`--nodes=1`). Partition, account, QOS and GPU
type names come from `configs/site.env`.

**Smoke mode.** `--smoke N` applies the file's `smoke:` overrides, then sets every `max_samples` / `max-samples` to N
and the time limit to 1 h, and writes under `outputs/smoke/` unless `--output-root` is given.
`scripts/smoke_test.sh` runs one smoke job for each kind of run.
