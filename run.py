#!/usr/bin/env python
# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

"""Run the paper experiments from their YAML files in configs/experiments/.

    python run.py configs/experiments/<experiment>.yaml --list              # runs of an experiment
    python run.py configs/experiments/<experiment>.yaml [RUN ...]           # print the full config and commands (dry run)
    python run.py configs/experiments/<experiment>.yaml [RUN ...] --submit  # one SLURM job per run
    python run.py configs/experiments/<experiment>.yaml RUN --local         # run now, in this shell or allocation

RUN is a run name or a glob pattern (default: all runs). Other options:

    --steps infer,eval        run only these steps of each run
    --set KEY=VALUE           override a value of the resolved run, e.g. --set steps.infer.args.batch_size=8
    --smoke [N]               N samples per inference step (default 16), outputs under outputs/smoke/
    --output-root DIR         root of the run outputs (default: outputs)

Each run writes everything to <output-root>/<experiment>/<run>/: the resolved configuration (run.yaml), the argument
file of every step (configs/<step>.yaml), predictions and metrics. Site settings (SLURM, conda environments, data and
model locations) come from configs/site.env. See configs/experiments/README.md for the file format.
"""

from __future__ import annotations

import argparse
import copy
import fnmatch
import itertools
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parent
RUN_KEYS = {"description", "paper", "slurm", "vars", "steps", "smoke"}
STEP_KEYS = {"script", "module", "command", "args", "style", "env", "vllm", "env_file", "description"}
VLLM_ENV = {
    "EYEVLM_VLLM_OVERWRITE_CACHE": "0",  # overwriting the datasets cache causes bus errors on the cluster
    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    "VLLM_USE_FLASHINFER_SAMPLER": "0",
}
BASE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "DISABLE_VERSION_CHECK": "1",
    "TOKENIZERS_PARALLELISM": "false",
}
PLACEHOLDER = re.compile(r"(?<!\$)\{([A-Za-z_][A-Za-z0-9_]*)\}")
SITE_VAR = re.compile(r"\$\{([A-Z_][A-Z0-9_]*)\}")
SAMPLE_KEYS = ("max_samples", "max-samples")


# ---------------------------------------------------------------------------------------------------------------------
# Site settings
# ---------------------------------------------------------------------------------------------------------------------
def load_site_env() -> dict[str, str]:
    """Return the environment after sourcing configs/site.env (or EYEVLM_SITE_ENV)."""
    site_env = os.environ.get("EYEVLM_SITE_ENV") or str(REPO_ROOT / "configs" / "site.env")
    if not Path(site_env).is_file():
        sys.exit(f"ERROR: site settings not found: {site_env}")
    out = subprocess.run(
        ["bash", "-c", 'set -a; source "$1" >/dev/null; env -0', "site", site_env],
        capture_output=True,
        check=True,
        cwd=REPO_ROOT,
    ).stdout
    env = dict(item.split("=", 1) for item in out.decode().split("\0") if "=" in item)
    env.pop("_", None)
    return env


# ---------------------------------------------------------------------------------------------------------------------
# Experiment file -> runs
# ---------------------------------------------------------------------------------------------------------------------
def deep_merge(base: Any, override: Any) -> Any:
    """Merge override into base (dicts recursively; a None value deletes the key)."""
    if not isinstance(base, dict) or not isinstance(override, dict):
        return copy.deepcopy(override)
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if value is None:
            merged.pop(key, None)
        elif isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def expand_runs(spec: dict) -> list[dict]:
    """Expand the `runs:` list of an experiment into fully merged runs (before placeholder substitution)."""
    defaults = {k: v for k, v in spec.items() if k in RUN_KEYS - {"description", "paper"}}
    templates = spec.get("templates", {})
    runs = []
    for item in spec["runs"]:
        base = deep_merge(defaults, templates[item["template"]]) if "template" in item else defaults
        own = {k: v for k, v in item.items() if k in RUN_KEYS}
        unknown = set(item) - RUN_KEYS - {"name", "template", "matrix", "exclude"}
        if unknown:
            sys.exit(f"ERROR: unknown keys in run {item.get('name', item)}: {sorted(unknown)}")
        axes = list(item.get("matrix", {}).items())
        for combo in itertools.product(*[list(values.items()) for _, values in axes]) if axes else [()]:
            axis_vars = {axis: key for (axis, _), (key, _) in zip(axes, combo)}
            if any(all(axis_vars.get(a) == v for a, v in ex.items()) for ex in item.get("exclude", [])):
                continue
            run = base
            for _, override in combo:
                run = deep_merge(run, override or {})
            run = deep_merge(run, own)
            run["vars"] = {**run.get("vars", {}), **axis_vars}
            name = item.get("name") or "_".join(axis_vars.values())
            run["name"] = PLACEHOLDER.sub(lambda m: str(axis_vars.get(m.group(1), m.group(0))), name)
            runs.append(run)
    names = [r["name"] for r in runs]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        sys.exit(f"ERROR: duplicate run names: {duplicates}")
    return runs


def substitute(value: Any, variables: dict[str, Any], site: dict[str, str]) -> Any:
    """Replace {var} and ${SITE_VAR} in strings; a string that is exactly one {var} takes the variable's type."""
    if isinstance(value, dict):
        return {k: substitute(v, variables, site) for k, v in value.items()}
    if isinstance(value, list):
        return [substitute(v, variables, site) for v in value]
    if not isinstance(value, str):
        return value
    whole = PLACEHOLDER.fullmatch(value)
    if whole and whole.group(1) in variables:
        return substitute(variables[whole.group(1)], variables, site)

    def var(match: re.Match) -> str:
        name = match.group(1)
        if name not in variables:
            raise KeyError(f"undefined variable {{{name}}} in {value!r}")
        resolved = substitute(variables[name], variables, site)
        return json.dumps(resolved) if isinstance(resolved, bool) else str(resolved)

    value = PLACEHOLDER.sub(var, value)
    return SITE_VAR.sub(lambda m: site.get(m.group(1), ""), value)


def resolve_run(run: dict, experiment: str, output_root: str, site: dict[str, str]) -> dict:
    """Substitute every placeholder; built-ins: {run}, {experiment}, {out} (the run directory), {root} (output root)."""
    out = f"{output_root}/{experiment}/{run['name']}"
    variables = {**run.get("vars", {}), "run": run["name"], "experiment": experiment, "out": out, "root": output_root}
    resolved = {
        "name": run["name"],
        "experiment": experiment,
        "out": out,
        "slurm": substitute(run.get("slurm", {}), variables, site),
        "vars": {k: substitute(v, variables, site) for k, v in run.get("vars", {}).items()},
        "steps": {},
    }
    for step_name, step in run.get("steps", {}).items():
        if step is None:
            continue
        unknown = set(step) - STEP_KEYS
        if unknown:
            sys.exit(f"ERROR: unknown keys in step {run['name']}.{step_name}: {sorted(unknown)}")
        resolved["steps"][step_name] = substitute(step, variables, site)
    return resolved


def apply_set(run: dict, assignments: list[str]) -> None:
    """Apply --set KEY=VALUE (dotted keys, YAML values) to a resolved run."""
    for assignment in assignments:
        key, _, raw = assignment.partition("=")
        target = run
        parts = key.split(".")
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = yaml.safe_load(raw) if raw else ""


def apply_smoke(run: dict, samples: int) -> None:
    """Smoke mode (after the experiment's `smoke:` overrides): 1 h jobs and N samples wherever a step limits samples.

    vLLM inference steps that leave the sample count to the script default (no sample key) also get max_samples=N.
    """
    run["slurm"]["time"] = "01:00:00"
    for step in run["steps"].values():
        args = step.setdefault("args", {})
        keys = [key for key in SAMPLE_KEYS if key in args]
        if not keys and step.get("vllm"):
            keys = ["max_samples"]
        for key in keys:
            args[key] = samples


# ---------------------------------------------------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------------------------------------------------
def gpu_request(slurm: dict, site: dict[str, str]) -> str | None:
    """Map the run's `gpus: <h100|mig>:<n>` to the site's GRES names (None for CPU jobs)."""
    gpus = slurm.get("gpus")
    if not gpus:
        return None
    kind, _, count = str(gpus).partition(":")
    gres = {"h100": site.get("EYEVLM_GPU_TYPE", "h100"), "mig": site.get("EYEVLM_GPU_MIG_TYPE", "")}.get(kind, kind)
    return f"{gres or site.get('EYEVLM_GPU_TYPE', 'h100')}:{count or 1}"


def uses_mig(slurm: dict, site: dict[str, str]) -> bool:
    """The MIG fix is needed when the run asks for a MIG slice and the site has MIG slices."""
    gpu_type, mig_type = site.get("EYEVLM_GPU_TYPE", "h100"), site.get("EYEVLM_GPU_MIG_TYPE", "")
    return str(slurm.get("gpus", "")).startswith("mig:") and bool(mig_type) and mig_type != gpu_type


def conda_env(step: dict, site: dict[str, str]) -> str:
    role = step.get("env", "vllm")
    return site.get("EYEVLM_TRAIN_ENV" if role == "train" else "EYEVLM_VLLM_ENV", "eyevlm")


def step_argv(run: dict, step_name: str, step: dict) -> list[str]:
    """Command line of a step; YAML-style steps read their arguments from <out>/configs/<step>.yaml."""
    style = step.get("style", "yaml")
    args = step.get("args", {})
    if "command" in step:
        argv = [str(a) for a in step["command"]]
    elif "module" in step:
        argv = ["python", "-m", step["module"]]
    else:
        argv = ["python", step["script"]]
    if style == "yaml":
        return argv + [f"{run['out']}/configs/{step_name}.yaml"] if args else argv
    if style == "kv":  # llamafactory-cli: key=value words
        return argv + [f"{k}={v}" for k, v in args.items()]
    for key, value in args.items():  # style == "cli"
        if value is None or value is False:
            continue
        argv.append(f"--{key}")
        if value is True:
            continue
        argv += [str(v) for v in value] if isinstance(value, list) else [str(value)]
    return argv


def step_env(run: dict, step: dict, site: dict[str, str]) -> dict[str, str]:
    """Variables set for a step (on top of the site settings)."""
    env = dict(BASE_ENV)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}:{REPO_ROOT}"
    env["XDG_CACHE_HOME"] = str(REPO_ROOT / ".cache")
    env["MPLCONFIGDIR"] = str(REPO_ROOT / ".cache" / "matplotlib")
    if step.get("vllm"):
        env.update(VLLM_ENV)
        if uses_mig(run["slurm"], site):
            env["EYEVLM_ENABLE_VLLM_MIG_UUID_PATCH"] = "1"  # loaded through sitecustomize.py (repo root on PYTHONPATH)
    return env


def describe(run: dict, site: dict[str, str]) -> dict:
    """The full resolved run, as printed and saved to run.yaml."""
    slurm = dict(run["slurm"])
    slurm["gpus"] = gpu_request(slurm, site)
    steps = {}
    for name, step in run["steps"].items():
        steps[name] = {
            "command": shlex.join(step_argv(run, name, step)),
            "conda_env": conda_env(step, site),
            "env": step_env(run, step, site),
            **{k: v for k, v in step.items() if k in {"script", "module", "env_file", "args"}},
        }
    return {
        "experiment": run["experiment"],
        "run": run["name"],
        "output_dir": run["out"],
        "slurm": slurm,
        "vars": run["vars"],
        "steps": steps,
        "site": {
            k: site.get(k, "") for k in sorted(site) if k.startswith(("EYEVLM_", "SBATCH_", "HF_")) or k == "CONDA_SH"
        },
    }


# ---------------------------------------------------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------------------------------------------------
def in_conda_env(argv: list[str], target_env: str, site: dict[str, str]) -> list[str]:
    """Run argv in another conda environment than the active one."""
    if target_env == os.environ.get("CONDA_DEFAULT_ENV", ""):
        return argv
    conda_sh = site.get("CONDA_SH") or ""
    script = (
        f'source "{conda_sh}" && conda activate {target_env} && '
        'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" && exec "$@"'
    )
    return ["bash", "-c", script, "step", *argv]


def resolve_model_snapshot(args: dict, env: dict[str, str], target_env: str, site: dict[str, str]) -> None:
    """Replace a Hugging Face model id by its local snapshot directory (offline), as the paper launchers did."""
    model = args.get("model_name_or_path")
    if not isinstance(model, str) or (REPO_ROOT / model).exists() or model.startswith(("/", ".", "saves/")):
        return
    code = (
        "import sys; from huggingface_hub import snapshot_download as s; print(s(sys.argv[1], local_files_only=True))"
    )
    argv = in_conda_env(["python", "-c", code, model], target_env, site)
    result = subprocess.run(argv, capture_output=True, text=True, env=env, cwd=REPO_ROOT)
    if result.returncode != 0:
        sys.exit(f"ERROR: model {model} is not in the Hugging Face cache ({site.get('HF_HOME')}):\n{result.stderr}")
    args["model_name_or_path"] = result.stdout.strip().splitlines()[-1]


def load_env_file(path: str) -> dict[str, str]:
    """Variables of an env file (e.g. the API key file), without printing them."""
    if not path or not (REPO_ROOT / path).is_file():
        sys.exit(f"ERROR: env file not found: {path!r} (set EYEVLM_API_ENV_FILE in configs/site.env)")
    out = subprocess.run(
        ["bash", "-c", 'set -a; source "$1" >/dev/null; env -0', "envfile", path],
        capture_output=True,
        check=True,
        cwd=REPO_ROOT,
        env={"PATH": os.environ.get("PATH", "")},
    ).stdout
    return {k: v for k, v in (i.split("=", 1) for i in out.decode().split("\0") if "=" in i) if k.endswith("_KEY")}


def run_local(run: dict, site: dict[str, str]) -> None:
    """Execute the steps of a run in order, in the current allocation."""
    out = REPO_ROOT / run["out"]
    (out / "configs").mkdir(parents=True, exist_ok=True)
    for name, step in run["steps"].items():
        env = {**os.environ, **site, **step_env(run, step, site)}
        target_env = conda_env(step, site)
        if step.get("vllm") and "args" in step:
            resolve_model_snapshot(step["args"], env, target_env, site)
        if step.get("style", "yaml") == "yaml" and step.get("args"):
            (out / "configs" / f"{name}.yaml").write_text(yaml.safe_dump(step["args"], sort_keys=False))
        if step.get("env_file"):
            env.update(load_env_file(step["env_file"]))
        command = step_argv(run, name, step)
        print(f"\n=== {run['name']} / {name} (conda env {target_env}): {shlex.join(command)}", flush=True)
        result = subprocess.run(in_conda_env(command, target_env, site), env=env, cwd=REPO_ROOT)
        if result.returncode != 0:
            sys.exit(f"ERROR: step {name} of {run['name']} failed with exit code {result.returncode}")
    print(f"\nDone: {run['name']} -> {run['out']}")


def submit(run: dict, site: dict[str, str], forward: list[str], experiment_file: str, dry: bool) -> None:
    """Write <out>/job.sh and submit it with sbatch (one job per run)."""
    slurm = run["slurm"]
    gres = gpu_request(slurm, site)
    job_name = slurm.get("job_name", f"{run['experiment']}_{run['name']}")[:64]
    header = [
        f"#SBATCH -J {job_name}",
        "#SBATCH -o logs/%j_%x.out",
        "#SBATCH -e logs/%j_%x.err",
        f"#SBATCH -t {slurm.get('time', '08:00:00')}",
        f"#SBATCH -c {slurm.get('cpus', 16)}",
        f"#SBATCH --mem {slurm.get('mem', '64G')}",
        "#SBATCH --nodes=1",
    ]
    env = {**os.environ, **site}
    if gres:
        header.append(f"#SBATCH --gpus={gres}")
    elif site.get("EYEVLM_SLURM_CPU_PARTITION"):
        env["SBATCH_PARTITION"] = site["EYEVLM_SLURM_CPU_PARTITION"]
    else:
        env.pop("SBATCH_PARTITION", None)
    first_env = conda_env(next(iter(run["steps"].values()), {}), site)
    command = shlex.join(["python", "run.py", experiment_file, run["name"], "--local", *forward])
    script = "\n".join(
        [
            "#!/bin/bash",
            *header,
            "set -euo pipefail",
            f"cd {shlex.quote(str(REPO_ROOT))}",
            f'source "${{CONDA_SH:-{site.get("CONDA_SH", "")}}}"',
            f"conda activate {first_env}",
            'export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"',
            command,
            "",
        ]
    )
    print(f"--- job script for {run['name']} ---\n{script}")
    if dry:
        return
    out = REPO_ROOT / run["out"]
    out.mkdir(parents=True, exist_ok=True)
    (REPO_ROOT / "logs").mkdir(exist_ok=True)
    (out / "run.yaml").write_text(yaml.safe_dump(describe(run, site), sort_keys=False))
    job_file = out / "job.sh"
    job_file.write_text(script)
    result = subprocess.run(["sbatch", str(job_file)], env=env, cwd=REPO_ROOT, capture_output=True, text=True)
    print(result.stdout.strip() or result.stderr.strip())
    if result.returncode != 0:
        sys.exit(f"ERROR: sbatch failed for {run['name']}")


# ---------------------------------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("experiment", help="configs/experiments/<experiment>.yaml")
    parser.add_argument("runs", nargs="*", help="run names or glob patterns (default: all)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="list the runs")
    mode.add_argument("--submit", action="store_true", help="submit one SLURM job per run")
    mode.add_argument("--local", action="store_true", help="run the steps now")
    parser.add_argument("--steps", default="", help="comma-separated steps to run (default: all)")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a resolved value")
    parser.add_argument("--smoke", nargs="?", const=16, type=int, help="smoke test with N samples (default 16)")
    parser.add_argument("--output-root", default=None, help="root of the run outputs (default: outputs)")
    args = parser.parse_args(argv)

    os.chdir(REPO_ROOT)
    experiment_file = os.path.relpath(Path(args.experiment).resolve(), REPO_ROOT)
    spec = yaml.safe_load(Path(experiment_file).read_text())
    experiment = spec.get("name", Path(experiment_file).stem)
    runs = expand_runs(spec)
    patterns = args.runs or ["*"]
    selected = [r for r in runs if any(fnmatch.fnmatchcase(r["name"], p) for p in patterns)]
    missing = [p for p in patterns if not any(fnmatch.fnmatchcase(r["name"], p) for r in runs)]
    if missing:
        sys.exit(f"ERROR: no run matches {missing}; runs: {', '.join(r['name'] for r in runs)}")

    if args.list:
        for run in selected:
            gpus = run.get("slurm", {}).get("gpus", "cpu")
            print(
                f"{run['name']:<48} {str(gpus):<8} {run.get('slurm', {}).get('time', ''):<9} "
                f"steps: {', '.join(k for k, v in run.get('steps', {}).items() if v)}"
            )
        return

    site = load_site_env()
    output_root = args.output_root or ("outputs/smoke" if args.smoke else "outputs")
    forward = [f"--set={s}" for s in args.set] + (["--steps", args.steps] if args.steps else [])
    forward += ([f"--smoke={args.smoke}"] if args.smoke else []) + ["--output-root", output_root]
    for raw in selected:
        if args.smoke:  # the experiment's smoke overrides, for the steps this run has
            smoke = copy.deepcopy(spec.get("smoke") or {})
            smoke["steps"] = {k: v for k, v in smoke.get("steps", {}).items() if raw.get("steps", {}).get(k)}
            raw = deep_merge(raw, smoke)
        run = resolve_run(raw, experiment, output_root, site)
        if args.smoke:
            apply_smoke(run, args.smoke)
        apply_set(run, args.set)
        if args.steps:
            keep = args.steps.split(",")
            unknown = set(keep) - set(run["steps"])
            if unknown:
                sys.exit(f"ERROR: {run['name']} has no step {sorted(unknown)}; steps: {list(run['steps'])}")
            run["steps"] = {k: v for k, v in run["steps"].items() if k in keep}
        print(f"========== {experiment} / {run['name']} ==========")
        print(yaml.safe_dump(describe(run, site), sort_keys=False, width=200))
        if args.local:
            run_local(run, site)
        elif args.submit:
            submit(run, site, forward, experiment_file, dry=False)
        else:
            submit(run, site, forward, experiment_file, dry=True)
    if not (args.local or args.submit):
        print(f"Dry run: {len(selected)} run(s) printed, nothing written or submitted (add --submit or --local).")


if __name__ == "__main__":
    main()
