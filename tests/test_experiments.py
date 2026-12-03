# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

"""The experiment files in configs/experiments/ must resolve, and every step must be accepted by the script it runs.

These checks run without GPUs, data or models: they cover the runner (run.py), the experiment YAML files and the two
helper scripts the experiments call.
"""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tests"))

import run as runner  # noqa: E402


SITE = {
    "EYEVLM_GPU_TYPE": "h100",
    "EYEVLM_GPU_MIG_TYPE": "h100_mig_40gb",
    "EYEVLM_VLLM_ENV": "eyevlm",
    "EYEVLM_TRAIN_ENV": "eyevlm",
    "EYEVLM_API_ENV_FILE": ".env.local",
}
EXPERIMENT_FILES = sorted((REPO_ROOT / "configs" / "experiments").glob("*.yaml"))


def entrypoint_parameters(script: str) -> tuple[set[str], bool]:
    """Read the parameters of the function a script passes to run_with_optional_yaml (no import needed)."""
    tree = ast.parse((REPO_ROOT / script).read_text(encoding="utf-8"))
    names = [
        node.args[0].id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "run_with_optional_yaml"
    ]
    assert len(names) == 1, f"{script}: expected one run_with_optional_yaml(...) call"
    func = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == names[0])
    params = {a.arg for a in func.args.args + func.args.kwonlyargs}
    return params, func.args.kwarg is not None


def load_evaluation_module(script: str):
    """Import an evaluation script by path (they import their helpers from evaluation/)."""
    sys.path.insert(0, str(REPO_ROOT / "evaluation"))
    try:
        name = "experiment_check_" + Path(script).stem.replace("-", "_")
        spec = importlib.util.spec_from_file_location(name, REPO_ROOT / script)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(REPO_ROOT / "evaluation"))


def all_runs() -> list[dict]:
    runs = []
    for path in EXPERIMENT_FILES:
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))
        for raw in runner.expand_runs(spec):
            runs.append(runner.resolve_run(raw, spec["name"], "outputs", SITE))
    return runs


RUNS = all_runs()
STEPS = [(run, name, step) for run in RUNS for name, step in run["steps"].items()]


def step_id(item) -> str:
    run, name, _ = item
    return f"{run['experiment']}/{run['name']}/{name}"


def test_experiment_files_exist_and_name_matches():
    assert len(EXPERIMENT_FILES) >= 10
    for path in EXPERIMENT_FILES:
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert spec["name"] == path.stem
        assert spec["runs"], path


def test_every_run_has_steps_and_resources():
    for run in RUNS:
        assert run["steps"], run["name"]
        assert run["slurm"].get("time"), run["name"]
        gpus = run["slurm"].get("gpus")
        assert gpus is None or str(gpus).split(":")[0] in {"h100", "mig"}, (run["name"], gpus)


@pytest.mark.parametrize("item", STEPS, ids=step_id)
def test_step_entry_point_exists(item):
    _, _, step = item
    if "script" in step:
        assert (REPO_ROOT / step["script"]).is_file(), step["script"]
    elif "module" in step:
        assert (REPO_ROOT / (step["module"].replace(".", "/") + ".py")).is_file(), step["module"]
    else:
        assert step["command"][0] == "llamafactory-cli"
        configs = [a for a in step["command"] if str(a).endswith(".yaml")]
        assert all((REPO_ROOT / c).is_file() for c in configs), configs


@pytest.mark.parametrize("item", [s for s in STEPS if s[2].get("script", "").startswith("inference/")], ids=step_id)
def test_inference_step_arguments_are_entrypoint_parameters(item):
    _, _, step = item
    params, has_kwargs = entrypoint_parameters(step["script"])
    unknown = set(step["args"]) - params
    assert has_kwargs or not unknown, f"not accepted by {step['script']}: {sorted(unknown)}"


@pytest.mark.parametrize(
    "item",
    [
        s
        for s in STEPS
        if s[2].get("script", "").startswith("evaluation/evaluation-") and s[2].get("style", "yaml") == "yaml"
    ],
    ids=step_id,
)
def test_evaluation_step_arguments_parse(item, tmp_path, monkeypatch):
    _, _, step = item
    config = tmp_path / "eval.yaml"
    config.write_text(yaml.safe_dump(step["args"]), encoding="utf-8")
    module = load_evaluation_module(step["script"])
    if hasattr(module, "parse_args"):
        module.parse_args([str(config)])
    else:  # evaluation-SG-subset.py parses inside main()
        monkeypatch.setattr(module, "evaluate_subset", lambda **kwargs: None)
        monkeypatch.setattr(sys, "argv", [step["script"], str(config)])
        module.main()


def test_gaze_following_evaluation_sees_the_coordinate_scale():
    """evaluation-q1.py reads ambiguous coordinates as 0-1000 only when the prediction path contains "qwen"."""
    for run in RUNS:
        steps = run["steps"]
        if steps.get("eval", {}).get("script") != "evaluation/evaluation-q1.py":
            continue
        infer = next(s for n, s in steps.items() if n == "infer")
        qwen_coordinates = "qwen" in str(infer["args"].get("template", "")).lower()
        assert qwen_coordinates == ("qwen" in steps["eval"]["args"]["pred_json"].lower()), run["name"]


def test_vllm_steps_keep_the_dataset_cache_and_patch_mig_slices():
    for run in RUNS:
        for step in run["steps"].values():
            if not step.get("vllm"):
                continue
            env = runner.step_env(run, step, SITE)
            assert env["EYEVLM_VLLM_OVERWRITE_CACHE"] == "0"
            assert (env.get("EYEVLM_ENABLE_VLLM_MIG_UUID_PATCH") == "1") == str(run["slurm"]["gpus"]).startswith(
                "mig:"
            )


def test_mig_patch_is_off_where_the_site_has_no_mig_slices():
    run = next(r for r in RUNS if str(r["slurm"].get("gpus")).startswith("mig:"))
    step = next(s for s in run["steps"].values() if s.get("vllm"))
    site = {**SITE, "EYEVLM_GPU_MIG_TYPE": "h100"}
    assert "EYEVLM_ENABLE_VLLM_MIG_UUID_PATCH" not in runner.step_env(run, step, site)
    assert runner.gpu_request(run["slurm"], site) == "h100:1"


def test_tensor_parallel_runs_request_enough_gpus_and_disable_custom_all_reduce():
    for run in RUNS:
        for step in run["steps"].values():
            tp = step.get("args", {}).get("tensor_parallel_size", 1)
            if isinstance(tp, int) and tp > 1:
                assert int(str(run["slurm"]["gpus"]).split(":")[1]) >= tp, run["name"]
                if "InternVL3_5-38B" in str(step["args"].get("model_name_or_path")):
                    assert step["args"]["disable_custom_all_reduce"] is True, run["name"]


def test_step_command_lines():
    run = {"out": "outputs/x/y"}
    assert runner.step_argv(run, "infer", {"script": "a.py", "args": {"k": 1}}) == [
        "python",
        "a.py",
        "outputs/x/y/configs/infer.yaml",
    ]
    cli = {"module": "m.n", "style": "cli", "args": {"a-b": 2, "flag": True, "off": False, "lst": [1, 2]}}
    assert runner.step_argv(run, "s", cli) == ["python", "-m", "m.n", "--a-b", "2", "--flag", "--lst", "1", "2"]
    kv = {"command": ["llamafactory-cli", "train", "c.yaml"], "style": "kv", "args": {"max_steps": 2}}
    assert runner.step_argv(run, "train", kv) == ["llamafactory-cli", "train", "c.yaml", "max_steps=2"]


def test_placeholders_keep_types_and_json():
    variables = {"n": 2, "flag": True, "name": "x"}
    assert runner.substitute("{n}", variables, {}) == 2
    assert runner.substitute("a_{name}_{n}", variables, {}) == "a_x_2"
    assert runner.substitute('{"dtype":"bfloat16"}', variables, {}) == '{"dtype":"bfloat16"}'
    assert runner.substitute("${HOME_DIR}/f", variables, {"HOME_DIR": "/h"}) == "/h/f"
    with pytest.raises(KeyError):
        runner.substitute("{missing}", variables, {})


def test_dry_run_prints_and_writes_nothing(tmp_path):
    experiment = "configs/experiments/data_scale.yaml"
    result = subprocess.run(
        [sys.executable, "run.py", experiment, "qwen8b_n1000", "--smoke", "4", "--output-root", str(tmp_path / "o")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "max_samples: 4" in result.stdout
    assert "#SBATCH --nodes=1" in result.stdout
    assert not (tmp_path / "o").exists()


def test_tokenizer_overlay(tmp_path):
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from make_tokenizer_overlay import make_overlay

    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors").write_text("w")
    (model / "tokenizer_config.json").write_text('{"own": true}')
    override = tmp_path / "tok.json"
    override.write_text('{"base": true}')
    out = make_overlay(str(model), str(override), str(tmp_path / "overlay"))
    assert (out / "model.safetensors").is_symlink()
    assert json.loads((out / "tokenizer_config.json").read_text()) == {"base": True}
    make_overlay(str(model), str(override), str(out))  # replaces its own overlay
    with pytest.raises(SystemExit):
        make_overlay(str(model), str(override), str(model))  # never replaces another directory


def test_text_only_data(tmp_path):
    rows = [
        {
            "images": ["a.jpg"],
            "conversations": [{"from": "human", "value": "<image>Q <image>"}, {"from": "gpt", "value": "<image>A"}],
            "metadata": {"label": 1},
        }
    ]
    (tmp_path / "vat_test_sa_qwen_sharegpt_meta.json").write_text(json.dumps(rows))
    subprocess.run(
        [
            sys.executable,
            "scripts/prepare_text_only_data.py",
            "--data_dir",
            str(tmp_path),
            "--output_dir",
            str(tmp_path / "o"),
            "--tasks",
            "sa",
        ],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
    )
    out = json.loads((tmp_path / "o" / "vat_test_sa_qwen_sharegpt_meta_text_only.json").read_text())
    assert out == [
        {
            "conversations": [{"from": "human", "value": "Q <image>"}, {"from": "gpt", "value": "<image>A"}],
            "metadata": {"label": 1},
        }
    ]
    info = json.loads((tmp_path / "o" / "dataset_info.json").read_text())
    assert info["vat_test_sa_qwen_sharegpt_meta_text_only"]["columns"] == {"messages": "conversations"}


def test_smoke_limits_samples_of_every_vllm_step():
    """--smoke caps the samples of every vLLM inference step, also where the run leaves max_samples to the script."""
    for run, name, step in STEPS:
        if not step.get("vllm"):
            continue
        smoke = copy.deepcopy(run)
        runner.apply_smoke(smoke, 16)
        args = smoke["steps"][name]["args"]
        assert any(args.get(key) == 16 for key in runner.SAMPLE_KEYS), f"{run['name']}.{name}"
