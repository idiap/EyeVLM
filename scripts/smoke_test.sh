#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

# Smoke test of the experiments on a few samples, using the settings in configs/site.env. Run it from the conda
# environment (it calls run.py), after `bash scripts/setup_site.sh`.
#
#   MODE=dryrun bash scripts/smoke_test.sh         # resolve every run of every experiment and print the smoke jobs
#   MODE=local  bash scripts/smoke_test.sh         # CPU checks: QA generation, MTGS post-processing, tests
#   MODE=submit bash scripts/smoke_test.sh         # submit the GPU smoke jobs (inference + evaluation, 2-step training)
#   MODE=status bash scripts/smoke_test.sh         # job states and the files each job wrote
#   JOBS=zs_gf_incontext,train_ftspec_gf MODE=submit bash scripts/smoke_test.sh   # a subset
#
# Each job is one run of configs/experiments/ with `run.py --smoke N`: N samples per inference step, 2 training steps
# on N samples, 1 h jobs, and everything written under outputs/smoke/<TAG>/ (never to saves/). The API job (paid
# requests) is only dry-run; submit it with JOBS=api_sg.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
source "${EYEVLM_SITE_ENV:-configs/site.env}"

MODE="${MODE:-dryrun}"
JOBS="${JOBS:-all}"
TAG="${TAG:-smoke}"
SMOKE_SAMPLES="${SMOKE_SAMPLES:-16}"
PYTHON="${PYTHON:-python}"
OUT="outputs/smoke/${TAG}"
STATE="${OUT}/jobs.tsv"
E="configs/experiments"

GPU_JOBS=(
  zs_gf_incontext zs_vat_incontext zs_gf_prbase zs_internvl38b_cp sg_prbase_vat_sa sg_incontext_vat_lah sg_qwen32b_cp_laeo
  ft_gf ft_vatcp_vat ft_alld_cp ft_size_n1000 ft_sg_vat ft_sg_alld_cp_val sampling_r01 textonly_lah textonly_llm_sa grid2
  train_ftspec_gf train_ftspec_vat_sg train_alld_gfosg train_size_n1000
)
API_JOBS=(api_sg)

# job_spec <name>: "<experiment file>|<run>|<paper result>"
job_spec() {
  case "$1" in
    zs_gf_incontext) echo "${E}/zero_shot_benchmark.yaml|gf_qwen8b_gazefollow|Tab. 1, 2 (PrInContext-CoT)" ;;
    zs_vat_incontext) echo "${E}/zero_shot_benchmark.yaml|gf_qwen8b_vat|Tab. 2" ;;
    zs_gf_prbase) echo "${E}/zero_shot_prompts.yaml|gf_qwen8b_prbase|Tab. 1 (PrBase)" ;;
    zs_internvl38b_cp) echo "${E}/zero_shot_benchmark.yaml|gf_internvl38b_childplay|Tab. 6 (InternVL3.5-38B, 2 GPUs)" ;;
    sg_prbase_vat_sa) echo "${E}/zero_shot_prompts.yaml|sg_qwen8b_vat_prbase_sa|Tab. 1 (social gaze PrBase)" ;;
    sg_incontext_vat_lah) echo "${E}/zero_shot_prompts.yaml|sg_qwen8b_vat_princontext_lah|Tab. 1 (PrInContext-CoT)" ;;
    sg_qwen32b_cp_laeo) echo "${E}/zero_shot_benchmark.yaml|sg_qwen32b_childplay_laeo|Tab. 3 (Qwen3-VL-32B)" ;;
    ft_gf) echo "${E}/finetuned.yaml|gf_qwen8b_ftspec_gazefollow|Tab. 2, 4, 9 (FTspec GazeFollow)" ;;
    ft_vatcp_vat) echo "${E}/finetuned.yaml|vatcp_qwen8b_ftspec_vat|Tab. 2 (FTspec VAT)" ;;
    ft_alld_cp) echo "${E}/finetuned.yaml|vatcp_qwen8b_alld_gfosg_childplay|Tab. 6 (AllD/GFo+SG ChildPlay)" ;;
    ft_size_n1000) echo "${E}/data_scale.yaml|qwen8b_n1000|Tab. 10 (data scale)" ;;
    ft_sg_vat) echo "${E}/finetuned.yaml|sg_qwen8b_ftspec_vat_test|Tab. 3, 4 (FTspec social gaze)" ;;
    ft_sg_alld_cp_val) echo "${E}/finetuned.yaml|sg_qwen8b_alld_gfosg_childplay_val|Tab. 3 (AllD/GFo+SG, validation)" ;;
    sampling_r01) echo "${E}/sampling.yaml|qwen8b_t07_r01|Tab. 8 (sampling)" ;;
    textonly_lah) echo "${E}/blind_baselines.yaml|text_qwen3vl8b_lah|Tab. 11 (text-only VLM)" ;;
    textonly_llm_sa) echo "${E}/blind_baselines.yaml|text_qwen3_8b_sa|Tab. 11 (text-only LLM)" ;;
    grid2) echo "${E}/grid.yaml|qwen8b_grid2|Tab. 12 (grid 2x2)" ;;
    train_ftspec_gf) echo "${E}/training.yaml|train_gf_qwen8b|Training: FTspec GazeFollow (stage 1)" ;;
    train_ftspec_vat_sg) echo "${E}/training.yaml|train_ftspec_vat_sg|Training: FTspec stage 2 (VAT social gaze)" ;;
    train_alld_gfosg) echo "${E}/training.yaml|train_alld_gfosg|Training: AllD/GFo+SG" ;;
    train_size_n1000) echo "${E}/training.yaml|train_gf_qwen8b_n1000|Training: data scale" ;;
    api_sg) echo "${E}/api_models.yaml|sg_gemini31pro_lah|Tab. 4 (API, social gaze)" ;;
    *) echo "ERROR: unknown job $1" >&2; return 1 ;;
  esac
}

selected_jobs() {
  if [[ "${JOBS}" == "all" && "${MODE}" == dryrun ]]; then printf '%s\n' "${GPU_JOBS[@]}" "${API_JOBS[@]}"
  elif [[ "${JOBS}" == "all" ]]; then printf '%s\n' "${GPU_JOBS[@]}"; else tr ',' '\n' <<<"${JOBS}"; fi
}

# run.py arguments of smoke job <name>
smoke_args() {
  echo "--smoke ${SMOKE_SAMPLES} --output-root ${OUT} --set slurm.job_name=smoke_$1"
}

echo "Final configuration:"
for name in REPO_ROOT MODE JOBS TAG SMOKE_SAMPLES PYTHON OUT SBATCH_PARTITION SBATCH_ACCOUNT SBATCH_QOS \
  EYEVLM_GPU_TYPE EYEVLM_GPU_MIG_TYPE EYEVLM_TRAIN_ENV EYEVLM_VLLM_ENV HF_HOME; do
  echo "  ${name}=${!name:-}"
done

run_dryrun() {  # writes nothing
  local failed=0 name experiment run table file log
  log="$(mktemp)"
  echo "== Every run of every experiment resolves"
  for file in "${E}"/*.yaml; do
    if "${PYTHON}" run.py "${file}" >"${log}" 2>&1; then
      printf '  %-8s %-26s %s runs\n' ok "$(basename "${file}")" "$(grep -c '^--- job script' "${log}")"
    else
      printf '  %-8s %s\n' FAILED "$(basename "${file}")"; tail -3 "${log}"; failed=$((failed + 1))
    fi
  done
  echo "== Smoke jobs"
  while read -r name; do
    IFS='|' read -r experiment run table <<<"$(job_spec "${name}")"
    # shellcheck disable=SC2046
    if "${PYTHON}" run.py "${experiment}" "${run}" $(smoke_args "${name}") >"${log}" 2>&1; then
      printf '  %-8s %-22s %-36s %s\n' ok "${name}" "${run}" "${table}"
    else
      printf '  %-8s %-22s %-36s %s\n' FAILED "${name}" "${run}" "${table}"; tail -3 "${log}"; failed=$((failed + 1))
    fi
  done < <(selected_jobs)
  rm -f "${log}"
  echo "Dry-run failures: ${failed}"
  return "${failed}"
}

run_submit() {
  local name experiment run table output job_id
  mkdir -p "${OUT}"
  while read -r name; do
    IFS='|' read -r experiment run table <<<"$(job_spec "${name}")"
    # shellcheck disable=SC2046
    output="$("${PYTHON}" run.py "${experiment}" "${run}" $(smoke_args "${name}") --submit 2>&1)" || true
    job_id="$(sed -n 's/^Submitted batch job //p' <<<"${output}")"
    [[ -n "${job_id}" ]] || tail -3 <<<"${output}"
    printf '%s\t%s\t%s\t%s\n' "${name}" "${job_id:-FAILED}" "${run}" "${table}" | tee -a "${STATE}"
  done < <(selected_jobs)
  echo "Check with: MODE=status TAG=${TAG} bash scripts/smoke_test.sh"
}

run_status() {
  [[ -f "${STATE}" ]] || { echo "No jobs recorded in ${STATE}"; return 1; }
  local name job_id run table state exit_code
  printf '  %-22s %-10s %-12s %-6s %s\n' job job_id state exit "files written"
  # the last submission of each job
  while IFS=$'\t' read -r name job_id run table; do
    state=unknown exit_code=-
    if [[ "${job_id}" =~ ^[0-9]+$ ]]; then
      read -r state exit_code < <(sacct -n -X -j "${job_id}" -o State%20,ExitCode 2>/dev/null | awk 'NR==1') || true
    fi
    printf '  %-22s %-10s %-12s %-6s %s\n' "${name}" "${job_id}" "${state:-unknown}" "${exit_code:--}" \
      "$(find "${OUT}/$(basename "$(job_spec "${name}" | cut -d'|' -f1)" .yaml)/${run}" -type f \
        \( -name "*.jsonl" -o -path "*metrics*.json" -o -name "adapter_model.safetensors" \) -size +0 2>/dev/null \
        | sed "s|^${OUT}/||" | sort | tr '\n' ' ')"
  done < <(awk -F'\t' '{last[$1] = $0} END {for (k in last) print last[k]}' "${STATE}" | sort)
}

run_local() {
  local failed=0 tmp
  tmp="$(realpath -m "${OUT}/local")"
  mkdir -p "${tmp}/data" "${tmp}/qa_generation"
  echo "== QA generation (gaze following, GazeFollow test, 20 samples)"
  if (cd "${tmp}" && "${PYTHON}" "${REPO_ROOT}/qa_generation/QA_pairs_q1.py" --dataset gazefollow --split test \
    --mode coord --target_model qwen --max_samples 20 --overwrite \
    --gazefollow_root "$(realpath -m "${GAZEFOLLOW_ROOT}")" --gazefollow_ann "$(realpath -m "${GAZE_ANN_ROOT}")") \
    >"${tmp}/qa_q1.log" 2>&1; then echo "  ok"; else echo "  FAILED (${tmp}/qa_q1.log)"; failed=$((failed + 1)); fi
  echo "== QA generation (social gaze, VAT test LAH, 20 rows)"
  if "${PYTHON}" qa_generation/generate_social_gaze_qa.py --ann_root "${EYEVLM_DATA_DIR}/Balanced-Subset" --output_dir "${tmp}/data" \
    --dataset vat --split test --task lah --max_rows 20 --overwrite >"${tmp}/qa_sg.log" 2>&1; then
    echo "  ok"; else echo "  FAILED (${tmp}/qa_sg.log)"; failed=$((failed + 1)); fi
  echo "== MTGS social gaze post-processing (configs/experiments/mtgs_baseline.yaml)"
  if "${PYTHON}" run.py "${E}/mtgs_baseline.yaml" --local --output-root "${OUT}" >"${tmp}/mtgs.log" 2>&1; then
    echo "  ok"; else echo "  FAILED (${tmp}/mtgs.log)"; failed=$((failed + 1)); fi
  echo "== Tests (tests/, without the model and training tests)"
  if "${PYTHON}" -m pytest -q tests --ignore=tests/model --ignore=tests/train -p no:cacheprovider \
    >"${tmp}/pytest.log" 2>&1; then echo "  ok: $(grep -E "passed|failed" "${tmp}/pytest.log" | tail -1)"; else
    echo "  FAILED: $(grep -E "passed|failed" "${tmp}/pytest.log" | tail -1) (${tmp}/pytest.log)"; failed=$((failed + 1)); fi
  echo "Local failures: ${failed}"
  return "${failed}"
}

case "${MODE}" in
  dryrun) run_dryrun ;;
  submit) run_submit ;;
  status) run_status ;;
  local) run_local ;;
  *) echo "ERROR: MODE must be dryrun, submit, status or local" >&2; exit 1 ;;
esac
