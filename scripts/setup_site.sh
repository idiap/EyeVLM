#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

# Check configs/site.env and link the data and checkpoints into the repository.
#
#   bash scripts/setup_site.sh              # create the links below and report what is missing
#   CHECK_ONLY=1 bash scripts/setup_site.sh # report only, change nothing
#
# Links (created only when the configured location is outside the repository; an existing link is replaced, an existing
# file or directory is left alone):
#   data/EyeVLM-Data                      -> EYEVLM_DATA_DIR (the released data: VQA/, Balanced-Subset/)
#   data/<file>.json                      -> data/EyeVLM-Data/VQA/<file>.json (data/dataset_info.json is kept)
#   data/raw/gazefollow_extended          -> GAZEFOLLOW_ROOT
#   data/raw/videoattentiontarget/images  -> VAT_ROOT/images
#   data/raw/childplay/images             -> CHILDPLAY_ROOT/images
#   data/raw/annotations                  -> GAZE_ANN_ROOT
#   data/mtgs_predictions                 -> MTGS_PREDICTIONS_DIR
#   saves                                 -> EYEVLM_SAVES_DIR

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
source "${EYEVLM_SITE_ENV:-configs/site.env}"
CHECK_ONLY="${CHECK_ONLY:-0}"
missing=0

echo "Final configuration (configs/site.env):"
for name in EYEVLM_SLURM_PARTITION EYEVLM_SLURM_CPU_PARTITION EYEVLM_SLURM_ACCOUNT EYEVLM_SLURM_QOS EYEVLM_GPU_TYPE \
  EYEVLM_GPU_MIG_TYPE CONDA_SH EYEVLM_TRAIN_ENV EYEVLM_VLLM_ENV HF_HOME HF_HUB_OFFLINE EYEVLM_SAVES_DIR \
  EYEVLM_DATA_DIR GAZEFOLLOW_ROOT VAT_ROOT VAT_IMAGE_ROOT CHILDPLAY_ROOT GAZE_ANN_ROOT MTGS_PREDICTIONS_DIR \
  EYEVLM_API_ENV_FILE CHECK_ONLY; do
  echo "  ${name}=${!name:-}"
done

status() { printf '  %-8s %s\n' "$1" "$2"; }

# link <path in repo> <target>: point the repository path at the configured location.
link() {
  local path="$1" target="$2"
  if [[ -z "${target}" ]]; then
    return 0
  fi
  local abs_target abs_path
  abs_target="$(realpath -m "${target}")"
  abs_path="$(realpath -m "${path}")"
  if [[ "${abs_target}" == "${abs_path}" ]]; then
    return 0  # already the repository location
  fi
  if [[ ! -e "${abs_target}" ]]; then
    status MISSING "${path} -> ${target} (target does not exist)"
    missing=$((missing + 1))
    return 0
  fi
  if [[ -e "${path}" && ! -L "${path}" ]]; then
    status KEEP "${path} (exists, not a link; not replaced)"
    return 0
  fi
  if [[ "${CHECK_ONLY}" != "1" ]]; then
    mkdir -p "$(dirname "${path}")"
    ln -sfn "${abs_target}" "${path}"
  fi
  status LINK "${path} -> ${abs_target}"
}

# need <path> <what>: report whether a required input is present.
need() {
  if [[ -e "$1" ]]; then
    status OK "$1"
  else
    status MISSING "$1 ($2)"
    missing=$((missing + 1))
  fi
}

echo "Links:"
link data/EyeVLM-Data "${EYEVLM_DATA_DIR}"
# In CHECK_ONLY mode data/EyeVLM-Data may not be linked yet: read the QA files from EYEVLM_DATA_DIR itself.
vqa_dir="data/EyeVLM-Data/VQA"
[[ -d "${vqa_dir}" ]] || vqa_dir="${EYEVLM_DATA_DIR:+${EYEVLM_DATA_DIR}/VQA}"
if [[ -n "${vqa_dir}" && -d "${vqa_dir}" ]]; then
  data_links=0
  # Only the paper's QA files (data/data_manifest.json); other files of the download are left alone.
  mapfile -t paper_files < <(python3 -c 'import json; [print(d["file"]) for d in json.load(open("data/data_manifest.json"))["datasets"]]')
  for name in "${paper_files[@]}"; do
    file="${vqa_dir}/${name}"
    [[ -e "${file}" ]] || continue
    out="$(link "data/$(basename "${file}")" "${file}")"
    [[ "${out}" == *LINK* ]] && data_links=$((data_links + 1)) || { [[ -n "${out}" ]] && echo "${out}"; }
  done
  status LINK "data/*.json -> ${vqa_dir} (${data_links} files)"
fi
link data/raw/gazefollow_extended "${GAZEFOLLOW_ROOT}"
link data/raw/videoattentiontarget/images "${VAT_ROOT:+${VAT_ROOT}/images}"
link data/raw/childplay/images "${CHILDPLAY_ROOT:+${CHILDPLAY_ROOT}/images}"
link data/raw/annotations "${GAZE_ANN_ROOT}"
link data/mtgs_predictions "${MTGS_PREDICTIONS_DIR}"
link saves "${EYEVLM_SAVES_DIR}"

echo "Data (released processed files, data/data_manifest.json):"
python3 - <<'EOF' || missing=$((missing + 1))
import json, pathlib, sys
manifest = json.loads(pathlib.Path("data/data_manifest.json").read_text())
absent = [d["file"] for d in manifest["datasets"] if not (pathlib.Path("data") / d["file"]).exists()]
total = len(manifest["datasets"])
print(f"  {'OK' if not absent else 'MISSING':8s} data/*.json: {total - len(absent)}/{total} paper files"
      + ("" if not absent else " (EyeVLM-Data VQA/, https://www.idiap.ch/en/dataset/eyevlm-data)"))
for name in absent[:5]:
    print(f"           missing data/{name}")
sys.exit(1 if absent else 0)
EOF
need data/raw/gazefollow_extended/test2 "GazeFollow images"
need data/raw/videoattentiontarget/images "VideoAttentionTarget frames"
need data/raw/childplay/images "ChildPlay frames"
need data/raw/annotations/vat_test.h5 "VSGaze annotations; only to rebuild QA files"
need "${EYEVLM_DATA_DIR}/Balanced-Subset/vat_test_lah_sampled.parquet" "EyeVLM-Data Balanced-Subset (https://www.idiap.ch/en/dataset/eyevlm-data); social gaze QA rebuild and MTGS rows"
need data/mtgs_predictions/mtgs_dino_static_predictions.pkl "MTGS-DINO-static predictions (official MTGS repository, https://github.com/idiap/MTGS); MTGS rows of Tables 3 and 4"

echo "Models and checkpoints:"
for model in Qwen/Qwen3-VL-8B-Instruct Qwen/Qwen3-VL-2B-Instruct Qwen/Qwen3-VL-4B-Instruct Qwen/Qwen3-VL-32B-Instruct \
  Qwen/Qwen3-8B OpenGVLab/InternVL3_5-38B-HF; do
  weights="$(find "${HF_HOME}/hub/models--${model/\//--}/snapshots" -name "*.safetensors" 2>/dev/null | head -1)"
  if [[ -n "${weights}" ]]; then status OK "base model ${model} (${HF_HOME})"; else
    status MISSING "base model ${model} weights in ${HF_HOME}: huggingface-cli download ${model}"; missing=$((missing + 1)); fi
done
need saves/Qwen/Qwen3-VL-8B-Instruct/lora/qwen3vl8b_ftspec_gazefollow/adapter_model.safetensors \
  "fine-tuned adapters (README > Checkpoints)"
need saves/Qwen/Qwen3-VL-8B-Instruct/merged/qwen3vl8b_ftspec_gazefollow/config.json \
  "merged FTspec GazeFollow model (README > Checkpoints)"

echo "Software:"
conda_sh="${CONDA_SH:-$(dirname "$(dirname "${CONDA_EXE:-$(command -v conda || echo /missing/bin/conda)}")")/etc/profile.d/conda.sh}"
need "${conda_sh}" "conda.sh; set CONDA_SH"
if [[ -f "${conda_sh}" ]]; then
  source "${conda_sh}"
  for env_name in "${EYEVLM_TRAIN_ENV}" "${EYEVLM_VLLM_ENV}"; do
    if conda env list | awk '{print $1}' | grep -qx "${env_name}"; then status OK "conda env ${env_name}"; else
      status MISSING "conda env ${env_name} (conda env create -f environment/...)"; missing=$((missing + 1)); fi
  done
fi

echo "SLURM:"
if command -v sinfo >/dev/null 2>&1; then
  for part in "${EYEVLM_SLURM_PARTITION}" "${EYEVLM_SLURM_CPU_PARTITION}"; do
    [[ -z "${part}" ]] && continue
    if sinfo -h -p "${part}" -o %P | grep -q .; then status OK "partition ${part}"; else
      status MISSING "partition ${part}"; missing=$((missing + 1)); fi
  done
  for gres in "${EYEVLM_GPU_TYPE}" "${EYEVLM_GPU_MIG_TYPE}"; do
    if sinfo -h ${EYEVLM_SLURM_PARTITION:+-p "${EYEVLM_SLURM_PARTITION}"} -o %G | tr ',' '\n' | grep -q "gpu:${gres}:"; then
      status OK "GPU type ${gres}"
    else
      status MISSING "GPU type ${gres} (not in sinfo -o %G)"; missing=$((missing + 1))
    fi
  done
else
  status SKIP "sinfo not found; run the launchers with bash on a GPU machine"
fi

echo "Missing items: ${missing}"
