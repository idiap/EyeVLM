#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>
#
# SPDX-License-Identifier: GPL-3.0-only

# Regenerate the 31 question-answer files of EyeVLM-Data/VQA/ from the source annotations.
#
#   bash scripts/generate_qa_data.sh                       # all files, written to outputs/qa_data/
#   OUT=<dir> SEED=0 bash scripts/generate_qa_data.sh
#
# Inputs (configs/site.env): GAZEFOLLOW_ROOT, VAT_IMAGE_ROOT, CHILDPLAY_ROOT (frames; the generators skip annotations
# whose frame is missing), GAZE_ANN_ROOT (VSGaze annotation files {gazefollow,vat,childplay}_{train,test}.h5) and
# EYEVLM_DATA_DIR/Balanced-Subset (the balanced social gaze tables).
#
#   gaze following, zero-shot      qa_generation/QA_pairs_q1.py   test                  *_test_coord_qwen_sharegpt.json
#   gaze point / in-out questions  qa_generation/QA_pairs_q2.py   train (jittered box)  *_coord_qwen_{gaze,inout}_sharegpt.json
#                                                                 and test              (GazeFollow: gaze point only)
#   social gaze                    qa_generation/generate_social_gaze_qa.py  train, val, test  *_{lah,laeo,sa}_qwen_sharegpt_meta.json
#
# The files match the released ones in rows, images, metadata and answers. The question wording (with, in the train
# files, metadata.head_bbox_jittered and, in the social gaze files, metadata.question_metadata) is drawn at random
# (SEED), so it differs from the release: use the released files to
# reproduce the paper's evaluation of the fine-tuned models exactly. Training does not depend on it (the questions
# are re-drawn from metadata.head_bbox at training time). Images are stored relative to data/ (raw/...).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
source "${EYEVLM_SITE_ENV:-configs/site.env}"

OUT="$(realpath -m "${OUT:-outputs/qa_data}")"
SEED="${SEED:-42}"
PYTHON="${PYTHON:-python}"
BALANCED_SUBSET_DIR="${BALANCED_SUBSET_DIR:-${EYEVLM_DATA_DIR}/Balanced-Subset}"
WORK="${OUT}/work"

echo "Final configuration:"
for name in OUT SEED PYTHON GAZEFOLLOW_ROOT VAT_IMAGE_ROOT CHILDPLAY_ROOT GAZE_ANN_ROOT BALANCED_SUBSET_DIR WORK; do
  echo "  ${name}=${!name:-}"
done

# The generators write ./data/*.json and ./qa_generation/sample_counts_*.json, and store frame paths as given. Run them
# in WORK, where raw/<dataset> links to the frames, so the stored paths are the release's data/-relative raw/... paths.
mkdir -p "${WORK}/data" "${WORK}/qa_generation" "${WORK}/raw/videoattentiontarget"
ln -sfn "$(realpath "${GAZEFOLLOW_ROOT}")" "${WORK}/raw/gazefollow_extended"
ln -sfn "$(realpath "${VAT_IMAGE_ROOT}")" "${WORK}/raw/videoattentiontarget/images"
ln -sfn "$(realpath "${CHILDPLAY_ROOT}")" "${WORK}/raw/childplay"
ann="$(realpath "${GAZE_ANN_ROOT}")"
common=(--mode coord --target_model qwen --random_seeds "${SEED}" --overwrite
  --gazefollow_root raw/gazefollow_extended --gazefollow_ann "${ann}"
  --vat_root raw/videoattentiontarget/images --vat_ann "${ann}"
  --childplay_root raw/childplay --childplay_ann "${ann}")

cd "${WORK}"
echo "== gaze following, zero-shot questions (test)"
"${PYTHON}" "${REPO_ROOT}/qa_generation/QA_pairs_q1.py" --dataset all --split test "${common[@]}"
echo "== gaze point and in/out questions (test)"
"${PYTHON}" "${REPO_ROOT}/qa_generation/QA_pairs_q2.py" --dataset all --split test "${common[@]}"
echo "== gaze point and in/out questions (train, jittered head box in the question)"
"${PYTHON}" "${REPO_ROOT}/qa_generation/QA_pairs_q2.py" --dataset all --split train --jitter_bbox "${common[@]}"
echo "== social gaze (train, val, test)"
"${PYTHON}" "${REPO_ROOT}/qa_generation/generate_social_gaze_qa.py" --ann_root "$(realpath "${BALANCED_SUBSET_DIR}")" \
  --output_dir "${WORK}/data" --dataset all --split all --task all --seed "${SEED}" --overwrite \
  --vat_image_root raw/videoattentiontarget/images --childplay_image_root raw/childplay

echo "== collect the released file set"
cd "${REPO_ROOT}"
"${PYTHON}" - "${WORK}/data" "${OUT}" <<'EOF'
import json
import sys
from pathlib import Path

work, out = Path(sys.argv[1]), Path(sys.argv[2])
manifest = json.loads(Path("data/data_manifest.json").read_text(encoding="utf-8"))
problems = []
for entry in manifest["datasets"]:
    name = entry["file"]
    source = work / name.replace("_sharegpt.json", "_sharegpt_sampling1.json")
    if not source.exists():
        source = work / name
    if not source.exists():
        problems.append(f"missing {name}")
        continue
    data = json.loads(source.read_text(encoding="utf-8"))
    for row in data:  # the generators record the seed of the pass; the released files do not
        if isinstance(row.get("metadata"), dict):
            row["metadata"].pop("sample_seed", None)
    rows = len(data)
    if rows != entry["rows"]:
        problems.append(f"{name}: {rows} rows, released {entry['rows']}")
    (out / name).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  {name}: {rows} rows")
if problems:
    sys.exit("ERROR:\n  " + "\n  ".join(problems))
print(f"{len(manifest['datasets'])} files in {out} (intermediate files in {work})")
EOF
