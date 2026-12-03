<!--
SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>

SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>

SPDX-License-Identifier: GPL-3.0-only
-->

# Social gaze in-context examples

Two worked examples (one positive, one negative) per dataset (`vat`, `childplay`) and task (`laeo`, `lah`, `sa`), used by the PrInContext-CoT social gaze prompt (`inference/social_gaze_prompts.py`, paper Appendix M.4).

- `metadata/<dataset>/<task>/<label>.json`: head boxes of the queried pair and `image`, the path of the example frame in the raw dataset (`data/raw/...`, relative to the repository root)
- `text/<dataset>/<task>/<label>.txt`: reasoning and answer shown to the model

The example images are frames of the VideoAttentionTarget and ChildPlay training sets. They are not distributed with this repository: download the datasets (README > Data) and place or link them under `data/raw/`; the loader reads the frames from there and reports the missing file otherwise. The gaze following examples in `../inContext.json` work the same way.
