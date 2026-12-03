<!--
SPDX-FileCopyrightText: © 2026 Idiap Research Institute <contact@idiap.ch>

SPDX-FileContributor: Hengfei Wang <hengfei.wang@idiap.ch>

SPDX-License-Identifier: GPL-3.0-only
-->

# Training configs behind the paper results

All runs use LLaMA-Factory LoRA SFT (rank 8 on q/k/v/o/gate/up/down, frozen vision tower, batch 64, lr 4e-4, cosine schedule with 10% warmup, 2 epochs, seed 42, images resized to 200,704 pixels). The config file name equals the output directory under `saves/`.

| Config | Base model | Training data | Paper results |
|---|---|---|---|
| `qwen3vl8b_ftspec_gazefollow` | Qwen3-VL-8B-Instruct | GazeFollow gaze point | FTspec GF (Tab. 2, 4, 8, 9, 10 "Full"); stage 1 of every FTspec run; Tab. 7 |
| `qwen3vl{2b,4b}_ftspec_gazefollow` | Qwen3-VL-2B / 4B | GazeFollow gaze point | Tab. 9 |
| `qwen3vl8b_gazefollow_n{1000,3000,5000,10000,50000}` | Qwen3-VL-8B-Instruct | first N GazeFollow samples | Tab. 10 |
| `qwen3vl8b_ftspec_vat` | FTspec GF model (merged) | VAT gaze point + in/out | FTspec VAT (Tab. 2) |
| `qwen3vl8b_ftspec_childplay` | FTspec GF model (merged) | ChildPlay gaze point + in/out | FTspec ChildPlay (Tab. 6) |
| `qwen3vl8b_ftspec_vat_sg` | FTspec GF model (merged) | VAT LAEO/LAH/SA | FTspec VAT SG, checkpoint-500 (Tab. 3, 4) |
| `qwen3vl8b_ftspec_childplay_sg` | FTspec GF model (merged) | ChildPlay LAEO/LAH/SA | FTspec ChildPlay SG, checkpoint-500 (Tab. 3) |
| `qwen3vl8b_alld_gfo` | Qwen3-VL-8B-Instruct | GF + VAT + ChildPlay gaze following | AllD/GFo, final step 9424 (Tab. 2, 6) |
| `qwen3vl8b_alld_gfosg` | Qwen3-VL-8B-Instruct | AllD/GFo data + VAT/ChildPlay social gaze | AllD/GFo+SG: gaze rows from the final step 12938 (Tab. 2, 4, 6), social gaze rows from checkpoint-5000 (Tab. 3, 4) |

Social gaze checkpoints were selected on the validation splits (`data/{vat,childplay}_val_*_qwen_sharegpt_meta.json`).
