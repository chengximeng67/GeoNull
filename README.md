<div align="center">

# GeoNull

### Magnitude–Direction Decoupling in Cross-Modal Attention for RGB-T Visual Grounding

**Ximeng Cheng** · **Qiaonan Zhu** · **Yichao Cao** · **Xiaobo Lu**

[![License](https://img.shields.io/badge/License-NVIDIA%20Non--Commercial-8b0000.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.4-76B900.svg?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Paper](https://img.shields.io/badge/Paper-Under%20Review-orange.svg)](#-citation)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Benchmarks-HuggingFace-yellow.svg)](https://huggingface.co/datasets/ximeng1996/RGB-T-REC)
[![Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-Exit--GeoNull--800-blue.svg)](https://huggingface.co/ximeng1996/Exit-GeoNull-800)

**Official implementation of GeoNull — a dual-dimension tensor-augmentation operator that decouples cross-modal feature-matching direction and feature-injection magnitude inside a single scaled dot-product attention, fully compatible with FlashAttention-2.**

</div>

---

![GeoNull framework overview](assets/framework_overview.png)

<p align="center"><i>Overview of GeoNull. (a) Single-stream LVLM pipeline that drops the TIR stream before the language decoder. (b) Intra- vs. Exit-GeoNull interaction architectures. (c) The GeoNull operator combining Epipolar Geo calibration, a +1 null-token online softmax, and Soft Gating <code>G = 1 − α<sub>null</sub></code>.</i></p>

## 📖 Overview

Extending Large Vision-Language Models to visible–thermal infrared (RGB-T) visual grounding requires **enhancing thermal contours while preserving discriminative RGB appearance details**. In cross-attention, two problems are entangled:

- **Cross-modal non-rigid spatial misalignment** makes feature matching unreliable;
- **Fixed-weight aggregation** injects textureless thermal features into thermally responsive regions and degrades appearance details.

**GeoNull** solves both inside the attention operator:

| Operator | Axis | What it does |
|---|---|---|
| **Geo** — Epipolar Geometry | feature dimension | Reformulates the epipolar Mahalanobis distance bias as a query–key inner product via an **upper-bound-preserving 4D homogeneous decomposition**, calibrating matching direction along the 1D epipolar line. |
| **Null** — Null-State Gating | sequence dimension | Appends a **zero-valued null token** with a learnable gating threshold to modulate injection magnitude, without static output bias or extra gating sub-networks. |

Both operators share one 4D homogeneous structure, retain the query self-decay term, and stay **fully compatible with on-chip online tiling kernels (FlashAttention-2)**.

## ✨ Highlights

- **Unified operator, no auxiliary branches** — direction calibration and magnitude modulation emerge from one scaled dot-product attention.
- **FlashAttention-2 native** — no dense 2D epipolar mask, no quadratic bias materialization.
- **Consistent gains across architectures** — GeoNull improves over every other single-stream operator (PEAFusion, UMFNet, DualVision) at the same interaction depth; Exit-GeoNull achieves the best overall AP<sub>50</sub> with single-stream decoding.
- **Pareto-optimal at the encoder exit** — best accuracy–latency trade-off on an NVIDIA L40 GPU.
- **New benchmarks** — a multi-scenario RGB-T person detection benchmark (39,199 images / 124,995 boxes) and the LLVIP-REC referring-expression benchmark (28,065 queries, 1,333 test queries).

## 🔥 News

- **[2026-11]** Code, benchmark construction scripts, evaluation pipeline, and comparison-method implementations are released.
- **[2026-12]** [Benchmark](https://huggingface.co/datasets/ximeng1996/RGB-T-REC) and the [**Exit-GeoNull-800**](https://huggingface.co/ximeng1996/Exit-GeoNull-800) checkpoint are available on Hugging Face.

## 🧪 Benchmarks

### Multi-scenario RGB-T Object Detection

Six public RGB-T datasets are unified into a single-category *person* detection benchmark, reformulated as natural-language instructions.

| Subset | Scenes | Images <sub>(train / test)</sub> | Boxes <sub>(train / test)</sub> |
|:-------|:-------|----------------------------------:|--------------------------------:|
| LLVIP  | Nighttime street pedestrians | 14,650 / 753 | 40,169 / 2,029 |
| VTUAV  | Top-down UAV, dense small targets | 11,071 / 591 | 46,275 / 2,422 |
| KAIST  | Vehicle-mounted, dynamic parallax | 3,888 / 446 | 7,820 / 969 |
| FLIR   | Vehicle-mounted field scenes | 2,652 / 431 | 8,948 / 1,567 |
| M3FD   | Glare, smoke occlusion, complex thermal sources | 2,395 / 401 | 7,617 / 1,259 |
| MFAD   | Adverse-weather thermal scenes | 1,555 / 366 | 4,782 / 1,138 |
| **Overall** | **6 datasets** | **36,211 / 2,988** | **115,611 / 9,384** |

### LLVIP-REC

A four-attribute referring-expression benchmark built on LLVIP (8,754 train / 436 test images, no image-level overlap).

| Subset | Focus | Queries <sub>(train / test)</sub> | Total | Avg. words |
|:-------|:------|----------------------------------:|------:|-----------:|
| App | Clothing color & texture | 6,645 / 342 | 6,987 | 13.93 |
| App+Pose | Low-light pose completion | 6,662 / 358 | 7,020 | 17.18 |
| App+Loc | Bimodal spatial reference | 6,712 / 314 | 7,026 | 17.57 |
| Full | All three attributes | 6,713 / 319 | 7,032 | 20.40 |
| **Overall** | **4 subsets** | **26,732 / 1,333** | **28,065** | **17.28** |

<p align="center">
<img src="assets/dataset_overview.png" width="70%" alt="Dataset overview" />
</p>

## 📊 Results

### Object Detection — Overall (%)

| Method | LLVIP | VTUAV | KAIST | FLIR | M3FD | MFAD | Overall AP<sub>50</sub> | Overall AP<sub>50:95</sub> |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| RGB-Only Baseline | 76.23 | 37.84 | 53.57 | 47.48 | 41.73 | 43.78 | 53.14 | 23.24 |
| Dual-Stream Concat | **89.64** | **74.73** | 55.80 | 57.31 | 60.42 | 44.40 | 66.41 | **32.90** |
| ViPT (CVPR'23) | 77.65 | 39.87 | 53.30 | 47.46 | 44.07 | 41.93 | 53.40 | 23.69 |
| **Intra-encoder** | | | | | | | | |
| PEAFusion-Intra | 78.94 | 39.43 | 54.56 | 48.58 | 42.36 | 44.85 | 54.84 | 24.13 |
| UMFNet-Intra | 82.77 | 56.18 | 53.71 | 50.17 | 46.81 | 40.91 | 57.75 | 27.04 |
| **Intra-GeoNull (Ours)** | 87.17 | 57.28 | 60.85 | 49.75 | 47.69 | 43.37 | 60.79 | 27.86 |
| **Encoder-exit** | | | | | | | | |
| PEAFusion-Exit | 77.41 | 39.17 | 52.58 | 45.00 | 37.42 | 43.37 | 52.16 | 22.77 |
| UMFNet-Exit | 81.64 | 54.82 | 57.13 | 49.15 | 47.29 | **45.89** | 58.69 | 27.24 |
| DualVision-Exit | 87.78 | 70.55 | 59.25 | 55.33 | **62.47** | 40.53 | 65.42 | 32.63 |
| **Exit-GeoNull (Ours)** | 87.67 | 70.18 | **62.73** | **58.50** | 60.78 | 44.37 | **66.79** | 32.79 |
| **Cascade** | | | | | | | | |
| **Cascade-GeoNull (Ours)** | 88.70 | 70.70 | 60.64 | 55.10 | 59.45 | 42.96 | 66.11 | 32.63 |

<sub>First six columns: AP<sub>50</sub> per subset. Last two: overall AP<sub>50</sub> and AP<sub>50:95</sub>. Bold = best per column.</sub>

### Referring Expression Comprehension — LLVIP-REC Acc@0.5 (%)

| Method | App | App+Pose | App+Loc | Full | Overall |
|:--|--:|--:|--:|--:|--:|
| RGB-Only Baseline | 71.64 | 71.79 | 79.94 | 84.64 | 76.74 |
| Dual-Stream Concat | 69.88 | 74.58 | 82.48 | 84.95 | 77.72 |
| ViPT (CVPR'23) | 71.64 | 74.58 | 80.25 | 83.07 | 77.19 |
| **Intra-encoder** | | | | | |
| PEAFusion-Intra | 71.93 | 70.95 | 82.17 | 83.70 | 76.89 |
| UMFNet-Intra | 72.22 | 74.30 | 83.12 | 82.45 | 77.79 |
| **Intra-GeoNull (Ours)** | 71.93 | **74.86** | 82.17 | 85.58 | 78.39 |
| **Encoder-exit** | | | | | |
| PEAFusion-Exit | 71.05 | 71.51 | 77.71 | 84.64 | 75.99 |
| UMFNet-Exit | 71.64 | 73.46 | 77.71 | 85.58 | 76.89 |
| DualVision-Exit | 69.88 | 73.18 | 83.12 | 84.64 | 77.42 |
| **Exit-GeoNull (Ours)** | **75.44** | 72.35 | 83.12 | **86.21** | **78.99** |
| **Cascade** | | | | | |
| **Cascade-GeoNull (Ours)** | 73.39 | 74.02 | **83.76** | 85.89 | **78.99** |

<sub>Bold = best per column. Metric: Acc@0.5 (%).</sub>

<p align="center">
<img src="assets/pareto_bubble.png" width="72%" alt="Accuracy-latency Pareto" />
</p>

## 📁 Repository Structure

```
GeoNull/
├── eaglevl/                  # Core model, training loop, operators
│   ├── model/                # LocateAnything / ViT / Qwen2 backbones
│   ├── utils/locany/         # Geo & Null operators, processors
│   └── train/                # Finetuning pipeline
├── LocateAnything-3B/        # Standalone modeling files for the base model
├── evaluation/               # DET / REC inference + COCO-style metrics
│   └── fastevaluate/         # Fast C++ COCO evaluator
├── locany_recipe/            # Benchmark construction & training recipes
│   └── build_det_rec_dataset.py
├── shell/                    # Training entry points
│   ├── train_mm_rgbt_alignment.sh        # Intra-GeoNull
│   ├── train_mm_rgbt_exit_geonull.sh     # Exit-GeoNull
│   └── train_mm_rgbt_cascade_geonull.sh  # Cascade-GeoNull
├── comparisons/              # Reference implementations of compared methods
│   ├── vipt/
│   ├── peafusion/
│   ├── umfnet/
│   ├── dualvision/
│   └── dual_stream_concat/
├── analysis/                 # Attention-probe & figure scripts
├── tests/                    # Operator / alignment unit tests
├── assets/                   # README figures
├── LICENSE                   # NVIDIA License (non-commercial)
├── NOTICE                    # Third-party attributions
└── README.md
```

## ⚙️ Installation

```bash
git clone https://github.com/chengximeng67/GeoNull.git
cd GeoNull

conda create -n geonull python=3.10 -y
conda activate geonull

# PyTorch (match your CUDA; this repo is validated with CUDA 12.4)
pip install torch==2.6.0 torchvision==0.21.0 \
    --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements.txt
pip install -e .

# Build the fast COCO evaluator
(cd evaluation/fastevaluate && pip install .)
```

> FlashAttention-2 is pinned to `2.7.4.post1`. If it fails to build, run training with `ATTN_IMPL=sdpa` (numerically equivalent fallback).

## 🗂️ Data & Checkpoints

| Asset | Repository | Contents |
|:--|:--|:--|
| Benchmark | [**ximeng1996/RGB-T-REC**](https://huggingface.co/datasets/ximeng1996/RGB-T-REC) | 39,199 RGB/TIR pairs, OD + REC annotations, training recipes |
| Checkpoint | [**ximeng1996/Exit-GeoNull-800**](https://huggingface.co/ximeng1996/Exit-GeoNull-800) | Exit-GeoNull-800 (3B), 2 safetensors shards, tokenizer & configs |

### Download

```bash
# run from the repository root
pip install -U "huggingface_hub[cli]"        # provides the `hf` CLI

hf download ximeng1996/RGB-T-REC --repo-type dataset --local-dir ./RGB-T-REC
hf download ximeng1996/Exit-GeoNull-800 --local-dir ./Exit-GeoNull-800
```

The dataset is stored in shards. Flatten the image folders and rename the
annotation folder once:

```bash
cd RGB-T-REC
shopt -s nullglob
for d in Visible Thermal; do
  for part in "$d"/part_*; do
    [ -d "$part" ] || continue
    mv -n "$part"/*.jpg "$d"/
    rmdir "$part"
  done
done
[ -d OD_jsonl ] && mv OD_jsonl Jsonl_person_only
cd ..
export RGBTREC_ROOT="$PWD/RGB-T-REC"
```

`file_index.json` maps each file name to its original shard path; it is only a
convenience and is not required by the training code.

Expected layout:

```text
$RGBTREC_ROOT/
├── Visible/{name}.jpg
├── Thermal/{name}.jpg
├── Jsonl_person_only/{det,rec}_{train,test}.jsonl
├── file_index.json
└── locany_recipe/
    ├── rgbt_det_rec_train_1x_ss.jsonl
    └── rgbt_det_rec_train_1x.jsonl
```

### Build the training recipe (once)

The checked-in `locany_recipe/rgbt_det_rec_1x_ss_recipe.json` uses a relative
`data/RGB-T-REC/All` path. Regenerate it against your own data root — the builder
writes an **absolute** `annotation` path and the correct `root`:

```bash
# run from the repository root
export RGBTREC_ROOT=/absolute/path/to/RGB-T-REC
python locany_recipe/build_det_rec_dataset.py \
    --out-dir locany_recipe --single-stream --repeat 1 --seed 42
```

This validates every image, so it takes a few minutes. It reproduces the
62,943-sample training file (`det 36,211 + rec 26,732`).

> The benchmark is distributed via Hugging Face rather than this Git repository.
> Original RGB-T sources (LLVIP, VTUAV, KAIST, FLIR, M3FD, MFAD) remain subject to
> their own licenses.

## 🚀 Training

```bash
# Intra-GeoNull (default): Geo + Null at all 27 encoder layers
bash shell/train_mm_rgbt_alignment.sh

# Exit-GeoNull: 3 cross-attention fusion blocks at the encoder exit
bash shell/train_mm_rgbt_exit_geonull.sh

# Cascade-GeoNull: intra-encoder + encoder-exit stages
bash shell/train_mm_rgbt_cascade_geonull.sh

# Continue training from the released Exit-GeoNull-800 checkpoint
MODEL_PATH=./Exit-GeoNull-800 bash shell/train_mm_rgbt_exit_geonull.sh

# 1-step smoke test
SMOKE=1 bash shell/train_mm_rgbt_alignment.sh
```

Common overrides: `CUDA_VISIBLE_DEVICES`, `MODEL_PATH`, `META_PATH`, `MAX_STEPS`, `SAVE_STEPS`, `ABL_OUTPUT_DIR`.

Default protocol: 4× NVIDIA L40, batch size 128, 800 steps, 80 warmup, AdamW + cosine, lr `1e-5` (backbone) / `1e-4` (added modules), seed 42, FlashAttention-2.

## 📏 Evaluation

```bash
export BASE_DATA_DIR=/absolute/path/to/RGB-T-REC   # Visible/, Thermal/, Jsonl_person_only/

# Evaluate the released Exit-GeoNull-800 checkpoint
MODELS="./Exit-GeoNull-800" EVAL_TASK=both bash evaluation/run_eval_rgbt_locany.sh

# Evaluate your own checkpoint
MODELS="runs/train_mm_rgbt_alignment/checkpoint-800" EVAL_TASK=both bash evaluation/run_eval_rgbt_locany.sh

# Only one task
MODELS="./Exit-GeoNull-800" EVAL_TASK=det bash evaluation/run_eval_rgbt_locany.sh
MODELS="./Exit-GeoNull-800" EVAL_TASK=rec bash evaluation/run_eval_rgbt_locany.sh
```

The script reads `${BASE_DATA_DIR}/Jsonl_person_only/{det,rec}_test.jsonl` by
default. Predictions and metrics are written under `ROOT_OUTPUT_DIR`
(default `./eval_rgbt`).

## ✅ Tests

```bash
pip install pytest
python -m pytest tests -q
```

The suite checks the Geo/Null operators, projection alignment, learning-rate
subgroups, and single-stream exit behaviour. Some cases require CUDA
(`torch.cuda.is_available()`) and a benchmark root in `DATA_ROOT`.

## 📝 Citation

```bibtex
@article{cheng2026geonull,
  title   = {GeoNull: Magnitude-Direction Decoupling in Cross-Modal Attention
             for RGB-T Visual Grounding},
  author  = {Cheng, Ximeng and Zhu, Qiaonan and Cao, Yichao and Lu, Xiaobo},
  journal = {Information Fusion},
  year    = {2026},
  note    = {Under review}
}
```

## 📜 License & Acknowledgements

This repository is released under the **NVIDIA License** — free for non-commercial
research and evaluation use only. Commercial use requires a separate license from
NVIDIA. See [`LICENSE`](LICENSE) for the full terms.

It contains code derived from NVIDIA LocateAnything / EAGLE. Third-party components
(Qwen2, LlamaFactory, DeepSpeed, OpenMMLab, cJSON, pycocotools, ViPT, PEAFusion)
retain their original licenses, listed in [`NOTICE`](NOTICE). The released
`Exit-GeoNull-800` weights are distributed under the same NVIDIA License.

We thank the authors of LocateAnything, EAGLE, ViPT, PEAFusion, UMFNet, and DualVision for their open research.

## 📬 Contact

- **Corresponding author:** Xiaobo Lu — `xblu2013@126.com`
- **Issues:** please open a GitHub issue for code/benchmark questions.
