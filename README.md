# SIC-BPS: Bottleneck Prompt Sidecars for SSM-Based Low-Light Image Enhancement

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20588452.svg)](https://doi.org/10.5281/zenodo.20588452)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official code and pretrained models for the paper:

> **Stabilizing Illumination Conditioning in SSM-Based Low-Light Image Enhancement with Bottleneck Prompt Sidecars**
> Wei Chen Ng, Qiyi Xie, Jian Ding Tan, Yan Kang Lee, Abdulrab Hakim Qaid Abdullah, Wei Hown Tee
> Preprint: [arXiv:2610.22958](https://arxiv.org/abs/2610.22958)

<p align="center">
  <img src="assets/architecture.png" width="90%" alt="SIC-BPS architecture">
</p>

## Overview

Low-light image enhancement (LLIE) requires more than brightness amplification, because real
low-light images exhibit spatially varying illumination, amplified noise, color distortion, and
local detail loss. This work studies *how* to inject illumination priors into an SSM/Mamba-based
restorer without destabilizing the state-space core. A lightweight illumination estimator predicts a
single-channel illumination map, which is converted into prompt tokens and injected through a
**residual sidecar adapter at the bottleneck** (the *Prompt-Adapter*), leaving the state-space core
untouched.

Under a locked three-seed protocol (seeds 3407/3408/3409), the Prompt-Adapter improves PSNR over the
Base model by **+0.94 dB** (LOL-v1), **+1.24 dB** (LOLv2-Real), and **+0.93 dB** (LOLv2-Synthetic),
while also improving SSIM, LPIPS, and masked dark-region metrics.

## Results

Y-channel locked protocol (BT.601 limited range, `data_range=255`, LPIPS-VGG). Mean over seeds
3407/3408/3409. Full per-seed numbers are in [`results/`](results/).

| Dataset          | Model          | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|------------------|----------------|:------:|:------:|:-------:|
| LOL-v1           | Base           | 25.01  | 0.9077 | 0.2292  |
| LOL-v1           | **Prompt-Adapter** | **25.95** | **0.9094** | **0.2273** |
| LOLv2-Real       | Base           | 20.73  | 0.8855 | 0.2415  |
| LOLv2-Real       | **Prompt-Adapter** | **21.97** | **0.8903** | **0.2309** |
| LOLv2-Synthetic  | Base           | 25.44  | 0.9634 | 0.0764  |
| LOLv2-Synthetic  | **Prompt-Adapter** | **26.37** | **0.9661** | **0.0710** |

## Installation

The model uses [Mamba](https://github.com/state-spaces/mamba), which requires a **CUDA GPU** and the
custom `mamba-ssm` / `causal-conv1d` kernels (no CPU-only path).

```bash
conda create -n mamballie python=3.10 -y
conda activate mamballie

# Install PyTorch matching your CUDA version first, e.g. CUDA 12.1:
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

> `mamba-ssm` and `causal-conv1d` compile CUDA kernels at install time; a matching `nvcc` toolchain
> must be available. See the [Mamba repo](https://github.com/state-spaces/mamba) for troubleshooting.

## Datasets

We do **not** redistribute datasets. Download the public LOL benchmarks from their original sources
and arrange them under `mamballie/data/` exactly as below (the loader auto-detects the layout):

| Dataset         | Source | Expected path | Layout |
|-----------------|--------|---------------|--------|
| LOL-v1          | [Chen Wei et al., BMVC 2018](https://daooshee.github.io/BMVC2018website/) | `mamballie/data/LOL-v1` | `our485/{low,high}`, `eval15/{low,high}` |
| LOL-v2 (Real)   | [Yang et al., LOL-v2](https://github.com/flyywh/CVPR-2020-Semi-Low-Light) | `mamballie/data/LOL-v2-real` | `Train/{Low,Normal}`, `Test/{Low,Normal}` |
| LOL-v2 (Synthetic) | [Yang et al., LOL-v2](https://github.com/flyywh/CVPR-2020-Semi-Low-Light) | `mamballie/data/LOL-v2-synthetic` | `Train/{Low,Normal}`, `Test/{Low,Normal}` |

## Pretrained models

Canonical Prompt-Adapter checkpoints (seed 3407) are in [`pretrained/`](pretrained/):

| File | Dataset | Config |
|------|---------|--------|
| `pretrained/mamballie_lol_v1.pth` | LOL-v1 | `configs/lol_v1_followup_prompt_adapter_bottleneck_long.yaml` |
| `pretrained/mamballie_lolv2_real.pth` | LOLv2-Real | `configs/lol_v2_real_prompt_adapter_main.yaml` |
| `pretrained/mamballie_lolv2_synthetic.pth` | LOLv2-Synthetic | `configs/lol_v2_synthetic_prompt_adapter_main.yaml` |

## Evaluation

Run inference + metrics on a test set using a pretrained checkpoint:

```bash
python -m mamballie.test \
  --config configs/lol_v1_followup_prompt_adapter_bottleneck_long.yaml \
  --checkpoint pretrained/mamballie_lol_v1.pth \
  --save_dir results/lol_v1            # optional: also writes enhanced images + illum maps
```

This reports PSNR / SSIM / LPIPS plus masked dark-region PSNR/SSIM under the locked Y-channel
protocol (`--metrics_protocol locked_y_vgg`, the default).

## Training

```bash
python -m mamballie.train \
  --config configs/lol_v1_followup_prompt_adapter_bottleneck_long.yaml
```

Each result is reported as mean ± std over seeds **3407, 3408, 3409**; the corresponding
`*_seed3408` / `*_seed3409` configs are in [`configs/`](configs/), alongside the Base and ablation
configs used in the paper.

## Citation

```bibtex
@article{ng2026mamballie,
  title   = {Stabilizing Illumination Conditioning in SSM-Based Low-Light Image
             Enhancement with Bottleneck Prompt Sidecars},
  author  = {Ng, Wei Chen and Xie, Qiyi and Tan, Jian Ding and
             Lee, Yan Kang and Abdullah, Abdulrab Hakim Qaid and
             Tee, Wei Hown},
  year    = {2026},
  note    = {Preprint, arXiv:2610.22958}
}
```

## License

Released under the [MIT License](LICENSE).
