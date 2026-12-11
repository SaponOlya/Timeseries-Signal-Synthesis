# Five-channel Hybrid Decomposed cGAN V5 — research reproduction

This repository contains the **5-channel V5** experiment `hybrid_decomposed_cgan_v5_port_170s_5ch_corr2_100_epochs`, 170 samples at 1 Hz, channels **PPG_GRN, PPG_IR, PPG_RED, T1, THERM**. Rest=0, Stress=1. Training participants P1–P6; validation P7; test P8–P9. The selected checkpoint is **epoch 10** (selected using validation, not test).

## Status

- **Generation:** ready; epoch-10 checkpoint, architecture and train-derived metadata included.
- **Training:** source training code and loss functions included. To run the original training notebook end-to-end, **`data/validation_170s_1hz_5ch.npz` is still needed**. The notebook is extracted from the research notebook, and some later diagnostic cells may require path adjustments. Full training from scratch is **not yet verified**.
- **Evaluation:** original notebook contains evaluation code, but **`data/test_170s_1hz_5ch.npz` is still needed** to reproduce held-out results.
- **Preprocessing/window creation:** intentionally omitted. The input is an already-prepared dataset in scaled space.

## Quick start

```bash
python -m pip install -r requirements.txt
python generate_v5_5ch.py --n-rest 100 --n-stress 100 --seed 20261000 --output synthetic_v5_5ch.npz
```

Alternatively, open `generate_v5_5ch_signals.ipynb` from the repository root. Generated `X_scaled` has shape `(n_rest+n_stress,170,5)` and is **not in physical sensor units**.

## Training from prepared data

The source training experiment is in `training/train_v5_5ch_extracted.ipynb`, with architecture in `models/` and losses in `models/decomposed_joint_cgan_losses.py`. Open the notebook from repository root or `training/`. Supply `data/validation_170s_1hz_5ch.npz` before running. The training notebook creates a new run directory and is intentionally configured to refuse overwriting existing experiment outputs.

`data/train_170s_1hz_5ch.npz` is included for research reproduction, subject to your authorization to share the participant-derived data. The metadata slope pools are also derived from training records.

## Data governance and access

This project is intended for a **private GitHub repository**. GitHub Private means invited collaborators only; possession of a URL does not grant access. Confirm ethics/consent and institutional data-sharing permissions before uploading any participant-derived data or model weights. A private repository alone is not a substitute for those permissions.

## Layout

- `training/`: extracted original training/evaluation notebook
- `models/`: model architecture and loss functions
- `data/`: prepared training windows and generation metadata
- `checkpoints/`: selected epoch-10 weights
- `generation/`: copies of generation scripts and notebook
- Root-level copies of the generation files and model/checkpoint/metadata for convenient execution with the original paths

The root copies are intentional for compatibility with the previously tested generation command; the organized subfolders are reference copies.
