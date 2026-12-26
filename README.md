# Dense Skip-CSP: code for the Chinese manuscript

This folder is a standalone upload package for the final Chinese manuscript, **Dense Skip-CSP 的结构设计与多层次实验评估** (r13f). The two model files and two training files are copied byte for byte from the experiment archive. `prepare_split.py`, `evaluate.py`, and `summarize_pairs.py` are new, portable helper scripts; they did not replace the archived experiment scripts or generate the paper's reported results.

## Contents

| File | Purpose |
|---|---|
| `aligned_models.py` | E-ConvNeXt style baseline and DS-CSP implementation |
| `csp_dense_models.py` | timm CSPResNet50 baseline, DS-CSP and widened baseline |
| `train_aligned_image100.py` | original E-ConvNeXt trainer; best checkpoint selected on `val` |
| `train_csp_dense.py` | original CSPResNet trainer; same training recipe |
| `data/confirmatory_split.tsv` | frozen 128,256 image assignments and SHA-256 digests; no images |
| `data/outside_pool_val.tsv` | 4,871 official-validation images without byte overlap with the training pool |
| `data/classes.txt` | 100 WNIDs, sorted as used by `ImageFolder` |
| `prepare_split.py` | recreate `train`, `val` (development), `eval_final` and optionally outside-pool validation from licensed source images |
| `evaluate.py` | portable accuracy, all-gates-off, stage-off and single-gate evaluation |
| `summarize_pairs.py` | paired seed effects, sample standard deviation and 95% Student t interval |
| `SOURCE_SHA256.json` | byte-level provenance for the four original code files and split |

The repository does **not** contain ImageNet images, trained weights, per-image predictions, or third-party source trees. The paper's `eval_final` has 6,415 images from the historical training image pool; the separate official validation recheck uses 4,871 outside-pool images after byte-identical overlap removal.

## Environment

The E-ConvNeXt confirmatory runs used Python 3.11, PyTorch 2.2.2, CUDA 12.1, timm 1.0.27, and an RTX 2070 SUPER 8 GB. CSPResNet training used the same recipe and environment. Install a matching PyTorch/CUDA build first, then the remaining dependencies from `requirements.txt`. The exact command for installing PyTorch depends on your platform and CUDA driver. These scripts require a GPU to reproduce the FP16 protocol.

## Data

Obtain ImageNet images through an authorized source and assemble the same 100 WNID class folders under `SOURCE_TRAIN/<wnid>/*.JPEG`. The source pool used in the study had 129,395 files. The TSV identifies the 128,256 retained files after content-hash deduplication, with the original WNID and filename. Files not listed in the TSV are not used for the confirmatory training split.

```bash
python prepare_split.py --source-train SOURCE_TRAIN --out DATA
```

To also create the separate outside-pool set, supply the official validation subset as WNID folders:

```bash
python prepare_split.py --source-train SOURCE_TRAIN --out DATA --source-val SOURCE_VAL --outside-out OUTSIDE_VAL
```

By default, this creates symlinks and checks every source file's SHA-256 against the frozen manifest. Use `--copy` when symlinks are unavailable. `--skip-sha256` is faster but gives weaker provenance. The resulting sizes are `train=115426`, `val=6415`, `eval_final=6415`. `val` is the development split used only to select checkpoints; `eval_final` is used after training. Keep the `eval_final` folder unavailable to training runs.

The class order must match across splits. `ImageFolder` uses sorted WNID folder names; `data/classes.txt` lists this order. The original frozen split manifest had SHA-256 `cc507a69efe6c123486ad0c758b69cc7eae914319e1c360792f78504bf9d7364`.

## Train

Examples below reproduce the main four arms for one seed. Repeat each command for seeds 0 through 4, keeping the same seed for each baseline/DS-CSP pair. The commands pass paths explicitly; the original trainers contain machine-specific default data paths that these commands override.

```bash
python train_aligned_image100.py --model baseline --seed 0 --data DATA --out runs/econvnext_baseline_seed0 --epochs 100 --batch-size 64 --workers 8 --amp-dtype fp16 --aug-profile timm
python train_aligned_image100.py --model denseskipcsp --seed 0 --data DATA --out runs/econvnext_denseskipcsp_seed0 --epochs 100 --batch-size 64 --workers 8 --amp-dtype fp16 --aug-profile timm
python train_csp_dense.py --model cspresnet_baseline --seed 0 --data DATA --out runs/cspresnet_baseline_seed0 --epochs 100 --batch-size 64 --workers 8 --amp-dtype fp16
python train_csp_dense.py --model cspresnet_denseskip --seed 0 --data DATA --out runs/cspresnet_denseskip_seed0 --epochs 100 --batch-size 64 --workers 8 --amp-dtype fp16
```

For the three-seed capacity controls in the paper, use the same seeds 0–2 and data split:

```bash
python train_aligned_image100.py --model baseline --depth-boost 2 3 --seed 0 --data DATA --out runs/econvnext_deep_seed0 --epochs 100 --batch-size 64 --workers 8 --amp-dtype fp16 --aug-profile timm
python train_csp_dense.py --model cspresnet_wide --seed 0 --data DATA --out runs/cspresnet_wide_seed0 --epochs 100 --batch-size 64 --workers 8 --amp-dtype fp16
```

Both trainers save `best.pt` and `metrics.csv` in `--out`. The checkpoint is chosen by the highest development (`val`) Top-1 accuracy. The five seed pairs and the three capacity pairs are independent training runs, not inference repeats.

## Evaluate

Evaluate each saved checkpoint on `DATA/eval_final`. The paper's main accuracy comparison uses FP16, batch size 64. For the fixed-checkpoint gate deletion diagnosis, compare intact and `--gates-off` using the **same** FP32, batch size 128 setting. Do not compare the FP16 intact number directly with the FP32 knockout number when reporting the paper's same-condition deletion loss.

```bash
python evaluate.py --host econvnext --checkpoint runs/econvnext_denseskipcsp_seed0/best.pt --data DATA/eval_final --precision fp16 --batch-size 64
python evaluate.py --host econvnext --checkpoint runs/econvnext_denseskipcsp_seed0/best.pt --data DATA/eval_final --precision fp32 --batch-size 128
python evaluate.py --host econvnext --checkpoint runs/econvnext_denseskipcsp_seed0/best.pt --data DATA/eval_final --precision fp32 --batch-size 128 --gates-off
```

Add `--output runs/seed0_dense_eval.json` to save machine-readable results. After evaluating matching seed pairs, use `summarize_pairs.py --baseline BASELINE_JSON_0 BASELINE_JSON_1 ... --dense DENSE_JSON_0 DENSE_JSON_1 ...` in the same seed order. Accuracy differences are computed from integer correct-image counts before rounding.

Use `--host cspresnet` for CSPResNet checkpoints. The paper also reports BN recalibration, routing interventions, and device latency. Those have additional frozen protocols and evaluation conditions in the project archive. This package provides the core model, training, splits and fixed-checkpoint gate interventions needed to inspect the main method and main comparison; it does not claim to rerun every supplemental analysis from a single command.

For stage and individual-gate diagnostics, pass `--stage-off 2` or `--gate-off 2 0` to `evaluate.py`. Stage 2 means paper Stage 3, because the Python stages are zero-based. Use FP32, batch 128 and the same intact checkpoint as the reference. For the outside-pool accuracy recheck, evaluate each checkpoint on `OUTSIDE_VAL` with FP32, batch 64 and `--device cpu`; that condition differs from the internal FP16/GPU condition. Keep `data/classes.txt` as the class-order reference for both datasets.

## Provenance and scope

`SOURCE_SHA256.json` records the original experiment paths and identical hashes of the copied core files. The original code must remain unchanged for provenance, even where it contains old path defaults and historical comments. The new helper scripts are clearly separate from those original files. Actual accuracy depends on licensed data bytes, compatible package versions, GPU kernels and the saved checkpoints; this package does not include trained weights.
