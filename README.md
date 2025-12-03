
# A Cross-Modal Graph Transformer for Robust Multimodal Human Activity Recognition

This repository contains a reference PyTorch implementation of the **Cross-Modal Graph Transformer (CMGT)** proposed in the paper:

> **A Cross-Modal Graph Transformer for Robust Multimodal Human Activity Recognition**

CMGT reframes multimodal HAR as **message passing over a sparse, cross-modal graph** with:

- **Modality-specific temporal encoders** for IMU, skeleton, physiology, and audio streams  
- **Lag-/correlation-aware edges** connecting short-range temporal tokens across modalities  
- **Edge-conditioned multi-head attention** that injects edge features directly into attention energies  
- **Modality reliability gating** to down-weight corrupted or missing modalities  
- **Attention-based readout** and temperature-scaled calibration

The code is organized as a **research scaffold**: it implements the core model and training loop and leaves dataset-specific preprocessing flexible so you can adapt it to UTD-MHAD, Berkeley MHAD, WESAD, MHEALTH, PAMAP2, or your own multimodal HAR corpus.

---

## 1. Project Structure

```text
cmgt_har/
├── cmgt/
│   ├── __init__.py
│   ├── config.py              # CMGTConfig dataclass (hyperparameters)
│   ├── models/
│   │   ├── __init__.py
│   │   ├── encoders.py        # Temporal encoders for IMU, skeleton, audio
│   │   └── cmgt.py            # Cross-Modal Graph Transformer model
│   ├── data/
│   │   ├── __init__.py
│   │   ├── datasets.py        # Generic HARWindowDataset and collate_fn
│   │   └── transforms.py      # Optional z-score transform scaffold
│   └── utils/
│       ├── __init__.py
│       ├── metrics.py         # Acc, F1, BA, AUROC, ECE
│       └── train_utils.py     # Optimizer/scheduler + train/eval loops
├── train.py                   # Training script
├── eval.py                    # Evaluation script
├── requirements.txt
└── README.md
```

---

## 2. Installation

```bash
git clone <your-github-url>.git
cd cmgt_har

python -m venv venv
source venv/bin/activate   # on Windows: venv\\Scripts\\activate

pip install -r requirements.txt
```

You need **PyTorch >= 2.0** with CUDA (optional but recommended). Install the appropriate wheel from the official PyTorch instructions if needed.

---

## 3. Dataset Format

The code uses a **generic CSV-driven interface** so you can plug in any window-level HAR dataset.

### 3.1 CSV schema

Each split (train/val/test) is described by a CSV file with at least:

- `label` : integer class ID in `[0, num_classes-1]`  
- One column per modality giving a path to a `.pt` or `.npz` file:
  - Example columns:
    - `imu_path`
    - `skel_path`
    - `physio_path`
    - `audio_path`

You specify which modalities to use at runtime (see `--modalities`).

Example `train.csv`:

```csv
id,label,imu_path,skel_path,physio_path,audio_path
0,3,data/train/imu_win0.pt,data/train/skel_win0.pt,data/train/physio_win0.pt,data/train/aud_win0.pt
1,7,data/train/imu_win1.pt,data/train/skel_win1.pt,data/train/physio_win1.pt,data/train/aud_win1.pt
...
```

### 3.2 Tensor shapes

Each referenced file should contain a single tensor/array with:

- IMU / Physio / Skeleton: `shape = (T, C)`
  - `T`: number of time steps in the window  
  - `C`: number of channels (e.g., IMU axes, joints×coords, physiology channels)
- Audio (log-mel): `shape = (F, T_f)`
  - `F`: number of mel bins  
  - `T_f`: number of STFT frames within the window

Allowed formats per file:

- `.pt`: PyTorch tensor saved via `torch.save(tensor, path)`  
- `.npz`: NumPy array saved via `numpy.savez(path, arr_0=array)`

The generic `HARWindowDataset` in `cmgt/data/datasets.py` loads these automatically.

---

## 4. Training

Assuming you have prepared:

- `train.csv`, `val.csv`
- per-modality `.pt` / `.npz` files as described

Run:

```bash
python train.py \
  --train_csv data/train.csv \
  --val_csv data/val.csv \
  --save_dir checkpoints \
  --num_classes 27 \
  --modalities imu skel physio audio \
  --epochs 100 \
  --batch_size 64 \
  --lr 1e-4 \
  --weight_decay 1e-2 \
  --device cuda
```

What this does:

- Instantiates `HARWindowDataset` for train/val  
- Infers channels per modality from the first training sample  
- Builds `CMGTConfig` and `CMGTModel` with:
  - `d_model=256`, `n_heads=8`, `n_layers=4` (configurable in `config.py`)  
- Trains with AdamW + cosine schedule and early checkpointing on validation macro-F1  
- Saves the best model to `checkpoints/cmgt_best.pt`

You can modify hyperparameters in `cmgt/config.py` or via CLI (basic ones like `lr`, `batch_size`, `num_classes`).

---

## 5. Evaluation

Given a trained checkpoint and a test CSV:

```bash
python eval.py \
  --test_csv data/test.csv \
  --checkpoint checkpoints/cmgt_best.pt \
  --modalities imu skel physio audio \
  --batch_size 64 \
  --device cuda
```

The script reports:

- Accuracy (`acc`)  
- Macro-F1 (`f1_macro`)  
- Micro-F1 (`f1_micro`)  
- Balanced Accuracy (`ba`)  
- Macro AUROC (`auroc_macro`)  
- Expected Calibration Error (`ece`)

These metrics correspond to those reported in the paper.

---

## 6. Model Internals (High-Level)

The implementation in `cmgt/models/cmgt.py` follows the paper’s structure:

1. **Per-modality encoders**
   - `Conv1DEncoder` for IMU/Physio (`(B, T, C) → (B, T, d_model)`)
   - `SkeletonEncoder` for pose/joints (flattened joints×coords as channels)
   - `AudioEncoder` for log-mel spectrograms (`(B, F, T_f) → (B, T_f, d_model)`)

2. **Token concatenation**
   - All modality tokens are flattened into a single node set per batch  
   - A learnable **modality embedding** is added to each node

3. **Graph construction**
   - A simple cosine-similarity-based graph builder (`build_graph`) constructs
     - **Intra-modal** edges: top-`k_intra` neighbors within each modality  
     - **Inter-modal** edges: top-`k_inter` neighbors across modalities  
   - Edge features include similarity, a placeholder lag term, and a simple
     distance feature. You can extend this with real lag-aware cross-correlation.

4. **Edge-conditioned multi-head attention**
   - Implemented in `EdgeConditionedMultiHeadAttention`:
     - Standard `Q,K,V` projections  
     - Edge MLP over edge attributes  
     - Edge-conditioned bias term injected into attention scores

5. **Modality gate**
   - A global gate computes per-modality reliability from pooled node states  
   - Gate values modulate readout weights so unreliable streams contribute less

6. **Readout & classifier**
   - Attention-based readout aggregates node states per window  
   - Final linear layer maps to activity logits  
   - Optional temperature parameter `T_cal` for calibration

This implementation is deliberately **modular** so you can plug in more advanced:

- Edge feature computation (true lead–lag, cross-correlation, priors)  
- Dynamic rewiring in latent space  
- Contrastive (InfoNCE) objectives and MaskDrop variants

---

## 7. Adapting to Specific Datasets

To adapt to a particular dataset (e.g., UTD-MHAD, WESAD, MHEALTH):

1. Implement a preprocessing script that:
   - Loads raw sensor files  
   - Synchronizes modalities to a common timeline  
   - Segments into windows (length `T`, stride `S`)  
   - Saves each window per modality as `.pt` or `.npz`  
   - Generates `train.csv`, `val.csv`, `test.csv` with appropriate paths & labels

2. Update `--num_classes` and `--modalities` in the CLI commands.  
3. Optionally tune:
   - `d_model`, `n_layers`, `n_heads`  
   - `k_intra`, `k_inter`  
   - `max_lag`, learning rate, batch size, etc.

---



