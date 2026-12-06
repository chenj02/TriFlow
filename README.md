# TriFlow

Training codebase for paper **TriFlow: Triple-Interval Dual-Anchored Consistency Models for Few-Step Generation** on Z-Image (6B).

## Overview

TriFlow trains a single shared `ZImageTransformer2DModel` across three disjoint conditioning intervals on `[0, 3]` without an auxiliary fake-score network or discriminator:

| Interval | Conditioning | Role | Loss |
| --- | --- | --- | --- |
| `[0, 1]` | `t` | Few-step Consistency Model (CM) shortcut | `L_CM` (finite-difference DDE) + `L_DA` (distribution matching) |
| `[1, 2]` | `2 - t` | Flow Anchor (real velocity reference) | `L_FA` (supervised by frozen CFG teacher) |
| `[2, 3]` | `2 + t` | Fake Flow Estimator | `L_Fake` (OT flow on detached student `[0, 1]` predictions) |

### Training Schedule

Every `dmd_ratio` steps (default `3`), training alternates between:
- **Distribution Anchor step (`global_step % dmd_ratio == 0`)**: Full-batch distribution matching optimizing the `[0, 1]` shortcut by contrasting the model's own `[1, 2]` real anchor (`2 - s`) and `[2, 3]` fake velocity (`2 + s`), supporting both velocity-space (`--dmd_space v`, default, Eq. 7–8) and normalized `x0`-space (`--dmd_space x0`).
- **Triple-interval split step (`global_step % dmd_ratio != 0`)**: Splits each local batch `1:1:1` across `[1, 2]` Flow Anchor (`L_FA`), `[2, 3]` Fake Flow (`L_Fake`), and `[0, 1]` Consistency (`L_CM`) (requires `--train_batch_size >= 3`).


## Installation

```bash
pip install -r requirements.txt
# Optional: install FlashAttention 2/3 matching your CUDA & PyTorch version for faster training.
```

> Note: `diffusers >= 0.32.0` and `transformers >= 4.51.0` are required for Z-Image (`qk_norm="rms_norm"` and `Qwen3ForCausalLM`).

## Data Preparation

Provide an annotation `.json` (list of dicts) or `.csv` file with at least `file_path` and `text`:

```json
[
  {
    "file_path": "images/000001.png",
    "text": "A detailed photograph of ...",
    "negative_prompt": "optional per-sample negative prompt"
  }
]
```

Two loading modes are supported:

1. **Precomputed latents (`--use_precomputed_latents`, recommended for speed)**:
   For each `file_path`, place `<file_path>.vae_latent.pt` and `<file_path>.text_embed.pt` alongside the image (or specify explicit `vae_latent_path` / `text_embed_path` fields in each JSON entry).
   - `.vae_latent.pt`: tensor `[C, H, W]` (or dict containing `"vae_latent"`), already scaled by `(z - shift_factor) * scaling_factor`.
   - `.text_embed.pt`: tensor `[L, D]` (or dict containing `"prompt_embeds"`).
2. **Raw images (omit `--use_precomputed_latents`)**:
   Loads RGB images from `file_path`, resizes/center-crops to `--image_sample_size`, and encodes VAE latents & Qwen3 text embeddings online.

Multiple datasets can be combined by passing JSON arrays of matching lengths to `--train_data_dir` and `--train_data_meta`:

```bash
export TRAIN_DATA_DIR='["your_data_path/dataset_a/images","your_data_path/dataset_b/images"]'
export TRAIN_DATA_META='["your_data_path/dataset_a/metadata.json","your_data_path/dataset_b/metadata.json"]'
```

## Training

1. Edit the placeholder paths in `scripts/train.sh` (or pass them via environment variables):
   - `MODEL_NAME`: base Z-Image directory containing `transformer/`, `vae/`, `text_encoder/`, `tokenizer/`, `scheduler/`.
   - `STUDENT_INIT_CKPT`: optional student init checkpoint (`student.pt` / `.safetensors` / checkpoint dir); set to `NONE` to initialize directly from `MODEL_NAME/transformer`.
   - `TEACHER_CKPT`: optional frozen teacher checkpoint; set to `NONE` to use `MODEL_NAME/transformer`.
   - `TRAIN_DATA_DIR`, `TRAIN_DATA_META`, `OUTPUT_DIR`, `LOCAL_OUTPUT_DIR`.

2. Launch training:

```bash
bash scripts/train.sh
```
