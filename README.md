# SlotVLA Reimplementation

Unofficial reimplementation of **SlotVLA**, an object-centric and object-relation-centric vision-language-action framework for robotic manipulation, presented at **ICRA 2026**.

Original project page:  
https://slot-vla.github.io

Original paper:
https://arxiv.org/abs/2511.06754

LIBERO+ dataset:  
https://huggingface.co/libero-plus

This repository contains PyTorch training scripts for:
- object-centric slot learning
- object-centric embodied action prediction
- object-relation-centric embodied action prediction

based on the SlotVLA framework introduced in:

> *SlotVLA: Towards Modeling of Object-Relation Representations in Robotic Manipulation*

---

# Overview

Most vision-language-action (VLA) models rely on dense visual tokenization, producing hundreds of visual tokens per frame. SlotVLA instead learns:

- object-centric slots
- object-relation-centric tokens
- task-aware slot filtering
- compact visuomotor representations

for efficient and interpretable robot manipulation.

This repository reimplements the training pipeline described in the SlotVLA paper.

---

# Repository Structure

```text
vla-scripts/
├── finetune-12_slotvla_slot-w-filter.py
├── finetune-3_slotvla_oc_to_action.py
└── finetune-3_slotvla_orc_to_action.py
```

---

# Training Pipeline

## Stage 1 — Object-Centric Slot Learning

Script:
```text
finetune-12_slotvla_slot-w-filter.py
```

This stage trains:
- object-centric slot representations
- slot filtering
- segmentation-aware object slots
- object bounding box prediction
- interactable object prediction

### Output

Produces pretrained object-centric slot checkpoints:

```text
pretrained_slots-w-filters_s16.safetensors
```

These checkpoints are reused by downstream embodied policy training scripts.

---

## Stage 2A — Object-Centric Embodied Action Prediction

Script:
```text
finetune-3_slotvla_oc_to_action.py
```

This stage:
- loads pretrained object-centric slot weights
- performs LoRA fine-tuning
- predicts continuous robot actions
- conditions action decoding on object-centric slot representations

---

## Stage 2B — Object-Relation-Centric Embodied Action Prediction

Script:
```text
finetune-3_slotvla_orc_to_action.py
```

This stage extends Stage 2 with:
- loads pretrained object-centric slot weights
- performs LoRA fine-tuning
- predicts continuous robot actions
- conditions action decoding on object-relation-centric representations

This corresponds to the full SlotVLA formulation described in the paper.

---

# Installation

## Recommended Environment

- Python 3.10+
- CUDA 11.8+
- PyTorch 2.1+

## Install Dependencies

```bash
pip install torch torchvision torchaudio
pip install transformers accelerate peft safetensors draccus tqdm matplotlib scipy
```

Optional logging:

```bash
pip install wandb tensorboard
```

---

# Dataset

This reimplementation uses the **LIBERO+** benchmark dataset introduced in the SlotVLA paper. LIBERO+ extends LIBERO with:

- object masks
- bounding boxes
- temporal object tracking
- RGB-D annotations
- task-relevant object labels

Dataset:

```text
https://huggingface.co/libero-plus
```

Expected structure:

```text
<data_root_dir>/
└── <data_name>/
    └── 1.0.0/
```

---

# Usage

## Stage 1 — Train Object-Centric Slots

```bash
CUDA_VISIBLE_DEVICES=0 torchrun \
    --standalone \
    --nnodes 1 \
    --nproc-per-node 1 \
    vla-scripts/finetune-12_slotvla_slot-w-filter.py \
    --vla_path "output_hf_model_openx" \
    --data_root_dir "/path/to/libero-plus" \
    --dataset_name real_data \
    --run_root_dir "/path/to/checkpoints" \
    --adapter_tmp_dir "/path/to/adapters" \
    --batch_size 16 \
    --horizon_size 36 \
    --number_of_slots 16 \
    --learning_rate 1e-5 \
    --save_steps 250 \
    --image_aug True \
    --modality_key 1000
```

---

## Stage 2A — Train Object-Centric Embodied Policy

```bash
CUDA_VISIBLE_DEVICES=0 torchrun \
    --standalone \
    --nnodes 1 \
    --nproc-per-node 1 \
    vla-scripts/finetune-3_slotvla_oc_to_action.py \
    --vla_path "output_hf_model_openx" \
    --data_root_dir "/path/to/libero-plus" \
    --dataset_name real_data \
    --run_root_dir "/path/to/checkpoints" \
    --adapter_tmp_dir "/path/to/adapters" \
    --lora_rank 64 \
    --grad_accumulation_steps 1 \
    --learning_rate 1e-5 \
    --number_of_slots 16 \
    --horizon_size 18 \
    --batch_size 6 \
    --image_aug True \
    --save_steps 1000 \
    --modality_key 1000 \
    --load_slot_relation_path "./pretrained_slots-w-filters_s16.safetensors"
```

---

## Stage 2B — Train Object-Relation-Centric Embodied Policy

```bash
CUDA_VISIBLE_DEVICES=0 torchrun \
    --standalone \
    --nnodes 1 \
    --nproc-per-node 1 \
    vla-scripts/finetune-3_slotvla_orc_to_action.py \
    --vla_path "output_hf_model_openx" \
    --data_root_dir "/path/to/libero-plus" \
    --dataset_name real_data \
    --run_root_dir "/path/to/checkpoints" \
    --adapter_tmp_dir "/path/to/adapters" \
    --lora_rank 64 \
    --grad_accumulation_steps 1 \
    --learning_rate 1e-5 \
    --number_of_slots 16 \
    --horizon_size 18 \
    --batch_size 6 \
    --image_aug True \
    --save_steps 1000 \
    --modality_key 1000 \
    --load_slot_relation_path "./pretrained_slots-w-filters_s16.safetensors"
```

---

# Notes

- This repository is a research reimplementation, which may differ from the original SlotVLA codebase of FPT Software.
- LoRA is used for parameter-efficient adaptation.
- Most OpenVLA backbone parameters are frozen during training.
- These scripts are research-oriented and experimental.

---

# Citation

If you find this repository useful, please cite the original SlotVLA paper:

```bibtex
@inproceedings{hanyu2026slotvla,
  title={SlotVLA: Towards Modeling of Object-Relation Representations in Robotic Manipulation},
  author={Hanyu, Taisei and Chung, Nhat and others},
  booktitle={IEEE International Conference on Robotics and Automation (ICRA)},
  year={2026}
}
```

