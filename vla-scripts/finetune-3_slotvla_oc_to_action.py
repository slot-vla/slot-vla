"""
Fine-tuning script for an OpenVLA-based robot vision-language model with
object-centric relation supervision and continuous action prediction.

This script:
- Loads a pretrained OpenVLA model and processor from HuggingFace.
- Freezes the main vision backbone, projector, and language model.
- Wraps the base model with a custom object-centric slot module.
- Loads pretrained object-relation slot weights from a .safetensors checkpoint.
- Optionally enables LoRA or 4-bit quantization for parameter-efficient training.
- Trains on an RLDS-formatted robotics dataset with RGB/depth sequences.
- Uses language annotations, object masks, bounding boxes, and interaction labels
  to supervise object-centric relation features.
- Predicts continuous actions from patch features, slotted visual tokens, and
  language inputs.
- Optimizes an L1 loss between predicted and decoded continuous actions.
- Periodically saves the processor, LoRA/base model weights, and object-centric
  weights during training.

Expected data:
- An RLDS dataset under `data_root_dir`
- Samples containing:
  - image tensors
  - segmentation maps
  - object metadata
  - language instructions
  - per-object reasoning and interaction annotations
  - action labels / tokenized action sequences

How to run:

Single-GPU:
    CUDA_VISIBLE_DEVICES=0 torchrun \
        --standalone \
        --nnodes 1 \
        --nproc-per-node 1 \
        vla-scripts/finetune-3_slotvla_oc_to_action.py \
        --vla_path "output_hf_model_openx" \
        --data_root_dir "/cm/archive" \
        --dataset_name real_data \
        --run_root_dir "/cm/shared/weights/openvla/ckpts" \
        --adapter_tmp_dir "/cm/shared/weights/openvla/adapters" \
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

Multi-GPU:
    CUDA_VISIBLE_DEVICES=3,4,5 torchrun \
        --standalone \
        --nnodes 1 \
        --nproc-per-node 3 \
        vla-scripts/finetune-3_slotvla_oc_to_action.py \
        --vla_path "output_hf_model_openx" \
        --data_root_dir "/cm/archive" \
        --dataset_name real_data \
        --run_root_dir "/cm/shared/weights/openvla/ckpts" \
        --adapter_tmp_dir "/cm/shared/weights/openvla/adapters" \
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

Modality key format:
    [RGB main, RGB wrist, Depth main, Depth wrist]

Examples:
    1000 -> RGB main only
    1100 -> RGB main + RGB wrist
    1111 -> All modalities
    0010 -> Depth main only

Example output:
- Object-centric checkpoint saved as:
  `relate_object_bboxes_w_mask_actionable_s16h18.safetensors`

Notes:
- Designed for GPU training and distributed execution via `torchrun`.
- This is a research/debugging-oriented training pipeline.
- Some helper functions and debug statements may intentionally interrupt execution
  during development.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import draccus
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import tqdm
from accelerate import PartialState
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from safetensors.torch import load_file, save_file
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoImageProcessor,
    AutoModelForVision2Seq,
    AutoProcessor,
    BitsAndBytesConfig,
)

sys.path.append("/cm/shared/workspace/robot-slotssm")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction, EmbodiedObject_LangSlot
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
from prismatic.losses.training_losses import RobotSSMObjectLossWithTrack
from prismatic.models.backbones.llm.prompting import PurePromptBuilder, VicunaV15ChatPromptBuilder
from prismatic.util.data_utils import PaddedCollatorForActionPredictionV3
from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.vla.datasets import RLDSBatchTransformV3_1, RLDSDatasetV3_1
from prismatic.vla.datasets.rlds.utils.data_utils import save_dataset_statistics
from scipy.ndimage import center_of_mass

MODALITIES = ("rgb_main", "rgb_wrist", "depth_main", "depth_wrist")


def process_modality_key(modality_key: str) -> tuple[dict[str, bool], int]:
    """Convert a 4-char binary modality string into flags."""
    if len(modality_key) != len(MODALITIES):
        raise ValueError(f"modality_key must have length {len(MODALITIES)}, got {modality_key!r}")

    modality_flags: dict[str, bool] = {}
    modality_num = 0

    for enabled, modality in zip(modality_key, MODALITIES):
        is_on = enabled == "1"
        modality_flags[modality] = is_on
        if is_on:
            modality_num += 1
            print(f"Using {modality} data.")

    return modality_flags, modality_num


def get_linear_module_names(
    module: torch.nn.Module,
    parent_name: str = "",
    exclude_patterns: Sequence[str] = (),
) -> list[str]:
    """Recursively collect names of Linear layers, excluding selected subtrees."""
    names: list[str] = []

    for child_name, child_module in module.named_children():
        full_name = f"{parent_name}.{child_name}" if parent_name else child_name

        if isinstance(child_module, torch.nn.Linear):
            if not any(pattern in full_name for pattern in exclude_patterns):
                names.append(full_name)
        else:
            names.extend(get_linear_module_names(child_module, full_name, exclude_patterns))

    return names


def filter_by_active_objs(reasoning_on_image, batched_active_objs):
    """Keep only object entries that match active language nouns."""
    filtered = []

    for batch_reasoning, active_objs in zip(reasoning_on_image, batched_active_objs):
        batch_filtered = []
        for step_reasoning in batch_reasoning:
            step_filtered = {
                obj_name: obj_value
                for obj_name, obj_value in step_reasoning.items()
                if any(active_obj in obj_name for active_obj in active_objs)
            }
            batch_filtered.append(step_filtered)
        filtered.append(batch_filtered)

    return filtered


def process_interactions(reasoning_on_image):
    """Extract interaction counts per object over the horizon."""
    batched_interactions = []

    for batch_entry in reasoning_on_image:
        horizon_interactions: dict[str, int] = {}
        processed: dict[str, list[int]] = {}

        for horizon_entry in batch_entry:
            for key, datum in horizon_entry.items():
                if key not in horizon_interactions:
                    horizon_interactions[key] = datum[0]

        for horizon_entry in batch_entry:
            for key in horizon_interactions.keys():
                if key in horizon_entry:
                    horizon_interactions[key] = horizon_entry[key][0]
                processed.setdefault(key, []).append(horizon_interactions[key])

        batched_interactions.append(processed)

    return batched_interactions


def process_seg_ids(reasoning_on_image):
    """Extract segmentation IDs per object."""
    batched_seg_ids = []

    for batch_entry in reasoning_on_image:
        seg_ids: dict[str, int] = {}
        for horizon_entry in batch_entry:
            for key, datum in horizon_entry.items():
                if key not in seg_ids:
                    seg_ids[key] = datum[1]
        batched_seg_ids.append(seg_ids)

    return batched_seg_ids


def process_bboxes(reasoning_on_image):
    """Build per-object bbox trajectories over the horizon."""
    batched_bboxes = []

    for batch_entry in reasoning_on_image:
        object_bboxes: dict[str, list[np.ndarray]] = {}

        for horizon_entry in batch_entry:
            for key in horizon_entry.keys():
                object_bboxes.setdefault(key, [])

        for horizon_entry in batch_entry:
            for key in object_bboxes.keys():
                if key in horizon_entry:
                    bbox = np.asarray(horizon_entry[key][2], dtype=np.float64)
                    bbox = np.append(bbox, 1.0)
                else:
                    bbox = np.zeros(5, dtype=np.float64)
                object_bboxes[key].append(bbox)

        batched_bboxes.append(object_bboxes)

    return batched_bboxes


def visualize_and_save_labeled_masks(seg_tensor, meta_list, output_dir="_segmentation_outputs", images=None):
    os.makedirs(output_dir, exist_ok=True)
    batch_size, horizon, size, _ = seg_tensor.shape
    cmap = plt.cm.get_cmap("tab20", 20)

    for b in range(batch_size):
        for h in range(horizon):
            mask = seg_tensor[b, h].cpu().numpy()

            for obj_name, obj_value in meta_list[b].items():
                obj_name = str(obj_name).replace("/", "_")
                binary_mask = mask == obj_value
                if not np.any(binary_mask):
                    continue

                color = np.array(cmap(obj_value % 20)[:3])
                colored = np.zeros((size, size, 3), dtype=np.float32)
                for c in range(3):
                    colored[:, :, c][binary_mask] = color[c]

                plt.figure(figsize=(4, 4))
                plt.imshow(colored)
                plt.axis("off")

                y, x = center_of_mass(binary_mask)
                if not (np.isnan(x) or np.isnan(y)):
                    plt.text(
                        x,
                        y,
                        obj_name,
                        fontsize=8,
                        color="white",
                        bbox=dict(facecolor="black", alpha=0.5, pad=1),
                    )

                save_path = os.path.join(output_dir, f"mask_{b}_{h}_{obj_name}.png")
                plt.savefig(save_path, bbox_inches="tight", pad_inches=0)
                plt.close()

            if images is not None:
                image = (images[b, h].cpu().numpy() * 255).astype(np.uint8)
                image = np.transpose(image, (1, 2, 0))
                save_path = os.path.join(output_dir, f"image_{b}_{h}.png")
                plt.imsave(save_path, image)

    print(f"Saved {batch_size} visualizations to: {output_dir}")

@dataclass
class FinetuneConfig:
    # fmt: off
    vla_path: str = "openvla/openvla-7b"                            # Path to OpenVLA model (on HuggingFace Hub)

    # Directory Paths
    data_root_dir: Path = Path("datasets/open-x-embodiment")        # Path to Open-X dataset directory
    dataset_name: str = "droid_wipe"                                # Name of fine-tuning dataset (e.g., `droid_wipe`)
    run_root_dir: Path = Path("runs")                               # Path to directory to store logs & checkpoints
    adapter_tmp_dir: Path = Path("vla-scripts/tmp")                     # Temporary directory for LoRA weights before fusing
    load_slot_relation_path: Path = Path("/cm/shared/weights/openvla/adapters/output_hf_model_openx+libero_goal+b6+lr-2e-05--image_aug--multiview1000/object_centric_w_mask.safetensors")

    # Fine-tuning Parameters
    batch_size: int = 16                                            # Fine-tuning batch size
    horizon_size: int = 16                                          # Temporal window size
    number_of_slots: int = 16                                       # The number of slots of the model
    max_steps: int = 31000                                          # Max number of fine-tuning steps
    save_steps: int = 5000                                          # Interval for checkpoint saving
    learning_rate: float = 2e-5                                     # Fine-tuning learning rate
    grad_accumulation_steps: int = 1                                # Gradient accumulation steps
    image_aug: bool = True                                          # Whether to train with image augmentations
    shuffle_buffer_size: int = 100_000                              # Dataloader shuffle buffer size (can reduce if OOM)
    save_latest_checkpoint_only: bool = True                        # Whether to save only one checkpoint per run and
                                                                    #   continually overwrite the latest checkpoint
                                                                    #   (If False, saves all checkpoints)

    # LoRA Arguments
    use_lora: bool = True                                           # Whether to use LoRA fine-tuning
    lora_rank: int = 32                                             # Rank of LoRA weight matrix
    lora_dropout: float = 0.0                                       # Dropout applied to LoRA weights
    use_quantization: bool = False                                  # Whether to 4-bit quantize VLA for LoRA fine-tuning
                                                                    #   => CAUTION: Reduces memory but hurts performance

    # Tracking Parameters
    wandb_project: str = "openvla"                                  # Name of W&B project to log to (use default!)
    wandb_entity: str = "stanford-voltron"                          # Name of entity to log under
    run_id_note: Optional[str] = None                               # Extra note for logging, Weights & Biases

    # fmt: on
    modality_key: str = "1000"     # Binary characters for using RGB main, RGB wrist, depth main, depth wrist
    resume: bool = False                                           # Whether to resume old run
    debug: bool = False                                           # Whether to use debug mode

@draccus.wrap()
def finetune(cfg: FinetuneConfig) -> None:
    print(f"Fine-tuning OpenVLA Model `{cfg.vla_path}` on `{cfg.dataset_name}`")

    # [Validate] Ensure GPU Available & Set Device / Distributed Context
    assert torch.cuda.is_available(), "Fine-tuning assumes at least one GPU is available!"
    distributed_state = PartialState()
    torch.cuda.set_device(device_id := distributed_state.local_process_index)
    torch.cuda.empty_cache()

    # Configure Unique Experiment ID & Log Directory
    exp_id = (
        f"{cfg.vla_path.split('/')[-1]}+{cfg.dataset_name}"
        f"+b{cfg.batch_size * cfg.grad_accumulation_steps}"
        f"+lr-{cfg.learning_rate}"
    )
    if cfg.use_lora:
        exp_id += f"+lora-r{cfg.lora_rank}+dropout-{cfg.lora_dropout}"
    if cfg.use_quantization:
        exp_id += "+q-4bit"
    if cfg.run_id_note is not None:
        exp_id += f"--{cfg.run_id_note}"
    if cfg.image_aug:
        exp_id += "--image_aug"
    exp_id += "--multiview"
    exp_id += cfg.modality_key + "--oc-action"

    # Start =>> Build Directories
    run_dir, adapter_dir = cfg.run_root_dir / exp_id, cfg.adapter_tmp_dir / exp_id
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(adapter_dir, exist_ok=True)

    # Quantization Config =>> only if LoRA fine-tuning
    quantization_config = None
    if cfg.use_quantization:
        assert cfg.use_lora, "Quantized training only supported for LoRA fine-tuning!"
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4"
        )

    # Register OpenVLA model to HF Auto Classes (not needed if the model is on HF Hub)
    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

    # Load OpenVLA Processor and Model using HF AutoClasses
    processor = AutoProcessor.from_pretrained(cfg.vla_path, trust_remote_code=False)
    vla = AutoModelForVision2Seq.from_pretrained(
        cfg.vla_path,
        torch_dtype=torch.bfloat16,
        quantization_config=quantization_config,
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    )
    # Device Placement =>> note that BitsAndBytes automatically handles for quantized training
    if cfg.use_quantization:
        vla = prepare_model_for_kbit_training(vla)
    else:
        vla = vla.to(device_id)

    vla.vision_backbone.requires_grad_(False)
    vla.projector.requires_grad_(False)
    vla.language_model.requires_grad_(False)
    vla = EmbodiedObject_LangSlot(base_model=vla, number_of_slots = cfg.number_of_slots)
    weights = load_file(cfg.load_slot_relation_path)
    vla.load_state_dict(weights, strict=False)

    vla.object_centric_tokenizer.requires_grad_(False)
    vla.object_centric_bbox_head.requires_grad_(False)
    vla.object_centric_mask_head.requires_grad_(False)

    # Device Placement =>> note that BitsAndBytes automatically handles for quantized training
    if cfg.use_quantization:
        vla = prepare_model_for_kbit_training(vla)
    else:
        vla = vla.to(device_id)

    # [LoRA] Wrap Model w/ PEFT `LoraConfig` =>> by default we set `target_modules=all-linear`
    if cfg.use_lora:
        # Get linear module names not in backbone
        linear_module_names = get_linear_module_names(vla.base_model, exclude_pattern=['vision_backbone'])

        lora_config = LoraConfig(
            r=cfg.lora_rank,
            lora_alpha=min(cfg.lora_rank, 16),
            lora_dropout=cfg.lora_dropout,
            target_modules=linear_module_names,
            init_lora_weights="gaussian",
        )
        vla.base_model = get_peft_model(vla.base_model, lora_config)
        vla.base_model.print_trainable_parameters()

    # Wrap VLA in PyTorch DDP Wrapper for Multi-GPU Training
    vla = DDP(vla, device_ids=[device_id], find_unused_parameters=True, gradient_as_bucket_view=True)

    # Create Optimizer =>> note that we default to a simple constant learning rate!
    trainable_params = [param for param in vla.parameters() if param.requires_grad]
    optimizer = AdamW(trainable_params, lr=cfg.learning_rate)

    # Create Action Tokenizer
    action_tokenizer = ActionTokenizer(processor.tokenizer)

    # Load Fine-tuning Dataset =>> note that we use an RLDS-formatted dataset following Open X-Embodiment by default.
    #   =>> If you want to use a non-RLDS dataset (e.g., a standard PyTorch Dataset) see the following commented block.
    #   =>> Note that our training code does not loop over epochs because the RLDS loader does this implicitly; if using
    #       your own Dataset, make sure to add the appropriate logic to the training loop!
    #
    # ---
    # from prismatic.vla.datasets import DummyDataset
    #
    # vla_dataset = DummyDataset(
    #     action_tokenizer,
    #     processor.tokenizer,
    #     image_transform=processor.image_processor.apply_transform,
    #     prompt_builder_fn=PurePromptBuilder if "v01" not in cfg.vla_path else VicunaV15ChatPromptBuilder,
    # )
    # ---
    # Create Collator and DataLoader
    collator = PaddedCollatorForActionPredictionV3(
        processor.tokenizer.model_max_length, processor.tokenizer.pad_token_id, padding_side="right"
    )
    if cfg.debug:
        print("Debug mode uses small batch size=",2)
        cfg.batch_size = 2

    window_size = cfg.horizon_size
    batch_transform = RLDSBatchTransformV3_1(
        action_tokenizer,
        processor.tokenizer,
        image_transform=processor.image_processor.apply_transform,
        prompt_builder_fn=PurePromptBuilder if "v01" not in cfg.vla_path else VicunaV15ChatPromptBuilder,
    )
    vla_dataset = RLDSDatasetV3_1(
        cfg.data_root_dir,
        cfg.dataset_name,
        batch_transform,
        resize_resolution=(224, 224),
        shuffle_buffer_size=cfg.shuffle_buffer_size,
        image_aug=cfg.image_aug,
        window_size=window_size,
        load_camera_views=("primary", "wrist"),
        load_depth=True,
        cropping=False
    )
    
    # [Important] Save Dataset Statistics =>> used to de-normalize actions for inference!
    if distributed_state.is_main_process:
        save_dataset_statistics(vla_dataset.dataset_statistics, adapter_dir)

    dataloader = DataLoader(
        vla_dataset,
        batch_size=cfg.batch_size,
        sampler=None,
        collate_fn=collator,
        num_workers=0,  # Important =>> Set to 0 if using RLDS; TFDS rolls its own parallelism!
    )

    # # Initialize Logging =>> W&B
    # if distributed_state.is_main_process:
    #     writer = SummaryWriter(log_dir=f"runs/{cfg.wandb_project}/ft+{exp_id}")
    #     # wandb.init(entity=cfg.wandb_entity, project=cfg.wandb_project, name=f"ft+{exp_id}",
    #     #            config={"_service_wait": 120})
    #     pass

    # Deque to store recent train metrics (used for computing smoothened metrics for gradient accumulation)
    recent_losses = deque(maxlen=cfg.grad_accumulation_steps)
    recent_action_accuracies = deque(maxlen=cfg.grad_accumulation_steps)
    recent_l1_losses = deque(maxlen=cfg.grad_accumulation_steps)

    # Train!
    chosen_data = None
    final_save = False
    modality_flags, modality_num = process_modality_key(cfg.modality_key)
    with tqdm.tqdm(total=cfg.max_steps, leave=False) as progress:
        vla.train()
        optimizer.zero_grad()
        for batch_idx, batch in enumerate(dataloader):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pixel_values = batch["all_pixel_values"].to(torch.bfloat16).to(device_id)
                batch_size = batch["all_pixel_values"].shape[0]
                texts = ["robot " + batch["tasks"][b]["instruction"] for b in range(batch_size)]
                outputs = vla.module.get_obj_slots(pixel_values, texts)

                patch_features = outputs['patch_features']
                slotted_features = outputs['visual_tokens']
                clip_embeddings = outputs['texts']
                clip_attention_mask = torch.logical_not(outputs['texts_attn'])
                llama_input_ids = batch["input_ids"].to(device_id)
                llama_attention_mask = batch["attention_mask"].to(device_id)
                llama_labels = batch["labels"]

                continuous_actions_pred = vla.module.decode_continuous_actions(
                    patch_features=patch_features,
                    slotted_features=slotted_features,
                    clip_embeddings=clip_embeddings,
                    clip_attention_mask=clip_attention_mask,
                    llama_input_ids=llama_input_ids,
                    llama_attention_mask=llama_attention_mask,
                    llama_labels=llama_labels,
                    interactable_features=outputs['interactable_features']
                ) # will return output of [cross-modality-slots, cross-modality-bboxes]
                action_chunk, action_dim = continuous_actions_pred.shape[1:]

            # Compute Accuracy and L1 Loss for Logging
            action_gt = batch["labels"][:, :, 1:].to(device_id)
            action_gt = action_gt[:,:,-1-(action_dim*action_chunk):-1]
            continuous_actions_pred = continuous_actions_pred.reshape(patch_features.shape[0], window_size, -1)

            # Compute L1 Loss on Predicted (Continuous) Actions
            continuous_actions_gt = torch.tensor(
                action_tokenizer.decode_token_ids_to_actions(action_gt.cpu().numpy())
            )
            continuous_actions_gt = continuous_actions_gt.to(device_id)

            action_l1_loss = torch.nn.functional.l1_loss(continuous_actions_pred.squeeze(), 
                                                         continuous_actions_gt.squeeze())

            # Normalize loss to account for gradient accumulation
            normalized_loss = action_l1_loss / cfg.grad_accumulation_steps

            # Backward pass
            normalized_loss.backward()

            # Compute gradient step index
            gradient_step_idx = batch_idx // cfg.grad_accumulation_steps

            # Push Metrics to W&B (every 10 gradient steps)
            if distributed_state.is_main_process and gradient_step_idx % 10 == 0:
                data_log = normalized_loss.detach().cpu().numpy()
                # wandb.log(
                #     data_log,
                #     step=gradient_step_idx,
                # )
                # for key, value in data_log.items():
                #     writer.add_scalar(key, value.float(), global_step=gradient_step_idx)

                print(data_log)

            # Optimizer Step
            if (batch_idx + 1) % cfg.grad_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
                progress.update()

            # Save Model Checkpoint =>> by default, only keeps the latest checkpoint, continually overwriting it!
            if (gradient_step_idx > 0 and gradient_step_idx % cfg.save_steps == 0):

                if distributed_state.is_main_process:
                    # if not final_save:
                    print(f"Saving Model Checkpoint for Step {gradient_step_idx} at", adapter_dir)
                    # Save Processor & Weights
                    processor.save_pretrained(adapter_dir)
                    vla.module.base_model.save_pretrained(adapter_dir)

                    merged_state_dict = vla.module.state_dict()
                    object_centric_state_dict = {k: v for k, v in merged_state_dict.items() if 'object_centric' in k}
                    save_file(object_centric_state_dict, str(adapter_dir) + f"/relate_object_bboxes_w_mask_actionable_s{cfg.number_of_slots}h{cfg.horizon_size}.safetensors")

                # Wait for processor and adapter weights to be saved by main process
                dist.barrier()
            
if __name__ == "__main__":
    finetune()
