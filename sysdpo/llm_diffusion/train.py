#!/usr/bin/env python
# coding=utf-8
# Copyright 2023 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
#
# This training script is adapted from the Diffusion-DPO training script:
#   Diffusion Model Alignment Using Direct Preference Optimization
#   Wallace et al., 2023. https://arxiv.org/abs/2311.12908
#   Code: https://github.com/SalesforceAIResearch/DiffusionDPO
#
# The script extends Diffusion-DPO to support joint LLM+diffusion alignment
# as described in SysDPO (Wang et al., 2025, https://arxiv.org/abs/2502.17721).

import argparse
import io
import logging
import math
import os
import random
import shutil
import sys
import signal
import atexit
from pathlib import Path

import accelerate
import datasets
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.state import AcceleratorState
from accelerate.utils import ProjectConfiguration, set_seed
from datasets import load_dataset
from packaging import version
from torchvision import transforms
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer
from transformers.utils import ContextManagers

from peft import get_peft_model, LoraConfig, TaskType
from peft.utils import get_peft_model_state_dict

import diffusers
from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel, StableDiffusionXLPipeline
from diffusers.optimization import get_scheduler
from diffusers.utils import check_min_version, deprecate, is_wandb_available, make_image_grid,convert_state_dict_to_diffusers
from diffusers.utils.import_utils import is_xformers_available
from diffusers.training_utils import cast_training_params, compute_snr
from diffusers.utils.torch_utils import is_compiled_module

from sysdpo.utils.system_prompt import get_system_prompt, get_prompt

from torch.distributed.fsdp import FullStateDictConfig
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import StateDictType

if is_wandb_available():
    import wandb

    
    
import functools
import gc
from torchvision.transforms.functional import crop
from transformers import AutoTokenizer, PretrainedConfig, AutoModelForCausalLM



# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.20.0")

logger = get_logger(__name__, log_level="INFO")

IMAGE_COLUMN_MAPPING = ('img_w_0', 'img_w_1', 'img_w_2', 'img_l_0', 'img_l_1', 'img_l_2')

CAPTION_COLUMN_MAPPING = ('caption_w_0', 'caption_w_1', 'caption_w_2', 'caption_l_0', 'caption_l_1', 'caption_l_2')

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["VECLIB_MAXIMUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"

        
def import_model_class_from_model_name_or_path(
    pretrained_model_name_or_path: str, revision: str, subfolder: str = "text_encoder"
):
    text_encoder_config = PretrainedConfig.from_pretrained(
        pretrained_model_name_or_path, subfolder=subfolder, revision=revision
    )
    model_class = text_encoder_config.architectures[0]

    if model_class == "CLIPTextModel":
        from transformers import CLIPTextModel

        return CLIPTextModel
    elif model_class == "CLIPTextModelWithProjection":
        from transformers import CLIPTextModelWithProjection

        return CLIPTextModelWithProjection
    else:
        raise ValueError(f"{model_class} is not supported.")


def parse_args():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser.add_argument(
        "--input_perturbation", type=float, default=0, help="The scale of input perturbation. Recommended 0.1."
    )
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default=None,
        required=True
    )
    parser.add_argument(
        "--pretrained_lm_model_name_or_path",
        type=str,
        default=None,
        required=True
    )
    parser.add_argument(
        "--ref_lm_model_name_or_path",
        type=str,
        default=None,
        required=False
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        required=False,
        help="Revision of pretrained model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--lm_lora",
        default=False,
        action="store_true"
    )
    parser.add_argument(
        "--unet_lora",
        default=False,
        action="store_true"
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=None
    )
    parser.add_argument(
        "--dataset_config_name",
        type=str,
        default=None,
        help="The config of the Dataset, leave as None if there's only one config.",
    )
    parser.add_argument(
        "--image_folder", 
        type=str, 
        default="images"
    )
    parser.add_argument(
        "--caption_column",
        type=str,
        default="caption",
        help="The column of the dataset containing a caption or a list of captions.",
    )
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
        help=(
            "For debugging purposes or quicker training, truncate the number of training examples to this "
            "value if set."
        ),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument(
        "--seed", 
        type=int, 
        default=None
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=None,
        help=(
            "The resolution for input images, all the images in the dataset will be resized to this"
            " resolution"
        ),
    )
    parser.add_argument(
        "--random_crop",
        default=False,
        action="store_true",
        help=(
            "If set the images will be randomly"
            " cropped (instead of center). The images will be resized to the resolution first before cropping."
        ),
    )
    parser.add_argument(
        "--no_hflip",
        action="store_true",
        help="whether to supress horizontal flipping",
    )
    parser.add_argument(
        "--train_batch_size", 
        type=int, 
        default=1, 
        help="Batch size (per device) for the training dataloader."
    )
    parser.add_argument(
        "--eval_batch_size", 
        type=int, 
        default=4, 
        help="Batch size (per device) for the training dataloader."
    )
    parser.add_argument(
        "--num_train_epochs", 
        type=int, 
        default=10)
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=2000,
        help="Total number of training steps to perform.  If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=64,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Whether or not to use gradient checkpointing to save memory at the expense of slower backward pass.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-6,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument(
        "--lm_learning_rate",
        type=float,
        default=1e-6,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument(
        "--scale_lr",
        action="store_true",
        default=False,
        help="Scale the learning rate by the number of GPUs, gradient accumulation steps, and batch size.",
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant_with_warmup",
        help=(
            'The scheduler type to use. Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial",'
            ' "constant", "constant_with_warmup"]'
        ),
    )
    parser.add_argument(
        "--lm_lr_scheduler",
        type=str,
        default="constant_with_warmup",
        help=(
            'The scheduler type to use. Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial",'
            ' "constant", "constant_with_warmup"]'
        ),
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=0,
        help=(
            "Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process."
        ),
    )
    parser.add_argument(
        "--lr_warmup_steps", type=int, default=150, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument(
        "--use_adafactor", action="store_true", help="Whether or not to use adafactor (should save mem)"
    )
    parser.add_argument(
        "--only_train_lm", action="store_true", help="Whether or not to only train the language model."
    )
    parser.add_argument(
        "--only_train_unet", action="store_true", help="Whether or not to only train the language model."
    )
    parser.add_argument("--adam_beta1", type=float, default=0.9, help="The beta1 parameter for the Adam optimizer.")
    parser.add_argument("--adam_beta2", type=float, default=0.999, help="The beta2 parameter for the Adam optimizer.")
    parser.add_argument("--lm_adam_beta1", type=float, default=0.9, help="The beta1 parameter for the Adam optimizer.")
    parser.add_argument("--lm_adam_beta2", type=float, default=0.999, help="The beta2 parameter for the Adam optimizer.")
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2, help="Weight decay to use.")
    parser.add_argument("--adam_epsilon", type=float, default=1e-08, help="Epsilon value for the Adam optimizer")
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
    parser.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help=(
            "[TensorBoard](https://www.tensorflow.org/tensorboard) log directory. Will default to"
            " *output_dir/runs/**CURRENT_DATETIME_HOSTNAME***."
        ),
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default="bf16",
        choices=["no", "fp16", "bf16"],
        help=(
            "Whether to use mixed precision. Choose between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >="
            " 1.10.and an Nvidia Ampere GPU.  Default to the value of accelerate config of the current system or the"
            " flag passed with the `accelerate.launch` command. Use this argument to override the accelerate config."
        ),
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="tensorboard",
        help=(
            'The integration to report the results and logs to. Supported platforms are `"tensorboard"`'
            ' (default), `"wandb"` and `"comet_ml"`. Use `"all"` to report to all integrations.'
        ),
    )
    parser.add_argument("--local_rank", type=int, default=-1, help="For distributed training: local_rank")
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=100
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default='latest',
        help=(
            "Whether training should be resumed from a previous checkpoint. Use a path saved by"
            ' `--checkpointing_steps`, or `"latest"` to automatically select the last available checkpoint.'
        ),
    )
    parser.add_argument("--noise_offset", type=float, default=0, help="The scale of noise offset.")
    parser.add_argument(
        "--tracker_project_name",
        type=str,
        default="sysdpo",
        help=(
            "The `project_name` argument passed to Accelerator.init_trackers for"
            " more information see https://huggingface.co/docs/accelerate/v0.17.0/en/package_reference/accelerator#accelerate.Accelerator"
        ),
    )

    parser.add_argument(
        "--pretrained_vae_model_name_or_path",
        type=str,
        default=None,
        help="Path to pretrained VAE model with better numerical stability. More details: https://github.com/huggingface/diffusers/pull/4038.",
    )
    parser.add_argument("--sdxl", action='store_true', help="Train sdxl")
    
    parser.add_argument("--beta_dpo", type=float, default=5000, help="The beta DPO temperature controlling strength of KL penalty")
    parser.add_argument("--lm_beta_dpo", type=float, default=0.1, help="The beta DPO temperature controlling strength of KL penalty")
    parser.add_argument(
        "--hard_skip_resume", action="store_true", help="Load weights etc. but don't iter through loader for loader resume, useful b/c resume takes forever"
    )
    parser.add_argument(
        "--proportion_empty_prompts",
        type=float,
        default=0.2,
        help="Proportion of image prompts to be replaced with empty strings. Defaults to 0 (no prompt replacement).",
    )
    parser.add_argument(
        "--split", type=str, default='train', help="Datasplit"
    )
    
    args = parser.parse_args()
    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank
    args.train_method = 'dpo'
    if args.resolution is None:
        if args.sdxl:
            args.resolution = 1024
        else:
            args.resolution = 512
    return args


# Adapted from pipelines.StableDiffusionXLPipeline.encode_prompt
def encode_prompt_sdxl(batch, text_encoders, tokenizers, proportion_empty_prompts, caption_column, is_train=True):
    prompt_embeds_list = []
    captions = []
    for col_name in caption_column:
        for caption in batch[col_name]:
            if random.random() < proportion_empty_prompts:
                captions.append("")
            elif isinstance(caption, str):
                captions.append(caption)

    with torch.no_grad():
        for tokenizer, text_encoder in zip(tokenizers, text_encoders):
            text_inputs = tokenizer(
                captions,
                padding="max_length",
                max_length=tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            text_input_ids = text_inputs.input_ids
            prompt_embeds = text_encoder(
                text_input_ids.to('cuda'),
                output_hidden_states=True,
            )

            # We are only ALWAYS interested in the pooled output of the final text encoder
            pooled_prompt_embeds = prompt_embeds[0]
            prompt_embeds = prompt_embeds.hidden_states[-2]
            bs_embed, seq_len, _ = prompt_embeds.shape
            prompt_embeds = prompt_embeds.view(bs_embed, seq_len, -1)
            prompt_embeds_list.append(prompt_embeds)

    prompt_embeds = torch.concat(prompt_embeds_list, dim=-1)
    pooled_prompt_embeds = pooled_prompt_embeds.view(bs_embed, -1)
    return {"prompt_embeds": prompt_embeds, "pooled_prompt_embeds": pooled_prompt_embeds}

def encode_prompt(batch, text_encoder, tokenizer, proportion_empty_prompts, caption_column, is_train=True):
    prompt_embeds_list = []
    captions = []
    for col_name in caption_column:
        for caption in batch[col_name]:
            if random.random() < proportion_empty_prompts and is_train:
                captions.append("")
            elif isinstance(caption, str):
                captions.append(caption)

    with torch.no_grad():
        
        text_inputs = tokenizer(
            captions,
            padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids
        prompt_embeds = text_encoder(
            text_input_ids.to('cuda'),
            output_hidden_states=True,
        )

        # We are only ALWAYS interested in the pooled output of the final text encoder
        encoder_hidden_states = prompt_embeds[0]

    return {"prompt_embeds": encoder_hidden_states}




def main():
    args = parse_args()
    
    #### START ACCELERATOR BOILERPLATE ###
    logging_dir = os.path.join(args.output_dir, args.logging_dir)

    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config
    )
    fsdp_plugin = getattr(accelerator.state, 'fsdp_plugin', None)

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed + accelerator.process_index) # added in + term, untested

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)
            assert len(os.listdir(args.output_dir)) < 2, f"Output directory {args.output_dir} is not empty."
    ### END ACCELERATOR BOILERPLATE
    
    
    ### START DIFFUSION BOILERPLATE ###
    # Load scheduler, tokenizer and models.
    noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, 
                                                    subfolder="scheduler")
    def enforce_zero_terminal_snr(scheduler):
        # Modified from https://arxiv.org/pdf/2305.08891.pdf
        # Turbo needs zero terminal SNR to truly learn from noise
        # Turbo: https://static1.squarespace.com/static/6213c340453c3f502425776e/t/65663480a92fba51d0e1023f/1701197769659/adversarial_diffusion_distillation.pdf
        # Convert betas to alphas_bar_sqrt
        alphas = 1 - scheduler.betas
        alphas_bar = alphas.cumprod(0)
        alphas_bar_sqrt = alphas_bar.sqrt()

        # Store old values.
        alphas_bar_sqrt_0 = alphas_bar_sqrt[0].clone()
        alphas_bar_sqrt_T = alphas_bar_sqrt[-1].clone()
        # Shift so last timestep is zero.
        alphas_bar_sqrt -= alphas_bar_sqrt_T
        # Scale so first timestep is back to old value.
        alphas_bar_sqrt *= alphas_bar_sqrt_0 / (alphas_bar_sqrt_0 - alphas_bar_sqrt_T)

        alphas_bar = alphas_bar_sqrt ** 2
        alphas = alphas_bar[1:] / alphas_bar[:-1]
        alphas = torch.cat([alphas_bar[0:1], alphas])
    
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        scheduler.alphas_cumprod = alphas_cumprod
        return 
    if 'turbo' in args.pretrained_model_name_or_path:
        enforce_zero_terminal_snr(noise_scheduler)
    
    # SDXL has two text encoders
    if args.sdxl:
        # Load the tokenizers
        if args.pretrained_model_name_or_path=="stabilityai/stable-diffusion-xl-refiner-1.0":
            tokenizer_and_encoder_name = "stabilityai/stable-diffusion-xl-base-1.0"
        else:
            tokenizer_and_encoder_name = args.pretrained_model_name_or_path
        tokenizer_one = AutoTokenizer.from_pretrained(
            tokenizer_and_encoder_name, subfolder="tokenizer", revision=args.revision, use_fast=False
        )
        tokenizer_two = AutoTokenizer.from_pretrained(
            args.pretrained_model_name_or_path, subfolder="tokenizer_2", revision=args.revision, use_fast=False
        )
    else:
        tokenizer = CLIPTokenizer.from_pretrained(
            args.pretrained_model_name_or_path, subfolder="tokenizer", revision=args.revision
        )

    lm_tokenizer = AutoTokenizer.from_pretrained(
            args.pretrained_lm_model_name_or_path, 
            token=os.environ['HF_TOKEN'], 
            padding_side='right'
            )
    lm_tokenizer.add_special_tokens({"pad_token": "<pad>"})
    def deepspeed_zero_init_disabled_context_manager():
        """
        returns either a context list that includes one that will disable zero.Init or an empty context list
        """
        deepspeed_plugin = AcceleratorState().deepspeed_plugin if accelerate.state.is_initialized() else None
        if deepspeed_plugin is None:
            return []

        return [deepspeed_plugin.zero3_init_context_manager(enable=False)]

    with ContextManagers(deepspeed_zero_init_disabled_context_manager()):
        # SDXL has two text encoders
        if args.sdxl:
            # import correct text encoder classes
            text_encoder_cls_one = import_model_class_from_model_name_or_path(
               tokenizer_and_encoder_name, args.revision
            )
            text_encoder_cls_two = import_model_class_from_model_name_or_path(
                tokenizer_and_encoder_name, args.revision, subfolder="text_encoder_2"
            )
            text_encoder_one = text_encoder_cls_one.from_pretrained(
                tokenizer_and_encoder_name, subfolder="text_encoder", revision=args.revision
            )
            text_encoder_two = text_encoder_cls_two.from_pretrained(
                args.pretrained_model_name_or_path, subfolder="text_encoder_2", revision=args.revision
            )
            if args.pretrained_model_name_or_path=="stabilityai/stable-diffusion-xl-refiner-1.0":
                text_encoders = [text_encoder_two]
                tokenizers = [tokenizer_two]
            else:
                text_encoders = [text_encoder_one, text_encoder_two]
                tokenizers = [tokenizer_one, tokenizer_two]
        else:
            text_encoder = CLIPTextModel.from_pretrained(
                args.pretrained_model_name_or_path, subfolder="text_encoder", revision=args.revision
            )
        # Can custom-select VAE (used in original SDXL tuning)
        if not args.only_train_lm:
            vae_path = (
                args.pretrained_model_name_or_path
                if args.pretrained_vae_model_name_or_path is None
                else args.pretrained_vae_model_name_or_path
            )
            vae = AutoencoderKL.from_pretrained(
                vae_path, subfolder="vae" if args.pretrained_vae_model_name_or_path is None else None, revision=args.revision
            )
            # clone of model
            ref_unet = UNet2DConditionModel.from_pretrained(
                args.pretrained_model_name_or_path,
                subfolder="unet", revision=args.revision
            )
        if not args.only_train_unet:
            if args.ref_lm_model_name_or_path is None:
                ref_lm = AutoModelForCausalLM.from_pretrained(
                    args.pretrained_lm_model_name_or_path,
                    token=os.environ['HF_TOKEN']
                )
            else:
                logger.info(f"Loading ref_lm from {args.ref_lm_model_name_or_path}")
                ref_lm = AutoModelForCausalLM.from_pretrained(
                    args.ref_lm_model_name_or_path,
                    token=os.environ['HF_TOKEN']
                )
            ref_lm.resize_token_embeddings(len(lm_tokenizer))
            ref_lm.config.pad_token_id = lm_tokenizer.pad_token_id
    
    
    # For mixed precision training we cast all non-trainable weights (vae, non-lora text_encoder and non-lora unet) to half-precision
    # as these weights are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
        args.mixed_precision = accelerator.mixed_precision
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
        args.mixed_precision = accelerator.mixed_precision
    
    if not args.only_train_unet:
        lm = AutoModelForCausalLM.from_pretrained(
                args.pretrained_lm_model_name_or_path,
                token=os.environ['HF_TOKEN']
            )
        lm.resize_token_embeddings(len(lm_tokenizer))
        lm.config.pad_token_id = lm_tokenizer.pad_token_id

        if args.lm_lora:
            peft_config = LoraConfig(
                r=16,
                lora_alpha=16,
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=['k_proj', 'gate_proj', 'v_proj', 'up_proj', 'q_proj', 'o_proj', 'down_proj']
            )
            lm = get_peft_model(lm, peft_config)
            lm.print_trainable_parameters()

    if not args.only_train_lm:
        unet = UNet2DConditionModel.from_pretrained(
            args.pretrained_model_name_or_path, subfolder="unet", revision=args.revision
        )
        if args.unet_lora:
            unet.requires_grad_(False)
            for param in unet.parameters():
                param.requires_grad_(False)
            unet_lora_config = LoraConfig(
                r=4,
                lora_alpha=4,
                init_lora_weights="gaussian",
                target_modules=["to_k", "to_q", "to_v", "to_out.0"],
            )
            unet.to(accelerator.device, dtype=weight_dtype)
            unet.add_adapter(unet_lora_config)
            if args.mixed_precision == "fp16":
                # only upcast trainable parameters (LoRA) into fp32
                cast_training_params(unet, dtype=torch.float32)
        # xformers efficient attention
    if not args.only_train_lm:
        if is_xformers_available():
            import xformers

            xformers_version = version.parse(xformers.__version__)
            if xformers_version == version.parse("0.0.16"):
                logger.warn(
                    "xFormers 0.0.16 cannot be used for training in some GPUs. If you observe problems during training, please update xFormers to at least 0.0.17. See https://huggingface.co/docs/diffusers/main/en/optimization/xformers for more details."
                )
            unet.enable_xformers_memory_efficient_attention()
        else:
            raise ValueError("xformers is not available. Make sure it is installed correctly")

    if not args.only_train_lm and not args.only_train_unet:
        unet, lm = accelerator.prepare(unet, lm)
    elif not args.only_train_lm:
        unet = accelerator.prepare(unet)
    elif not args.only_train_unet:
        lm = accelerator.prepare(lm)

    # Freeze vae, text_encoder(s), reference unet
    if not args.only_train_lm:
        vae.requires_grad_(False)
        vae.eval()
        if args.sdxl:
            text_encoder_one.requires_grad_(False)
            text_encoder_two.requires_grad_(False)
        else:
            text_encoder.requires_grad_(False)
        ref_unet.requires_grad_(False)
        ref_unet.eval()
        lora_layers = filter(lambda p: p.requires_grad, unet.parameters())
    if not args.only_train_unet:
        ref_lm.requires_grad_(False)
        ref_lm.eval()



    def unwrap_model(model):
        model = accelerator.unwrap_model(model)
        model = model._orig_mod if is_compiled_module(model) else model
        return model
    

    if args.scale_lr:
        args.learning_rate = (
            args.learning_rate * args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes
        )
        args.lm_learning_rate = (
            args.lm_learning_rate * args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes
        )
    if not args.only_train_lm:
        if args.use_adafactor or args.sdxl:
            optimizer = transformers.Adafactor(lora_layers if args.unet_lora else unet.parameters(),
                                            lr=args.learning_rate,
                                            weight_decay=args.adam_weight_decay,
                                            clip_threshold=1.0,
                                            scale_parameter=False,
                                            relative_step=False)
        else:
            optimizer = torch.optim.AdamW(
                lora_layers if args.unet_lora else unet.parameters(),
                lr=args.learning_rate,
                betas=(args.adam_beta1, args.adam_beta2),
                weight_decay=args.adam_weight_decay,
                eps=args.adam_epsilon,
            )
    if not args.only_train_unet:
        lm_optimizer = torch.optim.RMSprop(
            lm.parameters(),
            lr=args.lm_learning_rate
        )
        
        
        
    dataset = load_dataset(
        'csv',
        data_files=args.dataset_name,
        split='train',
    )

    def tokenize_captions(examples, is_train=True):
        captions = []
        caption_column = args.caption_column
        for caption in examples[caption_column]:
            if random.random() < args.proportion_empty_prompts:
                captions.append("")
            elif isinstance(caption, str):
                captions.append(caption)
            elif isinstance(caption, (list, np.ndarray)):
                # take a random caption if there are multiple
                captions.append(random.choice(caption) if is_train else caption[0])
            else:
                raise ValueError(
                    f"Caption column `{caption_column}` should contain either strings or lists of strings."
                )
        inputs = tokenizer(
            captions, max_length=tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt"
        )
        return inputs.input_ids

    # Preprocessing the datasets.
    train_transforms = transforms.Compose(
        [
            transforms.Resize(args.resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.RandomCrop(args.resolution) if args.random_crop else transforms.CenterCrop(args.resolution),
            transforms.Lambda(lambda x: x) if args.no_hflip else transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )

    
    ##### START BIG OLD DATASET BLOCK #####
    
    #### START PREPROCESSING/COLLATION ####
    sample_num = len(IMAGE_COLUMN_MAPPING) // 2
    def preprocess_train(examples):
        all_pixel_values = []
        for col_name in IMAGE_COLUMN_MAPPING:
            images = [Image.open(os.path.join(os.environ['HOME'], args.image_folder, image_path+".png")).convert("RGB") for image_path in examples[col_name]]
            pixel_values = [train_transforms(image) for image in images]
            all_pixel_values.append(pixel_values)
        im_tup_iterator = zip(*all_pixel_values)
        combined_pixel_values = []
        for im_tup in im_tup_iterator:
            combined_im = torch.cat(im_tup, dim=0) # no batch dim
            combined_pixel_values.append(combined_im)
        examples["pixel_values"] = combined_pixel_values
        return examples

    def collate_fn(examples):
        if not args.only_train_lm:
            pixel_values = torch.stack([example["pixel_values"] for example in examples])
            pixel_values = pixel_values.to(memory_format=torch.contiguous_format).float()
            return_d =  {"pixel_values": pixel_values}
            for col_name in CAPTION_COLUMN_MAPPING:
                return_d[col_name] = [example[col_name] for example in examples]
        else:
            return_d = dict()
        if not args.only_train_unet:
            for col_name in ['lm_output_w', 'lm_output_l']:
                return_d[col_name] = [example[col_name] for example in examples]

        system_prompt = get_system_prompt()
        return_d['prompt'] = [get_prompt(args.pretrained_lm_model_name_or_path, system_prompt, example['user_prompt']) for example in examples]
        return return_d
        
    #### END PREPROCESSING/COLLATION ####
    
    ### DATASET #####
    with accelerator.main_process_first():
        train_dataset, test_dataset = dataset.train_test_split(test_size=0.01).values()
        if args.max_train_samples is not None:
            train_dataset = train_dataset.shuffle(seed=args.seed).select(range(args.max_train_samples))
        
        if not args.only_train_lm:
            train_dataset = train_dataset.with_transform(preprocess_train)
            test_dataset = test_dataset.with_transform(preprocess_train)


    # DataLoaders creation:
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        shuffle=(args.split=='train'),
        collate_fn=collate_fn,
        batch_size=args.train_batch_size,
        num_workers=args.dataloader_num_workers,
        drop_last=True
    )

    test_dataloader = torch.utils.data.DataLoader(
        test_dataset,
        shuffle=False,
        collate_fn=collate_fn,
        batch_size=args.eval_batch_size,
        num_workers=args.dataloader_num_workers,
        drop_last=False
    )
    ##### END BIG OLD DATASET BLOCK #####
    
    # Scheduler and math around the number of training steps.
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True
    if not args.only_train_lm:
        if args.lr_scheduler == 'ReduceLROnPlateau':
            lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer=optimizer,
                mode='min',
                factor=0.5,
                patience=10,
                threshold=0.0001,
                threshold_mode='rel',
                cooldown=0,
                min_lr=0,
                eps=1e-08
            )
        else:
            lr_scheduler = get_scheduler(
                args.lr_scheduler,
                optimizer=optimizer,
                num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
                num_training_steps=args.max_train_steps * accelerator.num_processes,
            )
    if not args.only_train_unet:
        if args.lm_lr_scheduler == 'ReduceLROnPlateau':
            lm_lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                lm_optimizer,
                mode='min',
                factor=0.5,
                patience=10,
                threshold=0.0001,
                threshold_mode='rel',
                cooldown=0,
                min_lr=0,
                eps=1e-08
            )
        else:
            lm_lr_scheduler = get_scheduler(
                args.lm_lr_scheduler,
                optimizer=lm_optimizer,
                num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
                num_training_steps=args.max_train_steps * accelerator.num_processes,
            )


    
    #### START ACCELERATOR PREP ####
    if not args.only_train_lm and not args.only_train_unet:
        optimizer, lm_optimizer, train_dataloader, test_dataloader, lr_scheduler, lm_lr_scheduler = accelerator.prepare(
            optimizer, lm_optimizer, train_dataloader, test_dataloader, lr_scheduler, lm_lr_scheduler
        )
    elif not args.only_train_lm:
        optimizer, train_dataloader, test_dataloader, lr_scheduler = accelerator.prepare(
            optimizer, train_dataloader, test_dataloader, lr_scheduler
        )
    elif not args.only_train_unet:
        lm_optimizer, train_dataloader, test_dataloader, lm_lr_scheduler = accelerator.prepare(
            lm_optimizer, train_dataloader, test_dataloader, lm_lr_scheduler
        )
    if args.sdxl:
        if not args.only_train_lm:
            text_encoder_one.to(dtype=weight_dtype)
            text_encoder_two.to(dtype=weight_dtype)
            vae.to(dtype=weight_dtype)
            vae = accelerate.cpu_offload(vae, execution_device=accelerator.device, offload_buffers=True)
            text_encoder_one = accelerate.cpu_offload(text_encoder_one, execution_device=accelerator.device)
            text_encoder_two = accelerate.cpu_offload(text_encoder_two, execution_device=accelerator.device)
            ref_unet.to(dtype=weight_dtype)
            ref_unet = accelerate.cpu_offload(ref_unet, execution_device=accelerator.device, offload_buffers=True)
        if not args.only_train_unet:
            ref_lm.to(dtype=weight_dtype)
            ref_lm = accelerate.cpu_offload(ref_lm, execution_device=accelerator.device)
    else:
        if not args.only_train_lm:
            vae.to(dtype=weight_dtype)
            vae = accelerate.cpu_offload(vae, execution_device=accelerator.device, offload_buffers=True)
            text_encoder.to(dtype=weight_dtype)
            text_encoder = accelerate.cpu_offload(text_encoder, execution_device=accelerator.device)
        if not args.only_train_lm:
            ref_unet.to(dtype=weight_dtype)
            ref_unet = accelerate.cpu_offload(ref_unet, execution_device=accelerator.device)
        if not args.only_train_unet:
            ref_lm.to(dtype=weight_dtype)
            ref_lm = accelerate.cpu_offload(ref_lm, execution_device=accelerator.device)

    ### END ACCELERATOR PREP ###
    
    
    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        tracker_config = dict(vars(args))
        accelerator.init_trackers(args.tracker_project_name, tracker_config)

    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    global_step = 0
    local_step = 0
    first_epoch = 0
    with open(os.path.join(args.output_dir, "training_args.txt"), "w") as f:
        f.write(f"  Num examples = {len(train_dataset)}")
        f.write(f"  Num Epochs = {args.num_train_epochs}")
        f.write(f"  Num steps per epoch = {num_update_steps_per_epoch}")
        f.write(f"  Instantaneous batch size per device = {args.train_batch_size}")
        f.write(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
        f.write(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
        f.write(f"  Total optimization steps = {args.max_train_steps}")
        f.write(f"  Train dataset length = {len(train_dataset)}")
        f.write(f"  Test dataset length = {len(test_dataset)}")

    def save_models(save_path, fsdp_plugin):
        accelerator.wait_for_everyone()
        full_state_dict_config = FullStateDictConfig(offload_to_cpu=False, rank0_only=False)
        if not args.only_train_lm:
            os.makedirs(os.path.join(save_path, "unet"), exist_ok=True)
            if not args.unet_lora:
                with FSDP.state_dict_type(unet, StateDictType.FULL_STATE_DICT, full_state_dict_config):
                    unet_state_dict = accelerator.get_state_dict(unet, unwrap=False)
                torch.save(unet_state_dict, os.path.join(save_path, "unet", "state_dict.pt"))
                accelerator.unwrap_model(unet).save_pretrained(
                    os.path.join(save_path, "unet"),
                    is_main_process=accelerator.is_main_process,
                    save_function=accelerator.save,
                    state_dict=unet_state_dict
                    # safe_serialization=False
                    )
            else:
                
                unwrapped_unet = unwrap_model(unet)
                
                # Extract and save LoRA-specific state dict with FSDP context
                with FSDP.state_dict_type(unwrapped_unet, StateDictType.FULL_STATE_DICT):
                    unet_lora_state_dict = convert_state_dict_to_diffusers(
                        get_peft_model_state_dict(unwrapped_unet)
                    )
                
                # Save LoRA weights in a format compatible with Diffusers
                StableDiffusionPipeline.save_lora_weights(
                    save_directory=os.path.join(save_path, "unet"),
                    unet_lora_layers=unet_lora_state_dict,
                    safe_serialization=True,
                )
        if not args.only_train_unet:
            with FSDP.state_dict_type(lm, StateDictType.FULL_STATE_DICT, full_state_dict_config):
                lm_state_dict = accelerator.get_state_dict(lm, unwrap=False)

            accelerator.unwrap_model(lm).save_pretrained(
                os.path.join(save_path, "lm"),
                is_main_process=accelerator.is_main_process,
                save_function=accelerator.save,
                state_dict=lm_state_dict,
                # safe_serialization=False
            )
            if accelerator.is_main_process:
                lm_tokenizer.save_pretrained(
                    os.path.join(save_path, "lm")
                )

    progress_bar = tqdm(range(global_step, args.max_train_steps), disable=not accelerator.is_local_main_process)
    progress_bar.set_description("Steps")

    progress_bar_ac = tqdm(range(0, args.gradient_accumulation_steps), disable=not accelerator.is_local_main_process)
    progress_bar_ac.set_description("Accumulation")
        
    #### START MAIN TRAINING LOOP #####
    for epoch in range(first_epoch, args.num_train_epochs):
        if not args.only_train_lm:
            unet.train()
            diff_w_loss_accumulated = 0.0
            diff_l_loss_accumulated = 0.0
            implicit_acc_accumulated = 0.0
            model_loss_w_accumulated = 0.0
            model_loss_l_accumulated = 0.0
            img_w_0_accumulated = 0.0
            img_w_1_accumulated = 0.0
            img_l_0_accumulated = 0.0
            img_l_1_accumulated = 0.0
        if not args.only_train_unet:
            lm.train()
            lm_implicit_acc_accumulated = 0.0
            lm_w_loss_accumulated = 0.0
            lm_l_loss_accumulated = 0.0
        train_loss = 0.0
        inside_loss_accumulated = 0.0
        for step, batch in enumerate(train_dataloader):
            if not args.only_train_lm:
                unet.train()
            if not args.only_train_unet:
                lm.train()
            local_step += 1
            if not args.only_train_lm and not args.only_train_unet:
                models = [unet, lm]
            elif not args.only_train_unet:
                models = [lm]
            elif not args.only_train_lm:
                models = [unet]
            with accelerator.accumulate(models):
                # Convert images to latent space
                if not args.only_train_lm:
                    feed_pixel_values = torch.cat(batch["pixel_values"].chunk(sample_num * 2, dim=1))
                
                    #### Diffusion Stuff ####
                    # encode pixels --> latents
                    with torch.no_grad():
                        latents = vae.encode(feed_pixel_values.to(weight_dtype)).latent_dist.sample()
                        latents = latents * vae.config.scaling_factor

                    # Sample noise that we'll add to the latents
                    noise = torch.randn_like(latents)
                    # variants of noising
                    if args.noise_offset:
                        # https://www.crosslabs.org//blog/diffusion-with-offset-noise
                        noise += args.noise_offset * torch.randn(
                            (latents.shape[0], latents.shape[1], 1, 1), device=latents.device
                        )
                    if args.input_perturbation:
                        new_noise = noise + args.input_perturbation * torch.randn_like(noise)
                        
                    bsz = latents.shape[0]
                    # Sample a random timestep for each image
                    timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device)
                    timesteps = timesteps.long()
                    # only first 20% timesteps for SDXL refiner
                    if 'refiner' in args.pretrained_model_name_or_path:
                        timesteps = timesteps % 200
                    elif 'turbo' in args.pretrained_model_name_or_path:
                        timesteps_0_to_3 = timesteps % 4
                        timesteps = 250 * timesteps_0_to_3 + 249
                    
                    timesteps = timesteps.chunk(sample_num * 2)[0].repeat(sample_num*2)
                    noise = noise.chunk(sample_num * 2)[0].repeat(sample_num*2, 1, 1, 1)

                    # Add noise to the latents according to the noise magnitude at each timestep
                    # (this is the forward diffusion process)
                    
                    noisy_latents = noise_scheduler.add_noise(latents,
                                                            new_noise if args.input_perturbation else noise,
                                                            timesteps)
                    ### START PREP BATCH ###
                    if args.sdxl:
                        # Get the text embedding for conditioning
                        with torch.no_grad():
                            # Need to compute "time_ids" https://github.com/huggingface/diffusers/blob/v0.20.0-release/examples/text_to_image/train_text_to_image_sdxl.py#L969
                            # for SDXL-base these are torch.tensor([args.resolution, args.resolution, *crop_coords_top_left, *target_size))
                            if 'refiner' in args.pretrained_model_name_or_path:
                                add_time_ids = torch.tensor([args.resolution, 
                                                            args.resolution,
                                                            0,
                                                            0,
                                                            6.0], # aesthetics conditioning https://github.com/huggingface/diffusers/blob/v0.20.0/src/diffusers/pipelines/stable_diffusion_xl/pipeline_stable_diffusion_xl_img2img.py#L691C9-L691C24
                                                            dtype=weight_dtype,
                                                            device=accelerator.device)[None, :].repeat(timesteps.size(0), 1)
                            else: # SDXL-base
                                add_time_ids = torch.tensor([args.resolution, 
                                                            args.resolution,
                                                            0,
                                                            0,
                                                            args.resolution, 
                                                            args.resolution],
                                                            dtype=weight_dtype,
                                                            device=accelerator.device)[None, :].repeat(timesteps.size(0), 1)
                            prompt_batch = encode_prompt_sdxl(batch, 
                                                            text_encoders,
                                                            tokenizers,
                                                            args.proportion_empty_prompts, 
                                                            caption_column=CAPTION_COLUMN_MAPPING,
                                                            is_train=True,
                                                            )
                        unet_added_conditions = {"time_ids": add_time_ids,
                                                "text_embeds": prompt_batch["pooled_prompt_embeds"]}
                    else: # sd1.5
                        # Get the text embedding for conditioning
                        encoder_hidden_states = encode_prompt(batch, 
                                                            text_encoder,
                                                            tokenizer,
                                                            args.proportion_empty_prompts, 
                                                            caption_column=CAPTION_COLUMN_MAPPING,
                                                            is_train=True,
                                                            )

                    #### END PREP BATCH ####
                            
                    assert noise_scheduler.config.prediction_type == "epsilon"
                    target = noise
                
                    # Make the prediction from the model we're learning
                    model_batch_args = (noisy_latents,
                                        timesteps, 
                                        prompt_batch["prompt_embeds"] if args.sdxl else encoder_hidden_states["prompt_embeds"])
                    added_cond_kwargs = unet_added_conditions if args.sdxl else None
                    
                    model_pred = unet(
                                    *model_batch_args,
                                    added_cond_kwargs = added_cond_kwargs
                                    ).sample
                if not args.only_train_unet:
                    lm_output_w_seq = [prompt + lm_output_w for prompt, lm_output_w in zip(batch["prompt"], batch["lm_output_w"])]
                    lm_output_l_seq = [prompt + lm_output_l for prompt, lm_output_l in zip(batch["prompt"], batch["lm_output_l"])]
                    sequences = lm_output_w_seq + lm_output_l_seq
                    sequences_ids = lm_tokenizer(
                                        sequences, padding=True, return_tensors="pt"
                                    )
                    prompt_masks = lm_tokenizer(
                                        batch['prompt'], padding='max_length', return_tensors="pt", max_length=sequences_ids.input_ids.shape[1]
                                        ).attention_mask
                    prompt_masks = prompt_masks.bool().repeat(2,1).to('cuda')
                    prompt_masks = prompt_masks[:, 1:]
                    sequences_ids['input_ids'] = sequences_ids['input_ids'].to('cuda')
                    sequences_ids['attention_mask'] = sequences_ids['attention_mask'].to('cuda')

                    pad_mask = sequences_ids['input_ids'] != lm_tokenizer.pad_token_id
                    pad_mask = pad_mask[:, 1:] # remove first token

                    lm_output = lm(**sequences_ids).logits
                    # shift logits
                    lm_output = lm_output[:, :-1, :].contiguous()
                    # apply prompt mask
                    lm_probs = F.softmax(lm_output, dim=-1)
                    log_probs = torch.log(lm_probs.gather(-1, sequences_ids['input_ids'][:,1:, None]).clamp(min=1e-7)).squeeze(-1)
                    
                    mask = pad_mask & ~prompt_masks

                    log_probs = log_probs * mask
                    
                    # add mask to the log probs
                    log_probs_w, log_probs_l = log_probs.chunk(2)
                    mask_w, mask_l = mask.chunk(2)


                #### START LOSS COMPUTATION ####
                if args.train_method == 'sft': # SFT, casting for F.mse_loss
                    if not args.only_train_lm:
                        loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
                elif args.train_method == 'dpo':
                    if not args.only_train_lm: 
                        # model_pred and ref_pred will be (2 * LBS) x 4 x latent_spatial_dim x latent_spatial_dim
                        # losses are both 2 * LBS
                        # 1st half of tensors is preferred (y_w), second half is unpreferred
                        model_losses = (model_pred - target).pow(2).mean(dim=[1,2,3])
                        model_losses_w, model_losses_l = model_losses.chunk(2)
                        # below for logging purposes
                        raw_model_loss = 0.5 * (model_losses_w.mean() + model_losses_l.mean())
                        
                        model_diff = model_losses_w - model_losses_l # These are both LBS (as is t)
                    
                    with torch.no_grad(): # Get the reference policy (unet) prediction
                        if not args.only_train_lm:
                            ref_pred = ref_unet(
                                        *model_batch_args,
                                        added_cond_kwargs = added_cond_kwargs
                                        ).sample.detach()
                            ref_losses = (ref_pred - target).pow(2).mean(dim=[1,2,3])
                            ref_losses_w, ref_losses_l = ref_losses.chunk(2)
                            ref_diff = ref_losses_w - ref_losses_l
                            raw_ref_loss = ref_losses.mean()
                        if not args.only_train_unet:
                            ref_lm_output = ref_lm(**sequences_ids).logits.detach()
                            # shift logits
                            ref_lm_output = ref_lm_output[:, :-1, :].contiguous()
                            # apply prompt mask
                            ref_lm_probs = F.softmax(ref_lm_output, dim=-1)
                            ref_log_probs = torch.log(ref_lm_probs.gather(-1, sequences_ids['input_ids'][:,1:, None]).clamp(min=1e-7)).squeeze(-1)

                            ref_log_probs = ref_log_probs * mask
                            ref_log_probs_w, ref_log_probs_l = ref_log_probs.chunk(2)
                    if not args.only_train_unet:
                        lm_loss = (log_probs_w - ref_log_probs_w).sum(dim=-1) / mask_w.sum(dim=-1) - (log_probs_l - ref_log_probs_l).sum(dim=-1) / mask_l.sum(dim=-1)

                        lm_loss = lm_loss * args.lm_beta_dpo
                        lm_w_loss = log_probs_w.sum(dim=-1) / mask_w.sum(dim=-1) - ref_log_probs_w.sum(dim=-1) / mask_w.sum(dim=-1)
                        lm_l_loss = log_probs_l.sum(dim=-1) / mask_l.sum(dim=-1) - ref_log_probs_l.sum(dim=-1) / mask_l.sum(dim=-1)
                        lm_implicit_acc = (lm_loss > 0).sum().float() / lm_w_loss.size(0)

                    if not args.only_train_lm:
                        diff_w_loss = sum(model_losses_w.chunk(sample_num)) - sum(ref_losses_w.chunk(sample_num))
                        diff_l_loss = sum(model_losses_l.chunk(sample_num)) - sum(ref_losses_l.chunk(sample_num))
                        if sample_num == 2:
                            img_w_0, img_w_1 = model_losses_w.chunk(2)
                            img_l_0, img_l_1 = model_losses_l.chunk(2)
                        scale_term = -0.5 * args.beta_dpo
                        inside_term = scale_term * (model_diff - ref_diff)
                        inside_terms = inside_term.chunk(sample_num)
                        inside_term = sum(inside_terms)
                        implicit_acc = (inside_term > 0).sum().float() / inside_term.size(0)
                    if not args.only_train_lm and not args.only_train_unet:
                        loss = -1 * F.logsigmoid(lm_loss + inside_term).mean()
                        loss_inside = (lm_loss + inside_term).mean()
                    elif not args.only_train_unet:
                        loss = -1 * F.logsigmoid(lm_loss).mean()
                        loss_inside = lm_loss.mean()
                    elif not args.only_train_lm:
                        loss = -1 * F.logsigmoid(inside_term).mean()
                        loss_inside = inside_term.mean()
                    accelerator.log({"train_loss_sample": loss.item()}, step=local_step)
                    accelerator.log({"loss_inside_sample": loss_inside.item()}, step=local_step)
                    
                # Gather the losses across all processes for logging 
                avg_loss = accelerator.gather(loss.repeat(args.train_batch_size)).mean()
                train_loss += avg_loss.item() / args.gradient_accumulation_steps
                # Also gather:
                # - model MSE vs reference MSE (useful to observe divergent behavior)
                # - Implicit accuracy
                if args.train_method == 'dpo':
                    if not args.only_train_lm:
                        avg_model_mse = accelerator.gather(raw_model_loss.repeat(args.train_batch_size)).mean().item()
                        avg_ref_mse = accelerator.gather(raw_ref_loss.repeat(args.train_batch_size)).mean().item()
                        avg_diff_w_loss = accelerator.gather(diff_w_loss.repeat(args.train_batch_size)).mean().item()
                        diff_w_loss_accumulated += avg_diff_w_loss / args.gradient_accumulation_steps
                        avg_diff_l_loss = accelerator.gather(diff_l_loss.repeat(args.train_batch_size)).mean().item()
                        diff_l_loss_accumulated += avg_diff_l_loss / args.gradient_accumulation_steps
                        avg_model_loss_w = accelerator.gather(model_losses_w.repeat(args.train_batch_size)).mean().item()
                        model_loss_w_accumulated += avg_model_loss_w / args.gradient_accumulation_steps
                        avg_model_loss_l = accelerator.gather(model_losses_l.repeat(args.train_batch_size)).mean().item()
                        model_loss_l_accumulated += avg_model_loss_l / args.gradient_accumulation_steps
                        avg_acc = accelerator.gather(implicit_acc).mean().item()
                        implicit_acc_accumulated += avg_acc / args.gradient_accumulation_steps
                    if not args.only_train_unet:
                        avg_lm_w_loss = accelerator.gather(lm_w_loss.repeat(args.train_batch_size)).mean().item()
                        lm_w_loss_accumulated += avg_lm_w_loss / args.gradient_accumulation_steps
                        avg_lm_l_loss = accelerator.gather(lm_l_loss.repeat(args.train_batch_size)).mean().item()
                        lm_l_loss_accumulated += avg_lm_l_loss / args.gradient_accumulation_steps
                        avg_loss_inside = accelerator.gather(loss_inside.repeat(args.train_batch_size)).mean().item()
                        inside_loss_accumulated += avg_loss_inside / args.gradient_accumulation_steps
                        avg_lm_acc = accelerator.gather(lm_implicit_acc).mean().item()
                        lm_implicit_acc_accumulated += avg_lm_acc / args.gradient_accumulation_steps

                # Backpropagate
                accelerator.backward(loss)
                if not args.only_train_lm:
                    if accelerator.sync_gradients:
                        if not args.use_adafactor: # Adafactor does itself, maybe could do here to cut down on code
                            params_to_clip = lora_layers if args.unet_lora else unet.parameters()
                            accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)
                    optimizer.step()
                    lr_scheduler.step(loss)
                    optimizer.zero_grad()
                if not args.only_train_unet:
                    lm_optimizer.step()
                    if args.lm_lr_scheduler == 'ReduceLROnPlateau':
                        lm_lr_scheduler.step(loss)
                    else:
                        lm_lr_scheduler.step()
                    lm_optimizer.zero_grad()
                progress_bar_ac.update(1)
            

            # Checks if the accelerator has just performed an optimization step, if so do "end of batch" logging
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1
                accelerator.log({"train_loss": train_loss}, step=local_step)
                if args.train_method == 'dpo':
                    if not args.only_train_lm:
                        accelerator.log({"diff_w_loss_accumulated": diff_w_loss_accumulated}, step=local_step)
                        accelerator.log({"diff_l_loss_accumulated": diff_l_loss_accumulated}, step=local_step)
                        accelerator.log({"model_loss_w_accumulated": model_loss_w_accumulated}, step=local_step)
                        accelerator.log({"model_loss_l_accumulated": model_loss_l_accumulated}, step=local_step)
                        accelerator.log({"implicit_acc_accumulated": implicit_acc_accumulated}, step=local_step)
                        accelerator.log({"diff_w_loss_unaccumulated": avg_diff_w_loss}, step=local_step)
                        accelerator.log({"diff_l_loss_unaccumulated": avg_diff_l_loss}, step=local_step)
                        accelerator.log({"model_mse_unaccumulated": avg_model_mse}, step=local_step)
                        accelerator.log({"ref_mse_unaccumulated": avg_ref_mse}, step=local_step)
                    if not args.only_train_unet:
                        accelerator.log({"loss_inside_accumulated": inside_loss_accumulated}, step=local_step)
                        accelerator.log({"lm_w_loss_accumulated": lm_w_loss_accumulated}, step=local_step)
                        accelerator.log({"lm_l_loss_accumulated": lm_l_loss_accumulated}, step=local_step)
                        accelerator.log({"lm_implicit_acc_accumulated": lm_implicit_acc_accumulated}, step=local_step)
                        accelerator.log({"lm_w_loss_unaccumulated": avg_lm_w_loss}, step=local_step)
                        accelerator.log({"lm_l_loss_unaccumulated": avg_lm_l_loss}, step=local_step)
                    accelerator.log({"global_step":global_step}, step=local_step)
                
                # calculate the test loss
                # sample a batch from test_dataloader
                if not args.only_train_lm:
                    unet.eval()
                    test_acc_accumulated = 0.0
                    test_diff_w_loss_accumulated = 0.0
                    test_diff_l_loss_accumulated = 0.0
                if not args.only_train_unet:
                    lm.eval()
                    test_lm_acc_accumulated = 0.0
                    test_lm_w_loss_accumulated = 0.0
                    test_lm_l_loss_accumulated = 0.0
                test_loss = 0.0
                test_inside_loss_accumulated = 0.0

                for test_batch in test_dataloader:
                    with torch.no_grad():
                        if not args.only_train_lm:
                            if args.train_method == 'dpo':
                                feed_pixel_values = torch.cat(test_batch["pixel_values"].chunk(sample_num * 2, dim=1))
                            elif args.train_method == 'sft':
                                feed_pixel_values = test_batch["pixel_values"]
                            latents = vae.encode(feed_pixel_values.to(weight_dtype)).latent_dist.sample()
                            latents = latents * vae.config.scaling_factor
                            noise = torch.randn_like(latents)
                            if args.noise_offset:
                                noise += args.noise_offset * torch.randn(
                                    (latents.shape[0], latents.shape[1], 1, 1), device=latents.device
                                )
                            if args.input_perturbation:
                                new_noise = noise + args.input_perturbation * torch.randn_like(noise)
                            bsz = latents.shape[0]
                            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device)
                            timesteps = timesteps.long()
                            if 'refiner' in args.pretrained_model_name_or_path:
                                timesteps = timesteps % 200
                            elif 'turbo' in args.pretrained_model_name_or_path:
                                timesteps_0_to_3 = timesteps % 4
                                timesteps = 250 * timesteps_0_to_3 + 249
                            if args.train_method == 'dpo':
                                timesteps = timesteps.chunk(sample_num * 2)[0].repeat(sample_num*2)
                                noise = noise.chunk(sample_num * 2)[0].repeat(sample_num*2, 1, 1, 1)
                            noisy_latents = noise_scheduler.add_noise(latents,
                                                                    new_noise if args.input_perturbation else noise,
                                                                    timesteps)
                            if args.sdxl:
                                
                                if 'refiner' in args.pretrained_model_name_or_path:
                                    add_time_ids = torch.tensor([args.resolution, 
                                                                args.resolution,
                                                                0,
                                                                0,
                                                                6.0], # aesthetics conditioning
                                                                dtype=weight_dtype,
                                                                device=accelerator.device)[None, :].repeat(timesteps.size(0), 1)
                                else:
                                    add_time_ids = torch.tensor([args.resolution, 
                                                                args.resolution,
                                                                0,
                                                                0,
                                                                args.resolution, 
                                                                args.resolution],
                                                                dtype=weight_dtype,
                                                                device=accelerator.device)[None, :].repeat(timesteps.size(0), 1)
                                prompt_batch = encode_prompt_sdxl(test_batch,
                                                                text_encoders,
                                                                tokenizers,
                                                                args.proportion_empty_prompts, 
                                                                caption_column=CAPTION_COLUMN_MAPPING,
                                                                is_train=False,
                                                                )
                                unet_added_conditions = {"time_ids": add_time_ids,
                                                        "text_embeds": prompt_batch["pooled_prompt_embeds"]}
                            else:
                                encoder_hidden_states = encode_prompt(test_batch, 
                                                                    text_encoder,
                                                                    tokenizer,
                                                                    args.proportion_empty_prompts, 
                                                                    caption_column=CAPTION_COLUMN_MAPPING,
                                                                    is_train=False,
                                                                    )
                            assert noise_scheduler.config.prediction_type == "epsilon"
                            target = noise
                            model_batch_args = (noisy_latents,
                                                timesteps, 
                                                prompt_batch["prompt_embeds"] if args.sdxl else encoder_hidden_states["prompt_embeds"])
                            added_cond_kwargs = unet_added_conditions if args.sdxl else None
                            model_pred = unet(
                                            *model_batch_args,
                                            added_cond_kwargs = added_cond_kwargs
                                            ).sample
                        if not args.only_train_unet:
                            lm_output_w_seq = [prompt + lm_output_w for prompt, lm_output_w in zip(test_batch["prompt"], test_batch["lm_output_w"])]
                            lm_output_l_seq = [prompt + lm_output_l for prompt, lm_output_l in zip(test_batch["prompt"], test_batch["lm_output_l"])]
                            sequences = lm_output_w_seq + lm_output_l_seq
                            sequences_ids = lm_tokenizer(
                                                sequences, padding=True, return_tensors="pt"
                                            )
                            prompt_masks = lm_tokenizer(
                                                test_batch['prompt'], padding='max_length', return_tensors="pt", max_length=sequences_ids.input_ids.shape[1]
                                            ).attention_mask
                            prompt_masks = prompt_masks.bool().repeat(2,1).to('cuda')
                            prompt_masks = prompt_masks[:, 1:]
                            # prompt_masks = torch.tensor([[False] * (len(prompt) - 1) + [True] * (sequences_ids.input_ids.shape[1] - len(prompt)) for prompt in prompt_ids], device='cuda').repeat(2,1)
                            sequences_ids['input_ids'] = sequences_ids['input_ids'].to('cuda')
                            sequences_ids['attention_mask'] = sequences_ids['attention_mask'].to('cuda')
                            pad_mask = sequences_ids['input_ids'] != lm_tokenizer.pad_token_id
                            pad_mask = pad_mask[:, 1:]
                            lm_output = lm(**sequences_ids).logits
                            lm_output = lm_output[:, :-1, :].contiguous()
                            lm_probs = F.softmax(lm_output, dim=-1)
                            log_probs = torch.log(lm_probs.gather(-1, sequences_ids['input_ids'][:,1:, None]).clamp(min=1e-7)).squeeze(-1)
                            mask = pad_mask & ~prompt_masks
                            log_probs = log_probs * mask
                            log_probs_w, log_probs_l = log_probs.chunk(2)
                            mask_w, mask_l = mask.chunk(2)
                        # loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
                        if args.train_method == 'dpo':
                            if not args.only_train_lm:
                                model_losses = (model_pred - target).pow(2).mean(dim=[1,2,3])
                                model_losses_w, model_losses_l = model_losses.chunk(2)
                                model_diff = model_losses_w - model_losses_l
                                ref_pred = ref_unet(
                                            *model_batch_args,
                                            added_cond_kwargs = added_cond_kwargs
                                            ).sample.detach()
                                ref_losses = (ref_pred - target).pow(2).mean(dim=[1,2,3])
                                ref_losses_w, ref_losses_l = ref_losses.chunk(2)
                                ref_diff = ref_losses_w - ref_losses_l
                                raw_model_loss = 0.5 * (model_losses_w.mean() + model_losses_l.mean())
                                raw_ref_loss = ref_losses.mean()
                                diff_w_loss = sum(model_losses_w.chunk(sample_num)) - sum(ref_losses_w.chunk(sample_num))
                                diff_l_loss = sum(model_losses_l.chunk(sample_num)) - sum(ref_losses_l.chunk(sample_num))
                                scale_term = -0.5 * args.beta_dpo
                                inside_term = scale_term * (model_diff - ref_diff)
                                inside_terms = inside_term.chunk(sample_num)
                                inside_term = sum(inside_terms)
                                implicit_acc = (inside_term > 0).sum().float() / inside_term.size(0)
                            if not args.only_train_unet:
                                ref_lm_output = ref_lm(**sequences_ids).logits.detach()
                                ref_lm_output = ref_lm_output[:, :-1, :].contiguous()
                                ref_lm_probs = F.softmax(ref_lm_output, dim=-1)
                                ref_log_probs = torch.log(ref_lm_probs.gather(-1, sequences_ids['input_ids'][:,1:, None]).clamp(min=1e-7)).squeeze(-1)
                                ref_log_probs = ref_log_probs * mask
                                ref_log_probs_w, ref_log_probs_l = ref_log_probs.chunk(2)
                                lm_loss = (log_probs_w - ref_log_probs_w).sum(dim=-1) / mask_w.sum(dim=-1) - (log_probs_l - ref_log_probs_l).sum(dim=-1) / mask_l.sum(dim=-1)
                                lm_loss = lm_loss * args.lm_beta_dpo
                                lm_w_loss = log_probs_w.sum(dim=-1) / mask_w.sum(dim=-1) - ref_log_probs_w.sum(dim=-1) / mask_w.sum(dim=-1)
                                lm_l_loss = log_probs_l.sum(dim=-1) / mask_l.sum(dim=-1) - ref_log_probs_l.sum(dim=-1) / mask_l.sum(dim=-1)
                                lm_implicit_acc = (lm_loss > 0).sum().float() / lm_w_loss.size(0)
                            
                            if not args.only_train_lm and not args.only_train_unet:
                                loss = -1 * F.logsigmoid(lm_loss + inside_term).mean()
                                loss_inside = (lm_loss + inside_term).mean()
                            elif not args.only_train_unet:
                                loss = -1 * F.logsigmoid(lm_loss).mean()
                                loss_inside = lm_loss.mean()
                            elif not args.only_train_lm:
                                loss = -1 * F.logsigmoid(inside_term).mean()
                                loss_inside = inside_term.mean()
                            
                            avg_loss = accelerator.gather(loss.repeat(args.eval_batch_size)).mean()
                            test_loss += avg_loss.item() / len(test_dataloader)
                            avg_loss_inside = accelerator.gather(loss_inside.repeat(args.eval_batch_size)).mean().item()
                            test_inside_loss_accumulated += avg_loss_inside / len(test_dataloader)
                            if not args.only_train_unet:
                                avg_lm_w_loss = accelerator.gather(lm_w_loss.repeat(args.eval_batch_size)).mean().item()
                                test_lm_w_loss_accumulated += avg_lm_w_loss / len(test_dataloader)
                                avg_lm_l_loss = accelerator.gather(lm_l_loss.repeat(args.eval_batch_size)).mean().item()
                                test_lm_l_loss_accumulated += avg_lm_l_loss / len(test_dataloader)
                                avg_lm_acc = accelerator.gather(lm_implicit_acc).mean().item()
                                test_lm_acc_accumulated += avg_lm_acc / len(test_dataloader)
                            if not args.only_train_lm:
                                avg_diff_w_loss = accelerator.gather(diff_w_loss.repeat(args.eval_batch_size)).mean().item()
                                test_diff_w_loss_accumulated += avg_diff_w_loss / len(test_dataloader)
                                avg_diff_l_loss = accelerator.gather(diff_l_loss.repeat(args.eval_batch_size)).mean().item()
                                test_diff_l_loss_accumulated += avg_diff_l_loss / len(test_dataloader)
                                avg_acc = accelerator.gather(implicit_acc).mean().item()
                                test_acc_accumulated += avg_acc / len(test_dataloader)

                        else:
                            test_loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
                            test_loss /= len(test_dataloader)
                # Log the test loss
                if args.train_method == 'dpo':
                    accelerator.log({"test_inside_loss_accumulated": test_inside_loss_accumulated}, step=local_step)
                    accelerator.log({"test_loss": test_loss}, step=local_step)
                    if not args.only_train_unet:
                        accelerator.log({"test_lm_w_loss_accumulated": test_lm_w_loss_accumulated}, step=local_step)
                        accelerator.log({"test_lm_l_loss_accumulated": test_lm_l_loss_accumulated}, step=local_step)
                        accelerator.log({"test_lm_acc_accumulated": test_lm_acc_accumulated}, step=local_step)
                    if not args.only_train_lm:
                        accelerator.log({"test_diff_w_loss_accumulated": test_diff_w_loss_accumulated}, step=local_step)
                        accelerator.log({"test_diff_l_loss_accumulated": test_diff_l_loss_accumulated}, step=local_step)
                        accelerator.log({"test_acc_accumulated": test_acc_accumulated}, step=local_step)
                   
                # Save the model
                if global_step % args.checkpointing_steps == 0:
                    save_model_path = os.path.join(args.output_dir, f"model-{global_step}")
                    save_models(save_model_path, fsdp_plugin)
                    logger.info(f"Saved models to {save_model_path}")
                # Reset the training loss
                train_loss = 0.0
                if not args.only_train_lm:
                    implicit_acc_accumulated = 0.0
                    diff_w_loss_accumulated = 0.0
                    diff_l_loss_accumulated = 0.0
                    model_loss_w_accumulated = 0.0
                    model_loss_l_accumulated = 0.0
                    img_w_0_accumulated = 0.0
                    img_w_1_accumulated = 0.0
                    img_l_0_accumulated = 0.0
                    img_l_1_accumulated = 0.0
                if not args.only_train_unet:
                    lm_implicit_acc_accumulated = 0.0
                    lm_w_loss_accumulated = 0.0
                    lm_l_loss_accumulated = 0.0
                inside_loss_accumulated = 0.0
            if not args.only_train_lm and not args.only_train_unet:
                logs = {"step_loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0], "lm_lr": lm_lr_scheduler.get_last_lr()[0]}
            if not args.only_train_lm:
                logs = {"step_loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
            if not args.only_train_unet:
                logs = {"step_loss": loss.detach().item(), "lm_lr": lm_lr_scheduler.get_last_lr()[0]}
            progress_bar.set_postfix(**logs)
            if global_step >= args.max_train_steps:
                accelerator.wait_for_everyone()
                save_model_path = os.path.join(args.output_dir, f"model-{global_step}")
                save_models(save_model_path, fsdp_plugin)
                logger.info(f"Saved models to {save_model_path}")
                break


    accelerator.wait_for_everyone()
    accelerator.end_training()


if __name__ == "__main__":
    main()
