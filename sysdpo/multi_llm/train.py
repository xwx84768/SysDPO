import argparse
import io
import logging
import math
import os
import random
import sys
import signal
import atexit
from tqdm import tqdm
import torch.distributed as dist

import accelerate
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
import datasets
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
import transformers
from transformers import AutoTokenizer, PretrainedConfig, AutoModelForCausalLM
from accelerate import Accelerator, DistributedType
from accelerate.logging import get_logger
from accelerate.state import AcceleratorState
from accelerate.utils import ProjectConfiguration, set_seed, DeepSpeedPlugin
import wandb

from utils import (
    generate_together,
    generate_with_references,
    process_fn
)

logger = get_logger(__name__, log_level="INFO")



def parse_args():
    parser = argparse.ArgumentParser()
    
    # Framework arguments
    parser.add_argument(
        "--output_model_path",
        type=str,
        default=None,
        required=True,
        help="Path to pretrained model for the final output.",
    )
    parser.add_argument(
        "--share_output_model",
        action="store_true",
        help="Share output model with reference models.",
    )
    parser.add_argument(
        "--mid_model_path_list",
        type=str,
        default=None,
        required=True,
        help="Path to reference models on intermediate layers.",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=2,
        help="Number of layers before the final output.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Temperature for sampling.",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=150,
        help="Top-k for sampling.",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.95,
        help="Top-p for sampling.",
    )
    parser.add_argument(
        "--num_beams",
        type=int,
        default=2,
        help="Number of beams to use for beam search.",
    )
    parser.add_argument(
        "--diversity_penalty",
        type=float,
        default=10.0,
        help="Diversity penalty for diverse beam search.",
    )
    parser.add_argument(
        "--num_beam_groups",
        type=int,
        default=2,
        help="Number of beam groups for diverse beam search.",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=200,
        help="Maximum number of tokens to generate.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    parser.add_argument(
        "--num_sample",
        type=int,
        default=2,
        help="Number of samples to generate.",
    )
    parser.add_argument(
        "--deepspeed",
        type=str,
        default=None,
        help="Path to DeepSpeed config JSON file. If provided, enables DeepSpeed.",
    )
    parser.add_argument(
        "--cpu_offload",
        action="store_true",
        help="Use CPU offload.",
    )
    # Training arguments
    parser.add_argument(
        "--mid_learning_rate",
        type=float,
        default=5e-7,
        help="Learning rate for mid models.",
    )
    parser.add_argument(
        "--output_learning_rate", 
        type=float,
        default=5e-7,
        help="Learning rate for output model.",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.5,
        help="Beta for the loss.",
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="get_cosine_schedule_with_warmup",
        help="Learning rate scheduler.",
    )
    parser.add_argument(
        "--mid_warmup_steps",
        type=int,
        default=10,
        help="Learning rate warmup steps for mid models.",
    )
    parser.add_argument(
        "--output_warmup_steps",
        type=int,
        default=10,
        help="Learning rate warmup steps for output model.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size.",
    )
    parser.add_argument(
        "--max_data_samples",
        type=int,
        default=None,
        help="Maximum number of data samples.",
    )
    parser.add_argument(
        "--lora",
        action="store_true",
        help="Use LoRA.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=64,
        help="Gradient accumulation steps.",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Use gradient checkpointing.",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=1e-7,
        help="Epsilon value for clamping probabilities.",
    )
    parser.add_argument(
        "--grad_norm",
        action="store_true",
        help="Whether to apply gradient norm clipping with max_norm=1.0.",
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default="bf16",
        choices=["bf16", "fp16", "no"],
        help="Mixed precision.",
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=1,
        help="Number of epochs.",
    )
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=150,
        help="Maximum number of steps.",
    )
    parser.add_argument(
        "--checkpoint_steps",
        type=int,
        default=10,
        help="Number of steps to checkpoint.",
    )
    # Data arguments
    parser.add_argument(
        "--dataset_name",
        type=str,
        default='Intel/orca_dpo_pairs',
        help=(
            "The name of the Dataset (from the HuggingFace hub) to train on (could be your own, possibly private,"
            " dataset). It can also be a path pointing to a local copy of a dataset in your filesystem,"
            " or to a folder containing files that 🤗 Datasets can understand."
        ),
    )
    parser.add_argument(
        "--test_split",
        type=float,
        default=0.01,
        help="Dataset split.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        required=True,
        help="Output directory.",
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default='tensorboard',
        help="Report to.",
    )
    parser.add_argument(
        "--tracker_project_name",
        type=str,
        default="sysdpo",
        help="Tracker project name.",
    )
    parser.add_argument(
        "--local_rank",
        type=int,
        help="Local rank.",
    )
    parser.add_argument(
        "--output_model_only",
        action="store_true",
        help="output_model_only mode for output model.",
    )
    parser.add_argument(
        "--mid_only",
        action="store_true",
        help="output_model_only mode for mid models.",
    )
    parser.add_argument(
        "--remove_x",
        action="store_true",
    )

    args = parser.parse_args()

    if args.mid_model_path_list != '':
        args.mid_model_path_list = args.mid_model_path_list.split(",")
    else:
        args.mid_model_path_list = []

    if args.share_output_model:
        assert args.output_model_path in args.mid_model_path_list, "Output model should be in reference models."
        index = args.mid_model_path_list.index(args.output_model_path)
        args.mid_model_path_list.insert(0, args.mid_model_path_list.pop(index))

    if args.num_beams != args.num_sample:
        args.num_beams = args.num_sample
    if args.num_beam_groups != args.num_sample:
        args.num_beam_groups = args.num_sample

    return args

def main():
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    args = parse_args()
    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=os.path.join(args.output_dir, "logs"))

    if args.deepspeed:
        import deepspeed
        ds_config_file = dict(
            zero3=args.deepspeed,
        )
        zero3_plugin = DeepSpeedPlugin(hf_ds_config=ds_config_file["zero3"])
        deepspeed_plugins = {"zero3": zero3_plugin}
        mid_accelerators = []
        mid_accelerators.append(Accelerator(
            deepspeed_plugin=deepspeed_plugins,
            mixed_precision=args.mixed_precision,
            log_with=args.report_to,
            project_config=accelerator_project_config,
        ))
        for i in range(len(args.mid_model_path_list) - 1):
            mid_accelerators.append(Accelerator(
                mixed_precision=args.mixed_precision,
                log_with=args.report_to,
                project_config=accelerator_project_config,
            ))
        if not args.share_output_model:
            output_accelerator = Accelerator(
                mixed_precision=args.mixed_precision,
                log_with=args.report_to,
                project_config=accelerator_project_config,
            )
            accelerator = output_accelerator

        else:
            output_accelerator = mid_accelerators[0]
            accelerator = output_accelerator
    else:

        accelerator = Accelerator(
            mixed_precision=args.mixed_precision,
            log_with=args.report_to,
            project_config=accelerator_project_config,
        )
    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)
            assert len(os.listdir(args.output_dir)) < 2, f"Output directory {args.output_dir} is not empty."

    args.mid_learning_rate = (
        args.mid_learning_rate * args.gradient_accumulation_steps * args.batch_size * accelerator.num_processes
        )
    args.output_learning_rate = (
        args.output_learning_rate * args.gradient_accumulation_steps * args.batch_size * accelerator.num_processes
        )


    # Make one log on every process with the configuration for output_model_onlyging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_warning()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()

    if args.seed is not None:
        set_seed(args.seed + accelerator.process_index) # added in + term, untested

    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)


    # Load models
    mid_model_list = []
    ref_mid_model_list = []
    mid_tokenizer_list = []
    if args.lora:
        from peft import get_peft_model, LoraConfig, TaskType, PeftModel
        peft_config = LoraConfig(
            r=16,
            lora_alpha=16,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=['k_proj', 'gate_proj', 'v_proj', 'up_proj', 'q_proj', 'o_proj', 'down_proj']
        )
    for model_path in args.mid_model_path_list:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            token=os.environ['HF_TOKEN'],
            # use_flash_attention_2=True
        )
        if args.gradient_checkpointing:
            model.gradient_checkpointing_enable()
        ref_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            token=os.environ['HF_TOKEN'],)
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            padding_side="left",)
        if tokenizer.pad_token is None:
            tokenizer.add_special_tokens({'pad_token': '[PAD]'})
            model.resize_token_embeddings(len(tokenizer))
            model.config.pad_token_id = tokenizer.pad_token_id
            ref_model.resize_token_embeddings(len(tokenizer))
            ref_model.config.pad_token_id = tokenizer.pad_token_id
        if args.lora and not args.output_model_only:
            model = get_peft_model(model, peft_config)
            model.print_trainable_parameters()
            for name, param in model.named_parameters():
                if "lora" not in name:
                    param.requires_grad = False
        mid_model_list.append(model)
        mid_tokenizer_list.append(tokenizer)
        ref_mid_model_list.append(ref_model)

    if not args.share_output_model:
        output_tokenizer = AutoTokenizer.from_pretrained(
            args.output_model_path,
            padding_side="left",)
        output_model = AutoModelForCausalLM.from_pretrained(
            args.output_model_path,
            trust_remote_code=True,
            token=os.environ['HF_TOKEN'],
            # use_flash_attention_2=True
        )
        if args.gradient_checkpointing:
            output_model.gradient_checkpointing_enable()
        ref_output_model = AutoModelForCausalLM.from_pretrained(
            args.output_model_path,
            trust_remote_code=True,
            token=os.environ['HF_TOKEN'],)
        if output_tokenizer.pad_token is None:
            output_tokenizer.add_special_tokens({'pad_token': '[PAD]'})
            output_model.resize_token_embeddings(len(output_tokenizer))
            output_model.config.pad_token_id = output_tokenizer.pad_token_id
            ref_output_model.resize_token_embeddings(len(output_tokenizer))
            ref_output_model.config.pad_token_id = output_tokenizer.pad_token_id
        if args.lora and not args.mid_only:
            output_model = get_peft_model(output_model, peft_config)
            output_model.print_trainable_parameters()
            for name, param in output_model.named_parameters():
                if "lora" not in name:
                    param.requires_grad = False
    else:
        output_model = mid_model_list[0]
        output_tokenizer = mid_tokenizer_list[0]
        ref_output_model = ref_mid_model_list[0]

    for ref_model in ref_mid_model_list:
        ref_model.requires_grad_(False)
        ref_model.eval()
    if not args.share_output_model:
        ref_output_model.requires_grad_(False)
        ref_output_model.eval()

    if args.mid_only:
        output_model.requires_grad_(False)
    if args.output_model_only:
        for model in mid_model_list:
            model.requires_grad_(False)
    try:
        rank = torch.distributed.get_rank()
    except Exception as e:
        rank = 0
        logger.warning(f"Error getting rank: {e}")
    # Load optimizer and scheduler
    mid_optimizer_list = []
    mid_scheduler_list = []
    if not args.output_model_only:
        for idx, model in enumerate(mid_model_list):
            optimizer = torch.optim.RMSprop(
                [p for p in model.parameters() if p.requires_grad], 
                lr=args.mid_learning_rate,
            )
            scheduler = transformers.get_constant_schedule_with_warmup(
                optimizer,
                num_warmup_steps=args.mid_warmup_steps * accelerator.num_processes,
            )
            
            # Prepare the model, optimizer, and scheduler
            if args.deepspeed:
                mid_accelerators[idx].state.select_deepspeed_plugin("zero3")
                mid_model_list[idx], optimizer, scheduler = mid_accelerators[idx].prepare(mid_model_list[idx], optimizer, scheduler)
            else:
                mid_model_list[idx], optimizer, scheduler = accelerator.prepare(mid_model_list[idx], optimizer, scheduler)

            mid_optimizer_list.append(optimizer)
            mid_scheduler_list.append(scheduler)
    if not args.mid_only:
        if not args.share_output_model:
            output_optimizer = torch.optim.RMSprop(
                [p for p in output_model.parameters() if p.requires_grad],
                lr=args.output_learning_rate,
            )
            output_scheduler = transformers.get_constant_schedule_with_warmup(
                output_optimizer,
                num_warmup_steps=args.output_warmup_steps * accelerator.num_processes,
            )
            if args.deepspeed:
                output_accelerator.state.select_deepspeed_plugin("zero3")
                output_model, output_optimizer, output_scheduler = output_accelerator.prepare(output_model, output_optimizer, output_scheduler)
            else:
                output_model, output_optimizer, output_scheduler = accelerator.prepare(output_model, output_optimizer, output_scheduler)
        else:
            output_optimizer = mid_optimizer_list[0]
            output_scheduler = mid_scheduler_list[0]
        

    # Load dataset
    dataset = datasets.load_dataset(args.dataset_name)['train']

    if args.max_data_samples is not None:
        dataset = dataset.shuffle(seed=args.seed).select(range(min(args.max_data_samples, len(dataset))))

    
    def preprocess_fn(example):
        # For Intel/orca_dpo_pairs and similar datasets
        instruction = example.get("system", "")
        input_text = example.get("question", "")
        
        # Merge 'instruction' and 'input' with "\n\n"
        if not input_text == "":
            example['instruction'] = instruction + "\n\n" + input_text

        example["output_w"] = example.get("chosen", "")
        example["output_l"] = example.get("rejected", "")

        return example
    
    with accelerator.main_process_first():
        dataset = dataset.map(
            preprocess_fn,
            batched=False,
            num_proc=4,
        )

        train_dataset, test_dataset = dataset.train_test_split(test_size=args.test_split, seed=args.seed).values()

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
    )
    test_dataloader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
    )
    args.total_batch_size = args.batch_size * accelerator.num_processes * args.gradient_accumulation_steps

    train_dataloader, test_dataloader = accelerator.prepare(train_dataloader, test_dataloader)
    num_updates_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_epochs * num_updates_steps_per_epoch

    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
        args.mixed_precision = accelerator.mixed_precision
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
        args.mixed_precision = accelerator.mixed_precision

    for idx, ref_model in enumerate(ref_mid_model_list):
        if args.deepspeed:
            ref_mid_model_list[idx], *_ = deepspeed.initialize(model=ref_mid_model_list[idx], config=ds_config_file["zero3"])
        else:
            if args.cpu_offload:
                ref_mid_model_list[idx] = ref_mid_model_list[idx].to(dtype=weight_dtype) #, device=accelerator.device)
                ref_mid_model_list[idx] = accelerate.cpu_offload(ref_mid_model_list[idx], execution_device=accelerator.device)
            else:
                ref_mid_model_list[idx] = ref_mid_model_list[idx].to(dtype=weight_dtype, device=accelerator.device)
        ref_mid_model_list[idx].eval()    

    if args.mid_only:
        output_model = output_model.to(dtype=weight_dtype, device=accelerator.device)  
    if args.output_model_only: 
        for model in mid_model_list:
            model = model.to(dtype=weight_dtype, device=accelerator.device)
      
    
    if not args.share_output_model:
        if args.deepspeed:
            ref_output_model, *_  = deepspeed.initialize(model=ref_output_model, config=ds_config_file["zero3"])
        else:
            if args.cpu_offload:
                ref_output_model = ref_output_model.to(dtype=weight_dtype) #, device=accelerator.device)
                ref_output_model = accelerate.cpu_offload(ref_output_model, execution_device=accelerator.device)
            else:
                ref_output_model = ref_output_model.to(dtype=weight_dtype, device=accelerator.device)
        ref_output_model.eval()

    fsdp_plugin = getattr(accelerator.state, 'fsdp_plugin', None)

    if accelerator.is_main_process:
        tracker_config = dict(vars(args))
        accelerator.init_trackers(args.tracker_project_name, tracker_config)

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {args.num_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {args.total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    
    with open(os.path.join(args.output_dir, "training_args.txt"), "w") as f:
        f.write(f"  Num examples = {len(train_dataset)}")
        f.write(f"  Num Epochs = {args.num_epochs}")
        f.write(f"  Num steps per epoch = {num_updates_steps_per_epoch}")
        f.write(f"  Instantaneous batch size per device = {args.batch_size}")
        f.write(f"  Total train batch size (w. parallel, distributed & accumulation) = {args.total_batch_size}")
        f.write(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
        f.write(f"  Total optimization steps = {args.max_train_steps}")
        f.write(f"  Train dataset length = {len(train_dataset)}")
        f.write(f"  Test dataset length = {len(test_dataset)}")

    import json as _json
    with open(os.path.join(args.output_dir, "split_config.json"), "w") as f:
        _json.dump({
            "dataset_name": args.dataset_name,
            "test_split": args.test_split,
            "seed": args.seed,
        }, f, indent=4)
    
    progress_bar = tqdm(range(args.max_train_steps), disable=not accelerator.is_local_main_process)
    progress_bar.set_description("Steps")

    progress_bar_ac = tqdm(range(0, args.gradient_accumulation_steps), disable=not accelerator.is_local_main_process)
    progress_bar_ac.set_description("Accumulation")

    # Initialize the log files
    log_dir = args.output_dir
    
    # Get current rank for log file naming
    try:
        rank = torch.distributed.get_rank()
    except Exception as e:
        rank = 0
        logger.warning(f"Error getting rank: {e}")


    def get_probs(logits, seq, attn, eps):
        seq = seq.to(torch.int64)
        logits = torch.nan_to_num(logits)
        logits = logits[:, :-1, :].contiguous()
        probs = F.softmax(logits, dim=-1)
        probs = torch.nan_to_num(probs)
        probs = probs.gather(-1, seq[:,1:,None]).squeeze(-1)
        mask = attn[:,1:]
        probs = probs * mask
        probs = torch.nan_to_num(probs)
        log_probs = torch.log(probs.clamp(min=eps))
        log_probs = torch.nan_to_num(log_probs)
        log_probs = (log_probs * mask).sum(dim=-1) / mask.sum(dim=-1)
        log_probs = torch.nan_to_num(log_probs)
        probs = torch.exp(log_probs)
        probs = torch.nan_to_num(probs)
        return probs, log_probs


    global_step = 0
    for epoch in range(args.num_epochs):
        if args.share_output_model:
            accumulate_models = mid_model_list
            accumulate_optimizers = mid_optimizer_list
            accumulate_schedulers = mid_scheduler_list
        else:
            if args.mid_only:
                accumulate_models = mid_model_list
                accumulate_optimizers = mid_optimizer_list
                accumulate_schedulers = mid_scheduler_list
            elif args.output_model_only:
                accumulate_models = [output_model]
                accumulate_optimizers = [output_optimizer]
                accumulate_schedulers = [output_scheduler]
            else:
                accumulate_models = mid_model_list + [output_model]
                accumulate_optimizers = mid_optimizer_list + [output_optimizer]
                accumulate_schedulers = mid_scheduler_list + [output_scheduler]
        for model in accumulate_models:
            model.train()
        if args.deepspeed:
            unwrap_mid_models = [mid_accelerators[index].unwrap_model(model, keep_fp32_wrapper=True) for index, model in enumerate(mid_model_list)]
            unwrap_output_model = output_accelerator.unwrap_model(output_model, keep_fp32_wrapper=True)
            
            ref_unwrap_mid_models = [mid_accelerators[index].unwrap_model(model, keep_fp32_wrapper=True) for index, model in enumerate(ref_mid_model_list)]
            ref_unwrap_output_model = output_accelerator.unwrap_model(ref_output_model, keep_fp32_wrapper=True)
        else:
            unwrap_mid_models = [accelerator.unwrap_model(model, keep_fp32_wrapper=True) for model in mid_model_list]
            unwrap_output_model = accelerator.unwrap_model(output_model, keep_fp32_wrapper=True)
            ref_unwrap_mid_models = [accelerator.unwrap_model(model, keep_fp32_wrapper=True) for model in ref_mid_model_list]
            ref_unwrap_output_model = accelerator.unwrap_model(ref_output_model, keep_fp32_wrapper=True)

        train_loss_ac = 0.0
        main_loss_ac = 0.0
        final_reward_w_ac = 0.0
        final_reward_l_ac = 0.0
        accumulated_steps = 0
        for step, data in enumerate(train_dataloader):
            # Log output_w and output_l for this batch
            # Skip batch if any input or output text is too long (measured in tokens)
            max_token_length = 1000  # Adjust this threshold as needed
            skip_batch = False
            for b_idx in range(len(data["output_w"])):
                # Calculate token lengths using the output tokenizer
                instruction_tokens = output_tokenizer(data.get("instruction", [""])[b_idx], return_tensors="pt", truncation=False).input_ids
                output_w_tokens = output_tokenizer(data["output_w"][b_idx], return_tensors="pt", truncation=False).input_ids
                output_l_tokens = output_tokenizer(data["output_l"][b_idx], return_tensors="pt", truncation=False).input_ids
                
                instruction_token_length = instruction_tokens.shape[1]
                output_w_token_length = output_w_tokens.shape[1]
                output_l_token_length = output_l_tokens.shape[1]
                
                if instruction_token_length + output_w_token_length > max_token_length or instruction_token_length + output_l_token_length > max_token_length:
                    logger.info(f"Skipping batch {step}, example {b_idx}: instruction tokens={instruction_token_length}, output_w tokens={output_w_token_length} (limit: {max_token_length})")
                    skip_batch = True
                    break
            
            if skip_batch:
                continue
            
            ref_samples = []
            if not args.deepspeed:
                ref_unwrap_output_model.to(accelerator.device)
                for unwrap_model in ref_unwrap_mid_models:
                    unwrap_model.to(accelerator.device)
            with torch.no_grad():
                set_seed(args.seed)
                if fsdp_plugin:
                    rank = torch.distributed.get_rank()
                    test_in = [f'hello number {rank}',f'hello number {rank}']
                    
                    for tokenizer, model in zip(mid_tokenizer_list, unwrap_mid_models):
                        input_ids = tokenizer(test_in, return_tensors="pt").to(accelerator.device)
                        model(**input_ids)
                    if not args.share_output_model:
                        input_ids = output_tokenizer(test_in, return_tensors="pt").to(accelerator.device)
                        output_model(**input_ids)
                    
                # Use beam search to generate multiple samples at once
                ref_items = process_fn(
                    data,
                    model=ref_unwrap_output_model,
                    tokenizer=output_tokenizer,
                    reference_models=ref_unwrap_mid_models,
                    reference_tokenizers=mid_tokenizer_list,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    max_tokens=args.max_tokens,
                    rounds=args.rounds,
                    output_logits=False,
                    num_beams=2,
                    num_return_sequences=2,  # Generate multiple samples from first round
                    diversity_penalty=args.diversity_penalty,
                    num_beam_groups=2,
                    remove_x=args.remove_x,
                )
                # ref_items is now a list if num_return_sequences > 1
                if isinstance(ref_items, list):
                    ref_samples = ref_items
                else:
                    ref_samples = [ref_items]

            output_tokenizer.padding_side = "right"
            tokenization_w = output_tokenizer(data["output_w"], return_tensors="pt", padding=True, return_attention_mask=True)
            tokenization_w["input_ids"] = tokenization_w["input_ids"].to(output_accelerator.device if args.deepspeed else accelerator.device)
            tokenization_w["attention_mask"] = tokenization_w["attention_mask"].to(output_accelerator.device if args.deepspeed else accelerator.device)
          
            tokenization_l = output_tokenizer(data["output_l"], return_tensors="pt", padding=True, return_attention_mask=True)
            tokenization_l["input_ids"] = tokenization_l["input_ids"].to(output_accelerator.device if args.deepspeed else accelerator.device)
            tokenization_l["attention_mask"] = tokenization_l["attention_mask"].to(output_accelerator.device if args.deepspeed else accelerator.device)
            output_tokenizer.padding_side = "left"
            with torch.no_grad():
                for idx in range(len(ref_samples)):
                    ref_prompt = ref_samples[idx]["final_input_ids"].to(output_accelerator.device if args.deepspeed else accelerator.device)
                    ref_seq_w = torch.cat([ref_prompt, tokenization_w["input_ids"].clone().detach()], dim=1)
                    ref_final_logits = ref_output_model(ref_seq_w.to(torch.int64), attention_mask=(ref_seq_w!=output_tokenizer.pad_token_id))["logits"]
                    ref_mask_w = torch.cat([torch.zeros_like(ref_prompt), tokenization_w["attention_mask"].clone().detach()], dim=1)
                    ref_samples[idx]["final_probs_w"], ref_samples[idx]["log_final_probs_w"] = get_probs(ref_final_logits, ref_seq_w, ref_mask_w, args.eps)
                    
                    ref_seq_l = torch.cat([ref_prompt, tokenization_l["input_ids"].clone().detach()], dim=1)
                    ref_final_logits = ref_output_model(ref_seq_l.to(torch.int64), attention_mask=(ref_seq_l!=output_tokenizer.pad_token_id))["logits"]
                    
                    ref_mask_l = torch.cat([torch.zeros_like(ref_prompt), tokenization_l["attention_mask"].clone().detach()], dim=1)
                    ref_samples[idx]["final_probs_l"], ref_samples[idx]["log_final_probs_l"] = get_probs(ref_final_logits, ref_seq_l, ref_mask_l, args.eps)
                    
                    ref_samples[idx]["mid_probs"] = []
                    ref_samples[idx]["log_mid_probs"] = []
                    for round in range(args.rounds):
                        ref_mid_probs_round = []
                        ref_log_probs_round = []
                        for j, ref_model in enumerate(ref_mid_model_list):
                            if args.deepspeed:
                                ref_inputs = ref_samples[idx]["layered_input_ids"][round][j].to(mid_accelerators[j].device)
                                ref_outputs = ref_samples[idx]["layered_output_ids"][round][j].to(mid_accelerators[j].device)
                            else:
                                ref_inputs = ref_samples[idx]["layered_input_ids"][round][j].to(accelerator.device)
                                ref_outputs = ref_samples[idx]["layered_output_ids"][round][j].to(accelerator.device)
                            ref_seq = torch.cat([ref_inputs, ref_outputs], dim=1)
                            ref_attn = torch.cat([torch.zeros_like(ref_inputs), ref_outputs!=mid_tokenizer_list[j].pad_token_id], dim=1)
                            ref_logits = ref_model(ref_seq, attention_mask=(ref_seq!=mid_tokenizer_list[j].pad_token_id))["logits"]
                            ref_mid_probs, ref_mid_log_probs = get_probs(ref_logits, ref_seq, ref_attn, args.eps)
                            ref_mid_probs_round.append(ref_mid_probs)
                            ref_log_probs_round.append(ref_mid_log_probs)
                        
                        ref_samples[idx]["mid_probs"].append(ref_mid_probs_round)
                        ref_samples[idx]["log_mid_probs"].append(ref_log_probs_round)
                
                if not args.deepspeed:
                    ref_unwrap_output_model.to('cpu')
                    for unwrap_model in ref_unwrap_mid_models:
                        unwrap_model.to('cpu')
            samples = []
            with torch.no_grad():
                set_seed(args.seed)
                with torch.amp.autocast(device_type=accelerator.device.type, dtype=weight_dtype):
                    # Use beam search to generate multiple samples at once
                    items = process_fn(
                        data,
                        model=unwrap_output_model,
                        tokenizer=output_tokenizer,
                        reference_models=unwrap_mid_models,
                        reference_tokenizers=mid_tokenizer_list,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        top_k=args.top_k,
                        max_tokens=args.max_tokens,
                        rounds=args.rounds,
                        output_logits=False,
                        num_beams=args.num_beams,
                        num_return_sequences=args.num_sample,  # Generate multiple samples from first round
                        diversity_penalty=args.diversity_penalty,
                        num_beam_groups=args.num_beam_groups,
                        remove_x=args.remove_x,
                    )
                    
                    # items is now a list if num_return_sequences > 1
                    if isinstance(items, list):
                        samples = items
                    else:
                        samples = [items]
                    
                   
            for idx in range(len(samples)):
                if args.mid_only:
                    with torch.no_grad():
                        prompt = samples[idx]["final_input_ids"].to(output_accelerator.device if args.deepspeed else accelerator.device)
                        seq_w = torch.cat([prompt, tokenization_w["input_ids"]], dim=1)
                        final_logits = output_model(seq_w.to(torch.int64), attention_mask=(seq_w!=output_tokenizer.pad_token_id))["logits"]
                        smask_w = torch.cat([torch.zeros_like(prompt), tokenization_w["attention_mask"]], dim=1)
                        
                        samples[idx]["final_probs_w"], samples[idx]["log_final_probs_w"] = get_probs(final_logits, seq_w, mask_w, args.eps)
                        seq_l = torch.cat([prompt, tokenization_l["input_ids"]], dim=1)
                        final_logits = output_model(seq_l.to(torch.int64), attention_mask=(seq_l!=output_tokenizer.pad_token_id))["logits"]
                        mask_l = torch.cat([torch.zeros_like(prompt), tokenization_l["attention_mask"]], dim=1)
                        samples[idx]["final_probs_l"], samples[idx]["log_final_probs_l"] = get_probs(final_logits, seq_l, mask_l, args.eps)

                else:
                    prompt = samples[idx]["final_input_ids"].to(output_accelerator.device if args.deepspeed else accelerator.device)
                    seq_w = torch.cat([prompt, tokenization_w["input_ids"]], dim=1)
                    final_logits = output_model(seq_w.to(torch.int64), attention_mask=(seq_w!=output_tokenizer.pad_token_id))["logits"]
                    mask_w = torch.cat([torch.zeros_like(prompt), tokenization_w["attention_mask"]], dim=1)
                    
                    samples[idx]["final_probs_w"], samples[idx]["log_final_probs_w"] = get_probs(final_logits, seq_w, mask_w, args.eps)

                    seq_l = torch.cat([prompt, tokenization_l["input_ids"]], dim=1)
                    final_logits = output_model(seq_l.to(torch.int64), attention_mask=(seq_l!=output_tokenizer.pad_token_id))["logits"]
                    mask_l = torch.cat([torch.zeros_like(prompt), tokenization_l["attention_mask"]], dim=1)
                    samples[idx]["final_probs_l"], samples[idx]["log_final_probs_l"] = get_probs(final_logits, seq_l, mask_l, args.eps)

                samples[idx]["mid_probs"] = []
                samples[idx]["log_mid_probs"] = []
                if args.output_model_only:
                    with torch.no_grad():
                        for round in range(args.rounds):
                            mid_probs_round = []
                            log_probs_round = []
                            for j, model in enumerate(mid_model_list):
                                if args.deepspeed:
                                    inputs = samples[idx]["layered_input_ids"][round][j].to(mid_accelerators[j].device)
                                    outputs = samples[idx]["layered_output_ids"][round][j].to(mid_accelerators[j].device)
                                else:
                                    inputs = samples[idx]["layered_input_ids"][round][j].to(accelerator.device)
                                    outputs = samples[idx]["layered_output_ids"][round][j].to(accelerator.device)
                                seq = torch.cat([inputs, outputs], dim=1)
                                attn = torch.cat([torch.zeros_like(inputs), outputs!=mid_tokenizer_list[j].pad_token_id], dim=1)
                                logits = model(seq, attention_mask=(seq!=mid_tokenizer_list[j].pad_token_id))["logits"]
                                mid_probs, mid_log_probs = get_probs(logits, seq, attn, args.eps)
                                mid_probs_round.append(mid_probs)
                                log_probs_round.append(mid_log_probs)
                                
                        # Log intermediate model probabilities
                        samples[idx]["mid_probs"].append(mid_probs_round)
                        samples[idx]["log_mid_probs"].append(log_probs_round)
                else:
                    for round in range(args.rounds):
                        mid_probs_round = []
                        log_probs_round = []
                        for j, model in enumerate(mid_model_list):
                            if args.deepspeed:
                                inputs = samples[idx]["layered_input_ids"][round][j].to(mid_accelerators[j].device)
                                outputs = samples[idx]["layered_output_ids"][round][j].to(mid_accelerators[j].device)
                            else:
                                inputs = samples[idx]["layered_input_ids"][round][j].to(accelerator.device)
                                outputs = samples[idx]["layered_output_ids"][round][j].to(accelerator.device)
                            seq = torch.cat([inputs, outputs], dim=1)
                            attn = torch.cat([torch.zeros_like(inputs), outputs!=mid_tokenizer_list[j].pad_token_id], dim=1)
                            logits = model(seq, attention_mask=(seq!=mid_tokenizer_list[j].pad_token_id))["logits"]
                            mid_probs, mid_log_probs = get_probs(logits, seq, attn, args.eps)
                            mid_probs_round.append(mid_probs)
                            log_probs_round.append(mid_log_probs)
                            
                        samples[idx]["mid_probs"].append(mid_probs_round)
                        samples[idx]["log_mid_probs"].append(log_probs_round)
                    
\
            pzw = sum(
                samples[idx]['final_probs_w'] *
                torch.exp(
                    sum(
                        samples[idx]['log_mid_probs'][r][m]
                        for r in range(args.rounds)
                        for m in range(len(mid_model_list))
                    )
                )
                for idx in range(len(samples))
            )
            pzl = sum(
                samples[idx]['final_probs_l'] *
                torch.exp(
                    sum(
                        samples[idx]['log_mid_probs'][r][m]
                        for r in range(args.rounds)
                        for m in range(len(mid_model_list))
                    )
                )
                for idx in range(len(samples))
            )
            ref_pzw = sum(
                ref_samples[idx]['final_probs_w'] *
                torch.exp(
                    sum(
                        ref_samples[idx]['log_mid_probs'][r][m]
                        for r in range(args.rounds)
                        for m in range(len(ref_mid_model_list))
                    )
                )
                for idx in range(len(ref_samples))
            )
            ref_pzl = sum(
                ref_samples[idx]['final_probs_l'] *
                torch.exp(
                    sum(
                        ref_samples[idx]['log_mid_probs'][r][m]
                        for r in range(args.rounds)
                        for m in range(len(ref_mid_model_list))
                    )
                )
                for idx in range(len(ref_samples))
            )


            del ref_samples

            main_inside = torch.log(pzw.clamp(min=args.eps)) - torch.log(pzl.clamp(min=args.eps)) - torch.log(ref_pzw.clamp(min=args.eps)) + torch.log(ref_pzl.clamp(min=args.eps)) 
            final_reward_w = torch.log(pzw.clamp(min=args.eps)) - torch.log(ref_pzw.clamp(min=args.eps))
            final_reward_l = torch.log(pzl.clamp(min=args.eps)) - torch.log(ref_pzl.clamp(min=args.eps))
            main_loss = -1 * F.logsigmoid(args.beta * main_inside)
            pzw = torch.nan_to_num(pzw, nan=0.0, posinf=1e4, neginf=-1e4)
            pzl = torch.nan_to_num(pzl, nan=0.0, posinf=1e4, neginf=-1e4)
            ref_pzw = torch.nan_to_num(ref_pzw, nan=0.0, posinf=1e4, neginf=-1e4)
            ref_pzl = torch.nan_to_num(ref_pzl, nan=0.0, posinf=1e4, neginf=-1e4)
            main_inside = torch.log(pzw.clamp(min=args.eps)) - torch.log(pzl.clamp(min=args.eps)) - torch.log(ref_pzw.clamp(min=args.eps)) + torch.log(ref_pzl.clamp(min=args.eps)) 
            main_inside = torch.nan_to_num(main_inside, nan=0.0, posinf=1e4, neginf=-1e4)
            final_reward_w = torch.log(pzw.clamp(min=args.eps)) - torch.log(ref_pzw.clamp(min=args.eps))
            final_reward_w = torch.nan_to_num(final_reward_w, nan=0.0, posinf=1e4, neginf=-1e4)
            final_reward_l = torch.log(pzl.clamp(min=args.eps)) - torch.log(ref_pzl.clamp(min=args.eps))
            final_reward_l = torch.nan_to_num(final_reward_l, nan=0.0, posinf=1e4, neginf=-1e4)
            main_loss = -1 * F.logsigmoid(args.beta * main_inside)
            main_loss = torch.nan_to_num(main_loss, nan=0.0, posinf=1e4, neginf=-1e4)
            total_loss = main_loss.mean()

            total_loss /= args.gradient_accumulation_steps

            if args.deepspeed:
                if not args.output_model_only:
                    for index in range(len(mid_model_list)):
                        if args.grad_norm:
                            torch.nn.utils.clip_grad_norm_(mid_model_list[index].parameters(), max_norm=1.0)
                        mid_accelerators[index].backward(total_loss, retain_graph=True)
                if not args.mid_only:
                    if args.grad_norm:
                        torch.nn.utils.clip_grad_norm_(output_model.parameters(), max_norm=1.0)
                    output_accelerator.backward(total_loss)
            else:
                # Gradient clipping for all models
                if args.grad_norm:
                    for model in accumulate_models:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                accelerator.backward(total_loss)

            del samples

            accumulated_steps += 1
            avg_loss = accelerator.gather(total_loss.repeat(args.batch_size)).mean()
            train_loss_ac += avg_loss.item()
            avg_main_loss = accelerator.gather(main_loss.repeat(args.batch_size)).mean()
            main_loss_ac += avg_main_loss.item()
            avg_final_reward_w = accelerator.gather(final_reward_w.repeat(args.batch_size)).mean()
            final_reward_w_ac += avg_final_reward_w.item() / args.gradient_accumulation_steps
            avg_final_reward_l = accelerator.gather(final_reward_l.repeat(args.batch_size)).mean()
            final_reward_l_ac += avg_final_reward_l.item() / args.gradient_accumulation_steps

            if accelerator.is_main_process:
                accelerator.log({"sample_total_loss": total_loss.mean().detach().item() * args.gradient_accumulation_steps}, step=step + epoch * num_updates_steps_per_epoch)
                accelerator.log({"sample_main_loss": main_loss.mean().detach().item() * args.gradient_accumulation_steps}, step=step + epoch * num_updates_steps_per_epoch)
                accelerator.log({"sample_final_reward_w": final_reward_w.mean().detach().item()}, step=step + epoch * num_updates_steps_per_epoch)
                accelerator.log({"sample_final_reward_l": final_reward_l.mean().detach().item()}, step=step + epoch * num_updates_steps_per_epoch)
                progress_bar_ac.update(1)
        
            if accumulated_steps % args.gradient_accumulation_steps == 0:
                
                for optimizer in accumulate_optimizers:
                    optimizer.step()

                for scheduler in accumulate_schedulers:
                    scheduler.step()

                for optimizer in accumulate_optimizers:
                    optimizer.zero_grad(set_to_none=True)

                if accelerator.is_main_process:
                    progress_bar.update(1)
                    accelerator.log({"ac_train_loss": train_loss_ac}, step=step + epoch * num_updates_steps_per_epoch)
                    accelerator.log({"ac_main_loss": main_loss_ac}, step=step + epoch * num_updates_steps_per_epoch)
                    accelerator.log({"ac_final_reward_w": final_reward_w_ac}, step=step + epoch * num_updates_steps_per_epoch)
                    accelerator.log({"ac_final_reward_l": final_reward_l_ac}, step=step + epoch * num_updates_steps_per_epoch)
                train_loss_ac = 0.0
                main_loss_ac = 0.0
                final_reward_w_ac = 0.0
                final_reward_l_ac = 0.0

                global_step += 1
                if global_step % args.checkpoint_steps == 0:
                    save_model_path = os.path.join(args.output_dir, f"model_{global_step}")
                    accelerator.wait_for_everyone()
                    if args.deepspeed:
                        for index in range(len(mid_model_list)):
                            unwrap_model = mid_accelerators[index].unwrap_model(mid_model_list[index], keep_fp32_wrapper=True)
                            os.makedirs(os.path.join(save_model_path, f"mid_model_{index}_{unwrap_model.config.name_or_path}"), exist_ok=True)
                            unwrap_model.save_pretrained(
                                os.path.join(save_model_path, f"mid_model_{index}_{unwrap_model.config.name_or_path}"),
                                is_main_process=mid_accelerators[index].is_main_process,
                                save_function=mid_accelerators[index].save,
                                state_dict=mid_accelerators[index].get_state_dict(mid_model_list[index], unwrap=False)
                                )
                            mid_tokenizer_list[index].save_pretrained(
                                os.path.join(save_model_path, f"mid_model_{index}_{unwrap_model.config.name_or_path}"))
                        if not args.share_output_model:
                            unwrap_output_model = output_accelerator.unwrap_model(output_model, keep_fp32_wrapper=True)
                            os.makedirs(os.path.join(save_model_path, f"output_model_{unwrap_output_model.config.name_or_path}"), exist_ok=True)
                            unwrap_output_model.save_pretrained(
                                os.path.join(save_model_path, f"output_model_{unwrap_output_model.config.name_or_path}"),
                                is_main_process=output_accelerator.is_main_process,
                                save_function=output_accelerator.save,
                                state_dict=output_accelerator.get_state_dict(output_model)
                                )
                            output_tokenizer.save_pretrained(
                                os.path.join(save_model_path, f"output_model_{unwrap_output_model.config.name_or_path}"))
                    else:
                        for index, model in enumerate(mid_model_list):
                            unwrap_model = accelerator.unwrap_model(model, keep_fp32_wrapper=True)
                            try:
                                os.makedirs(os.path.join(save_model_path, f"mid_model_{index}_{model.module.config.name_or_path}"), exist_ok=True)
                                unwrap_model.save_pretrained(
                                    os.path.join(save_model_path, f"mid_model_{index}_{model.module.config.name_or_path}"))
                                mid_tokenizer_list[index].save_pretrained(
                                    os.path.join(save_model_path, f"mid_model_{index}_{model.module.config.name_or_path}"))
                            except:
                                os.makedirs(os.path.join(save_model_path, f"mid_model_{index}_{model.config.name_or_path}"), exist_ok=True)
                                unwrap_model.save_pretrained(
                                    os.path.join(save_model_path, f"mid_model_{index}_{model.config.name_or_path}"))
                                mid_tokenizer_list[index].save_pretrained(
                                    os.path.join(save_model_path, f"mid_model_{index}_{model.config.name_or_path}"))
                            
                        if not args.share_output_model:
                            unwrap_output_model = accelerator.unwrap_model(output_model, keep_fp32_wrapper=True)
                            try:
                                os.makedirs(os.path.join(save_model_path, f"output_model_{output_model.module.config.name_or_path}"), exist_ok=True)
                                unwrap_output_model.save_pretrained(
                                    os.path.join(save_model_path, f"output_model_{output_model.module.config.name_or_path}"))
                                output_tokenizer.save_pretrained(
                                    os.path.join(save_model_path, f"output_model_{output_model.module.config.name_or_path}"))
                            except:
                                os.makedirs(os.path.join(save_model_path, f"output_model_{output_model.config.name_or_path}"), exist_ok=True)
                                unwrap_output_model.save_pretrained(
                                    os.path.join(save_model_path, f"output_model_{output_model.config.name_or_path}"))
                                output_tokenizer.save_pretrained(
                                    os.path.join(save_model_path, f"output_model_{output_model.config.name_or_path}"))
                    logger.info(f"Saving model checkpoint to {save_model_path}")

                if global_step >= args.max_train_steps:
                    break

            if fsdp_plugin:
                rank = torch.distributed.get_rank()
                test_in = [f'hello number {rank}',f'hello number {rank}']
                
                for tokenizer, model in zip(mid_tokenizer_list, unwrap_mid_models):
                    input_ids = tokenizer(test_in, return_tensors="pt").to(accelerator.device)
                    model(**input_ids)
                if not args.share_output_model:
                    input_ids = output_tokenizer(test_in, return_tensors="pt").to(accelerator.device)
                    output_model(**input_ids)

if __name__ == "__main__":
    main()