import torch.multiprocessing as mp
import torch.distributed as dist
import torch
import json
import datasets
from fire import Fire
from functools import partial
from typing import List
from loguru import logger
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel, AutoConfig
import os
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
from peft import PeftModel
import datetime

from utils import (
    generate_together,
    generate_with_references,
    process_fn,
    DEBUG,
)

def setup(rank, world_size, master_port):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(master_port)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def cleanup():
    dist.destroy_process_group()

def is_lora_checkpoint(path):
    """Returns True if path is a local LoRA checkpoint directory."""
    return os.path.isdir(path) and os.path.exists(os.path.join(path, "adapter_config.json"))

def get_base_model_path(checkpoint_path):
    """Read the base HuggingFace model ID from adapter_config.json."""
    with open(os.path.join(checkpoint_path, "adapter_config.json")) as f:
        config = json.load(f)
    return config["base_model_name_or_path"]

def distributed_process(
    rank,
    world_size,
    output_model_path: str,
    output_folder: str,
    reference_models_paths: str = None,
    temperature: float = 0.7,
    max_tokens: int = 2048,
    rounds: int = 1,
    batch_size: int = 1,
    master_port: int = 12356,
    generator_name: str = None,
    seed: int = None,
    dataset_name: str = "Intel/orca_dpo_pairs",
    test_split: float = 0.01,
):
    setup(rank, world_size, master_port)

    # Set global seed if provided
    if seed is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        import random
        import numpy as np
        random.seed(seed)
        np.random.seed(seed)

    if reference_models_paths is None or reference_models_paths == "":
        reference_models = []
        reference_tokenizers = []
        share_model = False
    else:
        reference_models_paths = reference_models_paths.split(",")
        if output_model_path in reference_models_paths:
            share_model = True
            index = reference_models_paths.index(output_model_path)
        else:
            share_model = False

        reference_tokenizers = []
        reference_models = []

        for i, reference_model_path in enumerate(reference_models_paths):
            if is_lora_checkpoint(reference_model_path):
                base_path = get_base_model_path(reference_model_path)
                reference_models.append(AutoModelForCausalLM.from_pretrained(
                                        base_path,
                                        trust_remote_code=True,
                                        token=os.environ['HF_TOKEN']
                                        ).to(rank))
                reference_models[i] = PeftModel.from_pretrained(reference_models[i], reference_model_path)
                reference_tokenizers.append(AutoTokenizer.from_pretrained(
                                        base_path,
                                        trust_remote_code=True,
                                        token=os.environ['HF_TOKEN'],
                                        padding_side="left",
                                        ))
            else:
                reference_models.append(AutoModelForCausalLM.from_pretrained(
                                        reference_model_path,
                                        trust_remote_code=True,
                                        token=os.environ['HF_TOKEN']
                                        ).to(rank))
                reference_tokenizers.append(AutoTokenizer.from_pretrained(
                                        reference_model_path,
                                        trust_remote_code=True,
                                        token=os.environ['HF_TOKEN'],
                                        padding_side="left",
                                        ))

            if reference_tokenizers[i].pad_token_id is None:
                reference_tokenizers[i].pad_token_id = reference_tokenizers[i].eos_token_id

    if share_model:
        output_model = reference_models[index]
        output_tokenizer = reference_tokenizers[index]
    else:
        if is_lora_checkpoint(output_model_path):
            base_path = get_base_model_path(output_model_path)
            output_model = AutoModelForCausalLM.from_pretrained(
                base_path,
                trust_remote_code=True,
                token=os.environ['HF_TOKEN']
                ).to(rank)
            output_model = PeftModel.from_pretrained(output_model, output_model_path)
            output_tokenizer = AutoTokenizer.from_pretrained(
                base_path,
                trust_remote_code=True,
                token=os.environ['HF_TOKEN'],
                padding_side="left",
                )
        else:
            output_model = AutoModelForCausalLM.from_pretrained(
                output_model_path,
                trust_remote_code=True,
                token=os.environ['HF_TOKEN']
                ).to(rank)
            output_tokenizer = AutoTokenizer.from_pretrained(
                output_model_path,
                trust_remote_code=True,
                token=os.environ['HF_TOKEN'],
                padding_side="left",
                )
        if output_tokenizer.pad_token_id is None:
            output_tokenizer.pad_token_id = output_tokenizer.eos_token_id

    # Load eval set: same dataset and split as training, so eval portion is never seen during training.
    def preprocess_fn(example):
        instruction = example.get("system", "")
        input_text = example.get("question", "")
        if input_text:
            example['instruction'] = instruction + "\n\n" + input_text
        return example

    raw_dataset = datasets.load_dataset(dataset_name)['train']
    raw_dataset = raw_dataset.map(preprocess_fn, batched=False, num_proc=4)
    _, eval_dataset = raw_dataset.train_test_split(test_size=test_split, seed=seed).values()

    # Keep only the columns used during evaluation
    keep_cols = {"instruction", "dataset"}
    cols_to_remove = [c for c in eval_dataset.column_names if c not in keep_cols]
    eval_dataset = eval_dataset.remove_columns(cols_to_remove)
    if "dataset" not in eval_dataset.column_names:
        eval_dataset = eval_dataset.add_column("dataset", [dataset_name] * len(eval_dataset))

    logger.info(f"Start.")

    sampler = DistributedSampler(eval_dataset, num_replicas=world_size, rank=rank)
    dataloader = DataLoader(eval_dataset, batch_size=batch_size, sampler=sampler)

    results = []
    for i, item in enumerate(tqdm(dataloader)):

        result = process_fn(
            item,
            model=output_model,
            tokenizer=output_tokenizer,
            reference_models=reference_models,
            reference_tokenizers=reference_tokenizers,
            temperature=temperature,
            max_tokens=max_tokens,
            top_k=50,
            top_p=1.0,
            num_beams=1,
            num_return_sequences=1,
            diversity_penalty=0.0,
            num_beam_groups=1,
            remove_x=False,
            rounds=rounds,
        )
        items = []
        for j in range(len(item["instruction"])):
            items.append({"instruction": item["instruction"][j], "dataset": item["dataset"][j], "output": result["output"][j], "generator": generator_name})
        results += items
        with open(os.path.join(output_folder, 'log.txt'), "a") as f:
            f.write(json.dumps(items, indent=4))

        if i % 10 == 0:
            logger.info(f"Processed {i} samples.")
    all_results = [None] * world_size
    dist.all_gather_object(all_results, results)
    if rank == 0:
        with open(os.path.join(output_folder, 'log.json'), "w") as f:
            json.dump(all_results[0], f, indent=4)

    cleanup()

def main(output_model_path: str,
         output_folder: str,
         reference_models_paths: str = None,
         temperature: float = 0.7,
         max_tokens: int = 2048,
         rounds: int = 1,
         batch_size: int = 1,
         master_port: int = 12356,
         seed: int = None,
         dataset_name: str = None,
         test_split: float = None,
         ):
    # Auto-load split config saved by train.py so eval uses the exact same held-out set.
    # Checkpoint structure: <output_dir>/model_N/<role>/<model_name>
    # split_config.json lives in <output_dir>, which is 3 levels up from the checkpoint.
    if is_lora_checkpoint(output_model_path):
        training_output_dir = os.path.dirname(os.path.dirname(os.path.dirname(output_model_path)))
        split_config_path = os.path.join(training_output_dir, "split_config.json")
        if os.path.exists(split_config_path):
            with open(split_config_path) as f:
                split_config = json.load(f)
            if dataset_name is None:
                dataset_name = split_config.get("dataset_name")
            if test_split is None:
                test_split = split_config.get("test_split")
            if seed is None:
                seed = split_config.get("seed")
            logger.info(f"Loaded split config from {split_config_path}: "
                        f"dataset={dataset_name}, test_split={test_split}, seed={seed}")

    # Fall back to defaults matching train.py
    if dataset_name is None:
        dataset_name = "Intel/orca_dpo_pairs"
    if test_split is None:
        test_split = 0.01
    if seed is None:
        seed = 42

    def get_short_model_name(model_path):
        if is_lora_checkpoint(model_path):
            parts = model_path.rstrip("/").split("/")
            return "_".join(parts[-3:])
        last = model_path.split("/")[-1]
        import re
        match = re.match(r"([A-Za-z]+)", last)
        return match.group(1) if match else last

    now = datetime.datetime.now().strftime("%d_%H%M")
    output_model_name = get_short_model_name(output_model_path)
    ref_paths = reference_models_paths.split(",")
    ref_models = [get_short_model_name(ref_path) for ref_path in ref_paths]
    ref_models_str = "_".join(ref_models)
    base_output_folder = output_folder
    output_folder = os.path.join(
        output_folder,
        f"{output_model_name}-{ref_models_str}-{temperature}-{now}"
    )
    generator_name = f"{output_model_name}-{ref_models_str}-{temperature}-{now}"
    world_size = torch.cuda.device_count()
    os.makedirs(output_folder, exist_ok=True)
    # Write the actual output folder path so shell scripts can locate log.json after the run.
    with open(os.path.join(base_output_folder, ".last_run"), "w") as f:
        f.write(output_folder)
    with open(os.path.join(output_folder, 'log.txt'), "w") as f:
        pass
    mp.spawn(distributed_process,
             args=(world_size, output_model_path, output_folder, reference_models_paths, temperature, max_tokens, rounds, batch_size, master_port, generator_name, seed, dataset_name, test_split),
             nprocs=world_size,
             join=True)

if __name__ == "__main__":

    Fire(main)
