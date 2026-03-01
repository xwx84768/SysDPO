"""
Dataset generation script for LLM + Diffusion SysDPO training.

This script generates training datasets by:
1. Loading prompts (user_prompt + attribute)
2. Generating multiple image samples using SysDiffusion
3. Scoring images using Regressor model
4. Saving images and creating dataset CSV file

Based on the original eval.py from AISysDPO project.
"""

import torch.multiprocessing as mp
import torch.distributed as dist
import torch
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from sysdpo.utils.regressor import Regressor
from sysdpo.llm_diffusion.sysdiffusion import SysDiffusion
from sysdpo.llm_diffusion.sysdiffusion import parse_output
from sysdpo.utils.system_prompt import get_system_prompt
from transformers import AutoTokenizer, AutoModelForCausalLM
from diffusers import StableDiffusionXLPipeline, StableDiffusion3Pipeline, StableDiffusionPipeline
torch.set_grad_enabled(False)
from tqdm import tqdm
import os
import json
import argparse
import csv
import random

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["VECLIB_MAXIMUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"

# set max_split_size_mb
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:512"


def setup(rank, world_size, master_port):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = str(master_port)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup():
    dist.destroy_process_group()


class PromptDataset(Dataset):
    def __init__(self, prompts):
        self.prompts = prompts

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        return self.prompts[idx]


def main(rank, world_size, master_port, prompts, output_dir, regressor_path, 
         lm_model_path, diffusion_path, sample_num, img_num, use_fp16):
    setup(rank, world_size, master_port)

    # Set the device
    device = torch.device(f'cuda:{rank}')
    system_prompt = get_system_prompt()

    lm_tokenizer = AutoTokenizer.from_pretrained(
        lm_model_path, 
        padding_side='left'
        )
    lm_tokenizer.add_special_tokens({"pad_token": "<pad>"})
    lm_tokenizer.pad_token = lm_tokenizer.eos_token

    lm_model = AutoModelForCausalLM.from_pretrained(
        lm_model_path, 
        token=os.environ['HF_TOKEN'],
        torch_dtype=torch.float16 if use_fp16 else torch.float32
        )
    lm_model.resize_token_embeddings(len(lm_tokenizer))
    lm_model.config.pad_token_id = lm_tokenizer.pad_token_id
    lm_model.to(device)

    if 'stable-diffusion-xl' in diffusion_path:
        diffusion = StableDiffusionXLPipeline.from_pretrained(
            diffusion_path,
            torch_dtype=torch.float16 if use_fp16 else torch.float32,
            low_cpu_mem_usage=False,
            )
        gs = 5
    elif 'stable-diffusion-3' in diffusion_path:
        diffusion = StableDiffusion3Pipeline.from_pretrained(
            diffusion_path,
            torch_dtype=torch.float16 if use_fp16 else torch.float32,
            low_cpu_mem_usage=False
            )
        gs = 7.0
    else:
        diffusion = StableDiffusionPipeline.from_pretrained(
            diffusion_path,
            torch_dtype=torch.float16 if use_fp16 else torch.float32,
            low_cpu_mem_usage=False,
            safety_checker=None,
            )
        gs = 7.5
    diffusion.safety_checker = None
    diffusion.to(device)

    # Initialize pipeline
    pipeline = SysDiffusion(
        lm_model=lm_model,
        lm_tokenizer=lm_tokenizer,
        system_prompt=system_prompt,
        max_new_tokens=400,
        diffusion=diffusion,
        gs=gs,
        device=device
    )
    pipeline.eval()

    # Setup dataset
    prompt_dataset = PromptDataset(prompts)
    sampler = DistributedSampler(prompt_dataset, num_replicas=world_size, rank=rank)
    dataloader = DataLoader(prompt_dataset, batch_size=2, sampler=sampler, shuffle=False)

    # Initialize regressor
    regressor = Regressor(regressor_path).to(device)
    regressor.eval()

    # Create output directories
    images_dir = os.path.join(output_dir, 'images')
    os.makedirs(images_dir, exist_ok=True)
    log_path = os.path.join(output_dir, f'log_rank_{rank}.txt')
    with open(log_path, 'w') as f:
        f.write('')

    def final_score(scores):
        final_score = scores[0] - scores[2] + abs(scores[1] - 0.5 * (scores[0] + scores[2]))
        return final_score

    log_list = []
    log_index = 0

    for data in tqdm(dataloader, desc=f"Rank {rank}"):
        user_prompts = data['prompt']
        attributes = data['attribute']
        outputs, lm_outputs = [], []
        
        # Generate samples
        j = 0
        while len(outputs) < sample_num:
            output, lm_output = pipeline.generate(user_prompts, seed=j)
            if all([len(output_i) == img_num for output_i in output]):
                outputs.append(output)
                lm_outputs.append(lm_output)
                j += 1
            else:
                pass
        # Score and save each prompt's samples
        for i in range(len(user_prompts)):
            scores = []
            for j in range(sample_num):
                single_scores = regressor(outputs[j][i], attribute=attributes[i])
                single_scores = [single.item() for single in single_scores]
                scores.append(single_scores)
            
            # Create log dictionary
            log_dict = {
                'prompt': user_prompts[i], 
                'attribute': attributes[i], 
            }
            
            # Add sample data
            for sample_idx in range(sample_num):
                log_dict[f'sample_{sample_idx}'] = {
                    'lm_output': lm_outputs[sample_idx][i],
                    'img': f'{attributes[i]}_{log_index}_{sample_idx}',
                    'scores': scores[sample_idx],
                    'final_score': final_score(scores[sample_idx])
                }

            # Save images
            for sample_index in range(sample_num):
                if len(outputs[sample_index][i]) != img_num:
                    continue
                for t in range(img_num):
                    img_name = f'{attributes[i]}_{log_index}_{sample_index}_{t}.png'
                    img_path = os.path.join(images_dir, img_name)
                    outputs[sample_index][i][t].save(img_path)
            
            log_index += 1
            log_list.append(log_dict)

            # Write incremental log
            log_dict_str = json.dumps(log_dict, indent=4)
            with open(log_path, 'a') as f:
                f.write(f'{log_dict_str}\n')

    # Gather all logs on rank 0
    output = [None] * world_size
    dist.all_gather_object(output, log_list)
    if rank == 0:  
        all_logs = sum(output, [])
        log_data = {'log': all_logs}
        
        # Save complete log JSON
        log_json_path = os.path.join(output_dir, 'dataset_log.json')
        with open(log_json_path, 'w') as f:
            json.dump(log_data, f, indent=4)
        
        print(f"Saved complete log to {log_json_path}")
        print(f"Generated {len(all_logs)} samples")

    cleanup()

def parse_args():
    parser = argparse.ArgumentParser(description="Generate dataset for LLM + Diffusion SysDPO training")
    
    parser.add_argument(
        "--prompts_file",
        type=str,
        required=True,
        help="Path to JSON file containing prompts (format: {'prompts': [...]})"
    )
    
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output directory for images and logs"
    )
    
    parser.add_argument(
        "--regressor_path",
        type=str,
        required=True,
        help="Path to regressor model for attribute scoring"
    )
    
    parser.add_argument(
        "--lm_model_path",
        type=str,
        default="meta-llama/Meta-Llama-3-8B-Instruct",
        help="Path to language model"
    )
    
    parser.add_argument(
        "--diffusion_path",
        type=str,
        default="stabilityai/stable-diffusion-xl-base-1.0",
        help="Path to diffusion model"
    )
    
    parser.add_argument(
        "--sample_num",
        type=int,
        default=4,
        help="Number of samples to generate per prompt"
    )
    
    parser.add_argument(
        "--img_num",
        type=int,
        default=3,
        help="Number of images to generate per sample"
    )
    
    parser.add_argument(
        "--master_port",
        type=str,
        default='12355',
        help="Master port for distributed training"
    )
    
    parser.add_argument(
        "--use_fp16",
        action="store_true",
        help="Use FP16 precision"
    )
    
    parser.add_argument(
        "--test_split",
        type=float,
        default=0.1,
        help="Fraction of prompts to reserve for test set (default: 0.1)"
    )
    
    parser.add_argument(
        "--random_seed",
        type=int,
        default=42,
        help="Random seed for train/test split (default: 42)"
    )
    
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    
    # Load prompts
    with open(args.prompts_file) as json_file:
        prompts_data = json.load(json_file)
        all_prompts = prompts_data.get('prompts', prompts_data.get('log', []))
    
    if not all_prompts:
        raise ValueError("No prompts found in file. Expected format: {'prompts': [...]} or {'log': [...]}")
    
    # Split into train and test sets
    random.seed(args.random_seed)
    random.shuffle(all_prompts)
    
    test_size = int(len(all_prompts) * args.test_split)
    test_prompts = all_prompts[:test_size]
    train_prompts = all_prompts[test_size:]
    
    print(f"Total prompts: {len(all_prompts)}")
    print(f"Train prompts: {len(train_prompts)}")
    print(f"Test prompts: {len(test_prompts)}")
    
    # Save test prompts to separate file
    test_prompts_file = os.path.join(args.output_dir, 'test_prompts.json')
    os.makedirs(args.output_dir, exist_ok=True)
    with open(test_prompts_file, 'w') as f:
        json.dump({'prompts': test_prompts}, f, indent=2)
    print(f"Saved test prompts to {test_prompts_file}")
    
    # Use train prompts for generation
    prompts = train_prompts
    
    # Run generation
    world_size = torch.cuda.device_count()
    if world_size == 0:
        raise RuntimeError("No CUDA devices found")
    
    mp.spawn(
        main,
        args=(
            world_size,
            args.master_port,
            prompts,
            args.output_dir,
            args.regressor_path,
            args.lm_model_path,
            args.diffusion_path,
            args.sample_num,
            args.img_num,
            args.use_fp16,
        ),
        nprocs=world_size,
        join=True
    )
    

