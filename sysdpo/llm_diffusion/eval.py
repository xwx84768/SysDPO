import torch.multiprocessing as mp
import torch.distributed as dist
import torch
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from sysdpo.utils.regressor import Regressor
from sysdpo.llm_diffusion.sysdiffusion import SysDiffusion
from diffusers import StableDiffusionXLPipeline, StableDiffusion3Pipeline, StableDiffusionPipeline
from sysdpo.utils.system_prompt import get_system_prompt
from sysdpo.llm_diffusion.sysdiffusion import parse_output
from transformers import AutoTokenizer, AutoModelForCausalLM
from diffusers import UNet2DConditionModel
from peft import PeftModel
from collections import OrderedDict
torch.set_grad_enabled(False)
import os
import json
import argparse

# set max_split_size_mb
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:512"

def setup(rank, world_size, master_port):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = master_port
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

# Function to clean up the process group
def cleanup():
    dist.destroy_process_group()


class PromptDataset(Dataset):
    def __init__(self, prompts):
        self.prompts = prompts

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        return self.prompts[idx]


def main(rank, world_size, master_port, model_path, model_name, diffusion_path, unet_path, output_path, prompts, regressor_path, unet_lora=False, peft=True, img_num=3):
    rank = int(os.getenv('RANK', 0))
    setup(rank, world_size, master_port)

    # Set the device
    device = torch.device(f'cuda:{rank}')
    system_prompt = get_system_prompt()

    lm_tokenizer = AutoTokenizer.from_pretrained(
        model_path, 
        padding_side='left'
        )
    lm_tokenizer.add_special_tokens({"pad_token": "<pad>"})
    lm_tokenizer.pad_token = lm_tokenizer.eos_token
    if not peft:
        lm_model = AutoModelForCausalLM.from_pretrained(
            model_path, 
            torch_dtype=torch.float16
            )
        lm_model.resize_token_embeddings(len(lm_tokenizer))
        lm_model.config.pad_token_id = lm_tokenizer.pad_token_id
    else:
        lm_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16
            )
        lm_model.resize_token_embeddings(len(lm_tokenizer))
        lm_model.config.pad_token_id = lm_tokenizer.pad_token_id
        lm_model = PeftModel.from_pretrained(lm_model, model_path)

    lm_model.to(device)
    unet = UNet2DConditionModel.from_pretrained(
        unet_path,
        subfolder="unet" if 'stable-diffusion' in unet_path else None,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=False,
        ignore_mismatched_sizes=True,
        safety_checker=None,
        revision=None
        ).to(device)
    if os.path.exists(os.path.join(unet_path, 'state_dict.pt')):
        unet_state_dict = torch.load(os.path.join(unet_path, 'state_dict.pt'), map_location=device)
        new_state_dict = OrderedDict((k.replace("module.", ""), v) for k, v in unet_state_dict.items())
        unet.load_state_dict(new_state_dict)
    else:
        raise ValueError(f"Unet path {unet_path} does not exist")
    
    if 'stable-diffusion-xl' in diffusion_path:
        diffusion = StableDiffusionXLPipeline.from_pretrained(
            diffusion_path,
            unet=unet,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=False,
            )
        gs = 5
    elif 'stable-diffusion-3' in diffusion_path:
        diffusion = StableDiffusion3Pipeline.from_pretrained(
            diffusion_path,
            unet=unet,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=False
            )
        gs = 7.0
    else:
        diffusion = StableDiffusionPipeline.from_pretrained(
            diffusion_path,
            unet=unet,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=False,
            safety_checker=None,
            )
        gs = 7.5

    diffusion.safety_checker = None
    diffusion.to(device)

    pipe = SysDiffusion(lm_model=lm_model,
                        lm_tokenizer=lm_tokenizer,
                        system_prompt=system_prompt,
                        max_new_tokens=400,
                        diffusion=diffusion,
                        gs=gs,
                        device=device
                        )
    img_folder = os.path.join(output_path, 'images')
    log_path = os.path.join(output_path, 'log.txt')
    json_path = os.path.join(output_path, 'log.json')

    pipe.eval()
    prompt_dataset = PromptDataset(prompts)
    sampler = DistributedSampler(prompt_dataset, num_replicas=world_size, rank=rank)
    dataloader = DataLoader(prompt_dataset, batch_size=4, sampler=sampler, shuffle=False)
    regressor = Regressor(regressor_path).to(device)
    regressor.eval()

    sample_num = 1
    log_list = []
    log_index = 0
    if img_num == 3:
        def final_score(scores):
            final_score = scores[0] - scores[2] + abs(scores[1] - 0.5 * (scores[0] + scores[2]))
            return final_score
    elif img_num == 2:
        def final_score(scores):
            final_score = scores[0] - scores[1]
            return final_score
    
    for k, data in enumerate(dataloader):
        
        user_prompts = data['prompt']
        attributes = data['attribute']

        output, lm_output = pipe.generate(user_prompts, seed=-1, img_num=img_num)
        parsed_outputs = [parse_output(lm, img_num=img_num) for lm in lm_output]

        for i in range(len(user_prompts)):
            if len(output[i]) == 0:
                log_dict = {'prompt': user_prompts[i], 
                            'attribute': attributes[i], 
                            'sample': {
                                'lm_output': lm_output[i],
                                'parsed_lm_output': parsed_outputs[i],
                                'img': None,
                                'scores': None,
                                'final_score': None
                            },
                            }
                log_list.append(log_dict)
                log_dict = json.dumps(log_dict, indent=4)
                with open(log_path, 'a') as f:
                    f.write(f'{log_dict}\n')
                continue
            for t in range(len(output[i])):
                output[i][t].save(os.path.join(img_folder, f'{attributes[i]}_{log_index}_{t}.png'))
            scores = regressor(output[i], attribute=attributes[i])
            scores = [score.item() for score in scores]

            log_dict = {'prompt': user_prompts[i], 
                        'attribute': attributes[i], 
                        'sample': {
                            'lm_output': lm_output[i],
                            'parsed_lm_output': parsed_outputs[i],
                            'img': f'{attributes[i]}_{log_index}',
                            'scores': scores,
                            'final_score': final_score(scores) if len(scores) == img_num else None
                        },
                        }
            log_index += 1
            log_list.append(log_dict)
            log_dict = json.dumps(log_dict, indent=4)
            with open(log_path, 'a') as f:
                f.write(f'{log_dict}\n')

    log = {'log': log_list}
    with open(json_path, 'w') as f:
        json.dump(log, f, indent=4)
    cleanup()

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        required=True
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        required=True
    )
    parser.add_argument(
        "--unet_path",
        type=str,
        default=None,
        required=True
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default=None,
        required=False
    )
    parser.add_argument(
        "--diffusion_path",
        type=str,
        default=None,
        required=True
    )
    parser.add_argument(
        "--unet_lora",
        default=False,
        action="store_true"
    )
    parser.add_argument(
        "--peft",
        default=False,
        action="store_true"
    )
    parser.add_argument(
        "--port",
        type=str,
        default='12350'
    )
    parser.add_argument(
        "--test_prompts_file",
        type=str,
        default=None,
        help="Path to test prompts JSON file. If not provided, will use prompts_file. If generate_dataset.py was used, this should be <output_dir>/test_prompts.json"
    )
    parser.add_argument(
        "--regressor_path",
        type=str,
        default=None,
        help="Path to regressor model for attribute scoring"
    )
    args = parser.parse_args()
    return args



if __name__ == "__main__":
    # Load the prompts
    args = parse_args()
    model_path = args.model_path
    unet_path = args.unet_path
    model_name = args.model_name
    diffusion_path = args.diffusion_path
    output_path = args.output_path
    unet_lora = args.unet_lora
    peft = args.peft
    regressor_path = args.regressor_path
    master_port = args.port

    if not os.path.exists(os.path.join(output_path, 'images')):
        os.makedirs(os.path.join(output_path, 'images'))
    with open(os.path.join(output_path, 'log.txt'), 'w') as f:
        f.write('')
    
    # Get prompts file from argument or environment variable
    test_prompts_file = args.test_prompts_file or os.getenv('TEST_PROMPTS_FILE', None)
    
    with open(test_prompts_file) as json_file:
        test_data = json.load(json_file)
        prompts = test_data.get('prompts', test_data.get('log', []))
    
    world_size = torch.cuda.device_count()
    mp.spawn(main, args=(world_size, master_port, model_path, model_name, diffusion_path, unet_path, output_path, prompts, regressor_path, unet_lora, peft), nprocs=world_size, join=True)
