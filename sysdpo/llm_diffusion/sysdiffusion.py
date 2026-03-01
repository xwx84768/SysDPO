import torch
import re

def parse_output(lm_output, img_num):
    patterns = [
            r'\{\{prompt(\d+)\}\}\s*(.*?)(?=\{\{prompt\d+\}\}|\Z)',  # For prompt patterns like {{prompt1}}...
            r'\d+\.\s*\*\*(.*?)\*\*:(.*?)(?=\n\d+\.\s*\*\*|\Z)',  # For numbered lists with titles like 1.**Title:**
            r'\*\*[^*]+\*\*\s*(.*?)(?=\*\*|$)',  # Generic pattern for any **...**
            r'\*\*(.*?)\*\*:\s*(.*)',  # For specific keyword patterns like **keyword:**
            r'\d+\.\s*(.*?)(?=\d+\.|\Z)',  # For numbered lists
            r'\*\*(.*?)\*\*(.*?)(?=\n\*\*|$)',  # For descriptive titles with newline separation
            r'Image (\d+): (.*?)(?=\n\nImage \d+:|\n\n|$)', # Image 1: '...'
            r'(.*?)(?:\n\n|\Z)',
            r'(.*?)(?:\n|\Z)'
        ]
    re_patterns = [r'^[^\w]+',
                   r'\n+\d+\.$',
                   r'\d+\.$',
                   r'\*\*[^*]+\*\*$',
                   r'\*\*$']
    for pattern in patterns:
        matches = re.findall(pattern, lm_output, re.DOTALL)
        if matches:
            for i, match in enumerate(matches):
                if isinstance(match, tuple):
                    matches[i] = match[1]
            for i in range(len(re_patterns)):
                for re_pattern in re_patterns:
                    matches = [re.sub(re_pattern, '', element.strip()) for element in matches]
            matches = [element for element in matches if element != '' and len(element) > 5]
            if len(matches) > img_num:
                matches =  matches[:img_num]
            return matches
    return lm_output

class SysDiffusion(torch.nn.Module):
    def __init__(self, 
                 lm_model, 
                 lm_tokenizer,
                 system_prompt=None, 
                 max_new_tokens=400,
                 diffusion=None,
                 gs=None,
                 device='cuda'
                 ):
        super(SysDiffusion, self).__init__()
        self.lm = lm_model
        self.lm_tokenizer = lm_tokenizer
        self.gs = gs
        self.diffusion = diffusion
        self.system_prompt = system_prompt
        self.max_new_tokens = max_new_tokens
        self.device = device

    def get_prompt(self, system_prompt, user_prompt):
        
        input_text = f'''<|start_header_id|>system<|end_header_id|>

{system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>

{user_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>'''
        return input_text
    
    def lm_generate(self, user_prompts, seed=0):
        if seed != -1:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        input_texts = [self.get_prompt(self.system_prompt, user_prompt) for user_prompt in user_prompts]
        tokenization = self.lm_tokenizer(input_texts, padding=True, return_tensors="pt")
        device = self.lm.device
        tokenization['input_ids'] = tokenization['input_ids'].to(device)
        tokenization['attention_mask'] = tokenization['input_ids'] != self.lm_tokenizer.pad_token_id
        tokenization['attention_mask'] = tokenization['attention_mask'].to(device)
        tokenization.update({"max_new_tokens": self.max_new_tokens, "do_sample": True if seed != -1 else False, "pad_token_id": self.lm_tokenizer.eos_token_id, "temperature": 0.9})
        outputs = self.lm.generate(**tokenization)
        input_length = tokenization['input_ids'].shape[-1]
        outputs = [output[input_length:] for output in outputs]
        outputs = self.lm_tokenizer.batch_decode(outputs, skip_special_tokens=True)
        return outputs
    
    def diffusion_generate(self, prompts, seed=0):
        generator = torch.Generator(device=self.device)
        generator = generator.manual_seed(seed)
        imgs = self.diffusion(prompts, generator=generator, guidance_scale=self.gs, num_inference_steps=28).images
        return imgs
    
    def generate(self, user_prompt, img_num=3, seed=0):
        self.lm.eval()

        lm_outputs = self.lm_generate(user_prompt, seed=seed)
        diffusion_prompts = []
        num_prompts = []
        for lm_output in lm_outputs:
            diffusion_prompts+=parse_output(lm_output, img_num=img_num)
            num_prompts.append(len(parse_output(lm_output, img_num=img_num)))
        diffusion_outputs = self.diffusion_generate(prompts=diffusion_prompts, seed=seed)

        reconstructed_list = []
        diffusion_prompts_reconstructed = []
        index = 0
        for num in num_prompts:
            sublist = diffusion_outputs[index:index + num]
            sublist_prompts = diffusion_prompts[index:index + num]
            reconstructed_list.append(sublist)
            diffusion_prompts_reconstructed.append(sublist_prompts)
            index += num
        return reconstructed_list, lm_outputs
