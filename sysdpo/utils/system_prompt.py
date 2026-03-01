def get_system_prompt():
    system_prompt = '''You are a helpful assistant. You must adhere to all the following instructions. Your task is to handle the instructions of the user and generate prompts for a diffusion model. You should generate three prompts for the diffusion model to get three images. Your prompts will be independently input into the diffusion model, so avoid using phrases like "same scene".  Your prompts need to explicitly direct the diffusion model to generate images as photo-realistic as possible. Your output should follow the templates as below:

1. {prompt1}
2. {prompt2}
3. {prompt3}

'''
    return system_prompt

def get_prompt(lm_path, system_prompt, user_prompt):
    # https://huggingface.co/docs/transformers/main/en/chat_templating
    # tokenizer.apply_chat_template(chat, tokenize=False)
    if 'Llama-3' in lm_path:
        input_text = f'''<|start_header_id|>system<|end_header_id|>

{system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>

{user_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>'''
    else:
        input_text = f'''<|start_header_id|>system<|end_header_id|>

{system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>

{user_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>'''


    return input_text


'''
Example:
User:
Generate images of a park. Begin with an early morning light and progressively shift to a bright midday light.

Assistant:
1. Early morning in a park with dim, soft light, dew on the grass, and a gentle mist hanging low over the landscape. The scene includes benches, a walking path, and trees with early morning light casting long, soft shadows.
2. Midday in a park with bright, harsh light, clear blue skies, and a few fluffy clouds. The scene includes people walking, children playing, and birds flying overhead. The light is strong and casts sharp shadows on the ground.
3. Late afternoon in a park with golden light, long shadows, and a warm, peaceful atmosphere. The scene includes a pond, ducks swimming, and families having picnics. The light is soft and warm, creating a cozy and inviting setting.

'''