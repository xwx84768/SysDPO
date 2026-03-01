# Generation utilities for the multi-LLM collaboration system.
#
# The Mixture-of-Agents generation pipeline (process_fn, generate_with_references,
# generate_together, inject_references_to_messages) is adapted from:
#   Mixture-of-Agents Enhances Large Language Model Capabilities
#   Wang et al., 2024. https://arxiv.org/abs/2406.04692
#   Code: https://github.com/togethercomputer/MoA

import os
import json
import time
import requests
import copy
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel, AutoConfig
import torch
import torch.nn.functional as F
from loguru import logger
from jinja2 import Template, TemplateError
from types import MethodType
from tqdm import tqdm
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
import torch.distributed as dist

DEBUG = int(os.environ.get("DEBUG", "0"))

def process_fn(
    item,
    model,
    tokenizer,
    reference_models=[],
    reference_tokenizers=[],
    temperature=0.7,
    top_k=50,
    top_p=0.95,
    max_tokens=2048,
    rounds=1,
    output_logits=False,
    device='cuda',
    num_beams=1,
    num_return_sequences=1,
    diversity_penalty=0.0,
    num_beam_groups=1,
    remove_x=False,
):
    if num_return_sequences > 1:

        messages = [[{"role": "user", "content": content}] for content in item["instruction"]]

        references = item.get("references", [])
        samples = []

        if len(references) == 0 and len(reference_models) > 0:
            if rounds > 0:
                # Initialize lists to store first round results
                first_round_references = []
                first_round_probs = []
                first_round_input_ids = []
                first_round_output_ids = []
                
                # First round reference models (will generate multiple sequences)
                for reference_model, reference_tokenizer in tqdm(zip(reference_models, reference_tokenizers), desc="First round reference models"):
                    reference, prob, input_ids, output_ids = generate_with_references(
                        model=reference_model,
                        tokenizer=reference_tokenizer,
                        messages=messages,
                        references=[],  # No previous references for first round
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        max_tokens=max_tokens,
                        output_logits=output_logits,
                        device=device,
                        num_beams=num_beams,
                        num_return_sequences=num_return_sequences,
                        diversity_penalty=diversity_penalty,
                        num_beam_groups=num_beam_groups,
                    )

                    if reference is not None:
                        # Store the results for each return sequence
                        first_round_input_ids.append(input_ids)
                        first_round_output_ids.append(output_ids)
                        if output_logits:
                            first_round_probs.append(prob)
                        
                        # Process the references - they may be different for each batch item
                        batch_references = []
                        for batch_idx in range(len(messages)):
                            sequence_references = []
                            for seq_idx in range(num_return_sequences):
                                if isinstance(reference[batch_idx], list):
                                    # If reference is a list of sequences for this batch item
                                    sequence_references.append(reference[batch_idx][seq_idx])
                                else:
                                    # If reference is a single string for this batch item
                                    sequence_references.append(reference[batch_idx])
                            batch_references.append(sequence_references)
                        first_round_references.append(batch_references)
                
                # Now we have multiple sequences from the first round
                # For each sequence, we need to process the remaining rounds and generate a complete sample
                
                # Transform first_round_references from [models][batches][sequences] to [batches][sequences][models]
                # This makes it easier to process each sequence through the remaining rounds
                batched_first_round_refs = []
                for batch_idx in range(len(messages)):
                    sequence_refs = []
                    for seq_idx in range(num_return_sequences):
                        model_refs = []
                        for model_idx in range(len(reference_models)):
                            model_refs.append(first_round_references[model_idx][batch_idx][seq_idx])
                        sequence_refs.append(model_refs)
                    batched_first_round_refs.append(sequence_refs)
                
                # For each sequence from the first round, process through remaining rounds
                for seq_idx in range(num_return_sequences):
                    # Create references for this sequence
                    sequence_references = []
                    for batch_idx in range(len(messages)):
                        batch_refs = []
                        for model_idx in range(len(reference_models)):
                            batch_refs.append(batched_first_round_refs[batch_idx][seq_idx][model_idx])
                        sequence_references.append(batch_refs)
                    
                    # Initialize record for this sequence
                    sequence_record_references = [[] for _ in range(len(messages))]
                    sequence_record_probs = []
                    sequence_record_input_ids = []
                    sequence_record_output_ids = []
                    
                    # Add first round results to record
                    [sequence_record_references_i.extend([ref]) for sequence_record_references_i, ref in zip(sequence_record_references, sequence_references)]
                    
                    if output_logits:
                        sequence_record_probs.append(first_round_probs)
                    sequence_record_input_ids.append(first_round_input_ids)
                    sequence_record_output_ids.append([model_output_ids[:, seq_idx, :] for model_output_ids in first_round_output_ids])
                    
                    # Process remaining rounds for this sequence
                    prev_references = sequence_references
                    
                    for i_round in tqdm(range(1, rounds), desc=f"Rounds for sequence {seq_idx+1}/{num_return_sequences}"):
                        if DEBUG:
                            logger.info(
                                f"Round {i_round+1}/{rounds} for sequence {seq_idx+1}/{num_return_sequences}"
                            )
                        
                        round_references = [[] for _ in range(len(messages))]
                        round_probs = []
                        round_input_ids = []
                        round_output_ids = []
                        
                        for reference_model, reference_tokenizer in tqdm(zip(reference_models, reference_tokenizers), desc=f"Reference models for round {i_round+1}"):
                            reference, prob, input_ids, output_ids = generate_with_references(
                                model=reference_model,
                                tokenizer=reference_tokenizer,
                                messages=messages,
                                references=prev_references,
                                temperature=temperature,
                                top_k=top_k,
                                top_p=top_p,
                                max_tokens=max_tokens,
                                output_logits=output_logits,
                                device=device,
                                # No diverse beam search for subsequent rounds
                                num_beams=1,
                                num_return_sequences=1,
                            )

                            if reference is not None:
                                round_input_ids.append(input_ids)
                                round_output_ids.append(output_ids)
                                if output_logits:
                                    round_probs.append(prob)
                                [references_i.append(reference_i) for references_i, reference_i in zip(round_references, reference)]
                        
                        [sequence_record_references_i.append(references_i) for sequence_record_references_i, references_i in zip(sequence_record_references, round_references)]
                        if output_logits:
                            sequence_record_probs.append(round_probs)
                        sequence_record_input_ids.append(round_input_ids)
                        sequence_record_output_ids.append(round_output_ids)
                        
                        prev_references = round_references
                    
                    # Generate final output for this sequence with the output model
                    output, output_prob, final_input_ids, final_output_ids = generate_with_references(
                        model=model,
                        tokenizer=tokenizer,
                        messages=[[{"role": "user", "content": "Summarize and answer the question."}] for content in item["instruction"]] if remove_x else messages,
                        references=prev_references,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        max_tokens=max_tokens,
                        output_logits=output_logits,
                        device=device,
                        # No diverse beam search for final output
                        num_beams=1,
                        num_return_sequences=1,
                    )
                    
                    # Create result for this sequence
                    result = {
                        "output": output, 
                        "output_prob": output_prob if output_logits else None,
                        "final_input_ids": final_input_ids, 
                        "final_output_ids": final_output_ids,
                        "final_response": output,
                        "generator": model.config.name_or_path + "-together" if hasattr(model, 'config') else model.module.config.name_or_path + "-together", 
                        "layered_responses": sequence_record_references, 
                        "layered_probs": sequence_record_probs if output_logits else None,
                        "layered_input_ids": sequence_record_input_ids,
                        "layered_output_ids": sequence_record_output_ids
                    }
                    
                    samples.append(result)
            
            else:
                # If rounds is 0, just use the output model directly
                output, output_prob, final_input_ids, final_output_ids = generate_with_references(
                    model=model,
                    tokenizer=tokenizer,
                    messages=messages,
                    references=references,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    max_tokens=max_tokens,
                    output_logits=output_logits,
                    device=device,
                )
                
                result = {
                    "output": output, 
                    "output_prob": output_prob if output_logits else None,
                    "final_input_ids": final_input_ids, 
                    "final_output_ids": final_output_ids,
                    "final_response": output,
                    "generator": model.config.name_or_path + "-together" if hasattr(model, 'config') else model.module.config.name_or_path + "-together", 
                    "layered_responses": None, 
                    "layered_probs": None,
                    "layered_input_ids": None,
                    "layered_output_ids": None
                }
                
                samples.append(result)
        else:
            # If references are already provided or no reference models,
            # just use the output model directly
            output, output_prob, final_input_ids, final_output_ids = generate_with_references(
                model=model,
                tokenizer=tokenizer,
                messages=messages,
                references=references,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                max_tokens=max_tokens,
                output_logits=output_logits,
                device=device,
            )
            
            result = {
                "output": output, 
                "output_prob": output_prob if output_logits else None,
                "final_input_ids": final_input_ids, 
                "final_output_ids": final_output_ids,
                "final_response": output,
                "generator": model.config.name_or_path + "-together" if hasattr(model, 'config') else model.module.config.name_or_path + "-together", 
                "layered_responses": None, 
                "layered_probs": None,
                "layered_input_ids": None,
                "layered_output_ids": None
            }
            
            samples.append(result)
        
        # Return a single result if num_return_sequences=1, otherwise return all samples
        if num_return_sequences == 1 or len(samples) == 1:
            return samples[0]
        else:
            return samples
        
    else:
        messages = [[{"role": "user", "content": content}] for content in item["instruction"]]

        references = item.get("references", [])

        if len(references) == 0 and len(reference_models) > 0:

            prev_references = []
            record_references = [[] for _ in range(len(messages))]
            record_probs = []
            record_input_ids = []
            record_output_ids = []

            for i_round in tqdm(range(rounds), desc="Rounds"):

                if DEBUG:
                    logger.info(
                        f"Round {i_round+1}/{rounds} to collecting reference responses."
                    )

                references = [[] for _ in range(len(messages))]
                probs = []
                input_ids_list = []
                output_ids_list = []
                for reference_model, reference_tokenizer in tqdm(zip(reference_models, reference_tokenizers), desc="Reference models"):

                    reference, prob, input_ids, output_ids = generate_with_references(
                        model=reference_model,
                        tokenizer=reference_tokenizer,
                        messages=messages,
                        references=prev_references,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        output_logits=output_logits,
                        device=device,
                    )

                    if reference is not None:
                        
                        input_ids_list.append(input_ids)
                        output_ids_list.append(output_ids)
                        if output_logits:
                            # references.append(reference)
                            probs.append(prob)
                        [references_i.append(reference_i) for references_i, reference_i in zip(references, reference)]

                    

                [record_references_i.append(references_i) for record_references_i, references_i in zip(record_references, references)]
                # record_references.append(references)
                if output_logits:
                    record_probs.append(probs)
                record_input_ids.append(input_ids_list)
                record_output_ids.append(output_ids_list)            

                if i_round < rounds - 1:

                    prev_references = references

                    # references = [[] for _ in range(len(messages))]
                    # input_ids_list = []

        output, output_prob, final_input_ids, final_output_ids = generate_with_references(
            model=model,
            tokenizer=tokenizer,
            messages=[[{"role": "user", "content": "Summarize and answer the question."}] for content in item["instruction"]] if remove_x else messages,
            references=references,
            temperature=temperature,
            max_tokens=max_tokens,
            output_logits=output_logits,
            device=device,
        )
        result = {"output": output, 
                    "output_prob": output_prob if output_logits else None,
                    "final_input_ids": final_input_ids, 
                    "final_output_ids": final_output_ids,
                    "final_response": output,
                    "generator": model.config.name_or_path + "-together" if hasattr(model, 'config') else model.module.config.name_or_path + "-together", 
                    "layered_responses": record_references if rounds > 0 and len(reference_models) > 0 else None, 
                    "layered_probs": record_probs if rounds > 0 and output_logits and len(reference_models) > 0 else None,
                    "layered_input_ids": record_input_ids if rounds > 0 and len(reference_models) > 0 else None,
                    "layered_output_ids": record_output_ids if rounds > 0 and len(reference_models) > 0 else None}
        return result


def generate_together(
    model,
    tokenizer,
    messages,
    max_tokens=300,
    temperature=0.7,
    top_k=50,
    top_p=0.95,
    output_logits=False,
    device='cuda',
    num_beams=1,
    num_return_sequences=1,
    diversity_penalty=0.0,
    num_beam_groups=1,
):

    output = None
    
    try:
        messages_tokenized = [tokenizer.apply_chat_template(message, tokenize=False, add_generation_prompt=True) for message in messages]
    except TemplateError:
        messages_tokenized = [[] for _ in range(len(messages))]
        for i,message in enumerate(messages):
            assert len(message) == 2
            message = [{'role': 'user', 'content': message[0]['content'] + '\nUser query:\n' + message[1]['content']}]
            messages_tokenized[i] = tokenizer.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
        
    tokenization = tokenizer(messages_tokenized, add_special_tokens=True, return_tensors="pt", padding='longest', truncation=True, return_attention_mask=True)
    tokenization["input_ids"] = tokenization["input_ids"].to('cuda')
    tokenization["attention_mask"] = tokenization["attention_mask"].to('cuda')
    
    # Configure generation parameters
    generation_config = {
        'max_new_tokens': max_tokens, 
        'do_sample': True if temperature > 0 else False, 
        'temperature': temperature, 
        'top_k': top_k,
        'top_p': top_p,
        'output_scores': output_logits,
        'output_logits': output_logits,
        'return_dict_in_generate': output_logits,
    }
    
    # Add diverse beam search parameters if applicable
    use_diverse_beam_search = num_beam_groups > 1 and diversity_penalty > 0.0 and num_beams >= num_beam_groups
    
    if use_diverse_beam_search:
        generation_config.update({
            'num_beams': num_beams,
            'num_return_sequences': num_return_sequences,
            'num_beam_groups': num_beam_groups,
            'diversity_penalty': diversity_penalty,
            'do_sample': False,
        })
        
        tokenization.update(generation_config)
        
        if output_logits:
            outputs = model.generate(**tokenization, synced_gpus=True, trust_remote_code=True)
            logits = outputs['logits']
            outputs = outputs['sequences']
        else:
            if torch.cuda.device_count() > 1 and dist.is_available() and dist.is_initialized():
                outputs = model.generate(**tokenization, pad_token_id=tokenizer.pad_token_id, trust_remote_code=True)
            else:
                outputs = model.generate(**tokenization, trust_remote_code=True)
                
    else:
        # Use sampling with multiple generations when num_return_sequences > 1
        if num_return_sequences > 1:
            # Configure for sampling (disable beam search)
            sampling_config = generation_config.copy()
            
            all_outputs = []
            all_logits = []
            
            for i in range(num_return_sequences):
                # Set different seed for each generation
                torch.manual_seed(torch.randint(0, 2**32-1, (1,)).item())
                
                sampling_tokenization = {k: v for k, v in tokenization.items()}
                sampling_tokenization.update(sampling_config)
                
                if output_logits:
                    single_outputs = model.generate(**sampling_tokenization, trust_remote_code=True)
                    single_logits = single_outputs['logits']
                    single_outputs = single_outputs['sequences']
                    all_logits.append(single_logits)
                else:
                    if torch.cuda.device_count() > 1 and dist.is_available() and dist.is_initialized():
                        single_outputs = model.generate(**sampling_tokenization, pad_token_id=tokenizer.pad_token_id, trust_remote_code=True)
                    else:
                        single_outputs = model.generate(**sampling_tokenization, trust_remote_code=True)
                
                all_outputs.append(single_outputs)
            
            # Stack outputs to match expected format [batch_size * num_return_sequences, seq_len]
            # all_outputs is a list of [batch_size, seq_len] tensors with potentially different seq_len
            # First, find the maximum sequence length and pad all sequences to that length
            max_seq_len = max(output.size(-1) for output in all_outputs)
            
            # Pad all sequences to the same length
            padded_outputs = []
            for output in all_outputs:
                if output.size(-1) < max_seq_len:
                    # Pad with tokenizer.pad_token_id (typically 0 or specific pad token)
                    pad_size = max_seq_len - output.size(-1)
                    padding = torch.full((output.size(0), pad_size), tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0, 
                                        dtype=output.dtype, device=output.device)
                    padded_output = torch.cat([output, padding], dim=-1)
                else:
                    padded_output = output
                padded_outputs.append(padded_output)
            
            # Now stack the padded outputs
            stacked_outputs = torch.stack(padded_outputs, dim=0)  # [num_return_sequences, batch_size, seq_len]
            stacked_outputs = stacked_outputs.transpose(0, 1)  # [batch_size, num_return_sequences, seq_len]
            outputs = stacked_outputs.reshape(-1, stacked_outputs.size(-1))  # [batch_size * num_return_sequences, seq_len]
            
            if output_logits:
                # Combine logits from multiple generations
                # Handle different sequence lengths by padding logits as well
                max_logit_len = max(len(logit_seq) for logit_seq in all_logits)
                
                # Pad logits to same length
                padded_logits = []
                for logit_seq in all_logits:
                    if len(logit_seq) < max_logit_len:
                        # Pad with zero logits for the missing positions
                        pad_size = max_logit_len - len(logit_seq)
                        vocab_size = logit_seq[0].size(-1)
                        batch_size = logit_seq[0].size(0)
                        
                        # Create padding logits with very negative values (will become ~0 probability)
                        pad_logits = [torch.full((batch_size, vocab_size), -float('inf'), 
                                                dtype=logit_seq[0].dtype, device=logit_seq[0].device) 
                                    for _ in range(pad_size)]
                        padded_logit_seq = logit_seq + pad_logits
                    else:
                        padded_logit_seq = logit_seq
                    padded_logits.append(padded_logit_seq)
                
                # Now combine the padded logits
                logits = []
                for seq_idx in range(max_logit_len):  # For each sequence position
                    seq_logits = []
                    for gen_idx in range(num_return_sequences):  # For each generation
                        seq_logits.append(padded_logits[gen_idx][seq_idx])
                    logits.append(torch.cat(seq_logits, dim=0))  # Concatenate along batch dimension
                    
        else:
            tokenization.update(generation_config)
            
            if output_logits:
                outputs = model.generate(**tokenization, synced_gpus=True, trust_remote_code=True)
                logits = outputs['logits']
                outputs = outputs['sequences']
            else:
                if torch.cuda.device_count() > 1 and dist.is_available() and dist.is_initialized():
                    outputs = model.generate(**tokenization, pad_token_id=tokenizer.pad_token_id, trust_remote_code=True)
                else:
                    outputs = model.generate(**tokenization, trust_remote_code=True)
    
    # Handle output processing (same for both diverse beam search and sampling)        
    if num_return_sequences > 1:
        # Shape is [batch_size * num_return_sequences, seq_len]
        # Reshape to [batch_size, num_return_sequences, seq_len]
        batch_size = tokenization['input_ids'].shape[0]
        outputs = outputs.reshape(batch_size, num_return_sequences, -1)
        
    # Get only the generated tokens, not the input tokens
    input_length = tokenization['input_ids'].shape[1]
    if num_return_sequences > 1:
        # Handle multiple return sequences - outputs shape: [batch_size, num_return_seq, seq_len]
        generated_outputs = outputs[:, :, input_length:]
    else:
        # Handle single return sequence - outputs shape: [batch_size, seq_len]
        generated_outputs = outputs[:, input_length:]

    if output_logits:
        logits_tensor = torch.stack(logits, dim=1)
        probs = F.softmax(logits_tensor, dim=-1)
        
        if num_return_sequences > 1:
            # For multiple return sequences, we need to collect the probabilities
            # for each sequence separately
            batch_size = tokenization['input_ids'].shape[0]
            
            # This is a bit complex because the logits are for all beam candidates
            # We need to extract the probabilities for the tokens that were actually selected
            # Reshape generated_outputs to match the logits shape for gather operation
            generated_tokens_expanded = outputs.reshape(-1, outputs.size(-1))[:, input_length:].unsqueeze(-1)
            prob_selected = probs.reshape(-1, probs.size(1), probs.size(2))
            prob_selected = prob_selected.gather(-1, generated_tokens_expanded).squeeze(-1)
            
            # Reshape to [batch_size, num_return_seq, seq_len]
            prob_selected = prob_selected.reshape(batch_size, num_return_sequences, -1)
        else:
            # Standard handling for single sequences
            generated_tokens_expanded = outputs[:, input_length:].unsqueeze(-1)
            prob_selected = probs.gather(-1, generated_tokens_expanded).squeeze(-1)
    
    # Decode the generated outputs
    if num_return_sequences > 1:
        # For multiple sequences per batch item
        outputs_decoded = []
        for b in range(outputs.size(0)):  # For each batch item
            batch_outputs = []
            for s in range(num_return_sequences):  # For each generated sequence
                decoded = tokenizer.decode(outputs[b, s, input_length:], skip_special_tokens=True)
                batch_outputs.append(decoded)
            outputs_decoded.append(batch_outputs)
    else:
        # For single sequence per batch item
        outputs_decoded = tokenizer.batch_decode(outputs[:, input_length:], skip_special_tokens=True)

    return outputs_decoded, logits_tensor if output_logits else None, tokenization["input_ids"], generated_outputs


def inject_references_to_messages(
    messages,
    references,
):

    messages = copy.deepcopy(messages)

    for j, batch_references in enumerate(references):
        system = f"""You have been provided with a set of responses from various open-source models to the latest user query. Your task is to synthesize these responses into a single, high-quality response. It is crucial to critically evaluate the information provided in these responses, recognizing that some of it may be biased or incorrect. Your response should not simply replicate the given answers but should offer a refined, accurate, and comprehensive reply to the instruction. Ensure your response is well-structured, coherent, and adheres to the highest standards of accuracy and reliability.

Responses from models:"""
        for i, reference in enumerate(batch_references):

            system += f"\n{i+1}. {reference}"

        if messages[j][0]["role"] == "system":

            messages[j][0]["content"] += "\n\n" + system

        else:

            messages[j] = [{"role": "system", "content": system}] + messages[j]

    return messages


def generate_with_references(
    model,
    tokenizer,
    messages,
    references=[],
    max_tokens=2048,
    temperature=0.7,
    top_k=50,
    top_p=0.95,
    generate_fn=generate_together,
    output_logits=False,
    device='cuda',
    num_beams=1,
    num_return_sequences=1,
    diversity_penalty=0.0,
    num_beam_groups=1,
):

    if len(references) > 0:

        messages = inject_references_to_messages(messages, references)

    return generate_fn(
        model=model,
        tokenizer=tokenizer,
        messages=messages,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        max_tokens=max_tokens,
        output_logits=output_logits,
        device=device,
        num_beams=num_beams,
        num_return_sequences=num_return_sequences,
        diversity_penalty=diversity_penalty,
        num_beam_groups=num_beam_groups,
    )
