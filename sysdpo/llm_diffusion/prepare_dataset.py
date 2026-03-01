#!/usr/bin/env python
"""
Dataset preparation script for LLM + Diffusion SysDPO training.

This script converts raw evaluation data into a training dataset format.
It processes preference pairs and generates the CSV format required for training.
"""

import argparse
import csv
import json
import os
import re
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from sysdpo.llm_diffusion.sysdiffusion import parse_output

def calculate_score(scores: List[float]) -> float:
    """
    Calculate a single score from multiple attribute scores.
    
    For progressive attributes (minus, neutral, plus), this computes:
    score = score_minus - score_plus + abs(score_neutral - 0.5 * (score_minus + score_plus))
    """
    return scores[0] - scores[2] + abs(scores[1] - 0.5 * (scores[0] + scores[2]))


def load_dataset(dataset_file: str) -> List[Dict]:
    """
    Load evaluation data from JSON file.
    
    Expected format: JSON file with 'log' key containing list of dictionaries.
    Each dictionary should have:
    - 'prompt': user instruction
    - 'sample_X': samples with 'lm_output', 'scores', 'img' fields
    - 'attribute': attribute name (e.g., 'anger', 'happiness')
    """
    with open(dataset_file, 'r') as f:
        data = json.load(f)
    
    if isinstance(data, dict) and 'log' in data:
        return data['log']
    elif isinstance(data, list):
        return data
    else:
        raise ValueError(f"Unknown data format in {dataset_file}")


def create_preference_pairs(sample_data: Dict, exclude_test: Optional[List[str]] = None) -> List[Dict]:
    """
    Create preference pairs from evaluation samples.
    
    Args:
        sample_data: Dictionary with prompt, samples, and attribute
        exclude_test: List of prompts to exclude (test set)
    
    Returns:
        List of preference pair dictionaries ready for CSV
    """
    if exclude_test and sample_data.get('prompt') in exclude_test:
        return []
    
    pairs = []
    samples = [k for k in sample_data.keys() if k.startswith('sample_')]
    
    if len(samples) < 2:
        return []
    
    # Create all pairs of samples
    import itertools
    all_pairs = list(itertools.combinations(samples, 2))
    
    for pair in all_pairs:
        sample_0 = sample_data[pair[0]]
        sample_1 = sample_data[pair[1]]
        
        # Parse LLM outputs to get captions
        captions_0 = parse_output(sample_0['lm_output'], img_num=3)
        captions_1 = parse_output(sample_1['lm_output'], img_num=3)
        
        # Calculate scores
        score_0 = calculate_score(sample_0['scores'])
        score_1 = calculate_score(sample_1['scores'])
        
        # Determine winner/loser
        if score_0 < score_1:  # Lower score is better for some attributes
            winner, loser = sample_0, sample_1
            winner_captions, loser_captions = captions_0, captions_1
            winner_img, loser_img = sample_0['img'], sample_1['img']
            win_score, lose_score = score_0, score_1
            win_lm_output, lose_lm_output = sample_0['lm_output'], sample_1['lm_output']
        else:
            winner, loser = sample_1, sample_0
            winner_captions, loser_captions = captions_1, captions_0
            winner_img, loser_img = sample_1['img'], sample_0['img']
            win_score, lose_score = score_1, score_0
            win_lm_output, lose_lm_output = sample_1['lm_output'], sample_0['lm_output']
        
        # Build preference pair dictionary
        attribute = sample_data.get('attribute', 'unknown')
        pair_dict = {
            'user_prompt': sample_data['prompt'],
            'lm_output_w': win_lm_output,
            'lm_output_l': lose_lm_output,
            'img_w_0': f"{winner_img}_0",
            'img_w_1': f"{winner_img}_1",
            'img_w_2': f"{winner_img}_2",
            'img_l_0': f"{loser_img}_0",
            'img_l_1': f"{loser_img}_1",
            'img_l_2': f"{loser_img}_2",
            'score_w': win_score,
            'score_l': lose_score,
        }
        
        pair_dict.update({
            'caption_w_0': f"{winner_captions[0]}",
            'caption_w_1': f"{winner_captions[1]}",
            'caption_w_2': f"{winner_captions[2]}",
            'caption_l_0': f"{loser_captions[0]}",
            'caption_l_1': f"{loser_captions[1]}",
            'caption_l_2': f"{loser_captions[2]}",
        })
        
        pairs.append(pair_dict)
    
    return pairs


def save_dataset_csv(pairs: List[Dict], output_path: str):
    """Save preference pairs to CSV file."""
    if not pairs:
        print("Warning: No preference pairs to save!")
        return
    
    # Get all unique keys from all pairs
    fieldnames = set()
    for pair in pairs:
        fieldnames.update(pair.keys())
    fieldnames = sorted(list(fieldnames))
    
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(pairs)
    
    print(f"Saved {len(pairs)} preference pairs to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare dataset for LLM + Diffusion SysDPO training"
    )
    
    parser.add_argument(
        "--dataset_file",
        type=str,
        required=True,
        help="Path to dataset JSON file (with 'log' key or list of samples)"
    )
    
    parser.add_argument(
        "--output_csv",
        type=str,
        required=True,
        help="Output CSV file path"
    )
    
    parser.add_argument(
        "--test_prompts_file",
        type=str,
        default=None,
        help="Optional: JSON file with test prompts to exclude (should have 'log' key)"
    )
    
    parser.add_argument(
        "--min_score_diff",
        type=float,
        default=0.0,
        help="Minimum score difference to include pair (default: 0.0, include all)"
    )
    
    args = parser.parse_args()
    
    # Load test prompts to exclude (if provided)
    test_prompts = []
    if args.test_prompts_file:
        with open(args.test_prompts_file, 'r') as f:
            test_data = json.load(f)
            if isinstance(test_data, dict) and 'log' in test_data:
                test_prompts = [d['prompt'] for d in test_data['log']]
            elif isinstance(test_data, list):
                test_prompts = [d.get('prompt', '') for d in test_data]
    
    # Load evaluation data
    print(f"Loading dataset from {args.dataset_file}...")
    dataset_data = load_dataset(args.dataset_file)
    print(f"Loaded {len(dataset_data)} samples")
    
    # Create preference pairs
    print("Creating preference pairs...")
    all_pairs = []
    for sample_data in dataset_data:
        pairs = create_preference_pairs(sample_data, exclude_test=test_prompts)
        
        # Filter by minimum score difference
        if args.min_score_diff > 0:
            pairs = [p for p in pairs if abs(p['score_w'] - p['score_l']) >= args.min_score_diff]
        
        all_pairs.extend(pairs)
    
    print(f"Created {len(all_pairs)} preference pairs")
    
    # Save to CSV
    save_dataset_csv(all_pairs, args.output_csv)
    
    print("\nDataset preparation complete!")
    print(f"Output: {args.output_csv}")
    print(f"Total pairs: {len(all_pairs)}")


if __name__ == "__main__":
    main()

