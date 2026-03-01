"""
Evaluate ordering accuracy and average score from evaluation log.

Reads the log.json produced by eval.py and computes:
  - Ordering accuracy (whether scores are monotonically increasing)
  - Average score based on the scoring function
"""

import json
import argparse


def compute_eval_ratio(json_file_path):
    """
    Compute evaluation ratio metrics from a JSON log file.

    Args:
        json_file_path: Path to the JSON log file produced by eval.py

    Returns:
        Dictionary with evaluation metrics:
        - n_total_logs: Total number of log entries
        - n_valid: Number of valid entries with complete scores
        - n_correct: Number of entries with correctly ordered scores
        - accuracy: Ordering accuracy (n_correct / n_valid)
        - avg_score: Average score across valid entries
    """
    with open(json_file_path, 'r') as file:
        json_dict = json.load(file)
        dicts = json_dict['log']

    right = 0
    total = 0
    sum_score = 0
    img_num = len(dicts[0]['sample']['scores'])

    if img_num == 3:
        def get_score(a):
            return a[0] - a[2] + abs(a[1] - 0.5 * (a[0] + a[2]))
    elif img_num == 2:
        def get_score(a):
            return a[0] - a[1]
    else:
        raise ValueError(f"Unsupported img_num: {img_num}. Expected 2 or 3.")

    for entry in dicts:
        scores = entry['sample']['scores']
        if scores is not None and len(scores) == img_num:
            if img_num == 2:
                if scores[0] < scores[1]:
                    right += 1
            elif img_num == 3:
                if scores[0] < scores[1] and scores[1] < scores[2]:
                    right += 1
            sum_score += get_score(scores)
            total += 1

    accuracy = right / total if total > 0 else 0.0
    avg_score = sum_score / total if total > 0 else 0.0

    results = {
        'n_total_logs': len(dicts),
        'n_valid': total,
        'n_correct': right,
        'accuracy': accuracy,
        'avg_score': avg_score,
    }
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Compute ordering accuracy and average score from evaluation log."
    )
    parser.add_argument(
        'json_file',
        type=str,
        help="Path to the log.json file produced by eval.py."
    )
    args = parser.parse_args()

    results = compute_eval_ratio(args.json_file)
    print(f"Total\tValid\tCorrect\tAccuracy\tAvg Score")
    print(f"{results['n_total_logs']}\t{results['n_valid']}\t{results['n_correct']}\t{results['accuracy']:.2f}\t\t{results['avg_score']:.2f}")


if __name__ == "__main__":
    main()
