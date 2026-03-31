"""
Download QA datasets for NanoMSA training.

Week 1: TriviaQA only (ultra-minimal pilot)
Future: MS MARCO, Natural Questions

Usage:
    python data/download_datasets.py --dataset trivia_qa --output_dir data/raw
"""

import argparse
import json
import os
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm


def download_trivia_qa(output_dir: str):
    """Download TriviaQA dataset (rc.wikipedia split)."""
    print("Downloading TriviaQA (rc.wikipedia)...")

    dataset = load_dataset('trivia_qa', 'rc.wikipedia')

    output_path = Path(output_dir) / "trivia_qa"
    output_path.mkdir(parents=True, exist_ok=True)

    # Save splits
    for split_name in ['train', 'validation', 'test']:
        if split_name not in dataset:
            print(f"  Skipping {split_name} (not available)")
            continue

        split_data = dataset[split_name]
        print(f"  Processing {split_name}: {len(split_data)} samples")

        output_file = output_path / f"{split_name}.jsonl"

        with open(output_file, 'w', encoding='utf-8') as f:
            for idx, example in enumerate(tqdm(split_data, desc=f"Saving {split_name}")):
                # Extract key fields
                item = {
                    'id': f"trivia_qa_{split_name}_{idx}",
                    'question': example['question'],
                    'answer': example['answer']['value'],  # Primary answer
                    'answer_aliases': example['answer']['aliases'],  # Alternative forms
                    'entity_pages': example.get('entity_pages', []),  # Wikipedia evidence
                    'search_results': example.get('search_results', []),  # Search snippets
                    'source': 'trivia_qa'
                }

                f.write(json.dumps(item, ensure_ascii=False) + '\n')

        print(f"  Saved to {output_file}")

    # Print statistics
    train_size = len(dataset['train']) if 'train' in dataset else 0
    val_size = len(dataset['validation']) if 'validation' in dataset else 0
    test_size = len(dataset.get('test', [])) if 'test' in dataset else 0

    print(f"\nTriviaQA download complete:")
    print(f"  Train: {train_size:,} samples")
    print(f"  Validation: {val_size:,} samples")
    print(f"  Test: {test_size:,} samples")
    print(f"  Total: {train_size + val_size + test_size:,} samples")

    return output_path


def download_ms_marco(output_dir: str):
    """Download MS MARCO dataset (future use)."""
    print("Downloading MS MARCO...")
    # TODO: Implement for Phase 2
    raise NotImplementedError("MS MARCO download not yet implemented (Phase 2)")


def download_natural_questions(output_dir: str):
    """Download Natural Questions dataset (future use)."""
    print("Downloading Natural Questions...")
    # TODO: Implement for Phase 2
    raise NotImplementedError("Natural Questions download not yet implemented (Phase 2)")


def main():
    parser = argparse.ArgumentParser(description="Download QA datasets")
    parser.add_argument(
        '--dataset',
        type=str,
        default='trivia_qa',
        choices=['trivia_qa', 'ms_marco', 'natural_questions', 'all'],
        help='Dataset to download (default: trivia_qa for Week 1)'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='data/raw',
        help='Output directory for raw datasets'
    )

    args = parser.parse_args()

    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # Download requested dataset
    if args.dataset == 'trivia_qa':
        download_trivia_qa(args.output_dir)
    elif args.dataset == 'ms_marco':
        download_ms_marco(args.output_dir)
    elif args.dataset == 'natural_questions':
        download_natural_questions(args.output_dir)
    elif args.dataset == 'all':
        download_trivia_qa(args.output_dir)
        try:
            download_ms_marco(args.output_dir)
        except NotImplementedError:
            print("\nSkipping MS MARCO (not implemented)")
        try:
            download_natural_questions(args.output_dir)
        except NotImplementedError:
            print("\nSkipping Natural Questions (not implemented)")

    print("\n✓ Download complete!")


if __name__ == '__main__':
    main()
