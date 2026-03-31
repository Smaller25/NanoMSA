"""
Inspect preprocessed QA data.

Usage:
    python scripts/inspect_data.py data/processed/trivia_qa_train_1k.jsonl
"""

import argparse
import json
from pathlib import Path
from collections import Counter


def analyze_dataset(file_path: Path, n_samples: int = 5):
    """Analyze and display dataset statistics."""
    print(f"Analyzing: {file_path}")
    print("=" * 80)

    samples = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            samples.append(json.loads(line))

    print(f"\nDataset Statistics:")
    print(f"  Total samples: {len(samples):,}")

    # Token statistics
    query_tokens = [s['query_tokens'] for s in samples]
    answer_tokens = [s['answer_tokens'] for s in samples]
    context_tokens = [s['context_tokens'] for s in samples]
    total_tokens = [s['total_tokens'] for s in samples]

    print(f"\nToken Statistics:")
    print(f"  Query tokens:")
    print(f"    Mean: {sum(query_tokens) / len(query_tokens):.1f}")
    print(f"    Min: {min(query_tokens)}, Max: {max(query_tokens)}")
    print(f"  Answer tokens:")
    print(f"    Mean: {sum(answer_tokens) / len(answer_tokens):.1f}")
    print(f"    Min: {min(answer_tokens)}, Max: {max(answer_tokens)}")
    print(f"  Context tokens:")
    print(f"    Mean: {sum(context_tokens) / len(context_tokens):.1f}")
    print(f"    Min: {min(context_tokens)}, Max: {max(context_tokens)}")
    print(f"  Total tokens:")
    print(f"    Sum: {sum(total_tokens):,}")
    print(f"    Mean: {sum(total_tokens) / len(total_tokens):.1f}")

    # Source distribution
    sources = Counter(s['source'] for s in samples)
    print(f"\nSource Distribution:")
    for source, count in sources.most_common():
        print(f"  {source}: {count:,} ({count / len(samples) * 100:.1f}%)")

    # Sample examples
    print(f"\n{'=' * 80}")
    print(f"Sample Examples (first {n_samples}):")
    print('=' * 80)

    for i, sample in enumerate(samples[:n_samples]):
        print(f"\nExample {i + 1}:")
        print(f"  ID: {sample['id']}")
        print(f"  Query: {sample['query'][:200]}{'...' if len(sample['query']) > 200 else ''}")
        print(f"  Answer: {sample['answer']}")
        if sample.get('answer_aliases'):
            print(f"  Aliases: {', '.join(sample['answer_aliases'][:5])}")
        print(f"  Tokens: Q={sample['query_tokens']}, A={sample['answer_tokens']}, "
              f"C={sample['context_tokens']}")
        if sample.get('context'):
            context_preview = sample['context'][:150].replace('\n', ' ')
            print(f"  Context: {context_preview}...")
        print("-" * 80)


def main():
    parser = argparse.ArgumentParser(description="Inspect preprocessed QA data")
    parser.add_argument('file', type=str, help='Path to .jsonl file')
    parser.add_argument('-n', '--n_samples', type=int, default=5,
                        help='Number of sample examples to show')

    args = parser.parse_args()

    file_path = Path(args.file)
    if not file_path.exists():
        print(f"Error: File not found: {file_path}")
        return

    analyze_dataset(file_path, args.n_samples)


if __name__ == '__main__':
    main()
