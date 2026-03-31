"""
Create long-context training sequences for QA task.

Assembles multiple QA pairs into 8K-16K token sequences while:
1. Tracking document boundaries (for Document-wise RoPE)
2. Recording answer positions (for evaluation)
3. Adding distractor text (optional, for harder retrieval)

Output format:
{
    "id": "train_seq_0",
    "tokens": [101, 2054, ...],  # BPE token IDs
    "doc_ids": [0, 0, 0, 1, 1, ...],  # Document ID per token
    "qa_pairs": [
        {
            "query_start": 0,
            "query_end": 10,
            "answer_start": 500,
            "answer_end": 502,
            "original_id": "trivia_qa_train_0"
        }
    ],
    "length": 8192
}

Usage:
    # Basic (8K sequences, 2-3 QA pairs each)
    python data/create_long_context_qa.py \
        --input data/processed/trivia_qa_train.jsonl \
        --output data/training/trivia_qa_8k.jsonl \
        --target_length 8192 \
        --qa_per_seq 2

    # Long context (16K sequences, 4-5 QA pairs)
    python data/create_long_context_qa.py \
        --input data/processed/trivia_qa_train.jsonl \
        --output data/training/trivia_qa_16k.jsonl \
        --target_length 16384 \
        --qa_per_seq 4
"""

import argparse
import json
import random
from pathlib import Path
from typing import List, Dict, Tuple
from tqdm import tqdm

try:
    import tiktoken
    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False
    print("Warning: tiktoken not available, using word-based approximation")


# Special tokens
DOC_START_TOKEN = "<|doc_start|>"
DOC_END_TOKEN = "<|doc_end|>"
QUERY_START_TOKEN = "<|query|>"
ANSWER_START_TOKEN = "<|answer|>"


def count_tokens(text: str) -> int:
    """Count tokens in text."""
    if TIKTOKEN_AVAILABLE:
        encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))
    else:
        # Rough approximation
        return len(text.split())


def tokenize_text(text: str) -> List[int]:
    """Tokenize text to token IDs (placeholder for now)."""
    if TIKTOKEN_AVAILABLE:
        encoding = tiktoken.get_encoding("cl100k_base")
        return encoding.encode(text)
    else:
        # Placeholder: return fake IDs
        return list(range(len(text.split())))


def format_qa_document(qa_sample: Dict, include_context: bool = True) -> str:
    """
    Format a QA sample as a document.

    Format:
        <|doc_start|>
        Context: [evidence text]

        <|query|> Question: [question]
        <|answer|> Answer: [answer]
        <|doc_end|>
    """
    parts = [DOC_START_TOKEN]

    # Add context if available
    if include_context and qa_sample.get('context'):
        context = qa_sample['context']
        parts.append(f"Context: {context}")
        parts.append("")  # Blank line

    # Query
    query = qa_sample['query']
    parts.append(f"{QUERY_START_TOKEN} Question: {query}")

    # Answer
    answer = qa_sample['answer']
    parts.append(f"{ANSWER_START_TOKEN} Answer: {answer}")

    parts.append(DOC_END_TOKEN)

    return "\n".join(parts)


def create_sequence(
    qa_samples: List[Dict],
    target_length: int,
    include_context: bool = True,
    shuffle_order: bool = False
) -> Dict:
    """
    Create a training sequence from multiple QA samples.

    Args:
        qa_samples: List of QA samples to pack
        target_length: Target sequence length in tokens
        include_context: Whether to include evidence context
        shuffle_order: Randomly shuffle QA order (for harder retrieval)

    Returns:
        Sequence dict with tokens, doc_ids, and qa_pairs metadata
    """
    if shuffle_order:
        qa_samples = random.sample(qa_samples, len(qa_samples))

    # Build full text with document boundaries
    documents = []
    qa_metadata = []
    current_pos = 0

    for doc_idx, qa_sample in enumerate(qa_samples):
        # Format as document
        doc_text = format_qa_document(qa_sample, include_context)

        # Track positions
        doc_tokens = tokenize_text(doc_text)
        doc_length = len(doc_tokens)

        # Find query and answer positions (approximate)
        # For now, we'll compute offsets based on text structure
        query_marker_pos = doc_text.find(QUERY_START_TOKEN)
        answer_marker_pos = doc_text.find(ANSWER_START_TOKEN)

        # Estimate token positions (rough)
        query_start = current_pos + count_tokens(doc_text[:query_marker_pos])
        answer_start = current_pos + count_tokens(doc_text[:answer_marker_pos])

        qa_metadata.append({
            'doc_id': doc_idx,
            'query_start': query_start,
            'answer_start': answer_start,
            'original_id': qa_sample['id'],
            'query_text': qa_sample['query'],
            'answer_text': qa_sample['answer']
        })

        documents.append({
            'text': doc_text,
            'tokens': doc_tokens,
            'doc_id': doc_idx,
            'start_pos': current_pos,
            'length': doc_length
        })

        current_pos += doc_length

    # Concatenate all documents
    full_tokens = []
    doc_ids = []

    for doc in documents:
        full_tokens.extend(doc['tokens'])
        doc_ids.extend([doc['doc_id']] * doc['length'])

    # Truncate or pad to target length
    if len(full_tokens) > target_length:
        full_tokens = full_tokens[:target_length]
        doc_ids = doc_ids[:target_length]
    elif len(full_tokens) < target_length:
        # Pad with zeros (will be masked during training)
        padding = target_length - len(full_tokens)
        full_tokens.extend([0] * padding)
        doc_ids.extend([-1] * padding)  # -1 for padding

    return {
        'tokens': full_tokens,
        'doc_ids': doc_ids,
        'qa_pairs': qa_metadata,
        'length': len(full_tokens),
        'num_documents': len(documents)
    }


def load_qa_samples(input_file: Path) -> List[Dict]:
    """Load preprocessed QA samples."""
    samples = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            samples.append(json.loads(line))
    return samples


def create_training_sequences(
    qa_samples: List[Dict],
    target_length: int,
    qa_per_seq: int,
    include_context: bool = True,
    shuffle_order: bool = False
) -> List[Dict]:
    """
    Create training sequences by packing QA samples.

    Args:
        qa_samples: All QA samples
        target_length: Target sequence length (e.g., 8192)
        qa_per_seq: Number of QA pairs per sequence (e.g., 2-3)
        include_context: Include evidence context
        shuffle_order: Shuffle QA order within sequences

    Returns:
        List of training sequences
    """
    sequences = []

    # Group QA samples into batches
    for i in range(0, len(qa_samples), qa_per_seq):
        batch = qa_samples[i:i + qa_per_seq]

        if len(batch) < qa_per_seq:
            # Skip incomplete batches
            continue

        # Create sequence
        seq = create_sequence(
            batch,
            target_length=target_length,
            include_context=include_context,
            shuffle_order=shuffle_order
        )

        seq['id'] = f"train_seq_{i // qa_per_seq}"
        sequences.append(seq)

    return sequences


def main():
    parser = argparse.ArgumentParser(description="Create long-context QA training sequences")
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Input file (preprocessed QA samples .jsonl)'
    )
    parser.add_argument(
        '--output',
        type=str,
        required=True,
        help='Output file (.jsonl)'
    )
    parser.add_argument(
        '--target_length',
        type=int,
        default=8192,
        help='Target sequence length in tokens (default: 8192)'
    )
    parser.add_argument(
        '--qa_per_seq',
        type=int,
        default=2,
        help='Number of QA pairs per sequence (default: 2)'
    )
    parser.add_argument(
        '--max_sequences',
        type=int,
        default=None,
        help='Maximum number of sequences to create (for testing)'
    )
    parser.add_argument(
        '--no_context',
        action='store_true',
        help='Exclude evidence context (only Q&A)'
    )
    parser.add_argument(
        '--shuffle',
        action='store_true',
        help='Shuffle QA order within sequences'
    )

    args = parser.parse_args()

    print(f"Loading QA samples from {args.input}...")
    qa_samples = load_qa_samples(Path(args.input))
    print(f"  Loaded {len(qa_samples):,} samples")

    # Limit if max_sequences specified
    if args.max_sequences:
        max_qa = args.max_sequences * args.qa_per_seq
        qa_samples = qa_samples[:max_qa]
        print(f"  Limited to {len(qa_samples):,} samples for {args.max_sequences} sequences")

    print(f"\nCreating sequences:")
    print(f"  Target length: {args.target_length:,} tokens")
    print(f"  QA pairs per sequence: {args.qa_per_seq}")
    print(f"  Include context: {not args.no_context}")
    print(f"  Shuffle order: {args.shuffle}")

    sequences = create_training_sequences(
        qa_samples,
        target_length=args.target_length,
        qa_per_seq=args.qa_per_seq,
        include_context=not args.no_context,
        shuffle_order=args.shuffle
    )

    print(f"\nCreated {len(sequences):,} sequences")

    # Statistics
    total_qa = sum(len(seq['qa_pairs']) for seq in sequences)
    avg_length = sum(seq['length'] for seq in sequences) / len(sequences)

    print(f"  Total QA pairs: {total_qa:,}")
    print(f"  Average sequence length: {avg_length:,.0f} tokens")

    # Save sequences
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        for seq in tqdm(sequences, desc="Saving sequences"):
            f.write(json.dumps(seq) + '\n')

    print(f"\n✓ Saved to {output_path}")

    # Sample output
    print("\n" + "=" * 80)
    print("Sample sequence (first):")
    print("=" * 80)
    sample = sequences[0]
    print(f"ID: {sample['id']}")
    print(f"Length: {sample['length']:,} tokens")
    print(f"Documents: {sample['num_documents']}")
    print(f"QA pairs: {len(sample['qa_pairs'])}")
    print(f"\nQA pairs:")
    for qa in sample['qa_pairs']:
        print(f"  - Q: {qa['query_text'][:80]}...")
        print(f"    A: {qa['answer_text']}")
        print(f"    Positions: query@{qa['query_start']}, answer@{qa['answer_start']}")


if __name__ == '__main__':
    main()
