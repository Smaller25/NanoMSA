"""
Preprocess QA datasets into training format.

Extracts query-answer pairs and prepares them for long-context assembly.

Output format:
{
    "id": "trivia_qa_train_0",
    "query": "What is the capital of France?",
    "answer": "Paris",
    "context": "Evidence text from Wikipedia...",
    "source": "trivia_qa",
    "answer_aliases": ["Paris", "paris"],
    "query_tokens": 8,
    "answer_tokens": 2,
    "context_tokens": 150
}

Usage:
    python data/prepare_qa_datasets.py \\
        --input_dir data/raw/trivia_qa \\
        --output_file data/processed/trivia_qa_train.jsonl \\
        --split train \\
        --max_samples 1000  # For pilot testing
"""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

from tqdm import tqdm
import tiktoken


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    """Count tokens using tiktoken (approximate for BPE)."""
    try:
        encoding = tiktoken.get_encoding(encoding_name)
        return len(encoding.encode(text))
    except Exception:
        # Fallback: rough estimate
        return len(text.split())


def clean_text(text: str) -> str:
    """Clean text for training."""
    # Remove multiple spaces
    text = re.sub(r'\s+', ' ', text)
    # Remove leading/trailing whitespace
    text = text.strip()
    return text


def extract_context_from_evidence(entity_pages, max_tokens: int = 500) -> str:
    """
    Extract context from Wikipedia evidence pages.

    Args:
        entity_pages: Can be either:
            - Dict with keys ['title', 'wiki_context', ...] containing lists (TriviaQA format)
            - List of dicts (legacy format)
        max_tokens: Maximum tokens to include

    Returns:
        Concatenated context string
    """
    if not entity_pages:
        return ""

    contexts = []
    total_tokens = 0

    # Handle TriviaQA columnar format: Dict[List]
    if isinstance(entity_pages, dict):
        titles = entity_pages.get('title', [])
        wiki_texts = entity_pages.get('wiki_context', [])

        # Ensure both are lists
        if isinstance(titles, str):
            titles = [titles]
        if isinstance(wiki_texts, str):
            wiki_texts = [wiki_texts]

        # Zip together
        for title, wiki_text in zip(titles, wiki_texts):
            if not wiki_text or not isinstance(wiki_text, str):
                continue

            # Clean text
            wiki_text = clean_text(wiki_text)

            # Count tokens
            page_text = f"# {title}\n\n{wiki_text}"
            page_tokens = count_tokens(page_text)

            if total_tokens + page_tokens > max_tokens:
                # Truncate to fit
                remaining = max_tokens - total_tokens
                if remaining > 50:  # Only add if reasonable amount left
                    try:
                        encoding = tiktoken.get_encoding("cl100k_base")
                        tokens = encoding.encode(page_text)[:remaining]
                        page_text = encoding.decode(tokens)
                        contexts.append(page_text)
                    except Exception:
                        pass
                break

            contexts.append(page_text)
            total_tokens += page_tokens

    # Handle legacy List[Dict] format
    elif isinstance(entity_pages, list):
        for page in entity_pages:
            if not isinstance(page, dict):
                continue

            # Extract title and text
            title = page.get('title', '')
            wiki_text = page.get('wiki_context', '')

            if not wiki_text:
                continue

            # Clean text
            wiki_text = clean_text(wiki_text)

            # Count tokens
            page_text = f"# {title}\n\n{wiki_text}"
            page_tokens = count_tokens(page_text)

            if total_tokens + page_tokens > max_tokens:
                # Truncate to fit
                remaining = max_tokens - total_tokens
                if remaining > 50:
                    try:
                        encoding = tiktoken.get_encoding("cl100k_base")
                        tokens = encoding.encode(page_text)[:remaining]
                        page_text = encoding.decode(tokens)
                        contexts.append(page_text)
                    except Exception:
                        pass
                break

            contexts.append(page_text)
            total_tokens += page_tokens

    return "\n\n".join(contexts)


def process_trivia_qa_sample(sample: Dict, include_context: bool = True) -> Optional[Dict]:
    """Process a single TriviaQA sample into QA format."""
    try:
        question = clean_text(sample['question'])
        answer = clean_text(sample['answer'])
        answer_aliases = sample.get('answer_aliases', [])

        # Ensure answer is in aliases
        if answer not in answer_aliases:
            answer_aliases = [answer] + answer_aliases

        # Extract context from evidence
        context = ""
        if include_context:
            entity_pages = sample.get('entity_pages', [])
            context = extract_context_from_evidence(entity_pages, max_tokens=500)

        # Count tokens
        query_tokens = count_tokens(question)
        answer_tokens = count_tokens(answer)
        context_tokens = count_tokens(context) if context else 0

        return {
            'id': sample['id'],
            'query': question,
            'answer': answer,
            'answer_aliases': answer_aliases,
            'context': context,
            'source': sample.get('source', 'trivia_qa'),
            'query_tokens': query_tokens,
            'answer_tokens': answer_tokens,
            'context_tokens': context_tokens,
            'total_tokens': query_tokens + answer_tokens + context_tokens
        }

    except Exception as e:
        print(f"Error processing sample {sample.get('id', 'unknown')}: {e}")
        return None


def filter_sample(sample: Dict, min_query_tokens: int = 5, max_query_tokens: int = 100,
                   min_answer_tokens: int = 1, max_answer_tokens: int = 50) -> bool:
    """Filter out low-quality samples."""
    # Query length checks
    if sample['query_tokens'] < min_query_tokens or sample['query_tokens'] > max_query_tokens:
        return False

    # Answer length checks
    if sample['answer_tokens'] < min_answer_tokens or sample['answer_tokens'] > max_answer_tokens:
        return False

    # Basic quality checks
    if not sample['query'] or not sample['answer']:
        return False

    # Check if answer is too generic
    generic_answers = {'yes', 'no', 'unknown', 'n/a', 'none', 'unclear'}
    if sample['answer'].lower().strip() in generic_answers:
        return False

    return True


def process_dataset(
    input_file: Path,
    output_file: Path,
    max_samples: Optional[int] = None,
    include_context: bool = True,
    apply_filters: bool = True
) -> None:
    """Process a dataset file."""
    print(f"Processing {input_file}...")

    processed = []
    filtered_count = 0

    with open(input_file, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Processing samples"):
            if max_samples and len(processed) >= max_samples:
                break

            sample = json.loads(line)
            processed_sample = process_trivia_qa_sample(sample, include_context=include_context)

            if processed_sample is None:
                continue

            # Apply filters
            if apply_filters and not filter_sample(processed_sample):
                filtered_count += 1
                continue

            processed.append(processed_sample)

    # Save processed data
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w', encoding='utf-8') as f:
        for item in processed:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    # Statistics
    total_tokens = sum(s['total_tokens'] for s in processed)
    avg_tokens = total_tokens / len(processed) if processed else 0

    print(f"\nProcessing complete:")
    print(f"  Total samples: {len(processed):,}")
    print(f"  Filtered out: {filtered_count:,}")
    print(f"  Total tokens: {total_tokens:,}")
    print(f"  Average tokens/sample: {avg_tokens:.1f}")
    print(f"  Saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Preprocess QA datasets")
    parser.add_argument(
        '--input_dir',
        type=str,
        required=True,
        help='Input directory containing raw .jsonl files'
    )
    parser.add_argument(
        '--output_file',
        type=str,
        required=True,
        help='Output file for processed data'
    )
    parser.add_argument(
        '--split',
        type=str,
        default='train',
        choices=['train', 'validation', 'test'],
        help='Dataset split to process'
    )
    parser.add_argument(
        '--max_samples',
        type=int,
        default=None,
        help='Maximum samples to process (for testing)'
    )
    parser.add_argument(
        '--no_context',
        action='store_true',
        help='Exclude evidence context (only Q&A pairs)'
    )
    parser.add_argument(
        '--no_filters',
        action='store_true',
        help='Disable quality filters'
    )

    args = parser.parse_args()

    # Construct input file path
    input_file = Path(args.input_dir) / f"{args.split}.jsonl"

    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")

    output_file = Path(args.output_file)

    # Process dataset
    process_dataset(
        input_file=input_file,
        output_file=output_file,
        max_samples=args.max_samples,
        include_context=not args.no_context,
        apply_filters=not args.no_filters
    )

    print("\n✓ Preprocessing complete!")


if __name__ == '__main__':
    main()
