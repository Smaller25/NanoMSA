"""
Inspect raw TriviaQA data structure to understand the format.
"""

import json
import sys

def inspect_sample(file_path, sample_idx=0):
    """Inspect a specific sample from the raw data."""
    with open(file_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i == sample_idx:
                sample = json.loads(line)
                print("=" * 80)
                print(f"Sample {sample_idx} structure:")
                print("=" * 80)
                print(f"\nKeys: {list(sample.keys())}")

                for key, value in sample.items():
                    print(f"\n{key}:")
                    print(f"  Type: {type(value)}")
                    if isinstance(value, (list, dict)):
                        print(f"  Length/Keys: {len(value)}")
                        if isinstance(value, list) and len(value) > 0:
                            print(f"  First item type: {type(value[0])}")
                            print(f"  First item: {value[0]}")
                        elif isinstance(value, dict):
                            print(f"  Dict keys: {list(value.keys())}")
                            print(f"  Sample values: {dict(list(value.items())[:2])}")
                    else:
                        print(f"  Value: {str(value)[:200]}")

                return sample

    return None

if __name__ == '__main__':
    file_path = sys.argv[1] if len(sys.argv) > 1 else 'data/raw/trivia_qa/train.jsonl'

    # Check multiple samples
    print("Inspecting first sample (0)...")
    sample = inspect_sample(file_path, 0)

    print("\n\n" + "=" * 80)
    print("Inspecting problematic sample area (61884)...")
    print("=" * 80)
    sample = inspect_sample(file_path, 61884)
