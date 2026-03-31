#!/bin/bash
# Quick start guide for NanoMSA Week 1

set -e  # Exit on error

echo "=== NanoMSA Quick Start Guide ==="
echo ""
echo "Week 1 Tasks:"
echo "1. Download TriviaQA dataset"
echo "2. Preprocess into QA pairs"
echo "3. Test MSA attention module"
echo ""

# Check if in correct directory
if [ ! -f "requirements.txt" ]; then
    echo "Error: Run this script from the NanoMSA root directory"
    exit 1
fi

# Step 1: Install dependencies
echo "Step 1: Installing dependencies..."
echo "Run: pip install -r requirements.txt"
echo "(Skip if already installed)"
echo ""

# Step 2: Download TriviaQA (pilot - 1000 samples)
echo "Step 2: Download TriviaQA pilot data..."
echo "Run:"
echo "  python data/download_datasets.py --dataset trivia_qa --output_dir data/raw"
echo ""

# Step 3: Preprocess data
echo "Step 3: Preprocess into QA pairs (1K samples for testing)..."
echo "Run:"
echo "  python data/prepare_qa_datasets.py \\"
echo "    --input_dir data/raw/trivia_qa \\"
echo "    --output_file data/processed/trivia_qa_train_1k.jsonl \\"
echo "    --split train \\"
echo "    --max_samples 1000"
echo ""

# Step 4: Test MSA module
echo "Step 4: Test MSA attention module..."
echo "Run:"
echo "  python -m pytest tests/test_msa_attention.py -v"
echo ""

# Step 5: Inspect data
echo "Step 5: Inspect processed data..."
echo "Run:"
echo "  python scripts/inspect_data.py data/processed/trivia_qa_train_1k.jsonl"
echo ""

echo "=== Next Steps ==="
echo "Week 2: Implement long-context assembly and training script"
echo "Week 3-4: Stage 2 training (QA + MSA)"
echo ""

echo "For full instructions, see README.md"
