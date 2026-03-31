"""
Training script for NanoMSA Stage 2: QA + MSA learning.

Features:
- QA instruction tuning (causal language modeling)
- MSA attention with document boundaries
- Document-wise RoPE
- Sparse routing learning

Usage:
    python train/train_qa_msa.py \
        --train_data data/training/trivia_qa_8k.jsonl \
        --val_data data/training/trivia_qa_val.jsonl \
        --output_dir checkpoints/stage2 \
        --config configs/stage2.yaml
"""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# Add parent to path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from configs.msa_config import get_nanomsa_config, MSAConfig
from model.nanomsa_model import NanoMSA, NanoMSAConfig


class QADataset(Dataset):
    """
    Dataset for long-context QA sequences.

    Loads pre-assembled sequences with document boundaries.
    """

    def __init__(self, data_file: str, max_samples: Optional[int] = None, vocab_size: Optional[int] = None):
        self.samples = []
        self.vocab_size = vocab_size

        with open(data_file, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if max_samples and i >= max_samples:
                    break
                self.samples.append(json.loads(line))

        print(f"Loaded {len(self.samples)} sequences from {data_file}")
        if vocab_size:
            print(f"  Clipping tokens to vocab_size={vocab_size}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        """
        Returns:
            {
                'tokens': Tensor[seq_len],
                'doc_ids': Tensor[seq_len],
                'labels': Tensor[seq_len],  # Same as tokens, for causal LM
            }
        """
        sample = self.samples[idx]

        tokens = torch.tensor(sample['tokens'], dtype=torch.long)
        doc_ids = torch.tensor(sample['doc_ids'], dtype=torch.long)

        # Clip tokens to vocabulary size (for test mode with tiny config)
        if hasattr(self, 'vocab_size') and self.vocab_size:
            tokens = torch.clamp(tokens, 0, self.vocab_size - 1)

        # Labels = tokens shifted (handled in loss computation)
        labels = tokens.clone()

        return {
            'tokens': tokens,
            'doc_ids': doc_ids,
            'labels': labels
        }


def collate_fn(batch: List[Dict]) -> Dict:
    """Collate batch of sequences."""
    tokens = torch.stack([b['tokens'] for b in batch])
    doc_ids = torch.stack([b['doc_ids'] for b in batch])
    labels = torch.stack([b['labels'] for b in batch])

    return {
        'tokens': tokens,
        'doc_ids': doc_ids,
        'labels': labels
    }


class SimpleMSAModel(nn.Module):
    """
    Simplified MSA model for testing data pipeline.

    TODO: Replace with full nanochat-based model.
    """

    def __init__(self, config: MSAConfig):
        super().__init__()
        self.config = config

        # Token embeddings
        self.token_emb = nn.Embedding(config.vocab_size, config.n_embd)

        # Transformer layers (placeholder - use MSA attention)
        # TODO: Implement full transformer with MSACausalSelfAttention
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=config.n_embd,
                nhead=config.n_head,
                dim_feedforward=config.n_embd * 4,
                dropout=config.dropout,
                batch_first=True
            )
            for _ in range(config.n_layer)
        ])

        # Output head
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

    def forward(self, tokens: torch.Tensor, doc_ids: Optional[torch.Tensor] = None):
        """
        Forward pass.

        Args:
            tokens: [batch, seq_len]
            doc_ids: [batch, seq_len] (optional, for document-wise RoPE)

        Returns:
            logits: [batch, seq_len, vocab_size]
        """
        # Embed tokens
        x = self.token_emb(tokens)

        # Create causal mask
        seq_len = tokens.shape[1]
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=tokens.device),
            diagonal=1
        ).bool()

        # Transformer layers
        for layer in self.layers:
            # TODO: Pass doc_ids to MSA attention layers
            x = layer(x, src_mask=causal_mask)

        # Output
        x = self.ln_f(x)
        logits = self.lm_head(x)

        return logits


def compute_loss(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -1):
    """
    Compute causal language modeling loss.

    Args:
        logits: [batch, seq_len, vocab_size]
        labels: [batch, seq_len]
        ignore_index: Index to ignore (e.g., padding)

    Returns:
        loss: Scalar tensor
    """
    # Shift logits and labels for causal LM
    # Predict token i from tokens 0..i-1
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    # Flatten for cross entropy
    loss = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=ignore_index
    )

    return loss


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float = 1.0
) -> float:
    """Train for one epoch."""
    model.train()
    total_loss = 0
    num_batches = 0

    pbar = tqdm(dataloader, desc="Training")
    for batch in pbar:
        # Move to device
        tokens = batch['tokens'].to(device)
        doc_ids = batch['doc_ids'].to(device)
        labels = batch['labels'].to(device)

        # Forward pass
        logits = model(tokens, doc_ids)

        # Compute loss (ignore padding tokens with doc_id = -1)
        loss = compute_loss(logits, labels, ignore_index=0)  # TODO: proper padding token

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        # Track loss
        total_loss += loss.item()
        num_batches += 1

        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    avg_loss = total_loss / num_batches
    return avg_loss


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device
) -> float:
    """Evaluate on validation set."""
    model.eval()
    total_loss = 0
    num_batches = 0

    for batch in tqdm(dataloader, desc="Evaluating"):
        tokens = batch['tokens'].to(device)
        doc_ids = batch['doc_ids'].to(device)
        labels = batch['labels'].to(device)

        logits = model(tokens, doc_ids)
        loss = compute_loss(logits, labels, ignore_index=0)

        total_loss += loss.item()
        num_batches += 1

    avg_loss = total_loss / num_batches
    return avg_loss


def main():
    parser = argparse.ArgumentParser(description="Train NanoMSA Stage 2")
    parser.add_argument('--train_data', type=str, required=True)
    parser.add_argument('--val_data', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default='checkpoints/stage2')
    parser.add_argument('--config', type=str, default='stage2')
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--learning_rate', type=float, default=1e-5)
    parser.add_argument('--test_mode', action='store_true', help='Test with tiny model & data')

    args = parser.parse_args()

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load config
    if args.test_mode:
        print("⚠️  TEST MODE: Using tiny config")
        from configs.msa_config import get_nanomsa_tiny_config
        config = get_nanomsa_tiny_config()
        config.block_size = 512  # Small for testing
        max_train_samples = 10
        max_val_samples = 5
    else:
        config = get_nanomsa_config(args.config)
        max_train_samples = None
        max_val_samples = None

    print(f"\nConfig:")
    print(f"  Model: {config.n_layer} layers, {config.n_embd} dim")
    print(f"  Context: {config.block_size} tokens")
    print(f"  MSA enabled: {config.msa_enabled}, K={config.msa_k_sparse}")

    # Load datasets
    print(f"\nLoading data...")
    vocab_size = config.vocab_size if args.test_mode else None
    train_dataset = QADataset(args.train_data, max_samples=max_train_samples, vocab_size=vocab_size)

    if args.val_data:
        val_dataset = QADataset(args.val_data, max_samples=max_val_samples, vocab_size=vocab_size)
    else:
        val_dataset = None

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )

    if val_dataset:
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate_fn
        )

    # Create model
    print(f"\nInitializing model...")

    # Convert config to NanoMSAConfig
    if args.test_mode:
        nano_config = NanoMSAConfig(
            sequence_len=config.block_size,
            vocab_size=config.vocab_size,
            n_layer=config.n_layer,
            n_head=config.n_head,
            n_kv_head=config.n_head,
            n_embd=config.n_embd,
            msa_enabled=config.msa_enabled,
            msa_k_sparse=config.msa_k_sparse,
        )
    else:
        nano_config = NanoMSAConfig(
            sequence_len=config.block_size,
            vocab_size=config.vocab_size,
            n_layer=config.n_layer,
            n_head=config.n_head,
            n_kv_head=config.n_head,
            n_embd=config.n_embd,
            msa_enabled=config.msa_enabled,
            msa_k_sparse=config.msa_k_sparse,
        )

    model = NanoMSA(nano_config).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=config.weight_decay
    )

    # Training loop
    print(f"\n{'='*80}")
    print("Starting training...")
    print(f"{'='*80}")

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")

        train_loss = train_epoch(model, train_loader, optimizer, device)
        print(f"  Train loss: {train_loss:.4f}")

        if val_dataset:
            val_loss = evaluate(model, val_loader, device)
            print(f"  Val loss: {val_loss:.4f}")

        # Save checkpoint
        if not args.test_mode:
            output_dir = Path(args.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            checkpoint_path = output_dir / f"checkpoint_epoch_{epoch+1}.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'config': config
            }, checkpoint_path)
            print(f"  Saved checkpoint to {checkpoint_path}")

    print(f"\n{'='*80}")
    print("✓ Training complete!")
    print(f"{'='*80}")


if __name__ == '__main__':
    main()
