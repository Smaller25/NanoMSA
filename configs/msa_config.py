"""
MSA model configurations.

Defines model architectures for different training stages.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class MSAConfig:
    """
    Configuration for NanoMSA model.

    Extends nanochat architecture with MSA-specific parameters.
    """

    # Model architecture (from nanochat)
    n_layer: int = 20  # Number of transformer layers
    n_head: int = 10  # Number of attention heads
    n_embd: int = 1280  # Embedding dimension
    vocab_size: int = 65536  # BPE vocabulary size

    # Sequence length
    block_size: int = 8192  # Maximum sequence length (context window)
    max_position_embeddings: int = 65536  # RoPE max positions

    # Regularization
    dropout: float = 0.1
    bias: bool = False  # Bias in linear layers

    # MSA-specific parameters
    msa_enabled: bool = True  # Enable MSA attention
    msa_k_sparse: int = 256  # Top-K tokens for sparse attention
    msa_doc_rope: bool = True  # Document-wise RoPE
    msa_memory_window: int = 4096  # GPU cache size (tokens)

    # Training
    learning_rate: float = 1e-5  # For instruction tuning
    weight_decay: float = 0.1
    batch_size: int = 8
    gradient_accumulation_steps: int = 8  # Effective batch = 64

    # Optimizer
    optimizer_type: str = "adamw"  # or "muon"
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    def __post_init__(self):
        """Validate configuration."""
        assert self.n_embd % self.n_head == 0, "n_embd must be divisible by n_head"
        assert self.msa_k_sparse <= self.block_size, "k_sparse cannot exceed block_size"


# Predefined configurations

def get_nanomsa_config(stage: str = "stage2") -> MSAConfig:
    """
    Get configuration for specific training stage.

    Args:
        stage: "stage1" (base pretraining), "stage2" (QA+MSA), "stage3" (long-context)

    Returns:
        MSAConfig instance
    """
    if stage == "stage1":
        # Stage 1: Base pretraining (if needed)
        return MSAConfig(
            n_layer=20,
            n_head=10,
            n_embd=1280,
            block_size=8192,
            msa_enabled=False,  # Standard attention
            learning_rate=0.01,  # Higher for pretraining
            batch_size=16
        )

    elif stage == "stage2":
        # Stage 2: QA instruction tuning + MSA
        return MSAConfig(
            n_layer=20,
            n_head=10,
            n_embd=1280,
            block_size=16384,  # 16K context
            msa_enabled=True,
            msa_k_sparse=256,
            msa_doc_rope=True,
            learning_rate=1e-5,  # Lower for fine-tuning
            batch_size=8,
            gradient_accumulation_steps=8
        )

    elif stage == "stage3":
        # Stage 3: Long-context extension
        return MSAConfig(
            n_layer=20,
            n_head=10,
            n_embd=1280,
            block_size=32768,  # 32K context
            max_position_embeddings=65536,
            msa_enabled=True,
            msa_k_sparse=512,  # More tokens for longer context
            msa_doc_rope=True,
            learning_rate=5e-6,  # Very low for long-context
            batch_size=4,  # Smaller batch for memory
            gradient_accumulation_steps=16
        )

    else:
        raise ValueError(f"Unknown stage: {stage}. Choose from 'stage1', 'stage2', 'stage3'")


# Small config for testing
def get_nanomsa_tiny_config() -> MSAConfig:
    """Tiny model for unit testing."""
    return MSAConfig(
        n_layer=4,
        n_head=4,
        n_embd=256,
        vocab_size=1024,
        block_size=512,
        msa_enabled=True,
        msa_k_sparse=64,
        dropout=0.0,
        batch_size=2
    )


# Config for debugging (no sparse attention)
def get_nanomsa_debug_config() -> MSAConfig:
    """Debug config with MSA disabled."""
    return MSAConfig(
        n_layer=12,
        n_head=8,
        n_embd=768,
        block_size=4096,
        msa_enabled=False,  # Standard attention for comparison
        learning_rate=1e-5,
        batch_size=8
    )
