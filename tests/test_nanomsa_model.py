"""
Unit tests for NanoMSA model components.
"""

import torch
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from model.nanomsa_model import MSACausalSelfAttention, NanoMSAConfig


def test_gather_topk_selects_indexed_tokens():
    """Test that _gather_topk returns the tokens named by the indices."""
    config = NanoMSAConfig(sequence_len=64, n_layer=1, n_head=2, n_kv_head=2, n_embd=64, msa_k_sparse=8)
    attn = MSACausalSelfAttention(config, layer_idx=0)

    B, H, T, D, K = 1, 2, 16, 32, 4
    x = torch.randn(B, H, T, D)
    indices = torch.randint(0, T, (B, H, T, K))

    x_sparse = attn._gather_topk(x, indices)

    for i in range(T):
        for j in range(K):
            assert torch.equal(x_sparse[0, 0, i, j], x[0, 0, indices[0, 0, i, j]])
