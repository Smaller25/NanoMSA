"""
Unit tests for MSA attention components.

Tests:
1. DocumentWiseRoPE - position encoding resets at document boundaries
2. SparseTokenRouter - Top-K selection works correctly
3. MSACausalSelfAttention - full forward pass
"""

import pytest
import torch
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from model.msa_attention import (
    DocumentWiseRoPE,
    SparseTokenRouter,
    MSACausalSelfAttention,
    apply_rotary_pos_emb
)
from configs.msa_config import get_nanomsa_tiny_config


@pytest.fixture
def device():
    """Get available device."""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@pytest.fixture
def tiny_config():
    """Get tiny config for testing."""
    return get_nanomsa_tiny_config()


class TestDocumentWiseRoPE:
    """Test Document-wise Rotary Position Embedding."""

    def test_position_reset_at_boundaries(self):
        """Test that positions reset when document changes."""
        rope = DocumentWiseRoPE(dim=64, max_position_embeddings=1024)

        # Create doc_ids with 3 documents
        batch_size = 2
        seq_len = 12
        doc_ids = torch.tensor([
            [0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2],  # Batch 0: docs of length 4, 3, 5
            [0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2]   # Batch 1: docs of length 2, 4, 6
        ])

        positions = rope.compute_positions_by_doc(doc_ids)

        # Expected positions (reset at boundaries)
        expected = torch.tensor([
            [0, 1, 2, 3, 0, 1, 2, 0, 1, 2, 3, 4],
            [0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5]
        ])

        assert torch.equal(positions, expected), f"Expected {expected}, got {positions}"

    def test_standard_rope_without_doc_ids(self):
        """Test that standard RoPE works when doc_ids is None."""
        rope = DocumentWiseRoPE(dim=64)

        batch_size = 2
        num_heads = 4
        seq_len = 8
        head_dim = 64

        q = torch.randn(batch_size, num_heads, seq_len, head_dim)
        k = torch.randn(batch_size, num_heads, seq_len, head_dim)

        # Apply RoPE without doc_ids
        q_rot, k_rot = rope(q, k, doc_ids=None)

        # Check shapes
        assert q_rot.shape == q.shape
        assert k_rot.shape == k.shape

        # Check that embeddings changed
        assert not torch.allclose(q, q_rot)
        assert not torch.allclose(k, k_rot)

    def test_rope_with_doc_ids(self):
        """Test RoPE application with document boundaries."""
        rope = DocumentWiseRoPE(dim=64)

        batch_size = 2
        num_heads = 4
        seq_len = 8
        head_dim = 64

        q = torch.randn(batch_size, num_heads, seq_len, head_dim)
        k = torch.randn(batch_size, num_heads, seq_len, head_dim)

        # Two documents
        doc_ids = torch.tensor([
            [0, 0, 0, 0, 1, 1, 1, 1],
            [0, 0, 0, 1, 1, 1, 1, 1]
        ])

        q_rot, k_rot = rope(q, k, doc_ids=doc_ids)

        assert q_rot.shape == q.shape
        assert k_rot.shape == k.shape


class TestSparseTokenRouter:
    """Test Sparse Token Routing."""

    def test_top_k_selection(self):
        """Test that Top-K selection returns correct number of tokens."""
        router = SparseTokenRouter(d_model=256, k_sparse=32)

        batch_size = 2
        num_heads = 4
        seq_len = 64
        head_dim = 64

        q = torch.randn(batch_size, num_heads, seq_len, head_dim)
        k = torch.randn(batch_size, num_heads, seq_len, head_dim)

        top_k_scores, top_k_indices = router(q, k)

        # Check shapes
        assert top_k_scores.shape == (batch_size, num_heads, seq_len, 32)
        assert top_k_indices.shape == (batch_size, num_heads, seq_len, 32)

        # Check that indices are valid (within seq_len)
        assert (top_k_indices >= 0).all()
        assert (top_k_indices < seq_len).all()

    def test_causal_masking(self):
        """Test that causal mask prevents attending to future tokens."""
        router = SparseTokenRouter(d_model=256, k_sparse=16)

        batch_size = 1
        num_heads = 1
        seq_len = 32
        head_dim = 64

        q = torch.randn(batch_size, num_heads, seq_len, head_dim)
        k = torch.randn(batch_size, num_heads, seq_len, head_dim)

        top_k_scores, top_k_indices = router(q, k)

        # For each query position, check that all selected indices are <= query position
        # Only check indices with non-inf scores (valid selections)
        for query_pos in range(seq_len):
            scores = top_k_scores[0, 0, query_pos]
            indices = top_k_indices[0, 0, query_pos]

            # Filter out -inf scores (masked positions)
            valid_mask = ~torch.isinf(scores)
            valid_indices = indices[valid_mask]

            # Check that all valid selections are causal
            assert len(valid_indices) > 0, f"No valid indices at position {query_pos}"
            assert (valid_indices <= query_pos).all(), \
                f"Query at pos {query_pos} attended to future tokens: {valid_indices}"


class TestMSACausalSelfAttention:
    """Test full MSA attention module."""

    def test_forward_pass_standard(self, tiny_config):
        """Test forward pass without sparse attention (short sequence)."""
        # Disable sparse for this test
        tiny_config.msa_k_sparse = 512  # Larger than seq_len

        attn = MSACausalSelfAttention(tiny_config)

        batch_size = 2
        seq_len = 32
        n_embd = tiny_config.n_embd

        x = torch.randn(batch_size, seq_len, n_embd)

        output = attn(x, doc_ids=None, use_sparse=False)

        assert output.shape == x.shape

    def test_forward_pass_sparse(self, tiny_config):
        """Test forward pass with sparse attention."""
        tiny_config.msa_k_sparse = 16

        attn = MSACausalSelfAttention(tiny_config)

        batch_size = 2
        seq_len = 64
        n_embd = tiny_config.n_embd

        x = torch.randn(batch_size, seq_len, n_embd)

        output = attn(x, doc_ids=None, use_sparse=True)

        assert output.shape == x.shape

    def test_sparse_attention_is_causal(self, tiny_config):
        """Test that changing a token does not change outputs at earlier positions."""
        tiny_config.msa_k_sparse = 16

        attn = MSACausalSelfAttention(tiny_config)

        x = torch.randn(1, 64, tiny_config.n_embd)
        x_changed = x.clone()
        x_changed[0, 5] += 10.0

        with torch.no_grad():
            output = attn(x, use_sparse=True)
            output_changed = attn(x_changed, use_sparse=True)

        assert torch.allclose(output[:, :5], output_changed[:, :5])

    def test_forward_with_doc_ids(self, tiny_config):
        """Test forward pass with document boundaries."""
        attn = MSACausalSelfAttention(tiny_config)

        batch_size = 2
        seq_len = 64
        n_embd = tiny_config.n_embd

        x = torch.randn(batch_size, seq_len, n_embd)

        # Two documents per batch
        doc_ids = torch.cat([
            torch.zeros(batch_size, seq_len // 2, dtype=torch.long),
            torch.ones(batch_size, seq_len // 2, dtype=torch.long)
        ], dim=1)

        output = attn(x, doc_ids=doc_ids, use_sparse=True)

        assert output.shape == x.shape

    def test_gradient_flow(self, tiny_config):
        """Test that gradients flow through the module."""
        attn = MSACausalSelfAttention(tiny_config)

        batch_size = 2
        seq_len = 32
        n_embd = tiny_config.n_embd

        x = torch.randn(batch_size, seq_len, n_embd, requires_grad=True)

        output = attn(x)
        loss = output.sum()
        loss.backward()

        # Check that gradients exist
        assert x.grad is not None
        assert attn.q_proj.weight.grad is not None
        assert attn.k_proj.weight.grad is not None
        assert attn.v_proj.weight.grad is not None


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
