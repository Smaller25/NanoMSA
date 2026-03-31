"""
Quick test script for MSA attention module.

Tests basic functionality without pytest, useful for quick debugging.

Usage:
    python scripts/test_msa_quick.py
"""

import sys
from pathlib import Path
import torch

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from model.msa_attention import (
    DocumentWiseRoPE,
    SparseTokenRouter,
    MSACausalSelfAttention
)
from configs.msa_config import get_nanomsa_tiny_config


def test_document_wise_rope():
    """Test DocumentWiseRoPE position reset."""
    print("Testing DocumentWiseRoPE...")

    rope = DocumentWiseRoPE(dim=64, max_position_embeddings=1024)

    # Create doc_ids with boundaries
    doc_ids = torch.tensor([
        [0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2],
    ])

    positions = rope.compute_positions_by_doc(doc_ids)
    expected = torch.tensor([
        [0, 1, 2, 3, 0, 1, 2, 0, 1, 2, 3, 4],
    ])

    if torch.equal(positions, expected):
        print("  ✓ Position reset at boundaries: PASS")
    else:
        print(f"  ✗ Position reset FAILED")
        print(f"    Expected: {expected}")
        print(f"    Got: {positions}")
        return False

    # Test RoPE application
    q = torch.randn(1, 4, 12, 64)
    k = torch.randn(1, 4, 12, 64)

    q_rot, k_rot = rope(q, k, doc_ids)

    if q_rot.shape == q.shape and k_rot.shape == k.shape:
        print("  ✓ RoPE application: PASS")
    else:
        print("  ✗ RoPE shape mismatch: FAIL")
        return False

    return True


def test_sparse_token_router():
    """Test SparseTokenRouter Top-K selection."""
    print("\nTesting SparseTokenRouter...")

    router = SparseTokenRouter(d_model=256, k_sparse=16)

    q = torch.randn(1, 4, 32, 64)
    k = torch.randn(1, 4, 32, 64)

    top_k_scores, top_k_indices = router(q, k)

    # Check shapes
    if top_k_scores.shape == (1, 4, 32, 16) and top_k_indices.shape == (1, 4, 32, 16):
        print("  ✓ Top-K shapes: PASS")
    else:
        print(f"  ✗ Top-K shape mismatch: FAIL")
        print(f"    Scores: {top_k_scores.shape}, Indices: {top_k_indices.shape}")
        return False

    # Check causal mask (no future tokens)
    # Only check indices with non-inf scores (valid selections)
    for query_pos in range(32):
        scores = top_k_scores[0, 0, query_pos]
        indices = top_k_indices[0, 0, query_pos]

        # Filter out -inf scores (masked positions)
        valid_mask = ~torch.isinf(scores)
        valid_indices = indices[valid_mask]

        # Check that all valid selections are causal
        if len(valid_indices) > 0 and not (valid_indices <= query_pos).all():
            print(f"  ✗ Causal mask violated at position {query_pos}: FAIL")
            print(f"    Valid indices: {valid_indices}, query_pos: {query_pos}")
            return False

    print("  ✓ Causal masking: PASS")

    return True


def test_msa_attention():
    """Test full MSA attention forward pass."""
    print("\nTesting MSACausalSelfAttention...")

    config = get_nanomsa_tiny_config()
    config.msa_k_sparse = 16

    attn = MSACausalSelfAttention(config)

    # Test standard attention
    x = torch.randn(2, 32, config.n_embd)
    output = attn(x, use_sparse=False)

    if output.shape == x.shape:
        print("  ✓ Standard attention: PASS")
    else:
        print(f"  ✗ Standard attention shape mismatch: FAIL")
        return False

    # Test sparse attention
    x = torch.randn(2, 64, config.n_embd)
    output = attn(x, use_sparse=True)

    if output.shape == x.shape:
        print("  ✓ Sparse attention: PASS")
    else:
        print(f"  ✗ Sparse attention shape mismatch: FAIL")
        return False

    # Test with document boundaries
    doc_ids = torch.cat([
        torch.zeros(2, 32, dtype=torch.long),
        torch.ones(2, 32, dtype=torch.long)
    ], dim=1)

    output = attn(x, doc_ids=doc_ids, use_sparse=True)

    if output.shape == x.shape:
        print("  ✓ Document-aware attention: PASS")
    else:
        print(f"  ✗ Document-aware attention: FAIL")
        return False

    # Test gradient flow
    x_grad = torch.randn(2, 32, config.n_embd, requires_grad=True)
    output = attn(x_grad)
    loss = output.sum()
    loss.backward()

    if x_grad.grad is not None and attn.q_proj.weight.grad is not None:
        print("  ✓ Gradient flow: PASS")
    else:
        print("  ✗ Gradient flow: FAIL")
        return False

    return True


def main():
    print("=" * 80)
    print("MSA Attention Module Quick Test")
    print("=" * 80)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    # Run tests
    tests = [
        ("DocumentWiseRoPE", test_document_wise_rope),
        ("SparseTokenRouter", test_sparse_token_router),
        ("MSACausalSelfAttention", test_msa_attention),
    ]

    passed = 0
    failed = 0

    for name, test_fn in tests:
        try:
            if test_fn():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print(f"  ✗ {name} FAILED with exception:")
            print(f"    {e}")
            failed += 1

    # Summary
    print("\n" + "=" * 80)
    print(f"Test Results: {passed} passed, {failed} failed")
    print("=" * 80)

    if failed == 0:
        print("\n✅ All tests passed! MSA attention module is working correctly.")
        return 0
    else:
        print(f"\n❌ {failed} test(s) failed. Please check the errors above.")
        return 1


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)
