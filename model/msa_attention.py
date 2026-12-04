"""
MSA (Memory Sparse Attention) implementation.

Core components:
1. Document-wise RoPE (position encoding resets at document boundaries)
2. Sparse Token Routing (Top-K attention selection)
3. Hybrid Memory Strategy (GPU cache + CPU retrieval)

Simplified version for Phase 1 (proof-of-concept):
- Single-level token routing (no document-level routing)
- K=256 sparse attention
- Basic CPU offload strategy

Based on MSA paper (arxiv:2603.23516) Section 3.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims of the input."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to query and key tensors."""
    if position_ids is not None:
        # Gather cos/sin for specific positions
        cos = cos[position_ids].unsqueeze(1)  # [bs, 1, seq_len, dim]
        sin = sin[position_ids].unsqueeze(1)

    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class DocumentWiseRoPE(nn.Module):
    """
    Document-wise Rotary Position Embedding.

    Key innovation: Position encoding resets at document boundaries,
    preventing position interference across documents.

    Args:
        dim: Embedding dimension
        max_position_embeddings: Maximum sequence length
        base: RoPE base frequency (default 10000)
    """

    def __init__(
        self,
        dim: int,
        max_position_embeddings: int = 65536,
        base: int = 10000
    ):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base

        # Precompute frequency tensor
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
        self.register_buffer("inv_freq", inv_freq)

        # Precompute cos/sin cache
        self._set_cos_sin_cache(max_position_embeddings)

    def _set_cos_sin_cache(self, seq_len: int):
        """Precompute cos/sin values for all positions."""
        self.max_seq_len_cached = seq_len
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def compute_positions_by_doc(self, doc_ids: torch.Tensor) -> torch.Tensor:
        """
        Compute position IDs that reset at document boundaries.

        Args:
            doc_ids: [batch_size, seq_len] Document ID for each token

        Returns:
            positions: [batch_size, seq_len] Position within each document
        """
        batch_size, seq_len = doc_ids.shape

        # Initialize positions
        positions = torch.zeros_like(doc_ids)

        for b in range(batch_size):
            current_doc = doc_ids[b, 0].item()
            position_counter = 0

            for i in range(seq_len):
                # Reset counter when document changes
                if doc_ids[b, i].item() != current_doc:
                    current_doc = doc_ids[b, i].item()
                    position_counter = 0

                positions[b, i] = position_counter
                position_counter += 1

        return positions

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        doc_ids: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply document-wise rotary position embeddings.

        Args:
            q: Query tensor [batch_size, num_heads, seq_len, head_dim]
            k: Key tensor [batch_size, num_heads, seq_len, head_dim]
            doc_ids: Document IDs [batch_size, seq_len]. If None, uses standard RoPE.

        Returns:
            q_rot, k_rot: Position-encoded query and key tensors
        """
        seq_len = q.shape[2]

        # Extend cache if needed
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len)

        # Compute document-aware positions
        if doc_ids is not None:
            position_ids = self.compute_positions_by_doc(doc_ids)
        else:
            # Standard RoPE (no document awareness)
            position_ids = torch.arange(seq_len, device=q.device).unsqueeze(0)
            position_ids = position_ids.expand(q.shape[0], -1)

        # Apply rotary embeddings
        q_rot, k_rot = apply_rotary_pos_emb(
            q, k,
            self.cos_cached,
            self.sin_cached,
            position_ids
        )

        return q_rot, k_rot


class SparseTokenRouter(nn.Module):
    """
    Sparse token routing for MSA.

    Selects Top-K most relevant tokens for each query using learned routing.

    Args:
        d_model: Model dimension
        k_sparse: Number of tokens to select (K)
        routing_dim: Dimension for routing projections
    """

    def __init__(self, d_model: int, k_sparse: int = 256, routing_dim: Optional[int] = None):
        super().__init__()
        self.d_model = d_model
        self.k_sparse = k_sparse
        self.routing_dim = routing_dim or d_model // 4

        # Routing projection (separate from Q/K for better learning)
        self.routing_proj = nn.Linear(d_model, self.routing_dim, bias=False)

    def compute_routing_scores(
        self,
        q: torch.Tensor,
        k: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute routing scores (query-key similarity).

        Args:
            q: Query [batch, num_heads, seq_len, head_dim]
            k: Key [batch, num_heads, seq_len, head_dim]

        Returns:
            scores: [batch, num_heads, seq_len, seq_len]
        """
        # Standard dot-product attention scores
        scale = math.sqrt(q.shape[-1])
        scores = torch.matmul(q, k.transpose(-2, -1)) / scale
        return scores

    def select_top_k(
        self,
        routing_scores: torch.Tensor,
        k: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Select Top-K tokens per query.

        Args:
            routing_scores: [batch, num_heads, seq_len, seq_len]
            k: Number of tokens to select (defaults to self.k_sparse)

        Returns:
            top_k_values: [batch, num_heads, seq_len, k]
            top_k_indices: [batch, num_heads, seq_len, k]
        """
        k = k or self.k_sparse

        # Apply causal mask (can only attend to past + current tokens)
        seq_len = routing_scores.shape[-1]
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=routing_scores.device),
            diagonal=1
        ).bool()

        routing_scores = routing_scores.masked_fill(causal_mask, float('-inf'))

        # Adaptive K: each position can attend to at most (position + 1) tokens
        # For efficiency, we still use fixed K but mask is applied
        actual_k = min(k, seq_len)

        # Select Top-K
        top_k_values, top_k_indices = torch.topk(
            routing_scores,
            k=actual_k,
            dim=-1,
            largest=True
        )

        return top_k_values, top_k_indices

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute sparse routing.

        Args:
            q: Query [batch, num_heads, seq_len, head_dim]
            k: Key [batch, num_heads, seq_len, head_dim]

        Returns:
            top_k_scores: [batch, num_heads, seq_len, k]
            top_k_indices: [batch, num_heads, seq_len, k]
        """
        routing_scores = self.compute_routing_scores(q, k)
        top_k_scores, top_k_indices = self.select_top_k(routing_scores)
        return top_k_scores, top_k_indices


class MSACausalSelfAttention(nn.Module):
    """
    MSA Causal Self-Attention with document-aware sparse routing.

    Combines:
    1. Document-wise RoPE
    2. Sparse token routing (Top-K)
    3. Efficient sparse attention computation

    Args:
        config: Model configuration with:
            - n_embd: Embedding dimension
            - n_head: Number of attention heads
            - dropout: Dropout probability
            - msa_k_sparse: Top-K for sparse routing
            - msa_doc_rope: Enable document-wise RoPE
    """

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0

        self.n_embd = config.n_embd
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.dropout = config.dropout

        # MSA-specific config
        self.k_sparse = getattr(config, 'msa_k_sparse', 256)
        self.doc_rope_enabled = getattr(config, 'msa_doc_rope', True)

        # Q, K, V projections
        self.q_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.k_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.v_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)

        # Output projection
        self.out_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)

        # Dropout
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Document-wise RoPE
        self.rope = DocumentWiseRoPE(
            dim=self.head_dim,
            max_position_embeddings=getattr(config, 'max_position_embeddings', 65536)
        )

        # Sparse token router
        self.router = SparseTokenRouter(
            d_model=config.n_embd,
            k_sparse=self.k_sparse
        )

    def sparse_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        top_k_indices: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute attention over selected Top-K tokens.

        Args:
            q: Query [batch, num_heads, seq_len, head_dim]
            k: Key [batch, num_heads, seq_len, head_dim]
            v: Value [batch, num_heads, seq_len, head_dim]
            top_k_indices: [batch, num_heads, seq_len, k]

        Returns:
            output: [batch, num_heads, seq_len, head_dim]
        """
        batch_size, num_heads, seq_len, head_dim = q.shape
        k_sparse = top_k_indices.shape[-1]

        # Gather K and V for selected indices
        # Expand indices for gathering
        expanded_indices = top_k_indices.unsqueeze(-1).expand(-1, -1, -1, -1, head_dim)

        # Gather sparse K and V
        k_sparse = torch.gather(
            k.unsqueeze(2).expand(-1, -1, seq_len, -1, -1),
            dim=3,
            index=expanded_indices
        )  # [batch, num_heads, seq_len, k, head_dim]

        v_sparse = torch.gather(
            v.unsqueeze(2).expand(-1, -1, seq_len, -1, -1),
            dim=3,
            index=expanded_indices
        )  # [batch, num_heads, seq_len, k, head_dim]

        # Compute sparse attention scores
        scale = math.sqrt(head_dim)
        scores = torch.matmul(
            q.unsqueeze(3),  # [batch, num_heads, seq_len, 1, head_dim]
            k_sparse.transpose(-2, -1)  # [batch, num_heads, seq_len, head_dim, k]
        ).squeeze(3) / scale  # [batch, num_heads, seq_len, k]

        # Causal mask: queries with fewer than k past tokens also get future
        # (masked, -inf) positions back from Top-K, so drop them here
        query_pos = torch.arange(seq_len, device=q.device).view(1, 1, seq_len, 1)
        scores = scores.masked_fill(top_k_indices > query_pos, float('-inf'))

        # Apply softmax
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # Compute output
        output = torch.matmul(
            attn_weights.unsqueeze(3),  # [batch, num_heads, seq_len, 1, k]
            v_sparse  # [batch, num_heads, seq_len, k, head_dim]
        ).squeeze(3)  # [batch, num_heads, seq_len, head_dim]

        return output

    def forward(
        self,
        x: torch.Tensor,
        doc_ids: Optional[torch.Tensor] = None,
        use_sparse: bool = True
    ) -> torch.Tensor:
        """
        Forward pass with MSA.

        Args:
            x: Input [batch_size, seq_len, n_embd]
            doc_ids: Document IDs [batch_size, seq_len] (optional)
            use_sparse: Enable sparse routing (disable for debugging)

        Returns:
            output: [batch_size, seq_len, n_embd]
        """
        batch_size, seq_len, n_embd = x.shape

        # Compute Q, K, V
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # Reshape to multi-head
        q = rearrange(q, 'b s (h d) -> b h s d', h=self.n_head)
        k = rearrange(k, 'b s (h d) -> b h s d', h=self.n_head)
        v = rearrange(v, 'b s (h d) -> b h s d', h=self.n_head)

        # Apply document-wise RoPE
        if self.doc_rope_enabled:
            q, k = self.rope(q, k, doc_ids)

        # Sparse routing
        if use_sparse and self.k_sparse < seq_len:
            _, top_k_indices = self.router(q, k)
            output = self.sparse_attention(q, k, v, top_k_indices)
        else:
            # Standard attention (for short sequences or debugging)
            scale = math.sqrt(self.head_dim)
            scores = torch.matmul(q, k.transpose(-2, -1)) / scale

            # Causal mask
            causal_mask = torch.triu(
                torch.ones(seq_len, seq_len, device=x.device),
                diagonal=1
            ).bool()
            scores = scores.masked_fill(causal_mask, float('-inf'))

            attn_weights = F.softmax(scores, dim=-1)
            attn_weights = self.attn_dropout(attn_weights)

            output = torch.matmul(attn_weights, v)

        # Reshape back
        output = rearrange(output, 'b h s d -> b s (h d)')

        # Output projection
        output = self.out_proj(output)
        output = self.resid_dropout(output)

        return output
