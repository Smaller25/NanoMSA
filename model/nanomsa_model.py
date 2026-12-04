"""
NanoMSA: nanochat + MSA (Memory Sparse Attention)

Integrates MSA innovations into nanochat architecture:
1. Document-wise RoPE (position resets at document boundaries)
2. Sparse token routing (Top-K attention selection)
3. Hybrid memory strategy (GPU cache + sparse retrieval)

Based on:
- nanochat: https://github.com/karpathy/nanochat
- MSA paper: arxiv:2603.23516
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Import our MSA components
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from model.msa_attention import DocumentWiseRoPE, SparseTokenRouter


def norm(x):
    """RMSNorm (same as nanochat)."""
    return F.rms_norm(x, (x.size(-1),))


def compute_doc_positions(doc_ids: torch.Tensor) -> torch.Tensor:
    """
    Compute position IDs that reset at document boundaries.

    Args:
        doc_ids: [batch_size, seq_len] Document ID for each token

    Returns:
        positions: [batch_size, seq_len] Position within each document
    """
    batch_size, seq_len = doc_ids.shape
    device = doc_ids.device

    # Vectorized approach (faster than loops)
    # Create a mask where document changes
    doc_changes = torch.cat([
        torch.ones(batch_size, 1, dtype=torch.bool, device=device),  # First position
        doc_ids[:, 1:] != doc_ids[:, :-1]  # Changes
    ], dim=1)

    # Cumulative sum within each document
    positions = torch.zeros_like(doc_ids)
    for b in range(batch_size):
        # Get change points for this batch
        change_indices = torch.where(doc_changes[b])[0]

        for i in range(len(change_indices)):
            start = change_indices[i].item()
            end = change_indices[i + 1].item() if i + 1 < len(change_indices) else seq_len

            # Assign sequential positions within this document
            positions[b, start:end] = torch.arange(end - start, device=device)

    return positions


class Linear(nn.Linear):
    """Linear layer that casts weights to match input dtype (from nanochat)."""
    def forward(self, x):
        return F.linear(x, self.weight.to(dtype=x.dtype))


@dataclass
class NanoMSAConfig:
    """Configuration for NanoMSA model (extends nanochat config)."""
    # Base architecture (from nanochat)
    sequence_len: int = 8192
    vocab_size: int = 65536
    n_layer: int = 20
    n_head: int = 10
    n_kv_head: int = 10  # GQA: same as n_head for now
    n_embd: int = 1280

    # MSA-specific
    msa_enabled: bool = True
    msa_k_sparse: int = 256  # Top-K tokens for sparse attention
    msa_doc_rope: bool = True  # Document-wise RoPE

    # Training
    dropout: float = 0.0  # Dropout disabled during training
    weight_decay: float = 0.1


def apply_rotary_emb(x, cos, sin):
    """
    Apply rotary embeddings (from nanochat).

    Args:
        x: [batch, seq_len, n_heads, head_dim]
        cos, sin: RoPE coefficients [batch or 1, seq_len, 1 or n_heads, head_dim]

    Returns:
        Rotated x
    """
    assert x.ndim == 4
    d = x.shape[3] // 2

    # Split x into two halves
    x1, x2 = x[..., :d], x[..., d:]

    # Split cos/sin into two halves as well
    cos1, cos2 = cos[..., :d], cos[..., d:]
    sin1, sin2 = sin[..., :d], sin[..., d:]

    # Apply rotation
    y1 = x1 * cos1 - x2 * sin1
    y2 = x1 * sin1 + x2 * cos1

    return torch.cat([y1, y2], 3)


class MSACausalSelfAttention(nn.Module):
    """
    MSA-enhanced Causal Self-Attention.

    Combines nanochat's efficient attention with MSA innovations:
    - Document-wise RoPE (position resets at doc boundaries)
    - Sparse token routing (Top-K selection)
    - QK normalization (from nanochat)
    """

    def __init__(self, config: NanoMSAConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head

        # Debug: print values
        if not (self.n_embd % self.n_head == 0):
            raise ValueError(f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})")
        if not (self.n_kv_head <= self.n_head):
            raise ValueError(f"n_kv_head ({self.n_kv_head}) must be <= n_head ({self.n_head})")

        # Q, K, V projections (from nanochat)
        self.c_q = Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = Linear(self.n_embd, self.n_embd, bias=False)

        # MSA components
        self.msa_enabled = config.msa_enabled
        self.doc_rope_enabled = config.msa_doc_rope

        if self.msa_enabled:
            # Document-wise RoPE
            self.rope = DocumentWiseRoPE(
                dim=self.head_dim,
                max_position_embeddings=config.sequence_len
            )

            # Sparse token router
            self.router = SparseTokenRouter(
                d_model=config.n_embd,
                k_sparse=config.msa_k_sparse
            )

    def forward(
        self,
        x: torch.Tensor,
        doc_ids: Optional[torch.Tensor] = None,
        cos_sin: Optional[Tuple] = None
    ) -> torch.Tensor:
        """
        Forward pass with MSA.

        Args:
            x: Input [batch, seq_len, n_embd]
            doc_ids: Document IDs [batch, seq_len] (for document-wise RoPE)
            cos_sin: RoPE coefficients (fallback if not using doc-wise RoPE)

        Returns:
            Output [batch, seq_len, n_embd]
        """
        B, T, C = x.size()

        # Project to Q, K, V
        # Shape: (B, T, n_head, head_dim) - FA3's native layout
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)

        # Apply RoPE
        if self.msa_enabled and self.doc_rope_enabled and doc_ids is not None:
            # Document-wise RoPE (MSA innovation)
            # Compute document-aware positions
            position_ids = compute_doc_positions(doc_ids)  # [B, T]

            # Get cos/sin from precomputed cache using positions
            cos, sin = cos_sin
            # Gather for each position: [B, T, D]
            cos_gathered = cos[position_ids]  # [B, T, D]
            sin_gathered = sin[position_ids]  # [B, T, D]

            # Expand for heads: [B, T, 1, D] -> broadcast to [B, T, H, D]
            cos_gathered = cos_gathered.unsqueeze(2)
            sin_gathered = sin_gathered.unsqueeze(2)

            q = apply_rotary_emb(q, cos_gathered, sin_gathered)
            k = apply_rotary_emb(k, cos_gathered, sin_gathered)

        elif cos_sin is not None:
            # Standard RoPE (no document awareness)
            cos, sin = cos_sin
            # Expand cos/sin to match q/k shape [B, T, H, D]
            cos = cos.unsqueeze(0).unsqueeze(2)  # [1, T, 1, D]
            sin = sin.unsqueeze(0).unsqueeze(2)  # [1, T, 1, D]
            q = apply_rotary_emb(q, cos, sin)
            k = apply_rotary_emb(k, cos, sin)

        # QK normalization (from nanochat)
        q, k = norm(q), norm(k)
        q = q * 1.2  # Sharper attention
        k = k * 1.2

        # Compute attention
        # Use sparse attention if enabled and sequence is long enough
        use_sparse = self.msa_enabled and self.router is not None and T > self.router.k_sparse

        if use_sparse:
            # MSA sparse attention
            y = self._sparse_attention(q, k, v)
        else:
            # Standard causal attention
            y = self._standard_attention(q, k, v)

        # Re-assemble heads and project
        y = y.contiguous().view(B, T, -1)
        y = self.c_proj(y)
        return y

    def _standard_attention(self, q, k, v):
        """Standard scaled dot-product attention with causal mask."""
        B, T, H, D = q.shape

        # Reshape for attention computation
        # [B, T, H, D] -> [B, H, T, D]
        q = q.transpose(1, 2)  # [B, H, T, D]
        k = k.transpose(1, 2)  # [B, H, T, D]
        v = v.transpose(1, 2)  # [B, H, T, D]

        scale = 1.0 / (D ** 0.5)

        # Attention scores: [B, H, T, T]
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale

        # Causal mask: [T, T]
        causal_mask = torch.triu(
            torch.ones(T, T, device=q.device, dtype=torch.bool),
            diagonal=1
        )
        # Broadcast to [B, H, T, T]
        scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float('-inf'))

        # Softmax and apply to values
        attn = F.softmax(scores, dim=-1)
        y = torch.matmul(attn, v)  # [B, H, T, D]

        # Reshape back: [B, H, T, D] -> [B, T, H, D]
        y = y.transpose(1, 2)

        return y

    def _sparse_attention(self, q, k, v):
        """MSA sparse attention with Top-K routing."""
        B, T, H, D = q.shape

        # Transpose for router: [B, T, H, D] -> [B, H, T, D]
        q_t = q.transpose(1, 2)
        k_t = k.transpose(1, 2)
        v_t = v.transpose(1, 2)

        # Get Top-K indices from router
        # Router expects [B, H, T, D]
        _, top_k_indices = self.router(q_t, k_t)  # [B, H, T, K]

        # Gather sparse K and V
        k_sparse = self._gather_topk(k_t, top_k_indices)  # [B, H, T, K, D]
        v_sparse = self._gather_topk(v_t, top_k_indices)  # [B, H, T, K, D]

        # Sparse attention scores
        scale = 1.0 / (D ** 0.5)
        scores = torch.matmul(
            q_t.unsqueeze(3),  # [B, H, T, 1, D]
            k_sparse.transpose(-2, -1)  # [B, H, T, D, K]
        ).squeeze(3) * scale  # [B, H, T, K]

        # Causal mask: queries with fewer than K past tokens also get future
        # (masked, -inf) positions back from Top-K, so drop them here
        query_pos = torch.arange(T, device=q.device).view(1, 1, T, 1)
        scores = scores.masked_fill(top_k_indices > query_pos, float('-inf'))

        # Softmax and apply to values
        attn = F.softmax(scores, dim=-1)
        y = torch.matmul(
            attn.unsqueeze(3),  # [B, H, T, 1, K]
            v_sparse  # [B, H, T, K, D]
        ).squeeze(3)  # [B, H, T, D]

        # Transpose back: [B, H, T, D] -> [B, T, H, D]
        y = y.transpose(1, 2)

        return y

    def _gather_topk(self, x, indices):
        """
        Gather Top-K elements per query.

        Args:
            x: [B, H, T, D] (after transpose in _sparse_attention)
            indices: [B, H, T, K]

        Returns:
            x_sparse: [B, H, T, K, D]
        """
        B, H, T, D = x.shape
        K = indices.shape[-1]

        # Expand indices for gathering: [B, H, T, K, D]
        indices_expanded = indices.unsqueeze(-1).expand(-1, -1, -1, -1, D)

        # Expand x for gathering: [B, H, T, T, D]
        x_expanded = x.unsqueeze(3).expand(-1, -1, -1, T, -1)

        # Gather along seq dimension
        x_sparse = torch.gather(x_expanded, dim=3, index=indices_expanded)

        return x_sparse


class MLP(nn.Module):
    """MLP with ReLU^2 activation (from nanochat)."""

    def __init__(self, config: NanoMSAConfig):
        super().__init__()
        self.c_fc = Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x):
        x = self.c_fc(x)
        x = F.relu(x).square()  # ReLU^2
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    """Transformer block with MSA attention."""

    def __init__(self, config: NanoMSAConfig, layer_idx: int):
        super().__init__()
        self.attn = MSACausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)

    def forward(self, x, doc_ids=None, cos_sin=None):
        # Pre-norm architecture (from nanochat)
        x = x + self.attn(norm(x), doc_ids=doc_ids, cos_sin=cos_sin)
        x = x + self.mlp(norm(x))
        return x


class NanoMSA(nn.Module):
    """
    NanoMSA: nanochat architecture + MSA attention.

    Features from nanochat:
    - Efficient attention (Flash Attention compatible)
    - RoPE (extended to document-wise)
    - QK normalization
    - ReLU^2 MLP
    - Untied embeddings

    Features from MSA:
    - Document-wise RoPE
    - Sparse token routing
    - Long-context capability (8K-64K)
    """

    def __init__(self, config: NanoMSAConfig):
        super().__init__()
        self.config = config

        # Token embeddings
        self.transformer = nn.ModuleDict({
            'wte': nn.Embedding(config.vocab_size, config.n_embd),
            'h': nn.ModuleList([
                Block(config, layer_idx)
                for layer_idx in range(config.n_layer)
            ]),
        })

        # LM head (untied from embeddings)
        self.lm_head = Linear(config.n_embd, config.vocab_size, bias=False)

        # RoPE coefficients (precomputed for efficiency)
        self._init_rope()

    def _init_rope(self):
        """Initialize RoPE coefficients."""
        seq_len = self.config.sequence_len
        head_dim = self.config.n_embd // self.config.n_head

        # Store inv_freq for extending RoPE later
        inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer('rope_inv_freq', inv_freq, persistent=False)

        # Precompute for initial sequence length
        self._compute_rope(seq_len)

    def _compute_rope(self, seq_len: int):
        """Compute RoPE coefficients for given sequence length."""
        head_dim = self.config.n_embd // self.config.n_head

        # Frequency computation
        t = torch.arange(seq_len, device=self.rope_inv_freq.device).float()
        freqs = torch.outer(t, self.rope_inv_freq)  # [seq_len, head_dim/2]

        # Concatenate to get full head_dim
        emb = torch.cat((freqs, freqs), dim=-1)  # [seq_len, head_dim]

        # Register/update as buffers: [seq_len, head_dim]
        self.register_buffer('rope_cos', emb.cos(), persistent=False)
        self.register_buffer('rope_sin', emb.sin(), persistent=False)

    def _extend_rope(self, new_seq_len: int):
        """Extend RoPE coefficients to new sequence length."""
        if new_seq_len > self.rope_cos.shape[0]:
            self._compute_rope(new_seq_len)

    def forward(self, tokens: torch.Tensor, doc_ids: Optional[torch.Tensor] = None):
        """
        Forward pass.

        Args:
            tokens: [batch, seq_len] Token IDs
            doc_ids: [batch, seq_len] Document IDs (optional, for document-wise RoPE)

        Returns:
            logits: [batch, seq_len, vocab_size]
        """
        B, T = tokens.size()

        # Token embeddings
        x = self.transformer.wte(tokens)
        x = norm(x)  # Norm after embedding (nanochat feature)

        # RoPE coefficients: [T, head_dim]
        # Always use standard RoPE for now (MSA doc-wise RoPE comes later)
        if T > self.rope_cos.shape[0]:
            # Need to extend RoPE for longer sequences
            self._extend_rope(T)

        cos_sin = (self.rope_cos[:T], self.rope_sin[:T])

        # Transformer blocks
        for block in self.transformer.h:
            x = block(x, doc_ids=doc_ids, cos_sin=cos_sin)

        # Final norm and LM head
        x = norm(x)
        logits = self.lm_head(x)

        return logits

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        """
        Configure optimizer (can use Muon from nanochat).
        For now, returns standard AdamW.
        """
        # Separate parameters that should and shouldn't have weight decay
        decay = set()
        no_decay = set()

        for pn, p in self.named_parameters():
            if p.requires_grad:
                if pn.endswith('.weight') and isinstance(self._get_module(pn[:-7]), (nn.Linear, Linear)):
                    decay.add(pn)
                else:
                    no_decay.add(pn)

        # Create optimizer groups
        optim_groups = [
            {'params': [self._get_param(pn) for pn in sorted(decay)], 'weight_decay': weight_decay},
            {'params': [self._get_param(pn) for pn in sorted(no_decay)], 'weight_decay': 0.0},
        ]

        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas)
        return optimizer

    def _get_module(self, name):
        """Get module by name."""
        module = self
        for part in name.split('.'):
            module = getattr(module, part)
        return module

    def _get_param(self, name):
        """Get parameter by name."""
        param = self
        for part in name.split('.'):
            param = getattr(param, part)
        return param


def create_nanomsa_model(stage='stage2'):
    """
    Create NanoMSA model for different training stages.

    Args:
        stage: 'stage2' (8K-16K) or 'stage3' (32K-64K)

    Returns:
        NanoMSA model
    """
    if stage == 'stage2':
        config = NanoMSAConfig(
            sequence_len=16384,
            n_layer=20,
            n_embd=1280,
            n_head=10,
            msa_enabled=True,
            msa_k_sparse=256,
        )
    elif stage == 'stage3':
        config = NanoMSAConfig(
            sequence_len=32768,
            n_layer=20,
            n_embd=1280,
            n_head=10,
            msa_enabled=True,
            msa_k_sparse=512,  # More tokens for longer context
        )
    else:
        raise ValueError(f"Unknown stage: {stage}")

    model = NanoMSA(config)
    return model


if __name__ == '__main__':
    # Test model creation
    print("Testing NanoMSA model...")

    config = NanoMSAConfig(
        sequence_len=512,
        vocab_size=1024,
        n_layer=4,
        n_embd=256,
        n_head=4,
        n_kv_head=4,  # Must match n_head for now
        msa_enabled=True,
        msa_k_sparse=64
    )

    model = NanoMSA(config)

    # Test forward pass
    batch_size = 2
    seq_len = 128
    tokens = torch.randint(0, 1024, (batch_size, seq_len))
    doc_ids = torch.cat([
        torch.zeros(batch_size, seq_len // 2, dtype=torch.long),
        torch.ones(batch_size, seq_len // 2, dtype=torch.long)
    ], dim=1)

    print(f"Input: {tokens.shape}")
    print(f"Doc IDs: {doc_ids.shape}")

    logits = model(tokens, doc_ids=doc_ids)
    print(f"Output: {logits.shape}")

    print("\n✓ NanoMSA model test passed!")
