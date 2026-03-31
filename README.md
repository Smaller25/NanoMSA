# NanoMSA - Lightweight Memory Sparse Attention Implementation

First open-source implementation of MSA (Memory Sparse Attention) from the paper "MSA: Memory Sparse Attention for Long-Context Language Models" (arxiv:2603.23516).

## Overview

NanoMSA implements MSA's core mechanisms in a lightweight ~500M parameter model:
- **Document-wise RoPE**: Independent position encoding per document
- **Sparse Token Routing**: Top-K attention selection (K=256)
- **Hybrid Memory Strategy**: GPU cache + CPU sparse retrieval

**Target**: Scale from 16K → 64K context with <20% performance degradation on QA tasks.

## Architecture

Built on [nanochat](https://github.com/username/nanochat) (561M parameters):
- Base: Multi-Query Attention + RMSNorm
- Extension: MSA attention layers with document-aware routing

## Training Pipeline

### Phase 1: Ultra-minimal Pilot (Weeks 1-4)

**Data**: TriviaQA only
- 650K QA pairs
- 5B tokens
- 8K-16K context

**Training**:
- Stage 1: Skip (use nanochat checkpoint)
- Stage 2: QA instruction tuning + MSA (8K-16K)
- Stage 3: Length extrapolation (32K)

**Evaluation**:
- Primary: LLM-as-a-Judge (0-5 scale, GPT-4)
- Secondary: RULER synthetic retrieval
- Benchmarks: TriviaQA at 8K, 16K, 32K

### Budget: $120-160
- Training: 24h × $5/hr = $120
- Evaluation: GPT-4 API ~$40

## Project Structure

```
NanoMSA/
├── model/          # MSA attention implementation
├── data/           # QA dataset preprocessing
├── train/          # Training scripts
├── eval/           # LLM-as-judge + RULER
├── configs/        # Stage configurations
├── scripts/        # Utility scripts
└── notebooks/      # Analysis & visualization
```

## Key Features

1. **Document-aware Attention**: Respects document boundaries in multi-doc contexts
2. **Sparse Routing**: Learns to select relevant K=256 tokens per query
3. **Scalable**: Progressive training 8K → 16K → 32K → 64K
4. **Educational**: First open-source MSA implementation with detailed docs

## Status

🚧 **Week 1**: Data preparation + MSA core implementation

## References

- MSA Paper: arxiv:2603.23516 (2026)
- Base Model: nanochat (561M parameters)
- Datasets: TriviaQA, MS MARCO, Natural Questions

## License

MIT License (TBD after nanochat license review)
