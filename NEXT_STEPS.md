# Next Steps for NanoMSA

**Current Status**: Week 1 - 70% complete, all core components implemented and tested

---

## Immediate Actions (Complete Week 1)

### 1. Download TriviaQA Dataset
**Priority**: Critical
**Time**: 1-2 hours
**Command**:
```bash
cd /Users/smaller225/code/NanoMSA
python data/download_datasets.py --dataset trivia_qa --output_dir data/raw
```

**Expected Output**:
- `data/raw/trivia_qa/train.jsonl` (~138K samples)
- `data/raw/trivia_qa/validation.jsonl` (~18K samples)
- Total size: ~15GB

**Verification**:
```bash
wc -l data/raw/trivia_qa/*.jsonl
```

---

### 2. Preprocess Pilot Data (1K samples)
**Priority**: Critical
**Time**: 5-10 minutes
**Command**:
```bash
python data/prepare_qa_datasets.py \
    --input_dir data/raw/trivia_qa \
    --output_file data/processed/trivia_qa_train_1k.jsonl \
    --split train \
    --max_samples 1000
```

**Verification**:
```bash
python scripts/inspect_data.py data/processed/trivia_qa_train_1k.jsonl
```

**Expected Statistics**:
- 1,000 samples
- ~5-10 tokens per query
- ~2-5 tokens per answer
- ~300-500 tokens per context
- Total: ~500K tokens

---

### 3. Preprocess Full Training Set (Optional)
**Priority**: Medium (can do in Week 2)
**Time**: 1-2 hours
**Command**:
```bash
python data/prepare_qa_datasets.py \
    --input_dir data/raw/trivia_qa \
    --output_file data/processed/trivia_qa_train.jsonl \
    --split train
```

**Expected Output**:
- ~100K samples (after filtering)
- ~5B tokens total

---

## Week 2 Priorities

### 1. Long-Context Assembly
**Goal**: Create 8K-16K training sequences with document boundaries

**Tasks**:
- [ ] Adapt `data/make_long_context.py` for QA task
- [ ] Implement document packing (2-5 documents per sequence)
- [ ] Add document boundary tracking
- [ ] Test with 10 samples

**Script to create**: `data/create_long_context_qa.py`

**Example usage**:
```bash
python data/create_long_context_qa.py \
    --input data/processed/trivia_qa_train.jsonl \
    --output data/training/trivia_qa_8k.bin \
    --target_length 8192 \
    --documents_per_seq 3
```

---

### 2. Training Script (Stage 2)
**Goal**: QA instruction tuning + MSA learning

**Tasks**:
- [ ] Implement training loop
- [ ] Add wandb logging
- [ ] Checkpoint saving
- [ ] MSA-specific losses (optional: routing entropy regularization)

**File to create**: `train/train_qa_msa.py`

**Key features**:
```python
# Training loop
for batch in dataloader:
    tokens, doc_ids, labels = batch

    # Forward pass with MSA
    logits = model(tokens, doc_ids=doc_ids)

    # Loss: standard causal LM
    loss = F.cross_entropy(
        logits.view(-1, vocab_size),
        labels.view(-1)
    )

    # Optional: routing entropy regularization
    # Encourages sparse attention patterns
    if config.msa_routing_reg > 0:
        routing_entropy = compute_routing_entropy(attention_patterns)
        loss += config.msa_routing_reg * routing_entropy

    loss.backward()
    optimizer.step()
```

---

### 3. Base Model Integration
**Decision needed**: Fork nanochat or implement minimal GPT?

**Option A: Fork nanochat** (Recommended)
- Pros: Modern architecture, already has RoPE
- Cons: Need to understand their codebase
- Time: 2-3 hours to integrate MSA

**Option B: Minimal GPT**
- Pros: Full control, simpler
- Cons: More work to implement from scratch
- Time: 4-6 hours

**Action**: Review nanochat repo first
```bash
cd /Users/smaller225/code
git clone https://github.com/[nanochat-repo]  # Find actual repo
cd nanochat
# Review architecture, especially attention layers
```

---

### 4. LLM-as-a-Judge Evaluation
**Goal**: Implement 0-5 scale QA scoring

**File to create**: `eval/llm_as_judge.py`

**Key implementation**:
```python
import openai

def score_qa_response(query, predicted, gold, context):
    """Score QA response using GPT-4 (0-5 scale)."""
    prompt = f"""Rate this answer on a 0-5 scale following MSA paper criteria:

Query: {query}
Context: {context[:500]}...
Predicted Answer: {predicted}
Gold Answer: {gold}

Scoring (MSA Appendix A):
5 - Exactly matches gold answer
4 - All core info + minor additions
3 - Core info captured, slightly incomplete
2 - Partially relevant, missing key info
1 - Attempts answer but incorrect
0 - Unrelated or hallucination

Return only the score (0-5):"""

    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    score = int(response.choices[0].message.content.strip())
    return score
```

**Cost estimate**: ~$30-50 for 1K evaluations

---

## Week 3-4: Training

### Cloud GPU Setup
**Options**:
1. **RunPod** - A100 40GB @ $1.89/hr
2. **VESSL** - A100 @ $2.50/hr
3. **Lambda Labs** - A100 @ $1.99/hr

**Recommendation**: RunPod (lowest cost)

### Training Plan
**Stage 2: QA + MSA (8K-16K)**
- Data: 5B tokens (100K samples × 8-16K)
- Time: 20-25 hours on A100
- Cost: ~$40-50

**Stage 3: Long-context extension (32K)**
- Data: 2B tokens
- Time: 10-12 hours
- Cost: ~$20-25

---

## Week 5-6: Evaluation & Analysis

### Benchmarks
1. **TriviaQA QA** (LLM-as-Judge)
   - 8K, 16K, 32K contexts
   - Target: Score > 3.0 at 8K

2. **RULER** (Synthetic retrieval)
   - 4K, 8K, 16K, 32K
   - Target: 70%+ at 16K

3. **Analysis**
   - Routing pattern visualization
   - Document-wise RoPE effect
   - vs. baseline comparison

---

## Risks & Mitigation

### High Risk: MSA Routing Doesn't Learn
**Symptom**: Uniform attention, no sparsity
**Check**: Visualize attention patterns after training
**Mitigation**:
- Add entropy regularization loss
- Start with very sparse K=64
- Gradually increase to K=256

**Backup**: Fixed BM25-style routing

---

### High Risk: OOM at Long Context
**Symptom**: CUDA OOM at 16K+ sequences
**Mitigation**:
- Enable gradient checkpointing
- Reduce batch size to 4
- Use bfloat16 instead of float32

**Backup**: Target 16K instead of 32K

---

### Medium Risk: Data Preprocessing Slow
**Symptom**: Taking >6 hours for full dataset
**Mitigation**:
- Use multiprocessing (8 cores)
- Process in chunks
- Cache tokenization

---

## Success Metrics

### Week 1 (Current)
- [x] MSA attention implemented
- [x] Tests passing on CPU
- [ ] 1K samples preprocessed

### Week 2
- [ ] Long-context assembly working
- [ ] Training script ready
- [ ] Base model integrated

### Week 3-4
- [ ] Stage 2 training complete
- [ ] QA score > 2.0 at 8K
- [ ] RULER > 80% at 8K

### Week 5-6
- [ ] Stage 3 training complete
- [ ] QA score > 2.5 at 16K
- [ ] RULER > 70% at 16K
- [ ] Final report & analysis

---

## Resources

### Documentation
- MSA Paper: https://arxiv.org/abs/2603.23516
- TriviaQA: https://nlp.cs.washington.edu/triviaqa/
- RULER: https://github.com/hsiehjackson/RULER

### Code References
- Flash Attention 2: https://github.com/Dao-AILab/flash-attention
- RoPE Implementation: https://github.com/lucidrains/rotary-embedding-torch
- LM Evaluation Harness: https://github.com/EleutherAI/lm-evaluation-harness

### Similar Projects
- LongLoRA: https://github.com/dvlab-research/LongLoRA
- LongChat: https://github.com/DachengLi1/LongChat

---

## Questions?

### Technical
- MSA implementation details → Read `model/msa_attention.py`
- Data format → Read `data/prepare_qa_datasets.py`
- Testing → Run `python scripts/test_msa_quick.py`

### Project
- Progress → Read `WEEK1_STATUS.md`
- Quick start → Run `bash scripts/quick_start.sh`
- Overall plan → Read `README.md`

---

## Contact & Collaboration

If sharing this project:
1. GitHub repo (when ready)
2. Technical blog post (after results)
3. HuggingFace model (if successful)

---

**Last Updated**: 2026-03-31
**Next Review**: Week 2 (after data preprocessing)
