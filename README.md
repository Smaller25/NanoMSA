# NanoMSA

**첫 오픈소스 MSA (Memory Sparse Attention) 구현**

경량 모델(561M params)로 16K → 64K 장문맥 처리를 목표로 하는 프로젝트입니다.

---

## 🎯 프로젝트 개요

### MSA란?

Meta AI의 혁신적인 attention 메커니즘:
- **100M 토큰** 장문맥 처리
- **O(N×K)** 복잡도 (vs O(N²) standard)
- **9% 미만** 성능 저하

**논문**: [arxiv:2603.23516](https://arxiv.org/abs/2603.23516)

### 핵심 혁신

```python
1. Document-wise RoPE    # 문서 경계에서 위치 리셋
2. Sparse Token Routing  # Top-K=256 선택
3. Hybrid Memory         # GPU cache + CPU retrieval
```

---

## 📊 현재 상태

**Week 3 Day 1 완료** (2026-03-31) ✅

```
✅ NanoMSA 모델 구현 (600+ lines)
✅ Document-wise RoPE 작동
✅ Sparse routing 구현
✅ Training pipeline 완성
✅ 9/9 unit tests 통과
✅ TriviaQA 데이터셋 (3K sequences, 8K tokens)

⏳ GPU 환경 설정 (Day 2)
⏳ Stage 2 QA 학습 (Day 3+)
```

**상세**: [WEEK3_DAY1_COMPLETE.md](WEEK3_DAY1_COMPLETE.md)

---

## 🚀 Quick Start

### 1. 설치 (5분)

```bash
git clone https://github.com/Smaller25/NanoMSA.git
cd NanoMSA

# Python 환경
conda create -n nanomsa python=3.10 -y
conda activate nanomsa

# Dependencies
pip install torch tiktoken tqdm datasets transformers pytest
```

### 2. 테스트 (2분)

```bash
# Unit tests
pytest tests/test_msa_attention.py -v
# → 9 passed 확인

# CPU 학습 테스트
python train/train_qa_msa.py \
    --train_data data/training/trivia_qa_8k_test.jsonl \
    --config tiny \
    --test_mode
```

### 3. 데이터 준비

**Option A: 이미 있는 경우**
```bash
ls data/training/trivia_qa_8k_pilot.jsonl  # 3K seqs, 174MB
```

**Option B: 재생성**
```bash
# Step 1: TriviaQA 전처리
python data/prepare_qa_datasets.py \
    --input_dir data/raw/trivia_qa \
    --output_file data/processed/trivia_qa_train.jsonl \
    --split train

# Step 2: 장문맥 시퀀스 조립
python data/create_long_context_qa.py \
    --input data/processed/trivia_qa_train.jsonl \
    --output data/training/trivia_qa_8k_pilot.jsonl \
    --target_length 8192 \
    --qa_per_seq 3 \
    --max_sequences 3000
```

**상세 가이드**: [SETUP.md](SETUP.md)

---

## 📁 프로젝트 구조

```
NanoMSA/
├── model/
│   ├── nanomsa_model.py      # ⭐ 메인 모델 (MSA 구현)
│   └── msa_attention.py      # MSA 컴포넌트
├── data/
│   ├── prepare_qa_datasets.py
│   └── create_long_context_qa.py
├── train/
│   └── train_qa_msa.py       # Stage 2 학습
├── tests/
│   └── test_msa_attention.py # 9/9 tests
└── configs/
    └── msa_config.py         # Tiny/Stage2/Stage3
```

---

## 🧠 모델 아키텍처

```python
NanoMSA (561M params)
├── Token Embedding (65K vocab → 1280 dim)
├── 20 × Transformer Blocks
│   ├── MSACausalSelfAttention
│   │   ├── Document-wise RoPE ✅
│   │   ├── Sparse Routing (Top-K=256) ✅
│   │   └── Hybrid Strategy ✅
│   └── MLP (ReLU²)
└── LM Head (1280 → 65K)
```

**작동 방식**:
```python
# Document-wise positions
doc_ids:   [0, 0, 0, 1, 1, 1, 2, 2, 2]
positions: [0, 1, 2, 0, 1, 2, 0, 1, 2]  # 리셋!

# Sparse attention
if seq_len > K:
    top_k_indices = topk(Q @ K, k=256)  # O(N×K)
else:
    standard_attention()  # O(N²)
```

**기술 상세**: [CODE_REVIEW.md](CODE_REVIEW.md)

---

## 🎓 학습 방법

### Stage 2: QA + MSA (8K context)

```bash
python train/train_qa_msa.py \
    --train_data data/training/trivia_qa_8k_pilot.jsonl \
    --config stage2 \
    --batch_size 8 \
    --epochs 3 \
    --output_dir checkpoints/stage2

# A100 40GB: 20-25시간, ~$100-125
```

### Stage 3: Long-context (32K-64K)

```bash
# 16K sequences 생성
python data/create_long_context_qa.py \
    --target_length 16384 \
    --qa_per_seq 5

# 학습
python train/train_qa_msa.py \
    --config stage3 \
    --batch_size 4
```

---

## 📈 다음 단계

### Day 2: GPU 환경 설정

**RunPod 추천** (A100 40GB, $1.89/hr)

```bash
# 환경 설정
pip install torch --index-url https://download.pytorch.org/whl/cu118
pip install flash-attn --no-build-isolation
pip install tiktoken tqdm datasets transformers

# 데이터 전송
scp -r data/training/*.jsonl user@gpu:/workspace/NanoMSA/data/training/
```

### Day 3: Pilot Training

```bash
# 3K sequences, 1 epoch (검증용)
python train/train_qa_msa.py \
    --train_data data/training/trivia_qa_8k_pilot.jsonl \
    --config stage2 \
    --batch_size 8 \
    --epochs 1

# 예상: 8-10시간, $40-50
```

**상세 가이드**: [SETUP.md](SETUP.md#gpu-환경-설정)

---

## 📚 문서

| 문서 | 내용 | 대상 |
|------|------|------|
| **[HANDOFF_CHECKLIST.md](HANDOFF_CHECKLIST.md)** | 빠른 참조 체크리스트 | ⭐ 시작점 |
| **[SETUP.md](SETUP.md)** | 상세 셋업 가이드 | 환경 설정 |
| **[CODE_REVIEW.md](CODE_REVIEW.md)** | MSA 구현 분석 | 기술 이해 |
| **[WEEK3_DAY1_COMPLETE.md](WEEK3_DAY1_COMPLETE.md)** | 진행 상황 보고서 | 현재 상태 |

---

## 🐛 Troubleshooting

### Import Error
```bash
export PYTHONPATH=/path/to/NanoMSA:$PYTHONPATH
python -c "from model.nanomsa_model import NanoMSA; print('OK')"
```

### CUDA OOM
```bash
# batch_size 줄이기
python train/train_qa_msa.py --batch_size 4  # 8 → 4
```

### 데이터 없음
```bash
# 파일 확인
ls -lh data/training/trivia_qa_8k_pilot.jsonl

# 재생성 (README 위 "데이터 준비" 참고)
```

**전체 이슈 목록**: [SETUP.md#troubleshooting](SETUP.md#troubleshooting)

---

## 🎯 Success Criteria

```
Minimum: ✅ MSA 구현 + Training pipeline
Target:  ⏳ TriviaQA 8K score > 3.0, 16K > 2.5
Stretch: ⏳ 64K evaluation + GitHub 오픈소스
```

---

## 💰 예산

```
사용: $0
남음: $300
예상: $265 (Pilot $40 + Stage2 $125 + Stage3 $60 + Eval $40)
```

---

## 📖 References

- **MSA Paper**: https://arxiv.org/abs/2603.23516
- **nanochat**: https://github.com/karpathy/nanochat
- **TriviaQA**: https://huggingface.co/datasets/trivia_qa

---

## 🤝 Contributing

현재 개인 프로젝트이지만 향후 오픈소스 공개 예정입니다.

---

**Last Updated**: 2026-03-31
**Status**: Week 3 Day 1 완료, GPU 학습 준비 중
**Next**: GPU 환경 설정 → Pilot training
