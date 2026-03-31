# NanoMSA: Lightweight Memory Sparse Attention

**첫 오픈소스 MSA (Memory Sparse Attention) 구현**

경량 모델(~500M 파라미터)에서 MSA의 핵심 메커니즘을 구현하여 16K → 64K 장문맥 처리를 가능하게 하는 프로젝트입니다.

---

## 📋 목차

- [프로젝트 개요](#프로젝트-개요)
- [현재 진행 상황](#현재-진행-상황)
- [프로젝트 구조](#프로젝트-구조)
- [환경 설정](#환경-설정)
- [데이터셋 준비](#데이터셋-준비)
- [모델 아키텍처](#모델-아키텍처)
- [학습 방법](#학습-방법)
- [다음 단계](#다음-단계)
- [주요 파일 설명](#주요-파일-설명)
- [참고 문서](#참고-문서)

---

## 🎯 프로젝트 개요

### MSA (Memory Sparse Attention)란?

MSA는 Meta AI에서 발표한 혁신적인 attention 메커니즘으로:
- **100M 토큰**까지의 장문맥 처리
- **9% 미만**의 성능 저하
- **O(N×K)** 복잡도 (vs O(N²) standard attention)

**논문**: [MSA: Memory Sparse Attention](https://arxiv.org/abs/2603.23516)

### NanoMSA의 목표

1. ✅ **첫 오픈소스 MSA 구현** (공식 코드 미공개)
2. ✅ **경량 모델 검증** (561M params, 7B+ 아닌)
3. ⏳ **장문맥 QA 학습** (TriviaQA, 8K→64K)
4. ⏳ **커뮤니티 기여** (교육적 가치 + 재현 가능)

### 핵심 혁신

**1. Document-wise RoPE**
- 위치 인코딩이 문서 경계에서 **리셋**
- 독립적인 문서를 하나의 시퀀스로 처리
- 장문맥에서 위치 충돌 방지

**2. Sparse Token Routing**
- Top-K attention (K=64-512)
- Query와 관련된 토큰만 선택
- 390x 속도 향상 (N=100K, K=256 시)

**3. Hybrid Memory Strategy**
- GPU: 최근 토큰 (4K-8K)
- CPU: 이전 토큰 sparse retrieval
- 메모리 효율적 장문맥 처리

---

## 📊 현재 진행 상황

### Week 3 Day 1 완료 ✅ (2026-03-31)

**구현 완료:**
- ✅ Full NanoMSA model (600+ lines)
- ✅ nanochat + MSA 통합
- ✅ Document-wise RoPE 작동
- ✅ Sparse token routing 구현
- ✅ Hybrid attention strategy
- ✅ Training pipeline 통합
- ✅ 9/9 unit tests 통과
- ✅ CPU 학습 검증 (느리지만 작동)

**데이터셋 준비 완료:**
- ✅ TriviaQA 전처리 (61,852 samples)
- ✅ 장문맥 시퀀스 생성 (3,000 sequences, 8K each)
- ✅ Document boundary tracking
- ✅ 174MB pilot dataset

**다음 단계:**
- ⏳ GPU 환경 설정 (Day 2)
- ⏳ Stage 2 QA 학습 시작 (Day 3)
- ⏳ 16K-64K extension (Week 3-4)

**상세 보고:** `WEEK3_DAY1_COMPLETE.md` 참고

---

## 📁 프로젝트 구조

```
NanoMSA/
├── README.md                        # 이 파일
├── WEEK3_DAY1_COMPLETE.md          # Day 1 완료 보고서
├── CODE_REVIEW.md                  # 상세 코드 리뷰
│
├── model/                          # 모델 구현
│   ├── nanomsa_model.py           # ⭐ NanoMSA 메인 모델
│   ├── msa_attention.py           # MSA attention 컴포넌트
│   └── nanochat/                  # nanochat base (submodule)
│
├── data/                          # 데이터 파이프라인
│   ├── prepare_qa_datasets.py     # TriviaQA 전처리
│   ├── create_long_context_qa.py  # 장문맥 시퀀스 조립
│   ├── raw/                       # 원본 데이터 (gitignore)
│   ├── processed/                 # 전처리된 QA pairs
│   │   └── trivia_qa_train.jsonl # 61,852 samples, 170MB
│   └── training/                  # 학습용 시퀀스
│       └── trivia_qa_8k_pilot.jsonl # 3,000 seqs, 174MB
│
├── train/                         # 학습 스크립트
│   └── train_qa_msa.py           # Stage 2 QA 학습
│
├── eval/                          # 평가 스크립트
│   └── (TBD: LLM-as-a-Judge)
│
├── configs/                       # 모델 설정
│   └── msa_config.py             # Stage 2/3 configs
│
├── tests/                         # 유닛 테스트
│   └── test_msa_attention.py     # 9/9 tests 통과
│
└── notebooks/                     # 분석용 노트북
    └── (TBD)
```

---

## 🔧 환경 설정

### 필수 요구사항

- **Python**: 3.10+
- **PyTorch**: 2.0+ (GPU용은 CUDA 11.8+)
- **메모리**:
  - 개발/테스트: 16GB RAM (Mac)
  - 학습: A100 40GB (RunPod/VESSL)

### 설치 방법

#### 1. 저장소 클론

```bash
git clone <your-nanomsa-repo>
cd NanoMSA
```

#### 2. Python 환경 설정

```bash
# Conda 추천
conda create -n nanomsa python=3.10
conda activate nanomsa

# 또는 venv
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate  # Windows
```

#### 3. Dependencies 설치

**CPU 개발용 (Mac):**
```bash
pip install torch torchvision torchaudio
pip install tiktoken tqdm datasets transformers
pip install pytest  # 테스트용
```

**GPU 학습용 (RunPod/VESSL):**
```bash
# PyTorch with CUDA
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Flash Attention 2 (선택, 속도 향상)
pip install flash-attn --no-build-isolation

# 나머지 dependencies
pip install tiktoken tqdm datasets transformers
```

#### 4. 설치 확인

```bash
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')

from model.nanomsa_model import NanoMSA
print('✓ NanoMSA import successful')
"
```

---

## 📦 데이터셋 준비

### 현재 상태: ✅ 완료 (Pilot Dataset)

이미 준비된 데이터:
- `data/processed/trivia_qa_train.jsonl` (61,852 QA pairs)
- `data/training/trivia_qa_8k_pilot.jsonl` (3,000 sequences)
- `data/training/trivia_qa_8k_test.jsonl` (5 sequences, 테스트용)

**새 환경에서 데이터 재사용:**

```bash
# 데이터 파일들이 이미 있다면 바로 사용 가능
ls -lh data/processed/
ls -lh data/training/

# 또는 새 GPU 환경에 복사
scp -r data/training/*.jsonl user@gpu-server:/workspace/NanoMSA/data/training/
```

### (선택) 처음부터 데이터 생성하기

#### Step 1: TriviaQA 다운로드

```bash
python -c "
from datasets import load_dataset

# TriviaQA 다운로드
dataset = load_dataset('trivia_qa', 'rc.wikipedia')

# JSONL로 저장
import json
from pathlib import Path

output_dir = Path('data/raw/trivia_qa')
output_dir.mkdir(parents=True, exist_ok=True)

for split in ['train', 'validation']:
    output_file = output_dir / f'{split}.jsonl'
    with open(output_file, 'w') as f:
        for item in dataset[split]:
            f.write(json.dumps({
                'id': item['question_id'],
                'question': item['question'],
                'answer': item['answer']['value'],
                'answer_aliases': item['answer']['aliases'],
                'entity_pages': item['entity_pages'],
                'source': 'trivia_qa'
            }) + '\\n')
    print(f'Saved {split} to {output_file}')
"
```

#### Step 2: QA 전처리

```bash
python data/prepare_qa_datasets.py \
    --input_dir data/raw/trivia_qa \
    --output_file data/processed/trivia_qa_train.jsonl \
    --split train

# 출력: 61,852 samples, 170MB
```

**주요 처리:**
- Context 추출 (Wikipedia pages, max 500 tokens)
- 품질 필터링 (45% 제거)
- 토큰 카운팅 (tiktoken)

#### Step 3: 장문맥 시퀀스 조립

```bash
# Pilot (3,000 sequences, 8K each)
python data/create_long_context_qa.py \
    --input data/processed/trivia_qa_train.jsonl \
    --output data/training/trivia_qa_8k_pilot.jsonl \
    --target_length 8192 \
    --qa_per_seq 3 \
    --max_sequences 3000

# 출력: 3,000 sequences, 174MB
```

**주요 처리:**
- 3개 QA pairs → 1 시퀀스 (8K tokens)
- Document boundary tracking (`doc_ids`)
- Special tokens 추가 (`<|doc_start|>`, `<|query|>`, etc.)

---

## 🧠 모델 아키텍처

### NanoMSA 구조

```python
NanoMSA (561M parameters, Stage 2 config)
├── Token Embedding (65536 vocab → 1280 dim)
├── 20 Transformer Blocks
│   ├── MSACausalSelfAttention
│   │   ├── Q, K, V projections (1280 → 1280)
│   │   ├── Document-wise RoPE ✅
│   │   │   └─ Positions reset at doc boundaries
│   │   ├── Sparse Token Routing ✅
│   │   │   └─ Top-K=256 selection
│   │   ├── QK Normalization (RMSNorm)
│   │   └── Hybrid Attention
│   │       ├─ if T > K: Sparse attention
│   │       └─ else: Standard causal attention
│   └── MLP (ReLU^2)
│       └─ 1280 → 5120 → 1280
└── LM Head (untied, 1280 → 65536)
```

### MSA 핵심 메커니즘

**1. Document-wise RoPE (`compute_doc_positions`)**

```python
# 입력
doc_ids = [0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2]

# 출력 (각 문서마다 0부터 시작)
positions = [0, 1, 2, 3, 0, 1, 2, 0, 1, 2, 3, 4]

# 효과: 문서 간 위치 충돌 방지
```

**2. Sparse Token Routing (`SparseTokenRouter`)**

```python
# Query-Key similarity 계산
scores = q @ k.transpose(-2, -1)  # [B, H, T, T]

# Top-K 선택 (K=256)
top_k_indices = torch.topk(scores, k=256, dim=-1).indices

# 선택된 토큰만으로 attention
k_sparse = gather(k, top_k_indices)  # [B, H, T, K]
v_sparse = gather(v, top_k_indices)
output = softmax(q @ k_sparse) @ v_sparse
```

**3. Hybrid Strategy**

```python
def forward(self, x, doc_ids):
    T = x.shape[1]

    if T > self.k_sparse and self.msa_enabled:
        # 긴 시퀀스 → Sparse attention
        return self._sparse_attention(q, k, v)
    else:
        # 짧은 시퀀스 → Standard attention
        return self._standard_attention(q, k, v)
```

### 설정 옵션

**configs/msa_config.py:**

```python
# Tiny (테스트용)
- n_layer: 4
- n_embd: 256
- block_size: 512
- msa_k_sparse: 64
- Total: 3.7M params

# Stage 2 (QA 학습)
- n_layer: 20
- n_embd: 1280
- block_size: 16384
- msa_k_sparse: 256
- Total: 561M params

# Stage 3 (Long-context)
- n_layer: 20
- n_embd: 1280
- block_size: 65536
- msa_k_sparse: 512
- Total: 561M params
```

---

## 🚀 학습 방법

### Quick Test (CPU, 5 sequences)

```bash
python train/train_qa_msa.py \
    --train_data data/training/trivia_qa_8k_test.jsonl \
    --config tiny \
    --batch_size 2 \
    --epochs 1 \
    --test_mode

# 출력:
# - 3.7M params
# - Loss ~7.1
# - ~2 min/iteration (CPU)
```

### Stage 2 QA 학습 (GPU, 8K context)

```bash
python train/train_qa_msa.py \
    --train_data data/training/trivia_qa_8k_pilot.jsonl \
    --config stage2 \
    --batch_size 8 \
    --epochs 3 \
    --learning_rate 1e-5 \
    --output_dir checkpoints/stage2

# 예상 시간: 20-25시간 (A100 40GB)
# 예상 비용: $100-125
```

### (향후) Stage 3 Long-context (32K-64K)

```bash
# 16K sequences
python data/create_long_context_qa.py \
    --input data/processed/trivia_qa_train.jsonl \
    --output data/training/trivia_qa_16k.jsonl \
    --target_length 16384 \
    --qa_per_seq 5

# Train
python train/train_qa_msa.py \
    --train_data data/training/trivia_qa_16k.jsonl \
    --config stage3 \
    --batch_size 4 \
    --epochs 2
```

---

## 📈 다음 단계 (Week 3 Day 2+)

### Day 2 Morning: Final CPU Verification

```bash
cd /Users/smaller225/code/NanoMSA

# Stage 2 모델 로딩 테스트
python -c "
from model.nanomsa_model import create_nanomsa_model
import torch

model = create_nanomsa_model('stage2')
print(f'Stage 2: {sum(p.numel() for p in model.parameters()):,} params')

# 8K forward test
tokens = torch.randint(0, 65536, (1, 8192))
doc_ids = torch.zeros(1, 8192, dtype=torch.long)
logits = model(tokens, doc_ids)
print(f'✓ 8K forward: {tokens.shape} → {logits.shape}')
"
```

### Day 2 Afternoon: GPU 환경 설정

#### 1. GPU Provider 선택

**추천: RunPod A100 40GB**
- 가격: $1.89/hr
- 사양: A100 40GB, 16 vCPU, 120GB RAM
- PyTorch 이미지 선택

**대안:**
- VESSL AI ($2-3/hr)
- Lambda Labs ($1.10/hr, V100)

#### 2. 환경 설정

```bash
# RunPod pod 접속 후
cd /workspace

# 저장소 클론
git clone <your-nanomsa-repo>
cd NanoMSA

# Dependencies 설치
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install flash-attn --no-build-isolation
pip install tiktoken tqdm datasets transformers

# GPU 확인
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, Device: {torch.cuda.get_device_name(0)}')"
```

#### 3. 데이터 전송

**Option A: Upload (빠른 인터넷)**
```bash
# Local → RunPod
scp -r data/training/*.jsonl root@<pod-ip>:/workspace/NanoMSA/data/training/
```

**Option B: Regenerate (느린 업로드)**
```bash
# GPU 서버에서 직접 생성
python data/prepare_qa_datasets.py --input_dir data/raw/trivia_qa --output_file data/processed/trivia_qa_train.jsonl --split train
python data/create_long_context_qa.py --input data/processed/trivia_qa_train.jsonl --output data/training/trivia_qa_8k_pilot.jsonl --target_length 8192 --qa_per_seq 3 --max_sequences 3000
```

### Day 3: Pilot Training

```bash
# 3K sequences, 1 epoch (검증용)
python train/train_qa_msa.py \
    --train_data data/training/trivia_qa_8k_pilot.jsonl \
    --config stage2 \
    --batch_size 8 \
    --epochs 1 \
    --output_dir checkpoints/pilot

# 예상 시간: 8-10시간
# 예상 비용: $40-50
```

### Week 3-4: Full Stage 2 Training

```bash
# Full dataset 생성 (선택)
python data/create_long_context_qa.py \
    --input data/processed/trivia_qa_train.jsonl \
    --output data/training/trivia_qa_8k_full.jsonl \
    --target_length 8192 \
    --qa_per_seq 3
# → 20K sequences

# Train
python train/train_qa_msa.py \
    --train_data data/training/trivia_qa_8k_full.jsonl \
    --config stage2 \
    --batch_size 8 \
    --epochs 3 \
    --output_dir checkpoints/stage2
```

---

## 📚 주요 파일 설명

### 모델 (`model/`)

#### `nanomsa_model.py` (⭐ 핵심)
- **NanoMSA**: 메인 모델 클래스
- **MSACausalSelfAttention**: MSA attention 구현
- **compute_doc_positions**: Document-wise RoPE
- **create_nanomsa_model**: 편의 함수

**주요 메서드:**
```python
def forward(self, tokens, doc_ids=None):
    """
    Args:
        tokens: [B, T] token IDs
        doc_ids: [B, T] document IDs (for doc-wise RoPE)
    Returns:
        logits: [B, T, vocab_size]
    """
```

#### `msa_attention.py`
- **DocumentWiseRoPE**: RoPE with document boundaries
- **SparseTokenRouter**: Top-K routing
- **MSAConfig**: 설정 클래스

### 데이터 (`data/`)

#### `prepare_qa_datasets.py`
- TriviaQA → QA pairs 변환
- Context 추출, 필터링
- 토큰 카운팅

**사용:**
```bash
python data/prepare_qa_datasets.py \
    --input_dir data/raw/trivia_qa \
    --output_file data/processed/trivia_qa_train.jsonl \
    --split train \
    --max_samples 1000  # 테스트용
```

#### `create_long_context_qa.py`
- QA pairs → 장문맥 시퀀스
- Document boundary tracking
- Special tokens 추가

**사용:**
```bash
python data/create_long_context_qa.py \
    --input data/processed/trivia_qa_train.jsonl \
    --output data/training/trivia_qa_8k.jsonl \
    --target_length 8192 \
    --qa_per_seq 3
```

### 학습 (`train/`)

#### `train_qa_msa.py`
- Stage 2 QA 학습 스크립트
- QADataset, collate_fn
- Training loop
- Checkpoint 저장

**주요 기능:**
- Causal LM loss
- Gradient clipping
- Test mode (tiny config)
- Vocab clipping (test용)

### 테스트 (`tests/`)

#### `test_msa_attention.py`
- 9개 unit tests (모두 통과 ✅)
- Document-wise RoPE 검증
- Sparse attention 검증
- Causal masking 검증
- Full model 검증

**실행:**
```bash
pytest tests/test_msa_attention.py -v

# 결과:
# test_document_wise_rope PASSED
# test_sparse_routing PASSED
# test_causal_masking PASSED
# ... (9/9 passed)
```

### 설정 (`configs/`)

#### `msa_config.py`
- Tiny, Stage 2, Stage 3 configs
- `get_nanomsa_config(name)` 함수
- MSA 설정 (k_sparse, doc_rope, 등)

---

## 📖 참고 문서

### 프로젝트 문서

- **WEEK3_DAY1_COMPLETE.md**: Day 1 완료 상세 보고서
- **CODE_REVIEW.md**: MSA 작동 원리 + 구현 이슈 분석
- **WEEK2_STATUS.md**: Week 2 진행 상황

### 외부 리소스

- **MSA Paper**: https://arxiv.org/abs/2603.23516
- **nanochat**: https://github.com/karpathy/nanochat
- **TriviaQA**: https://huggingface.co/datasets/trivia_qa

---

## 🐛 Known Issues & Solutions

### 1. RoPE Dimension Mismatch
**문제**: `RuntimeError: size mismatch at dimension 3`
**원인**: cos/sin을 head_dim 전체로 줬는데 절반씩 split 필요
**해결**: `apply_rotary_emb`에서 cos/sin을 절반씩 split

### 2. Sequence Length Overflow
**문제**: `IndexError: index 8192 out of range [512]`
**원인**: RoPE cache가 512로 precompute됐는데 8K data
**해결**: `_extend_rope` 동적 확장

### 3. TriviaQA Format
**문제**: `'str' object has no attribute 'get'`
**원인**: TriviaQA가 Dict[List] 형식 (List[Dict] 아님)
**해결**: `isinstance` 체크로 두 포맷 모두 지원

### 4. Vocab Size Mismatch
**문제**: `IndexError: index out of range in self`
**원인**: tiktoken 100K vocab vs tiny config 1024 vocab
**해결**: Test mode에서 `torch.clamp(tokens, 0, vocab_size-1)`

### 5. Causal Mask Test Failure
**문제**: Position 0에서 future tokens attend
**원인**: topk가 -inf scores도 반환
**해결**: `valid_mask = ~torch.isinf(scores)` 필터링

---

## 💰 예산 계획

### 현재 지출: $0

### 예상 지출 (Week 3-6)

| Stage | 시간 | GPU | 비용 |
|-------|------|-----|------|
| Stage 2 Pilot | 8h | A100 | $40 |
| Stage 2 Full | 25h | A100 | $125 |
| Stage 3 (32K-64K) | 12h | A100 | $60 |
| Evaluation | - | GPT-4 API | $40 |
| **Total** | **45h** | - | **$265** |

**버퍼**: $35 (총 $300 이내)

---

## 🎯 Success Criteria

### Minimum (반드시 달성)
- ✅ MSA attention 구현 완료
- ✅ Document-wise RoPE 작동
- ✅ Sparse routing 작동
- ✅ Training pipeline 완성
- ⏳ Stage 2 학습 완료

### Target (목표)
- ⏳ TriviaQA 8K: LLM-as-judge score > 3.0
- ⏳ TriviaQA 16K: Score > 2.5
- ⏳ RULER 32K: Accuracy > 70%

### Stretch (추가)
- ⏳ 64K evaluation
- ⏳ GitHub 오픈소스 공개
- ⏳ 기술 블로그 포스트

---

## 🤝 Contributing

현재 개인 프로젝트이지만 향후 오픈소스 공개 예정입니다.

---

## 📝 License

TBD (MIT 예정)

---

## 📧 Contact

Issues 또는 질문은 GitHub Issues를 이용해주세요.

---

**Last Updated**: 2026-03-31
**Status**: Week 3 Day 1 완료, GPU 학습 준비 중
**Next Milestone**: Stage 2 QA training on GPU
