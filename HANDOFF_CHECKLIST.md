# 새 계정 핸드오프 체크리스트

**작성일**: 2026-03-31
**현재 상태**: Week 3 Day 1 완료 ✅
**다음 단계**: GPU 환경 설정 + Stage 2 학습

---

## ✅ 완료된 작업 (Week 1-3 Day 1)

### 코드 구현 (100% 완료)
- [x] NanoMSA 모델 (600+ lines, `model/nanomsa_model.py`)
- [x] Document-wise RoPE (위치 리셋)
- [x] Sparse Token Routing (Top-K=64-512)
- [x] Hybrid Attention (자동 전환)
- [x] Training pipeline (`train/train_qa_msa.py`)
- [x] 9/9 unit tests 통과

### 데이터 준비 (100% 완료)
- [x] TriviaQA 전처리 (61,852 samples → 170MB)
- [x] 장문맥 시퀀스 조립 (3,000 seqs, 8K each → 174MB)
- [x] Document boundary tracking
- [x] Test dataset (5 sequences)

### 검증 완료
- [x] CPU 학습 작동 확인 (느리지만 정상)
- [x] Forward/backward pass 정상
- [x] Gradient flow 확인
- [x] All unit tests 통과

---

## 📂 중요 파일 위치

### 코드 (Git 저장소)
```
model/nanomsa_model.py       # 메인 모델 (⭐ 가장 중요)
model/msa_attention.py       # MSA 컴포넌트
data/prepare_qa_datasets.py  # 전처리 스크립트
data/create_long_context_qa.py # 시퀀스 조립
train/train_qa_msa.py        # 학습 스크립트
configs/msa_config.py        # 설정
tests/test_msa_attention.py  # 테스트
```

### 데이터 (수동 전송 필요)
```
data/processed/trivia_qa_train.jsonl      # 61K samples, 170MB
data/training/trivia_qa_8k_pilot.jsonl    # 3K seqs, 174MB
data/training/trivia_qa_8k_test.jsonl     # 5 seqs, 296KB
```

### 문서
```
README.md                    # 전체 가이드 (⭐ 먼저 읽기)
SETUP.md                     # 빠른 셋업 가이드
CODE_REVIEW.md              # 상세 기술 분석
WEEK3_DAY1_COMPLETE.md      # Day 1 완료 보고서
HANDOFF_CHECKLIST.md        # 이 파일
```

---

## 🚀 새 환경에서 시작하기 (30분)

### 1단계: 코드 + 문서 (5분)

```bash
# 저장소 클론
git clone <your-nanomsa-repo>
cd NanoMSA

# 문서 확인
cat README.md              # 전체 개요
cat SETUP.md               # 빠른 셋업
cat WEEK3_DAY1_COMPLETE.md # 현재 진행 상황
```

### 2단계: 환경 설정 (10분)

```bash
# Python 환경
conda create -n nanomsa python=3.10 -y
conda activate nanomsa

# CPU용 (Mac 개발)
pip install torch torchvision torchaudio tiktoken tqdm datasets transformers pytest

# GPU용 (RunPod/VESSL)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install flash-attn --no-build-isolation  # 선택
pip install tiktoken tqdm datasets transformers
```

### 3단계: 검증 (5분)

```bash
# Import 확인
python -c "
import torch
from model.nanomsa_model import NanoMSA
print('✓ Import successful')
print(f'CUDA: {torch.cuda.is_available()}')
"

# Unit tests
pytest tests/test_msa_attention.py -v
# → 9 passed 나와야 함
```

### 4단계: 데이터 확인 (5분)

```bash
# 로컬에 이미 있는 경우
ls -lh data/processed/trivia_qa_train.jsonl
ls -lh data/training/trivia_qa_8k_pilot.jsonl

# GPU 서버로 전송 (SCP)
scp -r data/training/*.jsonl user@gpu:/workspace/NanoMSA/data/training/
scp -r data/processed/*.jsonl user@gpu:/workspace/NanoMSA/data/processed/

# 또는 GPU에서 재생성 (README.md 참고)
```

### 5단계: 테스트 실행 (5분)

```bash
# CPU에서 tiny model 테스트
python train/train_qa_msa.py \
    --train_data data/training/trivia_qa_8k_test.jsonl \
    --config tiny \
    --batch_size 2 \
    --epochs 1 \
    --test_mode

# 출력: Loss ~7.1, 정상 작동
```

---

## 📋 다음 단계 (Week 3 Day 2+)

### Day 2 Morning: CPU 최종 확인

```bash
# Stage 2 모델 로딩 테스트
python -c "
from model.nanomsa_model import create_nanomsa_model
import torch

model = create_nanomsa_model('stage2')
print(f'Stage 2: {sum(p.numel() for p in model.parameters()):,} params')

tokens = torch.randint(0, 65536, (1, 8192))
doc_ids = torch.zeros(1, 8192, dtype=torch.long)
logits = model(tokens, doc_ids)
print(f'✓ 8K forward: {tokens.shape} → {logits.shape}')
"
```

### Day 2 Afternoon: GPU 설정

1. **RunPod pod 생성**
   - Template: PyTorch 2.0+
   - GPU: A100 40GB ($1.89/hr)
   - Storage: 50GB

2. **환경 설정** (위 "새 환경에서 시작하기" 참고)

3. **데이터 전송** (SCP 또는 재생성)

4. **Tiny model GPU 테스트**
   ```bash
   python train/train_qa_msa.py \
       --train_data data/training/trivia_qa_8k_test.jsonl \
       --config tiny \
       --batch_size 2 \
       --epochs 1 \
       --test_mode

   # GPU에서는 ~10초/iteration (vs CPU 2분)
   ```

### Day 3: Pilot Training 시작

```bash
# 3K sequences, 1 epoch (검증용)
python train/train_qa_msa.py \
    --train_data data/training/trivia_qa_8k_pilot.jsonl \
    --config stage2 \
    --batch_size 8 \
    --epochs 1 \
    --output_dir checkpoints/pilot

# 예상: 8-10시간, $40-50
```

---

## 💰 예산 현황

```
사용: $0
남음: $300

예상 지출:
- Pilot (3K seqs, 1 epoch):    $40
- Stage 2 Full (20K, 3 epochs): $125
- Stage 3 (32K-64K):           $60
- Evaluation (GPT-4):          $40
-------------------------------------------
Total:                         $265
Buffer:                        $35
```

---

## 🐛 알려진 이슈 (모두 해결됨!)

1. ~~RoPE dimension mismatch~~ ✅ 해결
2. ~~Sequence length overflow~~ ✅ 해결
3. ~~TriviaQA format error~~ ✅ 해결
4. ~~Vocab size mismatch~~ ✅ 해결
5. ~~Causal mask test failure~~ ✅ 해결

**상세**: CODE_REVIEW.md 참고

---

## 📞 문제 해결 순서

1. **README.md** 먼저 읽기 (전체 그림)
2. **SETUP.md** 보고 환경 설정
3. **pytest 실행** (`tests/test_msa_attention.py -v`)
4. **Known Issues** 섹션 확인 (README.md)
5. **CODE_REVIEW.md** 참고 (구현 디테일)
6. **WEEK3_DAY1_COMPLETE.md** 참고 (디버깅 과정)

---

## 🎯 Success Criteria

### Minimum (반드시)
- ✅ MSA 구현 완료
- ✅ Training pipeline 완성
- ⏳ Stage 2 학습 완료

### Target (목표)
- ⏳ TriviaQA 8K: Score > 3.0
- ⏳ TriviaQA 16K: Score > 2.5
- ⏳ RULER 32K: > 70%

### Stretch (추가)
- ⏳ 64K evaluation
- ⏳ GitHub 오픈소스
- ⏳ 기술 블로그

---

## 📊 프로젝트 타임라인

```
Week 1:   ████████████████████ 100% (Foundation)
Week 2:   ██████████████░░░░░░  70% (Data + pipeline)
Week 3-1: ████████████████████ 100% (MSA 구현)
Week 3-2: ░░░░░░░░░░░░░░░░░░░░   0% (GPU setup) ← 다음
Week 3-3: ░░░░░░░░░░░░░░░░░░░░   0% (Stage 2 training)
Week 4:   ░░░░░░░░░░░░░░░░░░░░   0% (16K-32K)

Total:    ████████████░░░░░░░░  63%
```

---

## ✨ 핵심 포인트

### MSA의 3대 혁신

1. **Document-wise RoPE**: 문서 경계에서 위치 리셋
   ```python
   doc_ids:   [0, 0, 0, 1, 1, 1, 2, 2, 2]
   positions: [0, 1, 2, 0, 1, 2, 0, 1, 2]  # 리셋!
   ```

2. **Sparse Routing**: Top-K=256 선택
   ```python
   Q @ K → [B, H, T, T] → topk(K=256) → [B, H, T, K]
   # 390x speedup (N=100K, K=256)
   ```

3. **Hybrid Strategy**: 자동 전환
   ```python
   if T > K:
       sparse_attention()  # MSA
   else:
       standard_attention()  # 빠름
   ```

### 데이터 구조

```
TriviaQA → QA pairs → 장문맥 시퀀스
138K      61K         3K sequences
          (필터링)    (8K tokens each)
                      (3 docs/seq)
```

---

## 🔗 빠른 링크

- **전체 가이드**: README.md
- **빠른 셋업**: SETUP.md
- **기술 분석**: CODE_REVIEW.md
- **진행 상황**: WEEK3_DAY1_COMPLETE.md
- **테스트 실행**: `pytest tests/test_msa_attention.py -v`
- **CPU 테스트**: `python train/train_qa_msa.py --test_mode`

---

**Last Updated**: 2026-03-31
**Status**: ✅ Week 3 Day 1 완료, GPU 준비 중
**Next Action**: GPU 환경 설정 (Day 2)
**Estimated Time to Training**: 4-6 hours (setup) + 8-10 hours (pilot)
