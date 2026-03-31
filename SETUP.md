# 빠른 셋업 가이드

다른 환경/계정에서 NanoMSA를 빠르게 시작하기 위한 가이드입니다.

---

## 🚀 5분 Quick Start

### 1. 환경 설정 (2분)

```bash
# 프로젝트 클론
git clone <your-nanomsa-repo>
cd NanoMSA

# Python 환경
conda create -n nanomsa python=3.10 -y
conda activate nanomsa

# CPU (개발용)
pip install torch torchvision torchaudio tiktoken tqdm datasets transformers pytest

# GPU (학습용) - CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install tiktoken tqdm datasets transformers
```

### 2. 설치 확인 (30초)

```bash
python -c "
import torch
from model.nanomsa_model import NanoMSA
print(f'PyTorch: {torch.__version__}')
print(f'CUDA: {torch.cuda.is_available()}')
print('✓ NanoMSA import OK')
"
```

### 3. 데이터 확인 (30초)

```bash
# 이미 준비된 데이터
ls -lh data/processed/trivia_qa_train.jsonl  # 61K samples, 170MB
ls -lh data/training/trivia_qa_8k_pilot.jsonl  # 3K sequences, 174MB

# 없으면 README.md의 "데이터셋 준비" 섹션 참고
```

### 4. 테스트 실행 (1분)

```bash
# Unit tests (모두 통과해야 함)
pytest tests/test_msa_attention.py -v

# 출력: 9 passed
```

### 5. CPU 학습 테스트 (1분)

```bash
python train/train_qa_msa.py \
    --train_data data/training/trivia_qa_8k_test.jsonl \
    --config tiny \
    --batch_size 2 \
    --epochs 1 \
    --test_mode

# 출력: Loss ~7.1, 느리지만 작동
```

---

## 📦 현재 상태 체크리스트

### 구현 완료 ✅

- [x] NanoMSA model (600+ lines)
- [x] Document-wise RoPE
- [x] Sparse token routing
- [x] Hybrid attention
- [x] Training pipeline
- [x] 9/9 unit tests 통과
- [x] TriviaQA 전처리 (61K samples)
- [x] 장문맥 시퀀스 (3K seqs, 8K each)

### 다음 단계 ⏳

- [ ] GPU 환경 설정
- [ ] Stage 2 QA 학습 (8K context)
- [ ] 16K-64K extension
- [ ] LLM-as-a-Judge evaluation

---

## 🖥️ GPU 환경 셋업 (RunPod 기준)

### 1. Pod 생성

- **Template**: PyTorch 2.0+
- **GPU**: A100 40GB ($1.89/hr)
- **Storage**: 50GB

### 2. 프로젝트 설정

```bash
# Pod SSH 접속 후
cd /workspace

# 저장소 클론
git clone <your-nanomsa-repo>
cd NanoMSA

# Dependencies
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install flash-attn --no-build-isolation  # 선택
pip install tiktoken tqdm datasets transformers

# GPU 확인
nvidia-smi
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

### 3. 데이터 전송

**Option A: SCP 업로드**
```bash
# Local에서 실행
scp -r data/training/*.jsonl root@<pod-ip>:/workspace/NanoMSA/data/training/
scp -r data/processed/*.jsonl root@<pod-ip>:/workspace/NanoMSA/data/processed/
```

**Option B: 재생성 (느린 업로드 시)**
```bash
# Pod에서 실행
python data/prepare_qa_datasets.py \
    --input_dir data/raw/trivia_qa \
    --output_file data/processed/trivia_qa_train.jsonl \
    --split train

python data/create_long_context_qa.py \
    --input data/processed/trivia_qa_train.jsonl \
    --output data/training/trivia_qa_8k_pilot.jsonl \
    --target_length 8192 \
    --qa_per_seq 3 \
    --max_sequences 3000
```

### 4. Pilot Training 시작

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

---

## 🔍 Troubleshooting

### 문제 1: CUDA Out of Memory

```bash
# batch_size 줄이기
python train/train_qa_msa.py --batch_size 4  # 8 → 4

# 또는 gradient checkpointing 활성화 (코드 수정 필요)
```

### 문제 2: Import Error

```bash
# PYTHONPATH 설정
export PYTHONPATH=/workspace/NanoMSA:$PYTHONPATH

# 또는 sys.path 확인
python -c "import sys; print(sys.path)"
```

### 문제 3: 데이터 로딩 실패

```bash
# 파일 존재 확인
ls -lh data/training/trivia_qa_8k_pilot.jsonl

# 첫 줄 확인
head -1 data/training/trivia_qa_8k_pilot.jsonl | python3 -m json.tool
```

### 문제 4: RoPE Dimension Error

**해결됨!** 이미 수정됨. 만약 다시 나타나면:
- `model/nanomsa_model.py`의 `apply_rotary_emb` 확인
- cos/sin이 절반씩 split되는지 확인

---

## 📋 일일 체크리스트

### Day 2 (GPU 설정)

- [ ] RunPod pod 생성
- [ ] 환경 설정 완료
- [ ] GPU 확인 (nvidia-smi)
- [ ] 데이터 전송 완료
- [ ] pytest 통과
- [ ] Tiny config CPU test 성공

### Day 3 (Pilot Training)

- [ ] Stage 2 config 로딩 확인
- [ ] 8K forward pass 성공
- [ ] Pilot training 시작
- [ ] Loss 감소 확인
- [ ] Checkpoint 저장 확인

### Week 3-4 (Full Training)

- [ ] Full dataset 생성 (선택)
- [ ] Stage 2 학습 완료
- [ ] 16K sequences 생성
- [ ] 16K 학습 시작
- [ ] Evaluation 준비

---

## 📁 필수 파일 목록

### 코드 (Git에 있음)
- `model/nanomsa_model.py` ⭐
- `model/msa_attention.py`
- `data/prepare_qa_datasets.py`
- `data/create_long_context_qa.py`
- `train/train_qa_msa.py`
- `configs/msa_config.py`
- `tests/test_msa_attention.py`

### 데이터 (수동 전송 필요)
- `data/processed/trivia_qa_train.jsonl` (170MB)
- `data/training/trivia_qa_8k_pilot.jsonl` (174MB)
- `data/training/trivia_qa_8k_test.jsonl` (296KB)

### 문서
- `README.md` - 전체 가이드
- `SETUP.md` - 이 파일
- `WEEK3_DAY1_COMPLETE.md` - 진행 상황
- `CODE_REVIEW.md` - 상세 분석

---

## 🎯 다음 액션

### 지금 바로 (5분)

```bash
# 환경 확인
conda activate nanomsa
pytest tests/test_msa_attention.py -v

# Stage 2 config 테스트
python -c "
from model.nanomsa_model import create_nanomsa_model
model = create_nanomsa_model('stage2')
print(f'{sum(p.numel() for p in model.parameters()):,} params')
"
```

### 오늘 (2시간)

1. RunPod pod 생성
2. 환경 설정
3. 데이터 전송
4. Pilot training 시작

### 이번 주 (Day 3-7)

1. Pilot training 완료
2. 결과 분석
3. Full training 시작 (선택)

---

## 💡 유용한 명령어

### 모델 파라미터 확인

```bash
python -c "
from model.nanomsa_model import create_nanomsa_model

for name in ['tiny', 'stage2', 'stage3']:
    model = create_nanomsa_model(name)
    params = sum(p.numel() for p in model.parameters())
    print(f'{name}: {params:,} params')
"
```

### 데이터 통계

```bash
# QA pairs 개수
wc -l data/processed/trivia_qa_train.jsonl

# Sequences 개수
wc -l data/training/trivia_qa_8k_pilot.jsonl

# 첫 샘플 확인
head -1 data/training/trivia_qa_8k_pilot.jsonl | \
python3 -c "import json,sys; d=json.load(sys.stdin); \
print(f'Length: {d[\"length\"]}, Docs: {d[\"num_documents\"]}, QA: {len(d[\"qa_pairs\"])}')"
```

### Training 모니터링

```bash
# Loss tracking
tail -f checkpoints/pilot/train.log

# GPU 사용률
watch -n 1 nvidia-smi
```

---

## 📞 도움말

문제가 생기면:

1. **Known Issues** (README.md) 확인
2. **CODE_REVIEW.md** 참고 (구현 디테일)
3. **WEEK3_DAY1_COMPLETE.md** 참고 (디버깅 과정)
4. Unit tests 실행: `pytest tests/ -v`

---

**마지막 업데이트**: 2026-03-31
**작성자**: NanoMSA Project
**상태**: Week 3 Day 1 완료, GPU 준비 중
