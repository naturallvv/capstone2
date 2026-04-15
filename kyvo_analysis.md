# Kyvo 분석 메모

원본 리포지토리: `https://github.com/AadSah/kyvo`
로컬 리포지토리: `C:\Users\wq188\Desktop\캡스톤2\kyvo`
논문 PDF: `C:\Users\wq188\Desktop\캡스톤2\kyvo.pdf`

## Kyvo가 무엇인지

Kyvo는 decoder-only LLM을 확장해서 텍스트 토큰, 이미지 토큰, 구조화된 3D 장면 토큰이 하나의 autoregressive 시퀀스 안에서 함께 동작하도록 만든 모델이다.

논문 요약:
- 기반 모델: Llama-3.2-1B-Instruct
- 핵심 태스크: rendering (3D -> image), recognition (image -> 3D), instruction-following (image + 3D + text -> image + 3D), question-answering (image + 3D + text -> text)
- 핵심 주장: 별도의 3D 전용 아키텍처로 갈아타지 않아도, 하나의 토큰 단위 decoder만으로 언어, 이미지, 3D 장면을 정렬할 수 있다

## 리포지토리 구조

- `models/`: 멀티모달 임베딩 계층과 모델 빌더
- `dataset/`: 태스크별 시퀀스 구성 로직
- `scripts/full_finetune_single_device_3d.py`: 학습 레시피
- `scripts/generate_3d.py`: 평가 및 autoregressive 생성
- `scripts/tokenizer.py`: 추가 special token과 숫자 bin 정의
- `checkpointer/`: Meta 체크포인트와 Kyvo 가중치 형식 간 변환
- `configs/llama3_2/`: 데이터셋/태스크별 학습 및 평가 설정 파일

## 논문과 코드의 대응 관계

### 1. 통합 토큰 공간

논문:
- 텍스트, 이미지, 구조화된 3D가 모두 하나의 시퀀스로 직렬화된다.

코드:
- `scripts/tokenizer.py`에서 장면/객체 경계 토큰과 숫자 토큰을 추가한다.
- `models/model_component_builders.py`에서 기본 token embedding을 멀티모달 embedding으로 교체하고, 출력 projection도 확장한다.

### 2. 구조화된 3D 표현

논문:
- 하나의 장면은 shape, size, material, color, 3D location 같은 속성을 가진 객체들의 리스트로 표현된다.

코드:
- `dataset/multimodal_dataset.py`는 `[SCENE-START]`, `[OBJECT-START]`, `[SIZE]`, `[COLOR]`, `[MATERIAL]`, `[SHAPE]`, `[LOCATION]` 같은 토큰으로 3D 장면을 선형 시퀀스로 만든다.
- `scripts/generate_3d.py`는 예측된 텍스트를 다시 구조화된 객체 표현으로 파싱해서 평가에 사용한다.

### 3. VQGAN 기반 이미지 토큰화

논문:
- 이미지는 이산(discrete) 토큰으로 변환된다.

코드:
- `models/model_component_builders.py`에서 VQGAN codebook을 로드한다.
- 데이터셋/설정 파일에서는 `image_token_offset`을 사용해서 이미지 토큰이 별도의 토큰 구간을 차지하도록 한다.

### 4. 숫자 표현에 대한 cookbook

논문:
- 특히 연속적인 3D 값들을 어떻게 토큰화할지 같은, 모달리티별 토큰화 설계가 중요하다고 강조한다.

코드:
- `scripts/tokenizer.py`는 CLEVR와 Objectron용 연속 숫자 값을 이산화한다.
- 기본 설정에서는 단순 learned number embedding 대신 `sin_cos_plus_learned` 방식을 사용한다.

### 5. Center-token 재정렬과 이미지 초반 토큰 가중 손실

논문:
- rendering 품질은 이미지 토큰을 중심 패치부터 시작하도록 재정렬하고, 출력 이미지의 앞부분 몇 개 토큰 손실에 더 큰 가중치를 줄 때 좋아진다.

코드:
- `dataset/multimodal_dataset.py`에 center-token 재정렬이 구현되어 있다.
- `configs/llama3_2/train/clevr/rendering.yaml`에서 `reorder_image_tokens: True`로 설정한다.
- 같은 설정 파일에서 `weight_first_positions: 5`, `weight_first_positions_with_weight: 10.0`을 사용한다.
- `scripts/full_finetune_single_device_3d.py`에서 실제로 이 가중 손실을 학습에 적용한다.

## 코드에 정의된 주요 태스크 형식

- `3-I`: 3D -> image rendering
- `I-3`: image -> 3D recognition
- `I+3+Q-A`: image + 3D + question -> answer
- `I+3+T-I+3`: image + 3D + instruction -> image + 3D

이 매핑은 `dataset/multimodal_dataset.py`와 `scripts/generate_3d.py`에 직접 드러나 있다.

## 다음에 우선 읽으면 좋은 파일

1. `models/model_component_builders.py`
2. `dataset/multimodal_dataset.py`
3. `scripts/full_finetune_single_device_3d.py`
4. `scripts/generate_3d.py`
5. `configs/llama3_2/train/clevr/*.yaml`

## 실제 실행 시 주의할 점

- 이 리포지토리만으로는 실험을 끝까지 실행할 수 없다.
- 추가로 필요한 것:
  - Hugging Face에 공개된 dataset/codebook 번들
  - Llama-3.2-1B 또는 Llama-3.2-1B-Instruct 가중치
  - `kyvo.yml`에 맞는 CUDA 환경
- 로컬 PDF는 제공되어 있었지만, 이번 셸 세션에서는 해당 파일에서 자동 텍스트 추출이 되지 않았다. 그래서 위의 논문 요약은 공개 프로젝트 페이지와 arXiv HTML 버전으로 교차 확인했다.
