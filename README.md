# Capstone2: Sub-goal KYVO Robot Spatial Generation

이 저장소는 로봇 조작 과업에서 **현재 이미지와 instruction을 입력으로 받아 다음 sub-goal instruction, sub-goal image, sub-goal PCDS(point cloud data sequence)를 생성하는 KYVO-style 멀티모달 생성 파이프라인**을 정리한 캡스톤 실험 코드입니다.

## 핵심 아이디어

- 기존 VLA는 자연어 instruction과 이미지 입력을 이용해 로봇 행동을 생성하지만, 보지 못한 객체와 보지 못한 과업에서 공간 일반화가 어렵습니다.
- 본 프로젝트는 sub-goal 단위로 장면을 예측하고, 각 sub-goal에 대응하는 2D 이미지와 3D PCDS를 함께 생성해 downstream policy가 더 명시적인 공간 정보를 사용하도록 하는 방향을 실험합니다.
- KYVO의 핵심 아이디어인 "text / image / 3D 정보를 모두 discrete token sequence로 만들고 autoregressive transformer가 다음 token을 예측한다"는 구조를 로봇 sub-goal 생성 문제에 맞게 확장합니다.

## 현재 구현 상태

- `robot_spatial_export/`
  - final pipeline 데이터를 KYVO-style token sequence로 구성하는 스크립트
  - image tokenizer / PCDS tokenizer smoke 학습 스크립트
  - autoregressive overfit 및 strict parse 검증 스크립트
  - 시각화 및 데이터 검증 유틸
- `data/final_pipeline/`
  - 발표용 final pipeline 샘플 데이터
  - main instruction, sub instruction, sub-goal image, PCDS 시각화 결과 포함
- `robot_spatial_data/final_pipeline_*`
  - smoke 학습 / lookup tokenizer overfit / strict 1 epoch 검증 결과 중 가벼운 JSON, log, preview 이미지만 포함
- `kyvo/`
  - 원본 KYVO 기반 코드
  - BridgeSubgoal task format, robot VQ builder, 학습 옵션 등 일부 수정
- `kyvo_bridge_subgoal_overrides/`
  - 루트 git repo에 안전하게 포함하기 위해, 원본 KYVO에서 수정한 핵심 파일만 별도로 복사한 폴더입니다.
  - 새 환경에서는 원본 KYVO를 clone한 뒤 이 파일들을 같은 상대 경로에 덮어쓰면 됩니다.

## 실험 구분

1. `final_pipeline_end_to_end_vq_kyvo_autoreg_smoke`
   - tiny image VQ-VAE, tiny PCDS VQ-VAE, tiny KYVO-style model을 연결한 smoke test입니다.
   - 목적은 품질이 아니라 전체 학습 루프가 돌아가는지 확인하는 것입니다.

2. `final_pipeline_lookup_tokenizer_overfit`
   - lookup tokenizer를 사용한 end-to-end overfit sanity check입니다.
   - 실제 성능 주장이 아니라, "모델이 올바른 token sequence를 생성하면 sub-goal image와 PCDS로 디코딩될 수 있다"는 구조 검증입니다.

3. `final_pipeline_lookup_tokenizer_overfit_1epoch_strict`
   - fallback 없이 1 epoch만 학습했을 때 구조 토큰(`<EOIMG>` 등)을 생성하지 못해 strict parse가 실패하는지 확인한 결과입니다.
   - 이 결과는 충분히 학습되지 않은 autoregressive model이 delimiter token을 못 맞추면 image/PCDS 디코딩 단계로 갈 수 없음을 보여줍니다.

## 주의

- 대용량 모델 가중치, PDF, raw 데이터, `.pt`, `.npy` 파일은 기본적으로 git에서 제외했습니다.
- 실제 본 학습에서는 다음 구성이 필요합니다.
  - text: Llama tokenizer
  - image: 로봇 데이터로 학습한 image VQGAN/VQ-VAE tokenizer
  - PCDS: 로봇 데이터로 학습한 PCDS discrete tokenizer
  - KYVO/Llama backbone fine-tuning
