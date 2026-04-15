# KYVO BridgeSubgoal Overrides

루트 저장소 안의 `kyvo/` 폴더는 원본 KYVO를 clone한 별도 git repository입니다. 루트 repo에 그대로 추가하면 submodule/gitlink처럼 처리될 수 있어서, 본 캡스톤에서 수정한 핵심 KYVO 파일만 이 폴더에 별도로 복사해 두었습니다.

원본 KYVO를 다시 clone한 뒤 아래 파일들을 같은 상대 경로에 덮어쓰면 BridgeSubgoal smoke 학습 설정을 재현할 수 있습니다.

```text
kyvo_bridge_subgoal_overrides/dataset/multimodal_dataset.py
  -> kyvo/dataset/multimodal_dataset.py

kyvo_bridge_subgoal_overrides/models/model_builders.py
  -> kyvo/models/model_builders.py

kyvo_bridge_subgoal_overrides/scripts/full_finetune_single_device_3d.py
  -> kyvo/scripts/full_finetune_single_device_3d.py

kyvo_bridge_subgoal_overrides/configs/llama3_2/train/bridge-subgoal/full-smoke.yaml
  -> kyvo/configs/llama3_2/train/bridge-subgoal/full-smoke.yaml
```

주요 변경 목적:

- `BridgeSubgoal` dataset/task format 추가
- `Image + Text -> Text + Image + PCDS` 형태의 sub-goal 출력 시퀀스 지원
- robot image token range와 PCDS/special token range를 KYVO-style token ID 공간에 연결
- smoke 학습용 `llama3_2_1b_bridge_subgoal_robot_vq` builder 추가

