# KYVO 기반 Sub-goal 분해 + Sub-goal Image/PCDS 생성 계획

## 현재 목표

이제 KYVO의 역할은 단순히 “주어진 sub instruction에 맞는 3D 정보를 생성하는 모델”이 아닙니다.

우리가 만들고 싶은 모델은 하나의 KYVO 계열 backbone이 아래 세 가지를 동시에 수행하는 구조입니다.

```text
1. main instruction을 보고 다음 sub instruction을 생성한다.
2. 생성한 sub instruction에 맞는 sub-goal image를 생성한다.
3. 생성한 sub instruction에 맞는 sub-goal PCDS를 생성한다.
```

즉 목표 task는 다음과 같습니다.

```text
main instruction + previous/current sub instruction + current image
-> next sub instruction + sub-goal image + sub-goal PCDS
```

여기서 `sub instruction` 입력은 “이미 알고 있는 현재/이전 sub instruction”을 의미합니다. 가장 첫 단계에서는 이전 sub instruction이 없으므로 빈 문자열 대신 special token을 넣습니다.

예시:

```text
<NO_SUB_INSTRUCTION>
```

또는:

```text
<START_SUBGOAL>
```

## 모델 입출력 포맷

### 입력

```json
{
  "main_instruction": "pick up the cube and place it into the bin",
  "sub_instruction": "<NO_SUB_INSTRUCTION>",
  "current_image": "current image tokens or current image vector"
}
```

조금 더 KYVO 학습 포맷에 가깝게 쓰면 다음과 같습니다.

```text
<MAIN_INSTRUCTION>
pick up the cube and place it into the bin
</MAIN_INSTRUCTION>

<PREV_SUB_INSTRUCTION>
<NO_SUB_INSTRUCTION>
</PREV_SUB_INSTRUCTION>

<CURRENT_IMAGE>
current image tokens
</CURRENT_IMAGE>
```

### 출력

```json
{
  "next_sub_instruction": "move the gripper above the cube",
  "subgoal_image": "sub-goal image tokens",
  "subgoal_pcds": "sub-goal PCDS tokens"
}
```

KYVO autoregressive 출력 sequence로 보면 다음처럼 잡는 것이 자연스럽습니다.

```text
<SUB_INSTRUCTION>
move the gripper above the cube
</SUB_INSTRUCTION>

<SUBGOAL_IMAGE>
image_vq_token_1 image_vq_token_2 ...
</SUBGOAL_IMAGE>

<SUBGOAL_PCDS>
pcds_token_1 pcds_token_2 ...
</SUBGOAL_PCDS>
```

## 학습 샘플 단위

팀원이 만들고 있는 데이터는 아래 단위로 정리되어야 합니다.

```json
{
  "sample_id": "episode_000_step_000_to_subgoal_010",
  "main_instruction": "pick up the cube and place it into the bin",
  "input": {
    "sub_instruction": "<NO_SUB_INSTRUCTION>",
    "current_image_path": "images/current/episode_000_step_000.png"
  },
  "target": {
    "next_sub_instruction": "move the gripper above the cube",
    "subgoal_image_path": "images/subgoal/episode_000_step_010.png",
    "subgoal_pcds_path": "pcds/subgoal/episode_000_step_010.npz"
  }
}
```

두 번째 sub-goal부터는 `input.sub_instruction`에 직전 sub instruction을 넣습니다.

예시:

```json
{
  "sample_id": "episode_000_step_010_to_subgoal_020",
  "main_instruction": "pick up the cube and place it into the bin",
  "input": {
    "sub_instruction": "move the gripper above the cube",
    "current_image_path": "images/current/episode_000_step_010.png"
  },
  "target": {
    "next_sub_instruction": "grasp the cube",
    "subgoal_image_path": "images/subgoal/episode_000_step_020.png",
    "subgoal_pcds_path": "pcds/subgoal/episode_000_step_020.npz"
  }
}
```

이렇게 구성하면 KYVO는 main instruction 전체 목표를 계속 유지하면서, 직전 sub instruction과 현재 image를 보고 다음 sub-goal을 생성하는 방식으로 학습됩니다.

## 첫 sub instruction 입력 처리

첫 step에서는 이전 sub instruction이 없으므로 빈 문자열을 그대로 넣기보다 special token을 정의하는 편이 좋습니다.

추천 token:

```text
<NO_SUB_INSTRUCTION>
```

필요한 special token 후보:

```text
<MAIN_INSTRUCTION>
</MAIN_INSTRUCTION>
<PREV_SUB_INSTRUCTION>
</PREV_SUB_INSTRUCTION>
<NO_SUB_INSTRUCTION>
<CURRENT_IMAGE>
</CURRENT_IMAGE>
<SUB_INSTRUCTION>
</SUB_INSTRUCTION>
<SUBGOAL_IMAGE>
</SUBGOAL_IMAGE>
<SUBGOAL_PCDS>
</SUBGOAL_PCDS>
```

## PCDS tokenization 방향

KYVO가 PCDS를 직접 `1024 x (x, y, z, r, g, b)` 숫자 배열로 출력하게 하면 sequence가 너무 길고 불안정합니다.

따라서 PCDS는 별도 discrete tokenizer를 먼저 학습하고, KYVO는 PCDS token id sequence를 출력하게 하는 것이 맞습니다.

현재 진행 상태:

```text
PCDS 1024 x (x, y, z, r, g, b)
-> PCDS tokenizer
-> discrete PCDS token sequence
```

주의할 점:

현재 local patch tokenizer는 복원 품질 확인용으로는 좋아졌지만, patch 중심점을 입력 PCDS에서 재사용하는 버전은 KYVO 출력용으로는 부족합니다. KYVO가 token만 출력해서 PCDS를 복원하려면 아래 둘 중 하나가 필요합니다.

```text
방법 1. shape token과 center/position token을 분리해서 예측한다.
방법 2. token 자체가 local shape와 global/normalized center를 함께 담도록 tokenizer를 설계한다.
```

현 시점에서는 방법 1이 더 안전합니다.

추천 출력 구조:

```text
<SUBGOAL_PCDS>
center_token_1 shape_token_1
center_token_2 shape_token_2
...
</SUBGOAL_PCDS>
```

또는:

```json
{
  "pcds_center_tokens": [12, 44, 81, "..."],
  "pcds_shape_tokens": [203, 91, 7, "..."]
}
```

## KYVO 학습에서 필요한 target

최종적으로 KYVO 학습에는 아래 pretokenized 파일들이 필요합니다.

```text
text_source:
  main instruction + previous sub instruction

image_source:
  current image tokens

text_target:
  next sub instruction tokens

image_target:
  sub-goal image tokens

pcds_target:
  sub-goal PCDS discrete tokens
```

출력 sequence는 아래 순서로 묶는 것을 우선안으로 둡니다.

```text
text_target(next sub instruction)
-> image_target(sub-goal image)
-> pcds_target(sub-goal PCDS)
```

이 순서가 좋은 이유는 모델이 먼저 “무엇을 해야 하는지”를 text로 생성하고, 그 다음 그 text에 맞는 future image와 PCDS를 생성하도록 유도할 수 있기 때문입니다.

## 기존 계획에서 바뀐 점

이전 계획:

```text
external VLM이 sub instruction을 생성
KYVO는 current image + sub instruction -> sub-goal image + PCDS만 생성
```

수정된 계획:

```text
KYVO가 main instruction을 보고 next sub instruction까지 생성
KYVO가 같은 출력 sequence 안에서 sub-goal image와 sub-goal PCDS도 생성
```

따라서 KYVO는 단순 생성기가 아니라 다음 역할을 갖습니다.

```text
VLM planner + future image generator + future 3D/PCDS generator
```

## 다음 작업

1. 팀원이 만드는 데이터 manifest 포맷을 위 구조에 맞춰 확정합니다.
2. `<NO_SUB_INSTRUCTION>` 등 special token을 KYVO tokenizer에 추가합니다.
3. `next_sub_instruction + subgoal_image + subgoal_pcds`를 하나의 target sequence로 묶는 pretokenizer를 만듭니다.
4. PCDS tokenizer는 KYVO 출력만으로 decode 가능한 구조로 수정합니다. 우선 `center token + shape token` 분리 방식을 검토합니다.
5. 작은 데이터로 KYVO 입력/출력 sequence가 로딩되는지 smoke test를 진행합니다.
6. 이후 팀원 데이터 전체로 fine-tuning을 진행합니다.
