# final_pipeline 데이터 요약

## 위치

```text
C:\Users\wq188\Desktop\캡스톤2\data\final_pipeline
```

## 역할

이 폴더는 `put small spoon from basket to tray` 에피소드 하나를 subgoal 단위로 정리한 최종 파이프라인 산출물이다.

```text
main instruction
-> VLM sub-instruction segmentation
-> subgoal frame 선택
-> subgoal image 저장
-> subgoal object PCDS 추출
-> 시각화 결과 저장
```

## 파일 구조

```text
final_pipeline/
  ep01_final.json
  ep01_vlm_response.txt
  ep01_final_viz.png
  ep01_segments_detail.png
  frames/
    frame_0000.png ... frame_0027.png
  goal_pcds/
    sub1_t006_raw.npy
    sub1_t006_jbf.npy
    ...
  pcd_visualizations/
    overview_depthpro_vs_vggt.png
    seg1_depthpro.png ... seg5_depthpro.png
  pipeline_stage_viz/
    seg1_pipeline.png ... seg5_pipeline.png
```

## 에피소드 정보

```text
episode_id: 1
main instruction: put small spoon from basket to tray
frame count: 28
image resolution: 256 x 256
subgoal count: 5
```

## Subgoal 구성

```text
1. reach for the small spoon in the basket
   t_start=0, t_end=6, goal_image=frame_0006.png, PCDS points=796

2. grasp the small spoon with the gripper
   t_start=7, t_end=11, goal_image=frame_0011.png, PCDS points=815

3. lift the small spoon upwards
   t_start=12, t_end=15, goal_image=frame_0015.png, PCDS points=843

4. transport the small spoon towards the tray
   t_start=16, t_end=23, goal_image=frame_0023.png, PCDS points=844

5. lower the small spoon onto the tray
   t_start=24, t_end=27, goal_image=frame_0027.png, PCDS points=607
```

## PCDS 추출 파이프라인

`ep01_final.json` 기준 PCDS는 다음 파이프라인으로 만들어졌다.

```text
GroundingDINO-base
-> SAM2-base-plus
-> Apple Depth Pro
-> OpenCV joint bilateral filter
-> mask-restricted back-projection
```

좌표계는 다음과 같다.

```text
view: image_0 overhead, single-view, no fusion
coordinate_frame: camera frame, Depth Pro predicted intrinsics
```

주의: 이 데이터의 PCDS는 `data2/processed_3d`처럼 dataset depth에서 만든 point cloud가 아니라, `Depth Pro`로 예측한 depth와 predicted intrinsics를 사용한 object-level PCDS다.

## 학습 포맷으로 사용할 때 필요한 변환

현재 PCDS point 수는 subgoal마다 다르다.

```text
796, 815, 843, 844, 607
```

KYVO/PCDS tokenizer 학습에 넣으려면 고정 길이로 맞춰야 한다.

```text
예: N x 3 -> 1024 x 3 또는 128 x 3
```

추천 입력/출력 매핑은 다음과 같다.

```text
input:
  main_instruction
  previous_sub_instruction 또는 <NO_SUB_INSTRUCTION>
  current_image = frames/frame_{t_start}.png

target:
  next_sub_instruction = segment.sub_instruction
  subgoal_image = frames/{goal_image}
  subgoal_pcds = goal_pcds/sub{i}_t{t_end}_jbf.npy
```

`jbf.npy`는 RGB-guided joint bilateral filter 후처리가 들어간 PCDS이므로 현재 학습 target으로는 `raw.npy`보다 `jbf.npy`를 우선 사용하는 편이 낫다.

## 발표에서 강조할 점

이 폴더는 우리가 제안하는 구조의 핵심 데이터 단위를 보여준다.

```text
현재 이미지 + main instruction + previous sub instruction
-> next sub instruction + subgoal image + object-level subgoal PCDS
```

즉, 단순히 trajectory frame을 모은 것이 아니라, subgoal text와 subgoal image, subgoal PCDS를 한 샘플로 묶은 형태다.
