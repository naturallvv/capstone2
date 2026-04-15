# 로봇 공간정보 데이터 추출

이 폴더는 ManiSkill, LIBERO 같은 로봇 시뮬레이터에서 KYVO fine-tuning에 쓸 수 있는 공간정보 supervision을 뽑기 위한 도구입니다.

여기서는 로봇 action policy를 학습하지 않습니다. 목표는 같은 timestep의 원본 이미지와 그 이미지에 대응되는 현재 공간정보를 모으는 것입니다.

## 출력 구조

기본 export 결과는 원본 보존용 데이터입니다.

```text
samples/
  <sample_id>/
    cameras/
      <camera_name>/
        *_rgb.png
        *_depth.npy
        *_segmentation.png
scenes.jsonl
```

`scenes.jsonl`의 한 줄은 하나의 장면 샘플이며 대략 아래 형태입니다.

```json
{
  "sample_id": "...",
  "source": "maniskill or libero",
  "instruction": "...",
  "subtask": "...",
  "cameras": {
    "camera_name": {
      "rgb_path": "...",
      "depth_path": "...",
      "segmentation_path": "...",
      "params": {}
    }
  },
  "objects": [
    {
      "id": "...",
      "category": "...",
      "center_world": [0.0, 0.0, 0.0],
      "rotation_quat": [1.0, 0.0, 0.0, 0.0],
      "bbox2d_by_camera": {},
      "relations_xy": []
    }
  ]
}
```

KYVO 학습에 바로 쓰기 쉬운 target 파일도 별도로 만들 수 있습니다.

```text
kyvo_targets.jsonl
```

`kyvo_targets.jsonl`은 `scenes.jsonl`에서 필요한 것만 줄인 형태입니다.

```json
{
  "scene_id": "...",
  "source": "maniskill",
  "env_id": "PickCube-v1",
  "image": "samples/.../_rgb.png",
  "instruction": "pick up the cube",
  "subtask": "locate the cube",
  "camera": {
    "name": "base_camera",
    "intrinsic_cv": [],
    "extrinsic_cv": []
  },
  "objects": [
    {
      "category": "cube",
      "center_world": [0.0, 0.0, 0.02],
      "rotation_quat": [1.0, 0.0, 0.0, 0.0],
      "bbox2d": [0, 0, 10, 10],
      "relations": []
    }
  ]
}
```

핵심은 원본 데이터와 학습용 target을 분리하는 것입니다. 원본 `scenes.jsonl`은 최대한 많은 정보를 남기고, `kyvo_targets.jsonl`은 모델이 예측해야 할 공간정보만 담습니다.

## ManiSkill 환경

현재 권장 환경은 별도 conda 환경입니다. 기존 KYVO 환경과 섞지 않는 편이 안전합니다.

```powershell
conda create -n maniskill python=3.10 -y
conda activate maniskill
pip install -U mani_skill gymnasium pillow numpy
```

Windows에서는 기본 Vulkan 렌더링 backend가 SAPIEN camera 쪽에서 crash가 날 수 있습니다. 이 경우 `--render_backend cpu` 또는 `--render_backend sapien_cpu`를 사용합니다. 현재 smoke test에서는 `--render_backend cpu`로 RGB 렌더링이 정상 동작했습니다.

## ManiSkill 100장면 생성

아래 명령은 `PickCube-v1` 장면 100개를 만들고, 동시에 KYVO용 `kyvo_targets.jsonl`도 생성합니다.

```powershell
C:\Users\wq188\miniconda3\envs\maniskill\python.exe C:\Users\wq188\Desktop\캡스톤2\robot_spatial_export\export_maniskill.py `
  --env_id PickCube-v1 `
  --num_samples 100 `
  --camera_width 256 `
  --camera_height 256 `
  --render_backend cpu `
  --instruction "pick up the cube" `
  --subtask "locate the cube" `
  --output_dir C:\Users\wq188\Desktop\캡스톤2\robot_spatial_data\maniskill_pickcube_100 `
  --write_kyvo_targets `
  --target_camera base_camera `
  --target_categories cube
```

이미 `scenes.jsonl`이 있는 경우에는 다시 시뮬레이터를 돌리지 않고 target 파일만 만들 수 있습니다.

```powershell
C:\Users\wq188\miniconda3\envs\maniskill\python.exe C:\Users\wq188\Desktop\캡스톤2\robot_spatial_export\build_kyvo_targets.py `
  --scenes C:\Users\wq188\Desktop\캡스톤2\robot_spatial_data\maniskill_pickcube_100\scenes.jsonl `
  --output C:\Users\wq188\Desktop\캡스톤2\robot_spatial_data\maniskill_pickcube_100\kyvo_targets.jsonl `
  --target_camera base_camera `
  --target_categories cube
```

## 빠른 시각화

생성된 장면을 빠르게 확인하려면 RGB 이미지 위에 bbox만 그린 preview를 만들 수 있습니다.

```powershell
C:\Users\wq188\miniconda3\envs\maniskill\python.exe C:\Users\wq188\Desktop\캡스톤2\robot_spatial_export\visualize_maniskill_export.py `
  --root C:\Users\wq188\Desktop\캡스톤2\robot_spatial_data\maniskill_pickcube_100 `
  --num_samples 12 `
  --cols 4 `
  --output C:\Users\wq188\Desktop\캡스톤2\robot_spatial_data\maniskill_pickcube_100\preview_first12_bbox_only.png
```

텍스트까지 보고 싶으면 `--show_text`를 추가하면 됩니다.

공간정보 자체가 맞는지 확인하려면 bbox만 보지 말고, 3D 중심점을 카메라에 다시 투영한 결과를 확인하는 편이 좋습니다.

아래 명령은 RGB 이미지 위에 bbox와 3D 중심점 projection을 함께 그리고, 오른쪽에는 world XY top-down 위치와 projection 오차, depth 차이를 같이 표시합니다.

```powershell
C:\Users\wq188\miniconda3\envs\maniskill\python.exe C:\Users\wq188\Desktop\캡스톤2\robot_spatial_export\visualize_spatial_validation.py `
  --root C:\Users\wq188\Desktop\캡스톤2\robot_spatial_data\maniskill_pickcube_100 `
  --num_samples 8 `
  --cols 1 `
  --camera base_camera `
  --target_categories cube `
  --output C:\Users\wq188\Desktop\캡스톤2\robot_spatial_data\maniskill_pickcube_100\spatial_validation_first8.png
```

이 그림에서 빨간 십자점은 `center_world`를 `extrinsic_cv`와 `intrinsic_cv`로 이미지에 다시 투영한 위치이고, 초록 bbox 중심과 거의 겹치면 3D pose와 카메라 파라미터가 이미지와 잘 맞는 것입니다.

가운데 top-down 표는 기본적으로 `world_xy` 기준입니다. 즉, 카메라 이미지 좌표가 아니라 시뮬레이터 월드 좌표의 `x/y`를 위에서 내려다본 것입니다. 사진과 더 비슷한 감각으로 보고 싶으면 `--topdown_frame camera_xz`를 사용합니다.

```powershell
C:\Users\wq188\miniconda3\envs\maniskill\python.exe C:\Users\wq188\Desktop\캡스톤2\robot_spatial_export\visualize_spatial_validation.py `
  --root C:\Users\wq188\Desktop\캡스톤2\robot_spatial_data\maniskill_pickcube_100 `
  --num_samples 8 `
  --cols 1 `
  --camera base_camera `
  --target_categories cube `
  --topdown_frame camera_xz `
  --output C:\Users\wq188\Desktop\캡스톤2\robot_spatial_data\maniskill_pickcube_100\spatial_validation_first8_camera_xz.png
```

축을 실행마다 바뀌지 않게 고정하고 싶으면 `--axis_limits`를 사용합니다. `world_xy`에서는 `x_min x_max y_min y_max`, `camera_xz`에서는 `x_min x_max z_min z_max` 순서입니다.

## 여러 task 합치기

여러 task의 `kyvo_targets.jsonl`을 하나의 학습 manifest로 합칠 수 있습니다. 이때 이미지 파일은 복사하지 않고, 각 row에 `dataset_root`와 절대경로 `image_path`를 추가합니다.

```powershell
C:\Users\wq188\miniconda3\envs\maniskill\python.exe C:\Users\wq188\Desktop\캡스톤2\robot_spatial_export\combine_kyvo_targets.py `
  --inputs `
    C:\Users\wq188\Desktop\캡스톤2\robot_spatial_data\maniskill_pickcube_100 `
    C:\Users\wq188\Desktop\캡스톤2\robot_spatial_data\maniskill_stackpyramid_100 `
    C:\Users\wq188\Desktop\캡스톤2\robot_spatial_data\maniskill_plugcharger_100 `
  --output C:\Users\wq188\Desktop\캡스톤2\robot_spatial_data\maniskill_assetfree_300\kyvo_targets.jsonl
```

현재 생성해 둔 학습용 manifest는 아래와 같습니다.

```text
C:\Users\wq188\Desktop\캡스톤2\robot_spatial_data\maniskill_base_visible_1499\kyvo_targets.jsonl
C:\Users\wq188\Desktop\캡스톤2\robot_spatial_data\maniskill_hand_visible_400\kyvo_targets.jsonl
C:\Users\wq188\Desktop\캡스톤2\robot_spatial_data\maniskill_multiview_visible_1899\kyvo_targets.jsonl
```

`visible` manifest는 `bbox2d`가 없는 target 객체를 제외한 버전입니다. 즉, 이미지에 보이지 않는 객체를 모델에게 맞히라고 시키지 않기 위한 학습용 정리본입니다.

## LIBERO

LIBERO는 공식 README 기준으로 Python 3.8 환경과 원본 repo 설치를 권장합니다.

```powershell
conda create -n libero python=3.8.13 -y
conda activate libero
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
cd LIBERO
pip install -r requirements.txt
pip install -e .
```

설치 후에는 아래 형태로 export를 실행할 수 있습니다.

```powershell
C:\Users\wq188\miniconda3\envs\libero\python.exe C:\Users\wq188\Desktop\캡스톤2\robot_spatial_export\export_libero.py `
  --suite libero_spatial `
  --task_id 0 `
  --num_init_states 20 `
  --output_dir C:\Users\wq188\Desktop\캡스톤2\robot_spatial_data\libero_spatial_task0
```

LIBERO는 `LIBERO-Spatial`, `LIBERO-Object`처럼 공간 관계나 객체 변화에 대한 controlled distribution shift를 보기 좋습니다. 다만 exporter 안정성은 ManiSkill에서 먼저 검증한 뒤 확장하는 편이 안전합니다.

## 다음 단계

현재 데이터셋은 다음 관계를 학습시키기 위한 출발점입니다.

```text
RGB image + instruction/subtask -> current 3D spatial JSON
```

즉, 미래 상태나 action을 예측하는 것이 아니라 현재 장면의 객체 위치, 회전, bbox, 관계 같은 공간정보를 예측하도록 만드는 것이 목표입니다.
