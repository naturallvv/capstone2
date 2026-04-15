import argparse
import re
from pathlib import Path

from common import (
    add_pairwise_relations,
    bbox_from_mask,
    maybe_unbatch,
    pose_to_dict,
    sanitize_name,
    save_depth,
    save_rgb,
    save_segmentation,
    to_jsonable,
    to_numpy,
    write_jsonl,
    write_kyvo_targets,
)


def get_mapping(env):
    root = getattr(env, "unwrapped", env)
    return getattr(root, "segmentation_id_map", {}) or {}


def actor_name(actor, fallback):
    for attr in ("name", "uid"):
        value = getattr(actor, attr, None)
        if value:
            return str(value)
    return fallback


def actor_pose(actor):
    pose = getattr(actor, "pose", None)
    if pose is None and hasattr(actor, "get_pose"):
        pose = actor.get_pose()
    return pose_to_dict(pose)


def get_first_present(mapping, keys):
    for key in keys:
        if key in mapping:
            return mapping[key]
    return None


def extract_cameras(obs, sample_dir, sample_id):
    cameras = {}
    sensor_data = obs.get("sensor_data", {}) if isinstance(obs, dict) else {}
    sensor_param = obs.get("sensor_param", {}) if isinstance(obs, dict) else {}

    for camera_name, data in sensor_data.items():
        camera_dir = sample_dir / "cameras" / sanitize_name(camera_name)
        camera = {"name": camera_name}

        if isinstance(data, dict):
            rgb = get_first_present(data, ("rgb", "Color"))
            depth = get_first_present(data, ("depth", "Position"))
            segmentation = get_first_present(data, ("segmentation", "Segmentation"))
        else:
            continue

        camera["rgb_path"] = save_rgb(rgb, camera_dir / f"{sample_id}_rgb.png")
        camera["depth_path"] = save_depth(depth, camera_dir / f"{sample_id}_depth.npy")
        camera["segmentation_path"] = save_segmentation(
            segmentation, camera_dir / f"{sample_id}_segmentation.png"
        )

        params = sensor_param.get(camera_name, {}) if isinstance(sensor_param, dict) else {}
        camera["params"] = to_jsonable(params)
        camera["segmentation_array"] = maybe_unbatch(segmentation)
        cameras[camera_name] = camera

    return cameras


def relativize_camera_paths(cameras, root_dir):
    for camera in cameras.values():
        for key in ("rgb_path", "depth_path", "segmentation_path"):
            if camera.get(key):
                camera[key] = str(Path(camera[key]).relative_to(root_dir))
    return cameras


def extract_objects(env, cameras, exclude_actor_re):
    objects = []
    seg_id_map = get_mapping(env)
    exclude_pattern = re.compile(exclude_actor_re, flags=re.IGNORECASE)

    for seg_id, actor in seg_id_map.items():
        name = actor_name(actor, f"seg_{seg_id}")
        if name.lower() in {"background", "ground", "world"}:
            continue
        if exclude_pattern.search(name):
            continue

        pose = actor_pose(actor)
        obj = {
            "id": sanitize_name(f"{name}_{seg_id}"),
            "category": name,
            "source_segmentation_id": int(seg_id),
            "center_world": pose["position"] if pose else None,
            "rotation_quat": pose["quaternion_xyzw_or_wxyz"] if pose else None,
            "size": None,
            "bbox2d_by_camera": {},
        }

        for camera_name, camera in cameras.items():
            seg = camera.get("segmentation_array")
            if seg is None:
                continue
            bbox = bbox_from_mask(to_numpy(seg) == int(seg_id))
            if bbox:
                obj["bbox2d_by_camera"][camera_name] = bbox

        if obj["center_world"] or obj["bbox2d_by_camera"]:
            objects.append(obj)

    return add_pairwise_relations(objects)


def export_samples(args):
    try:
        import gymnasium as gym
        import mani_skill.envs  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "ManiSkill is not installed. Install in a separate env first, e.g. "
            "`pip install -U mani_skill gymnasium`."
        ) from exc

    out_dir = Path(args.output_dir)
    rows = []

    env = gym.make(
        args.env_id,
        obs_mode=args.obs_mode,
        render_mode=args.render_mode,
        control_mode=args.control_mode,
        render_backend=args.render_backend,
        sensor_configs={"width": args.camera_width, "height": args.camera_height},
    )

    try:
        for sample_idx in range(args.num_samples):
            obs, info = env.reset(seed=args.seed + sample_idx)
            sample_id = f"{args.env_id}_{sample_idx:06d}"
            sample_dir = out_dir / "samples" / sample_id
            cameras = extract_cameras(obs, sample_dir, sample_id)
            objects = extract_objects(env, cameras, args.exclude_actor_re)
            cameras = relativize_camera_paths(cameras, out_dir)

            rows.append(
                {
                    "sample_id": sample_id,
                    "source": "maniskill",
                    "env_id": args.env_id,
                    "instruction": args.instruction,
                    "subtask": args.subtask,
                    "cameras": {
                        name: {
                            k: v
                            for k, v in camera.items()
                            if k != "segmentation_array"
                        }
                        for name, camera in cameras.items()
                    },
                    "objects": objects,
                    "info": to_jsonable(info),
                }
            )
    finally:
        env.close()

    output_file = out_dir / "scenes.jsonl"
    write_jsonl(output_file, rows)
    if args.write_kyvo_targets:
        target_categories = [
            category.strip()
            for category in args.target_categories.split(",")
            if category.strip()
        ]
        write_kyvo_targets(
            out_dir / "kyvo_targets.jsonl",
            rows,
            camera_name=args.target_camera,
            target_categories=target_categories,
            require_bbox=args.require_bbox,
        )
    print(f"Saved {len(rows)} ManiSkill samples to: {output_file.resolve()}")


def main():
    parser = argparse.ArgumentParser(
        description="Export RGB/Depth/Segmentation/Object poses from ManiSkill."
    )
    parser.add_argument("--env_id", default="PickCube-v1")
    parser.add_argument(
        "--obs_mode",
        default="state_dict+rgb+depth+segmentation",
        help="Use ManiSkill mixed observation modes when available.",
    )
    parser.add_argument("--render_mode", default="rgb_array")
    parser.add_argument("--camera_width", type=int, default=256)
    parser.add_argument("--camera_height", type=int, default=256)
    parser.add_argument(
        "--render_backend",
        default="cpu",
        help="Windows에서 기본 Vulkan 렌더러가 크래시나면 cpu/sapien_cpu를 사용합니다.",
    )
    parser.add_argument("--control_mode", default="pd_joint_delta_pos")
    parser.add_argument(
        "--exclude_actor_re",
        default="panda|robot|link|finger|hand|tcp|table|workspace",
        help="KYVO target JSON을 깔끔하게 만들기 위해 제외할 actor 이름 정규식입니다.",
    )
    parser.add_argument("--num_samples", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--instruction", default="")
    parser.add_argument("--subtask", default="")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--write_kyvo_targets", action="store_true")
    parser.add_argument("--target_camera", default="base_camera")
    parser.add_argument(
        "--require_bbox",
        action="store_true",
        help="지정한 카메라에서 bbox가 있는 객체만 KYVO target에 포함합니다.",
    )
    parser.add_argument(
        "--target_categories",
        default="",
        help="쉼표로 구분한 target category 목록입니다. 비우면 모든 객체를 포함합니다.",
    )
    args = parser.parse_args()
    export_samples(args)


if __name__ == "__main__":
    main()
