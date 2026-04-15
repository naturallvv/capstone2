import argparse
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def to_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    elif hasattr(value, "cpu") and hasattr(value, "numpy"):
        value = value.cpu().numpy()
    return np.asarray(value)


def to_jsonable(value):
    if value is None:
        return None
    if hasattr(value, "detach") or (hasattr(value, "cpu") and hasattr(value, "numpy")):
        return to_jsonable(to_numpy(value))
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def safe_name(value):
    value = str(value)
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")
    return value or "unknown"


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
    if pose is None:
        return None
    if hasattr(pose, "p") and hasattr(pose, "q"):
        return {
            "position": to_jsonable(to_numpy(pose.p).reshape(-1)[:3]),
            "quaternion": to_jsonable(to_numpy(pose.q).reshape(-1)[:4]),
        }
    return None


def get_mapping(env):
    root = getattr(env, "unwrapped", env)
    return getattr(root, "segmentation_id_map", {}) or {}


def pointcloud_from_obs(obs):
    pc = obs["pointcloud"]
    xyzw = to_numpy(pc["xyzw"])
    rgb = to_numpy(pc["rgb"])
    segmentation = to_numpy(pc["segmentation"])

    if xyzw.ndim == 3 and xyzw.shape[0] == 1:
        xyzw = xyzw[0]
    if rgb.ndim == 3 and rgb.shape[0] == 1:
        rgb = rgb[0]
    if segmentation.ndim == 3 and segmentation.shape[0] == 1:
        segmentation = segmentation[0]
    if segmentation.ndim == 2 and segmentation.shape[-1] == 1:
        segmentation = segmentation[:, 0]

    colors = rgb.astype(np.float32)
    if colors.size and colors.max() > 1.0:
        colors = colors / 255.0
    return xyzw.astype(np.float32), colors.astype(np.float32), segmentation.astype(np.int64)


def render_rgb(env):
    image = to_numpy(env.render())
    if image.ndim == 4 and image.shape[0] == 1:
        image = image[0]
    if image.shape[-1] > 3:
        image = image[..., :3]
    if np.issubdtype(image.dtype, np.floating):
        if image.size and float(np.nanmax(image)) <= 1.0:
            image = image * 255.0
    return np.clip(image, 0, 255).astype(np.uint8)


def sample_points(points, num_points, rng):
    replace = len(points) < num_points
    indices = rng.choice(len(points), size=num_points, replace=replace)
    return points[indices], replace


def normalize_points(points):
    xyz = points[:, :3]
    center = xyz.mean(axis=0)
    centered = xyz - center
    scale = float(np.max(np.linalg.norm(centered, axis=1)))
    if scale < 1e-6:
        scale = 1.0
    normalized = points.copy()
    normalized[:, :3] = centered / scale
    return normalized.astype(np.float32), center.astype(np.float32), scale


def bbox_from_flat_seg(segmentation, seg_id, width, height):
    if segmentation.shape[0] != width * height:
        return None
    mask = segmentation.reshape(height, width) == int(seg_id)
    if not np.any(mask):
        return None
    ys, xs = np.where(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def save_preview(path, rgb_image, bbox, points, title):
    xyz = points[:, :3]
    colors = np.clip(points[:, 3:6], 0.0, 1.0)
    fig = plt.figure(figsize=(15, 8), dpi=140)
    fig.suptitle(title, fontsize=12)

    ax_img = fig.add_subplot(2, 3, 1)
    ax_img.imshow(rgb_image)
    if bbox:
        x0, y0, x1, y1 = bbox
        ax_img.add_patch(
            plt.Rectangle(
                (x0, y0),
                max(1, x1 - x0),
                max(1, y1 - y0),
                fill=False,
                edgecolor="lime",
                linewidth=2,
            )
        )
    ax_img.set_title("render RGB + bbox")
    ax_img.axis("off")

    ax = fig.add_subplot(2, 3, 2, projection="3d")
    ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=colors, s=4, depthshade=False)
    ax.set_title("3D")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.view_init(elev=20, azim=-60)

    for idx, (a, b, xlabel, ylabel, name) in enumerate(
        [
            (0, 1, "x", "y", "XY"),
            (0, 2, "x", "z", "XZ"),
            (1, 2, "y", "z", "YZ"),
        ],
        start=3,
    ):
        ax2 = fig.add_subplot(2, 3, idx)
        ax2.scatter(xyz[:, a], xyz[:, b], c=colors, s=4)
        ax2.set_title(name)
        ax2.set_xlabel(xlabel)
        ax2.set_ylabel(ylabel)
        ax2.grid(True, alpha=0.25)

    ax_note = fig.add_subplot(2, 3, 6)
    ax_note.axis("off")
    note = [
        "ManiSkill pointcloud obs",
        "world-frame xyzw",
        "",
        f"points: {len(points)}",
        f"x: [{xyz[:, 0].min():.3f}, {xyz[:, 0].max():.3f}]",
        f"y: [{xyz[:, 1].min():.3f}, {xyz[:, 1].max():.3f}]",
        f"z: [{xyz[:, 2].min():.3f}, {xyz[:, 2].max():.3f}]",
    ]
    if bbox:
        note.append(f"bbox: {bbox}")
    ax_note.text(0.05, 0.95, "\n".join(note), ha="left", va="top", fontsize=10)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    fig.savefig(path)
    plt.close(fig)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def export_dataset(args):
    try:
        import gymnasium as gym
        import mani_skill.envs  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "ManiSkill is not installed. Use the ManiSkill conda environment first."
        ) from exc

    output_dir = Path(args.output_dir).resolve()
    pcds_dir = output_dir / "pcds"
    rgb_dir = output_dir / "rgb"
    preview_dir = output_dir / "previews"
    rng = np.random.default_rng(args.seed)
    exclude_actor_re = re.compile(args.exclude_actor_re, flags=re.IGNORECASE)
    target_categories = {
        category.strip()
        for category in args.target_categories.split(",")
        if category.strip()
    }

    env = gym.make(
        args.env_id,
        obs_mode="pointcloud",
        render_mode="rgb_array",
        control_mode=args.control_mode,
        render_backend=args.render_backend,
        sensor_configs={"width": args.camera_width, "height": args.camera_height},
    )

    rows = []
    categories = Counter()
    skipped = Counter()
    try:
        for sample_idx in range(args.num_samples):
            obs, info = env.reset(seed=args.seed + sample_idx)
            xyzw, rgb_points, segmentation = pointcloud_from_obs(obs)
            render = render_rgb(env)
            sample_id = f"{args.env_id}_{sample_idx:06d}"
            rgb_path = rgb_dir / f"{sample_id}_rgb.png"
            rgb_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(render).save(rgb_path)

            mapping = get_mapping(env)
            for seg_id, actor in sorted(mapping.items(), key=lambda item: int(item[0])):
                name = actor_name(actor, f"seg_{seg_id}")
                if exclude_actor_re.search(name):
                    continue
                if target_categories and name not in target_categories:
                    continue

                mask = segmentation == int(seg_id)
                valid = mask & np.isfinite(xyzw[:, :3]).all(axis=1) & (xyzw[:, 3] > 0)
                if int(valid.sum()) < args.min_valid_points:
                    skipped["too_few_points"] += 1
                    continue

                point_values = np.concatenate([xyzw[valid, :3], rgb_points[valid]], axis=1)
                sampled, used_replacement = sample_points(point_values, args.num_points, rng)
                normalized, center, scale = normalize_points(sampled)
                bbox = bbox_from_flat_seg(
                    segmentation,
                    seg_id,
                    args.camera_width,
                    args.camera_height,
                )

                pcds_sample_id = f"{sample_id}__seg{int(seg_id):03d}_{safe_name(name)}"
                npz_rel = Path("pcds") / f"{pcds_sample_id}.npz"
                npz_path = output_dir / npz_rel
                npz_path.parent.mkdir(parents=True, exist_ok=True)
                pose = actor_pose(actor)
                np.savez_compressed(
                    npz_path,
                    points=normalized,
                    points_raw=sampled,
                    center=center,
                    scale=np.asarray([scale], dtype=np.float32),
                    segmentation_id=np.asarray([int(seg_id)], dtype=np.int32),
                    bbox=np.asarray(bbox if bbox else [-1, -1, -1, -1], dtype=np.int32),
                )

                row = {
                    "sample_id": pcds_sample_id,
                    "source": "maniskill_pointcloud",
                    "env_id": args.env_id,
                    "seed": args.seed + sample_idx,
                    "category": name,
                    "segmentation_id": int(seg_id),
                    "bbox2d": bbox,
                    "num_points": args.num_points,
                    "num_valid_points_before_sampling": int(valid.sum()),
                    "used_replacement_sampling": bool(used_replacement),
                    "point_format": ["x", "y", "z", "r", "g", "b"],
                    "coordinate_frame": "world",
                    "normalization": {
                        "type": "object_center_scale",
                        "center_xyz": center.tolist(),
                        "scale": scale,
                    },
                    "pose": pose,
                    "pcds_path": str(npz_rel),
                    "rgb_path": str(rgb_path.relative_to(output_dir)),
                }
                rows.append(row)
                categories[name] += 1

                if len(rows) <= args.preview_count:
                    save_preview(
                        preview_dir / f"{pcds_sample_id}.png",
                        render,
                        bbox,
                        normalized,
                        f"{pcds_sample_id} normalized PCDS",
                    )
    finally:
        env.close()

    write_jsonl(output_dir / "pcds_manifest.jsonl", rows)
    summary = {
        "env_id": args.env_id,
        "obs_mode": "pointcloud",
        "camera_width": args.camera_width,
        "camera_height": args.camera_height,
        "num_env_resets": args.num_samples,
        "output_samples": len(rows),
        "num_points": args.num_points,
        "min_valid_points": args.min_valid_points,
        "coordinate_frame": "world",
        "categories": dict(sorted(categories.items())),
        "skipped": dict(sorted(skipped.items())),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "README.md").write_text(
        "\n".join(
            [
                "# ManiSkill Pointcloud PCDS Dataset",
                "",
                "ManiSkill `obs_mode=\"pointcloud\"`에서 직접 받은 point cloud 기반 PCDS 데이터셋입니다.",
                "",
                "- `points`: 정규화된 `1024 x (x, y, z, r, g, b)` 배열",
                "- `points_raw`: ManiSkill pointcloud obs의 world-frame 원본 좌표",
                "- `rgb/`: `env.render()`로 저장한 확인용 RGB 이미지",
                "- `previews/`: RGB + bbox + PCDS 시각화",
                "- `pcds_manifest.jsonl`: 학습용 manifest",
                "",
                f"- output_samples: {summary['output_samples']}",
                f"- coordinate_frame: {summary['coordinate_frame']}",
                f"- camera: {summary['camera_width']} x {summary['camera_height']}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Export tokenizer-ready PCDS directly from ManiSkill pointcloud observations."
    )
    parser.add_argument("--env_id", default="PickCube-v1")
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--camera_width", type=int, default=1024)
    parser.add_argument("--camera_height", type=int, default=1024)
    parser.add_argument("--render_backend", default="cpu")
    parser.add_argument("--control_mode", default="pd_joint_delta_pos")
    parser.add_argument("--num_points", type=int, default=1024)
    parser.add_argument("--min_valid_points", type=int, default=16)
    parser.add_argument("--preview_count", type=int, default=8)
    parser.add_argument("--target_categories", default="")
    parser.add_argument(
        "--exclude_actor_re",
        default="panda|robot|link|finger|hand|tcp|table|workspace|ground|goal|base|jaw|arm|wrist",
    )
    parser.add_argument(
        "--output_dir",
        default="robot_spatial_data/maniskill_pointcloud_pickcube_1024_smoke",
    )
    args = parser.parse_args()
    summary = export_dataset(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
