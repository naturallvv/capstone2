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


def safe_name(value):
    value = str(value)
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")
    return value or "unknown"


def load_jsonl(path):
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def matrix(value):
    arr = np.asarray(value, dtype=np.float64)
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def paired_path(image_path, suffix):
    image_path = Path(image_path)
    candidate = image_path.with_name(image_path.name.replace("_rgb.png", suffix))
    return candidate if candidate.exists() else None


def resolve_image_path(row, manifest_dir):
    for key in ("source_image_path", "image_path"):
        image_path = row.get(key)
        if image_path and Path(image_path).exists():
            return Path(image_path)

    image_path = row.get("image")
    if image_path:
        candidate = manifest_dir / image_path
        if candidate.exists():
            return candidate

    return None


def load_segmentation(path):
    if path is None:
        return None
    path = Path(path)
    if path.suffix == ".npy":
        seg = np.load(path)
    else:
        seg = np.asarray(Image.open(path))
    if seg.ndim == 3:
        seg = seg[..., 0]
    return seg.astype(np.int64)


def load_depth(path):
    depth = np.load(path).astype(np.float32)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if depth.ndim != 2:
        raise ValueError(f"Expected 2D depth, got shape {depth.shape} from {path}")
    if depth.size and float(np.nanmax(depth)) > 10.0:
        depth = depth / 1000.0
    return depth


def bbox_mask(shape, bbox):
    mask = np.zeros(shape[:2], dtype=bool)
    if not bbox:
        return mask
    x0, y0, x1, y1 = [int(v) for v in bbox]
    h, w = shape[:2]
    x0 = max(0, min(w - 1, x0))
    x1 = max(0, min(w - 1, x1))
    y0 = max(0, min(h - 1, y0))
    y1 = max(0, min(h - 1, y1))
    if x1 < x0 or y1 < y0:
        return mask
    mask[y0 : y1 + 1, x0 : x1 + 1] = True
    return mask


def infer_segmentation_id(segmentation, bbox):
    if segmentation is None or not bbox:
        return None
    x0, y0, x1, y1 = [int(v) for v in bbox]
    h, w = segmentation.shape[:2]
    x0 = max(0, min(w - 1, x0))
    x1 = max(0, min(w - 1, x1))
    y0 = max(0, min(h - 1, y0))
    y1 = max(0, min(h - 1, y1))
    patch = segmentation[y0 : y1 + 1, x0 : x1 + 1]
    labels = patch.reshape(-1)
    labels = labels[labels > 0]
    if labels.size == 0:
        return None
    values, counts = np.unique(labels, return_counts=True)
    return int(values[np.argmax(counts)])


def object_mask(segmentation, bbox, segmentation_id):
    base = bbox_mask(segmentation.shape if segmentation is not None else (0, 0), bbox)
    if segmentation is None or segmentation_id is None:
        return base, "bbox"
    mask = segmentation == int(segmentation_id)
    if bbox:
        mask = mask & base
    if np.any(mask):
        return mask, "segmentation_in_bbox"
    return base, "bbox_fallback"


def unproject_points(depth, rgb, mask, intrinsic):
    valid = mask & np.isfinite(depth) & (depth > 0)
    ys, xs = np.where(valid)
    if len(xs) == 0:
        return None

    k = matrix(intrinsic)
    fx, fy = float(k[0, 0]), float(k[1, 1])
    cx, cy = float(k[0, 2]), float(k[1, 2])
    zs = depth[ys, xs]
    x_cam = (xs.astype(np.float32) - cx) / fx * zs
    y_cam = (ys.astype(np.float32) - cy) / fy * zs
    colors = rgb[ys, xs, :3]
    return np.column_stack([x_cam, y_cam, zs, colors]).astype(np.float32)


def sample_points(points, num_points, rng):
    replace = len(points) < num_points
    indices = rng.choice(len(points), size=num_points, replace=replace)
    return points[indices]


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


def make_preview(path, points, title, image_path=None, bbox=None):
    xyz = points[:, :3]
    colors = np.clip(points[:, 3:6], 0.0, 1.0)
    fig = plt.figure(figsize=(15, 8), dpi=140)
    fig.suptitle(title, fontsize=12)

    ax_img = fig.add_subplot(2, 3, 1)
    if image_path is not None and Path(image_path).exists():
        rgb = Image.open(image_path).convert("RGB")
        ax_img.imshow(rgb)
        if bbox:
            x0, y0, x1, y1 = [int(v) for v in bbox]
            width = max(1, x1 - x0)
            height = max(1, y1 - y0)
            rect = plt.Rectangle(
                (x0, y0),
                width,
                height,
                fill=False,
                edgecolor="lime",
                linewidth=2,
            )
            ax_img.add_patch(rect)
        ax_img.set_title("Original RGB + bbox")
    else:
        ax_img.text(0.5, 0.5, "No RGB", ha="center", va="center")
        ax_img.set_title("Original RGB")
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
        "PCDS preview",
        "",
        f"points: {len(points)}",
        f"x: [{xyz[:, 0].min():.3f}, {xyz[:, 0].max():.3f}]",
        f"y: [{xyz[:, 1].min():.3f}, {xyz[:, 1].max():.3f}]",
        f"z: [{xyz[:, 2].min():.3f}, {xyz[:, 2].max():.3f}]",
    ]
    if bbox:
        note.append(f"bbox: {[int(v) for v in bbox]}")
    ax_note.text(0.05, 0.95, "\n".join(note), ha="left", va="top", fontsize=10)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    fig.savefig(path)
    plt.close(fig)


def build_dataset(args):
    manifest_path = Path(args.manifest)
    manifest_dir = manifest_path.resolve().parent
    output_dir = Path(args.output_dir).resolve()
    pcds_dir = output_dir / "pcds"
    preview_dir = output_dir / "previews"
    rows = load_jsonl(manifest_path)
    out_rows = []
    skipped = Counter()
    categories = Counter()

    rng = np.random.default_rng(args.seed)
    for row_index, row in enumerate(rows):
        image_path = resolve_image_path(row, manifest_dir)
        if image_path is None:
            skipped["missing_rgb"] += 1
            continue

        depth_path = paired_path(image_path, "_depth.npy")
        if depth_path is None:
            skipped["missing_depth"] += 1
            continue

        seg_path = paired_path(image_path, "_segmentation.png")
        if seg_path is None:
            seg_path = paired_path(image_path, "_segmentation.npy")

        intrinsic = row.get("camera", {}).get("intrinsic_cv")
        if intrinsic is None:
            skipped["missing_intrinsic"] += 1
            continue

        try:
            rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32) / 255.0
            depth = load_depth(depth_path)
            segmentation = load_segmentation(seg_path)
        except Exception as exc:
            skipped[f"load_error:{type(exc).__name__}"] += 1
            continue

        for obj_index, obj in enumerate(row.get("objects", [])):
            bbox = obj.get("bbox2d")
            if not bbox:
                skipped["missing_bbox"] += 1
                continue

            seg_id = obj.get("source_segmentation_id")
            if seg_id is None:
                seg_id = infer_segmentation_id(segmentation, bbox)
            mask, mask_source = object_mask(segmentation, bbox, seg_id)
            points = unproject_points(depth, rgb, mask, intrinsic)
            if points is None or len(points) < args.min_valid_points:
                skipped["too_few_points"] += 1
                continue

            sampled = sample_points(points, args.num_points, rng)
            normalized, center, scale = normalize_points(sampled)

            scene_id = safe_name(row.get("scene_id", f"row_{row_index:06d}"))
            category = safe_name(obj.get("category", "object"))
            sample_id = f"{scene_id}__obj{obj_index:02d}_{category}"
            rel_path = Path("pcds") / f"{sample_id}.npz"
            npz_path = output_dir / rel_path
            npz_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                npz_path,
                points=normalized,
                points_raw=sampled,
                center=center,
                scale=np.asarray([scale], dtype=np.float32),
                bbox=np.asarray(bbox, dtype=np.int32),
                segmentation_id=np.asarray([-1 if seg_id is None else int(seg_id)], dtype=np.int32),
            )

            out_row = {
                "sample_id": sample_id,
                "scene_id": row.get("scene_id"),
                "source_dataset": row.get("dataset"),
                "env_id": row.get("env_id"),
                "camera": row.get("camera", {}).get("name"),
                "category": obj.get("category"),
                "object_index": obj_index,
                "bbox2d": bbox,
                "segmentation_id": seg_id,
                "mask_source": mask_source,
                "num_points": args.num_points,
                "num_valid_points_before_sampling": int(len(points)),
                "point_format": ["x", "y", "z", "r", "g", "b"],
                "coordinate_frame": "camera",
                "normalization": {
                    "type": "object_center_scale",
                    "center_xyz": center.tolist(),
                    "scale": scale,
                },
                "pcds_path": str(rel_path),
                "rgb_path": str(image_path.resolve()),
                "depth_path": str(depth_path.resolve()),
                "segmentation_path": str(seg_path.resolve()) if seg_path else None,
            }
            out_rows.append(out_row)
            categories[obj.get("category", "object")] += 1

            if len(out_rows) <= args.preview_count:
                make_preview(
                    preview_dir / f"{sample_id}.png",
                    normalized,
                    f"{sample_id} normalized PCDS",
                    image_path=image_path,
                    bbox=bbox,
                )

    write_jsonl(output_dir / "pcds_manifest.jsonl", out_rows)
    summary = {
        "input_manifest": str(manifest_path.resolve()),
        "input_rows": len(rows),
        "output_samples": len(out_rows),
        "num_points": args.num_points,
        "min_valid_points": args.min_valid_points,
        "coordinate_frame": "camera",
        "point_format": ["x", "y", "z", "r", "g", "b"],
        "normalization": "object_center_scale",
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
                "# ManiSkill PCDS Tokenizer Dataset",
                "",
                "PCDS 이산 토크나이저 학습을 위한 point cloud 데이터셋입니다.",
                "",
                "각 `.npz` 파일은 아래 배열을 포함합니다.",
                "",
                "- `points`: 정규화된 `1024 x (x, y, z, r, g, b)` float32 배열",
                "- `points_raw`: 카메라 좌표계의 원본 샘플링 point 배열",
                "- `center`: 정규화에 사용한 object 중심",
                "- `scale`: 정규화에 사용한 scale",
                "- `bbox`: 2D bounding box",
                "- `segmentation_id`: bbox 내부에서 추정한 segmentation label",
                "",
                "첫 tokenizer 학습에는 `points`를 사용하고, 복원 결과를 원래 좌표로 되돌릴 때는 `points_raw`, `center`, `scale`을 함께 참고합니다.",
                "",
                f"- output_samples: {summary['output_samples']}",
                f"- input_rows: {summary['input_rows']}",
                f"- num_points: {summary['num_points']}",
                f"- skipped: {summary['skipped']}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Build 1024-point PCDS dataset for discrete point-cloud tokenizer training."
    )
    parser.add_argument(
        "--manifest",
        default="robot_spatial_data/maniskill_singlearm_visible_1899/kyvo_targets.jsonl",
    )
    parser.add_argument(
        "--output_dir",
        default="robot_spatial_data/maniskill_pcds_tokenizer_1024",
    )
    parser.add_argument("--num_points", type=int, default=1024)
    parser.add_argument("--min_valid_points", type=int, default=16)
    parser.add_argument("--preview_count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    summary = build_dataset(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
