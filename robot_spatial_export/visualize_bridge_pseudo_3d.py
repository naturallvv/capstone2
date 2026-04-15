import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def read_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def resolve_path(dataset_root, relative_path):
    path = Path(relative_path)
    if path.is_absolute():
        return path
    direct = Path(relative_path)
    if direct.exists():
        return direct
    root = Path(dataset_root)
    candidate = root / path
    if candidate.exists():
        return candidate
    if path.parts and path.parts[0] == root.name:
        candidate = root.parent / path
        if candidate.exists():
            return candidate
    return root / path


def set_equal_3d_axes(ax, xyz):
    mins = xyz.min(axis=0)
    maxs = xyz.max(axis=0)
    centers = (mins + maxs) / 2
    radius = max(float((maxs - mins).max()) / 2, 1e-4)
    ax.set_xlim(centers[0] - radius, centers[0] + radius)
    ax.set_ylim(centers[1] - radius, centers[1] + radius)
    ax.set_zlim(centers[2] - radius, centers[2] + radius)


def summarize_points(xyz):
    return (
        f"points: {len(xyz)}\n"
        f"x [{xyz[:, 0].min():+.3f}, {xyz[:, 0].max():+.3f}]\n"
        f"y [{xyz[:, 1].min():+.3f}, {xyz[:, 1].max():+.3f}]\n"
        f"z/depth [{xyz[:, 2].min():+.3f}, {xyz[:, 2].max():+.3f}]\n"
        "depth type: monocular pseudo-depth"
    )


def visualize_row(row, dataset_root, output_dir):
    rgb_path = resolve_path(dataset_root, row["rgb_path"])
    depth_path = resolve_path(dataset_root, row["depth_path"])
    points_path = resolve_path(dataset_root, row["points_path"])

    rgb = np.asarray(Image.open(rgb_path).convert("RGB"))
    depth = np.load(depth_path)
    with np.load(points_path) as data:
        xyz = data["xyz"].astype(np.float32)
        colors = data["rgb"].astype(np.float32) / 255.0
        intrinsics = data["intrinsics"].astype(np.float32)

    sample_id = f"{row['episode_name']}_{Path(row['frame_name']).stem}"
    fig = plt.figure(figsize=(16, 10))
    grid = fig.add_gridspec(2, 4)

    ax_rgb = fig.add_subplot(grid[0, 0])
    ax_rgb.imshow(rgb)
    ax_rgb.set_title("RGB")
    ax_rgb.axis("off")

    ax_depth = fig.add_subplot(grid[0, 1])
    depth_im = ax_depth.imshow(depth, cmap="magma")
    ax_depth.set_title("Estimated Depth")
    ax_depth.axis("off")
    fig.colorbar(depth_im, ax=ax_depth, fraction=0.046, pad=0.04)

    ax_3d = fig.add_subplot(grid[:, 2:], projection="3d")
    ax_3d.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=colors, s=6, alpha=0.85)
    ax_3d.set_title("Pseudo Point Cloud 3D")
    ax_3d.set_xlabel("x")
    ax_3d.set_ylabel("y")
    ax_3d.set_zlabel("z/depth")
    set_equal_3d_axes(ax_3d, xyz)

    ax_xy = fig.add_subplot(grid[1, 0])
    ax_xy.scatter(xyz[:, 0], xyz[:, 1], c=colors, s=4, alpha=0.85)
    ax_xy.set_title("XY projection")
    ax_xy.set_xlabel("x")
    ax_xy.set_ylabel("y")
    ax_xy.grid(alpha=0.2)
    ax_xy.set_aspect("equal", adjustable="box")

    ax_xz = fig.add_subplot(grid[1, 1])
    ax_xz.scatter(xyz[:, 0], xyz[:, 2], c=colors, s=4, alpha=0.85)
    ax_xz.set_title("XZ projection")
    ax_xz.set_xlabel("x")
    ax_xz.set_ylabel("z/depth")
    ax_xz.grid(alpha=0.2)

    fig.suptitle(
        f"{sample_id}\n"
        f"{summarize_points(xyz)}\n"
        f"intrinsics fx={intrinsics[0, 0]:.1f}, fy={intrinsics[1, 1]:.1f}, "
        f"cx={intrinsics[0, 2]:.1f}, cy={intrinsics[1, 2]:.1f}",
        fontsize=11,
    )
    fig.tight_layout()
    output_path = output_dir / f"{sample_id}_pseudo_3d.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Visualize Bridge pseudo-3D RGB/depth/point cloud samples.")
    parser.add_argument(
        "--dataset_root",
        default="data/data",
        help="Root folder that contains raw/, processed/, and previews/.",
    )
    parser.add_argument(
        "--metadata",
        default="data/data/processed/bridge_subset_3d/metadata.jsonl",
    )
    parser.add_argument(
        "--output_dir",
        default="시각화 결과/bridge_pseudo_3d",
    )
    parser.add_argument("--max_frames", type=int, default=None)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = list(read_jsonl(args.metadata))
    if args.max_frames is not None:
        rows = rows[: args.max_frames]
    outputs = [visualize_row(row, args.dataset_root, output_dir) for row in rows]
    print(json.dumps({"output_dir": str(output_dir.resolve()), "outputs": [str(p.resolve()) for p in outputs]}, indent=2))


if __name__ == "__main__":
    main()
