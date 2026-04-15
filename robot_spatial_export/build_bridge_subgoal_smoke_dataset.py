import argparse
import json
import shutil
from pathlib import Path

import numpy as np


NO_SUB_INSTRUCTION = "<NO_SUB_INSTRUCTION>"


def safe_name(value):
    keep = []
    for ch in str(value):
        if ch.isalnum() or ch in "-_.":
            keep.append(ch)
        elif ch.isspace():
            keep.append("_")
    return "".join(keep).strip("_") or "unknown"


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def copy_file(src, dst):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def convert_points_npz(src, dst):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with np.load(src) as data:
        xyz = data["xyz"].astype(np.float32)
        rgb = data["rgb"].astype(np.uint8) if "rgb" in data else None
        intrinsics = data["intrinsics"].astype(np.float32) if "intrinsics" in data else None
    payload = {"points": xyz, "xyz": xyz}
    if rgb is not None:
        payload["rgb"] = rgb
    if intrinsics is not None:
        payload["intrinsics"] = intrinsics
    np.savez_compressed(dst, **payload)
    return dst, xyz


def build_dataset(episode_dir, processed_episode_dir, output_dir):
    episode_dir = Path(episode_dir)
    processed_episode_dir = Path(processed_episode_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    episode = json.loads((episode_dir / "episode.json").read_text(encoding="utf-8"))
    manifest_rows = []
    pcds_rows = []
    prev_sub_instruction = NO_SUB_INSTRUCTION

    for sub_index, segment in enumerate(episode["segments"], start=1):
        t_start = int(segment["t_start"])
        t_end = int(segment["t_end"])
        current_frame = f"frame_{t_start:04d}.png"
        goal_frame = f"frame_{t_end:04d}.png"
        sample_id = f"ep{int(episode['episode_id']):04d}_sub{sub_index:02d}_t{t_start:04d}_to_t{t_end:04d}"
        sub_name = safe_name(segment["sub_instruction"])

        current_src = episode_dir / "frames" / current_frame
        subgoal_src = episode_dir / "frames" / goal_frame
        pcds_src = processed_episode_dir / f"frame_{t_end:04d}_points.npz"
        depth_src = processed_episode_dir / f"frame_{t_end:04d}_depth.npy"

        if not current_src.exists():
            raise FileNotFoundError(current_src)
        if not subgoal_src.exists():
            raise FileNotFoundError(subgoal_src)
        if not pcds_src.exists():
            raise FileNotFoundError(pcds_src)

        current_dst = copy_file(current_src, output_dir / "images" / "current" / f"{sample_id}_{current_frame}")
        subgoal_dst = copy_file(subgoal_src, output_dir / "images" / "subgoal" / f"{sample_id}_{goal_frame}")
        pcds_dst, xyz = convert_points_npz(pcds_src, output_dir / "pcds" / f"{sample_id}_{sub_name}.npz")
        depth_dst = None
        if depth_src.exists():
            depth_dst = copy_file(depth_src, output_dir / "depth" / f"{sample_id}_depth.npy")

        row = {
            "sample_id": sample_id,
            "source": "bridge_v2_sample_pseudo_3d",
            "episode_id": episode["episode_id"],
            "main_instruction": episode["instruction"],
            "input": {
                "previous_sub_instruction": prev_sub_instruction,
                "current_timestep": t_start,
                "current_image_path": str(current_dst.relative_to(output_dir)),
            },
            "target": {
                "next_sub_instruction": segment["sub_instruction"],
                "subgoal_timestep": t_end,
                "subgoal_image_path": str(subgoal_dst.relative_to(output_dir)),
                "subgoal_pcds_path": str(pcds_dst.relative_to(output_dir)),
                "subgoal_depth_path": str(depth_dst.relative_to(output_dir)) if depth_dst else None,
            },
            "metadata": {
                "primitive_actions": segment.get("primitives", []),
                "source_goal_image": segment["goal_image"],
                "pcds_frame": "camera/pseudo-depth",
                "pcds_type": "monocular_depth_pseudo_xyz",
                "pcds_points": int(len(xyz)),
                "pcds_xyz_min": xyz.min(axis=0).tolist(),
                "pcds_xyz_max": xyz.max(axis=0).tolist(),
            },
        }
        manifest_rows.append(row)
        pcds_rows.append(
            {
                "sample_id": sample_id,
                "source": row["source"],
                "episode_id": row["episode_id"],
                "category": "subgoal_scene",
                "pcds_path": str(pcds_dst.relative_to(output_dir)),
                "sub_instruction": segment["sub_instruction"],
                "coordinate_frame": "camera/pseudo-depth",
                "points_key": "points",
            }
        )
        prev_sub_instruction = segment["sub_instruction"]

    manifest_path = output_dir / "subgoal_manifest.jsonl"
    pcds_manifest_path = output_dir / "pcds_manifest.jsonl"
    write_jsonl(manifest_path, manifest_rows)
    write_jsonl(pcds_manifest_path, pcds_rows)

    summary = {
        "output_dir": str(output_dir.resolve()),
        "episode_dir": str(episode_dir.resolve()),
        "processed_episode_dir": str(processed_episode_dir.resolve()),
        "manifest": str(manifest_path.resolve()),
        "pcds_manifest": str(pcds_manifest_path.resolve()),
        "num_samples": len(manifest_rows),
        "note": "Smoke dataset only. PCDS is pseudo-3D from monocular depth, not metric ground truth.",
        "schema": {
            "input": ["main_instruction", "previous_sub_instruction", "current_image_path"],
            "target": ["next_sub_instruction", "subgoal_image_path", "subgoal_pcds_path"],
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Build a self-contained sub-goal smoke dataset from sample_ep01_spoon.")
    parser.add_argument("--episode_dir", default="data/data/sample_ep01_spoon")
    parser.add_argument("--processed_episode_dir", default="data/data/processed/bridge_subset_3d/episode_000001")
    parser.add_argument("--output_dir", default="robot_spatial_data/bridge_spoon_subgoal_smoke")
    args = parser.parse_args()
    summary = build_dataset(args.episode_dir, args.processed_episode_dir, args.output_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
