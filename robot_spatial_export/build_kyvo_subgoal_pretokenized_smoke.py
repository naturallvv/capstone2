"""Bridge spoon sample을 KYVO dataset smoke용 pretokenized JSON으로 변환한다.

이 스크립트는 실제 VQGAN/PCDS tokenizer가 준비되기 전 발표용 구조 검증을 위한
stub tokenizer를 사용한다. 출력 파일들은 KYVO의 ThreeDMLLMDataset이 바로 읽을 수
있는 JSON 형식이다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
from PIL import Image


NO_SUB_INSTRUCTION = "<NO_SUB_INSTRUCTION>"


def byte_tokenize(text: str, max_len: int) -> List[int]:
    """UTF-8 byte를 Llama text-token 영역 안의 작은 정수 토큰으로 바꾼다."""
    return [int(byte) + 32 for byte in text.encode("utf-8")[:max_len]]


def image_to_stub_tokens(
    image_path: Path,
    image_size: int,
    image_vocab_size: int,
) -> List[int]:
    image = Image.open(image_path).convert("L")
    image = image.resize((image_size, image_size), Image.BICUBIC)
    arr = np.asarray(image, dtype=np.uint8)
    tokens = np.floor(arr.astype(np.float32) / 256.0 * image_vocab_size).astype(np.int64)
    tokens = np.clip(tokens, 0, image_vocab_size - 1)
    return tokens.reshape(-1).astype(int).tolist()


def load_points(npz_path: Path) -> np.ndarray:
    with np.load(npz_path) as data:
        if "points" in data:
            points = data["points"]
        elif "xyz" in data:
            points = data["xyz"]
        else:
            raise KeyError(f"{npz_path}에 points 또는 xyz 키가 없습니다.")
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"{npz_path}의 point shape가 예상과 다릅니다: {points.shape}")
    return points[:, :3]


def subsample_points(points: np.ndarray, count: int) -> np.ndarray:
    if len(points) == count:
        return points
    if len(points) > count:
        indices = np.linspace(0, len(points) - 1, count).round().astype(np.int64)
        return points[indices]
    repeat = int(np.ceil(count / max(len(points), 1)))
    tiled = np.tile(points, (repeat, 1))
    return tiled[:count]


def compute_bounds(point_sets: Iterable[np.ndarray], margin: float) -> Tuple[np.ndarray, np.ndarray]:
    stacked = np.concatenate(list(point_sets), axis=0)
    xyz_min = stacked.min(axis=0)
    xyz_max = stacked.max(axis=0)
    span = np.maximum(xyz_max - xyz_min, 1e-6)
    return xyz_min - span * margin, xyz_max + span * margin


def quantize_pcds_to_kyvo_three_d_tokens(
    points: np.ndarray,
    xyz_min: np.ndarray,
    xyz_max: np.ndarray,
    xyz_bins: int,
    pcds_points: int,
    token_start: int,
) -> List[int]:
    points = subsample_points(points, pcds_points)
    denom = np.maximum(xyz_max - xyz_min, 1e-6)
    normalized = np.clip((points - xyz_min) / denom, 0.0, 1.0)
    bins = np.floor(normalized * xyz_bins).astype(np.int64)
    bins = np.clip(bins, 0, xyz_bins - 1)

    tokens: List[int] = []
    for x_bin, y_bin, z_bin in bins:
        tokens.append(int(token_start + x_bin))
        tokens.append(int(token_start + xyz_bins + y_bin))
        tokens.append(int(token_start + 2 * xyz_bins + z_bin))
    return tokens


def parse_goal_timestep(goal_image: str) -> int:
    stem = Path(goal_image).stem
    # frame_0006 -> 6
    return int(stem.split("_")[-1])


def build_dataset(args: argparse.Namespace) -> Dict[str, object]:
    episode_dir = Path(args.episode_dir)
    processed_episode_dir = Path(args.processed_episode_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    episode = json.loads((episode_dir / "episode.json").read_text(encoding="utf-8"))
    segments = episode["segments"]
    main_instruction = episode["instruction"]

    target_point_paths = [
        processed_episode_dir / f"frame_{parse_goal_timestep(seg['goal_image']):04d}_points.npz"
        for seg in segments
    ]
    target_point_sets = [load_points(path) for path in target_point_paths]
    xyz_min, xyz_max = compute_bounds(target_point_sets, args.bounds_margin)

    text_source: Dict[str, Dict[str, List[int]]] = {}
    text_target: Dict[str, Dict[str, List[int]]] = {}
    image_source: Dict[str, List[int]] = {}
    image_target: Dict[str, List[int]] = {}
    three_d_target: Dict[str, Dict[str, List[int]]] = {}
    manifest_rows = []

    previous_sub_instruction = NO_SUB_INSTRUCTION
    for idx, segment in enumerate(segments, start=1):
        t_start = int(segment["t_start"])
        t_end = int(segment["t_end"])
        sub_instruction = segment["sub_instruction"]
        sample_id = f"ep{episode['episode_id']:04d}_sub{idx:02d}_t{t_start:04d}_to_t{t_end:04d}"

        current_image = episode_dir / "frames" / f"frame_{t_start:04d}.png"
        goal_image = episode_dir / "frames" / segment["goal_image"]
        pcds_path = processed_episode_dir / f"frame_{t_end:04d}_points.npz"

        prompt_text = (
            f"MAIN_INSTRUCTION: {main_instruction}\n"
            f"PREVIOUS_SUB_INSTRUCTION: {previous_sub_instruction}\n"
            "PREDICT_NEXT_SUBGOAL:"
        )

        text_source[sample_id] = {
            "token_ids": byte_tokenize(prompt_text, args.max_text_len)
        }
        text_target[sample_id] = {
            "token_ids": byte_tokenize(sub_instruction, args.max_text_len)
        }
        image_source[sample_id] = image_to_stub_tokens(
            current_image, args.image_size, args.image_vocab_size
        )
        image_target[sample_id] = image_to_stub_tokens(
            goal_image, args.image_size, args.image_vocab_size
        )
        three_d_target[sample_id] = {
            "token_ids": quantize_pcds_to_kyvo_three_d_tokens(
                load_points(pcds_path),
                xyz_min,
                xyz_max,
                args.xyz_bins,
                args.pcds_points,
                args.three_d_token_start,
            )
        }

        manifest_rows.append(
            {
                "sample_id": sample_id,
                "main_instruction": main_instruction,
                "previous_sub_instruction": previous_sub_instruction,
                "target_sub_instruction": sub_instruction,
                "current_image": str(current_image),
                "subgoal_image": str(goal_image),
                "subgoal_pcds": str(pcds_path),
            }
        )
        previous_sub_instruction = sub_instruction

    files = {
        "text_source": output_dir / "text_source.json",
        "text_target": output_dir / "text_target.json",
        "image_source": output_dir / "image_source.json",
        "image_target": output_dir / "image_target.json",
        "three_d_target": output_dir / "three_d_target.json",
    }
    payloads = {
        "text_source": text_source,
        "text_target": text_target,
        "image_source": image_source,
        "image_target": image_target,
        "three_d_target": three_d_target,
    }
    for name, path in files.items():
        path.write_text(
            json.dumps(payloads[name], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    manifest_path = output_dir / "manifest.jsonl"
    manifest_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in manifest_rows) + "\n",
        encoding="utf-8",
    )

    summary = {
        "verdict": "kyvo pretokenized smoke data built",
        "source_episode_dir": str(episode_dir.resolve()),
        "source_processed_episode_dir": str(processed_episode_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "num_samples": len(segments),
        "task_type": "I+T-T+I+3",
        "dataset_name": "BridgeSubgoal",
        "tokenization": {
            "text": "utf8_byte_stub_plus_32",
            "image": f"grayscale_{args.image_size}x{args.image_size}_{args.image_vocab_size}_bins_stub",
            "pcds": f"xyz_bins_{args.xyz_bins}_x_{args.pcds_points}_points_in_kyvo_3d_token_range",
            "note": "실제 VQGAN/PCDS VQ tokenizer가 아니라 KYVO main-path smoke용 stub token입니다.",
        },
        "kyvo_token_ranges": {
            "three_d_token_start": args.three_d_token_start,
            "three_d_token_end_exclusive": args.three_d_token_start + 3 * args.xyz_bins,
            "image_token_offset": args.image_token_offset,
            "image_vocab_size": args.image_vocab_size,
        },
        "xyz_min": xyz_min.tolist(),
        "xyz_max": xyz_max.tolist(),
        "files": {name: str(path.resolve()) for name, path in files.items()},
        "manifest": str(manifest_path.resolve()),
        "first_sample": manifest_rows[0] if manifest_rows else None,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode_dir", default="data/data/sample_ep01_spoon")
    parser.add_argument(
        "--processed_episode_dir",
        default="data/data/processed/bridge_subset_3d/episode_000001",
    )
    parser.add_argument(
        "--output_dir",
        default="robot_spatial_data/bridge_spoon_subgoal_kyvo_pretokenized_smoke",
    )
    parser.add_argument("--image_size", type=int, default=16)
    parser.add_argument("--image_vocab_size", type=int, default=64)
    parser.add_argument("--pcds_points", type=int, default=64)
    parser.add_argument("--xyz_bins", type=int, default=16)
    parser.add_argument("--max_text_len", type=int, default=192)
    parser.add_argument("--bounds_margin", type=float, default=0.02)
    parser.add_argument("--three_d_token_start", type=int, default=128256)
    parser.add_argument("--image_token_offset", type=int, default=129471)
    return parser.parse_args()


def main() -> None:
    summary = build_dataset(parse_args())
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
