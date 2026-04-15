import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


BOS = [128000]
EOS = [128001]
BOIMG = [129466]
EOIMG = [129467]
OUTSEP = [129470]
IMAGE_TOKEN_OFFSET = 129471


def matrix(value):
    arr = np.asarray(value, dtype=np.float64)
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def depth_path_from_image_path(image_path):
    path = Path(image_path)
    candidate = path.with_name(path.name.replace("_rgb.png", "_depth.npy"))
    return candidate if candidate.exists() else None


def load_manifest_row(path, index):
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return rows[index], len(rows)


def depth_to_point_cloud(row, num_points):
    source_image = Path(row.get("source_image_path", row["image_path"]))
    depth_path = depth_path_from_image_path(source_image)
    if depth_path is None:
        return None

    rgb = np.asarray(Image.open(row["image_path"]).convert("RGB"), dtype=np.float32) / 255.0
    depth = np.load(depth_path).astype(np.float32)
    if depth.max() > 10.0:
        depth = depth / 1000.0

    k = matrix(row["camera"]["intrinsic_cv"])
    fx, fy = float(k[0, 0]), float(k[1, 1])
    cx, cy = float(k[0, 2]), float(k[1, 2])

    h, w = depth.shape[:2]
    valid = np.isfinite(depth) & (depth > 0)
    ys, xs = np.where(valid)
    if len(xs) == 0:
        return None

    sample_indices = np.linspace(0, len(xs) - 1, min(num_points, len(xs)), dtype=np.int64)
    xs = xs[sample_indices]
    ys = ys[sample_indices]
    zs = depth[ys, xs]
    x_cam = (xs.astype(np.float32) - cx) / fx * zs
    y_cam = (ys.astype(np.float32) - cy) / fy * zs
    colors = rgb[ys, xs, :3]

    points = []
    for x, y, z, color in zip(x_cam, y_cam, zs, colors):
        points.append(
            [
                round(float(x), 4),
                round(float(y), 4),
                round(float(z), 4),
                round(float(color[0]), 3),
                round(float(color[1]), 3),
                round(float(color[2]), 3),
            ]
        )

    return {
        "type": "downsampled_point_cloud",
        "frame": "camera",
        "camera": row["camera"]["name"],
        "num_points": len(points),
        "point_format": ["x", "y", "z", "r", "g", "b"],
        "points": points,
    }


def object_level_fallback(row):
    return {
        "type": "object_level_pcds_fallback",
        "frame": "world",
        "camera": row["camera"]["name"],
        "objects": row["objects"],
    }


def toy_char_tokenize(text):
    # Format smoke only: this is not a real Llama/KYVO tokenizer.
    return [ord(ch) for ch in text]


def toy_image_tokens(start, length):
    return list(range(start, start + length))


def build_sequence(text_tokens, image_source, image_target, pcds_tokens):
    image_source = [x + IMAGE_TOKEN_OFFSET for x in image_source]
    image_target = [x + IMAGE_TOKEN_OFFSET for x in image_target]
    prefix = BOS + BOIMG + image_source + EOIMG + text_tokens + OUTSEP
    output = BOIMG + image_target + EOIMG + pcds_tokens + EOS
    tokens = prefix + output
    labels = [-100] * len(prefix) + output
    return prefix, output, tokens, labels


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="Verify KYVO I+T-I+3 format for sub-goal image + PCDS output."
    )
    parser.add_argument(
        "--manifest",
        default="robot_spatial_data/maniskill_singlearm_visible_1899/kyvo_targets.jsonl",
    )
    parser.add_argument("--sample_index", type=int, default=0)
    parser.add_argument("--num_points", type=int, default=128)
    parser.add_argument(
        "--output_dir",
        default="robot_spatial_data/kyvo_pcds_format_smoke",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    row, manifest_rows = load_manifest_row(args.manifest, args.sample_index)
    pcds = depth_to_point_cloud(row, args.num_points) or object_level_fallback(row)
    pcds_text = json.dumps(pcds, ensure_ascii=False, separators=(",", ":"))
    sub_goal_text = f"Generate the sub-goal image and point cloud for: {row['subtask']}."

    sample_id = "pcds_smoke_000"
    text_source = {sample_id: {"token_ids": toy_char_tokenize(sub_goal_text)}}
    image_source = {sample_id: toy_image_tokens(0, 16)}
    image_target = {sample_id: toy_image_tokens(32, 16)}
    three_d_target = {sample_id: {"token_ids": toy_char_tokenize(pcds_text)}}

    prefix, output, tokens, labels = build_sequence(
        text_source[sample_id]["token_ids"],
        image_source[sample_id],
        image_target[sample_id],
        three_d_target[sample_id]["token_ids"],
    )

    write_json(output_dir / "pcds_target.json", pcds)
    write_json(output_dir / "pretokenized" / "text_source.json", text_source)
    write_json(output_dir / "pretokenized" / "image_source.json", image_source)
    write_json(output_dir / "pretokenized" / "image_target.json", image_target)
    write_json(output_dir / "pretokenized" / "three_d_target.json", three_d_target)
    write_json(
        output_dir / "format_report.json",
        {
            "verdict": "PCDS can occupy KYVO three_d_target output position for task_type I+T-I+3.",
            "limitation": "This smoke test uses toy char token IDs and toy image tokens. Replace them with real image VQ tokens and a real PCDS tokenizer for training.",
            "manifest": str(Path(args.manifest).resolve()),
            "manifest_rows": manifest_rows,
            "source_scene_id": row["scene_id"],
            "pcds_type": pcds["type"],
            "pcds_num_points": pcds.get("num_points"),
            "task_type": "I+T-I+3",
            "sequence_pattern": "BOS BOIMG image_source EOIMG text OUTSEP BOIMG image_target EOIMG three_d_target EOS",
            "prefix_len": len(prefix),
            "output_len": len(output),
            "tokens_len": len(tokens),
            "labels_len": len(labels),
            "ignored_label_count": sum(1 for value in labels if value == -100),
            "pcds_token_count": len(three_d_target[sample_id]["token_ids"]),
            "pcds_starts_after_target_eoimg": True,
            "special_tokens": {
                "BOS": BOS[0],
                "EOS": EOS[0],
                "BOIMG": BOIMG[0],
                "EOIMG": EOIMG[0],
                "OUTSEP": OUTSEP[0],
                "IMAGE_TOKEN_OFFSET": IMAGE_TOKEN_OFFSET,
            },
        },
    )
    write_json(
        output_dir / "sequence_preview.json",
        {
            "prefix_first_32": prefix[:32],
            "output_first_32": output[:32],
            "output_last_32": output[-32:],
            "labels_first_32": labels[:32],
            "labels_around_output_start": labels[len(prefix) - 4 : len(prefix) + 16],
        },
    )

    print(f"Saved KYVO PCDS format smoke test to: {output_dir.resolve()}")
    print(f"PCDS type: {pcds['type']}")
    print(f"Token sequence length: {len(tokens)}")
    print(f"Loss prefix ignored labels: {sum(1 for value in labels if value == -100)}")


if __name__ == "__main__":
    main()
