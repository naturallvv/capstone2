import argparse
import json
from pathlib import Path

from common import write_jsonl


def resolve_target_path(input_path):
    input_path = Path(input_path).resolve()
    if input_path.is_dir():
        return input_path, input_path / "kyvo_targets.jsonl"
    return input_path.parent, input_path


def load_targets(input_path, keep_empty=False):
    dataset_root, path = resolve_target_path(input_path)
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dataset_name = dataset_root.name
    output_rows = []
    for row in rows:
        if not keep_empty and not row.get("objects"):
            continue
        image_rel = row.get("image")
        camera_name = row.get("camera", {}).get("name", "unknown_camera")
        original_scene_id = row.get("scene_id")
        row["dataset"] = dataset_name
        row["dataset_root"] = str(dataset_root)
        row["target_file"] = path.name
        row["camera_view"] = camera_name
        if image_rel:
            row["image_path"] = str((dataset_root / image_rel).resolve())
        if original_scene_id:
            row["scene_id"] = f"{dataset_name}/{camera_name}/{original_scene_id}"
        output_rows.append(row)
    return output_rows


def main():
    parser = argparse.ArgumentParser(
        description="Combine multiple kyvo_targets.jsonl files into one manifest."
    )
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--keep_empty",
        action="store_true",
        help="객체가 없는 target row도 유지합니다. 기본값은 빈 row 제거입니다.",
    )
    args = parser.parse_args()

    rows = []
    for input_path in args.inputs:
        rows.extend(load_targets(input_path, keep_empty=args.keep_empty))

    write_jsonl(args.output, rows)
    print(f"Saved {len(rows)} combined KYVO target rows to: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
