import argparse
import json
from pathlib import Path

from common import write_kyvo_targets


def main():
    parser = argparse.ArgumentParser(
        description="Convert raw exported scenes.jsonl to KYVO target JSONL."
    )
    parser.add_argument("--scenes", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--target_camera", default="base_camera")
    parser.add_argument(
        "--target_categories",
        default="",
        help="쉼표로 구분한 target category 목록입니다. 비우면 모든 객체를 포함합니다.",
    )
    parser.add_argument(
        "--require_bbox",
        action="store_true",
        help="지정한 카메라에서 bbox가 있는 객체만 target에 포함합니다.",
    )
    args = parser.parse_args()

    scenes = Path(args.scenes)
    rows = [
        json.loads(line)
        for line in scenes.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    target_categories = [
        category.strip()
        for category in args.target_categories.split(",")
        if category.strip()
    ]
    write_kyvo_targets(
        args.output,
        rows,
        camera_name=args.target_camera,
        target_categories=target_categories,
        require_bbox=args.require_bbox,
    )
    print(f"Saved {len(rows)} KYVO target rows to: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
