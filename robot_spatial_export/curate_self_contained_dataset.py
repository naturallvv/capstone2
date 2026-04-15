import argparse
import json
import re
import shutil
from collections import Counter
from pathlib import Path

from common import write_jsonl


def safe_name(value):
    value = str(value)
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")
    return value or "unknown"


def resolve_target_path(input_path):
    input_path = Path(input_path).resolve()
    if input_path.is_dir():
        return input_path, input_path / "kyvo_targets.jsonl"
    return input_path.parent, input_path


def load_rows(input_path):
    dataset_root, target_path = resolve_target_path(input_path)
    rows = [
        json.loads(line)
        for line in target_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return dataset_root, target_path, rows


def resolve_source_image(dataset_root, row):
    image_path = row.get("image_path")
    if image_path and Path(image_path).exists():
        return Path(image_path)
    image_rel = row.get("image")
    if image_rel:
        path = dataset_root / image_rel
        if path.exists():
            return path
    return None


def make_scene_id(dataset_name, camera_name, scene_id):
    return f"{dataset_name}/{camera_name}/{scene_id}"


def curate(inputs, output_dir, copy_images=True, skip_empty=True):
    output_dir = Path(output_dir).resolve()
    images_dir = output_dir / "images"
    rows_out = []

    for input_path in inputs:
        dataset_root, target_path, rows = load_rows(input_path)
        dataset_name = dataset_root.name
        for row in rows:
            if skip_empty and not row.get("objects"):
                continue

            camera_name = row.get("camera", {}).get("name", "unknown_camera")
            source_image = resolve_source_image(dataset_root, row)
            if source_image is None:
                raise FileNotFoundError(
                    f"Cannot resolve image for {dataset_name}: {row.get('image')}"
                )

            original_scene_id = row.get("scene_id", source_image.stem)
            image_name = f"{safe_name(original_scene_id)}.png"
            image_rel = Path("images") / safe_name(dataset_name) / safe_name(camera_name) / image_name
            image_dst = output_dir / image_rel

            if copy_images:
                image_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_image, image_dst)

            curated = dict(row)
            curated["scene_id"] = make_scene_id(dataset_name, camera_name, original_scene_id)
            curated["dataset"] = dataset_name
            curated["dataset_root"] = str(dataset_root)
            curated["target_file"] = target_path.name
            curated["camera_view"] = camera_name
            curated["image"] = str(image_rel)
            curated["image_path"] = str(image_dst)
            curated["source_image_path"] = str(source_image.resolve())
            rows_out.append(curated)

    return rows_out


def summarize(rows):
    return {
        "rows": len(rows),
        "datasets": dict(sorted(Counter(row["dataset"] for row in rows).items())),
        "cameras": dict(sorted(Counter(row["camera_view"] for row in rows).items())),
        "objects": dict(
            sorted(
                Counter(
                    obj["category"]
                    for row in rows
                    for obj in row.get("objects", [])
                ).items()
            )
        ),
        "missing_images": sum(
            1 for row in rows if not Path(row.get("image_path", "")).exists()
        ),
        "empty_rows": sum(1 for row in rows if not row.get("objects")),
        "null_bbox": sum(
            1
            for row in rows
            for obj in row.get("objects", [])
            if obj.get("bbox2d") is None
        ),
        "duplicate_scene_ids": len(rows) - len({row.get("scene_id") for row in rows}),
    }


def write_summary(output_dir, summary):
    path = Path(output_dir) / "summary.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def write_readme(output_dir, summary):
    path = Path(output_dir) / "README.md"
    lines = [
        "# ManiSkill Single-Arm Visible Dataset",
        "",
        "이 폴더는 KYVO fine-tuning용으로 정리한 self-contained 데이터셋입니다.",
        "TwoRobot 계열 task는 제외했고, bbox가 없는 target 객체도 제외했습니다.",
        "RGB 원본 이미지는 `images/` 아래에 복사되어 있어서 기존 실험 폴더를 정리해도 manifest 경로가 깨지지 않습니다.",
        "",
        "## 파일",
        "",
        "- `kyvo_targets.jsonl`: 학습용 manifest",
        "- `images/`: manifest에서 참조하는 RGB 이미지",
        "- `summary.json`: 데이터셋 통계",
        "",
        "## 요약",
        "",
        f"- rows: {summary['rows']}",
        f"- cameras: {summary['cameras']}",
        f"- missing_images: {summary['missing_images']}",
        f"- empty_rows: {summary['empty_rows']}",
        f"- null_bbox: {summary['null_bbox']}",
        f"- duplicate_scene_ids: {summary['duplicate_scene_ids']}",
        "",
        "## Datasets",
        "",
    ]
    for name, count in summary["datasets"].items():
        lines.append(f"- `{name}`: {count}")
    lines.extend(["", "## Objects", ""])
    for name, count in summary["objects"].items():
        lines.append(f"- `{name}`: {count}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(
        description="Create a self-contained KYVO dataset with copied RGB images."
    )
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--manifest_name",
        default="kyvo_targets.jsonl",
    )
    parser.add_argument(
        "--no_copy_images",
        action="store_true",
        help="이미지를 복사하지 않고 manifest만 생성합니다.",
    )
    parser.add_argument(
        "--keep_empty",
        action="store_true",
        help="객체가 없는 row도 유지합니다. 기본값은 제거입니다.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = curate(
        inputs=args.inputs,
        output_dir=output_dir,
        copy_images=not args.no_copy_images,
        skip_empty=not args.keep_empty,
    )
    manifest_path = output_dir / args.manifest_name
    write_jsonl(manifest_path, rows)
    summary = summarize(rows)
    write_summary(output_dir, summary)
    write_readme(output_dir, summary)

    print(f"Saved {len(rows)} rows to: {manifest_path}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
