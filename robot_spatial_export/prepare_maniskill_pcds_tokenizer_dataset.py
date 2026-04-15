import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from export_maniskill_pointcloud_pcds import export_dataset, safe_name


def read_jsonl(path):
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_child_args(args, env_id, env_index):
    return SimpleNamespace(
        env_id=env_id,
        num_samples=args.num_samples,
        seed=args.seed + env_index * args.seed_stride,
        camera_width=args.camera_width,
        camera_height=args.camera_height,
        render_backend=args.render_backend,
        control_mode=args.control_mode,
        num_points=args.num_points,
        min_valid_points=args.min_valid_points,
        preview_count=args.preview_count,
        target_categories=args.target_categories,
        exclude_actor_re=args.exclude_actor_re,
        output_dir=str(Path(args.output_dir).resolve() / safe_name(env_id)),
    )


def prepare(args):
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    combined_rows = []
    env_summaries = {}
    errors = {}
    categories = Counter()

    for env_index, env_id in enumerate(args.env_ids):
        child_args = build_child_args(args, env_id, env_index)
        child_dir = Path(child_args.output_dir)
        try:
            summary = export_dataset(child_args)
            env_summaries[env_id] = summary
        except Exception as exc:  # noqa: BLE001
            errors[env_id] = repr(exc)
            if not args.continue_on_error:
                raise
            continue

        child_manifest = child_dir / "pcds_manifest.jsonl"
        for row in read_jsonl(child_manifest):
            row = dict(row)
            row["dataset_root"] = child_dir.name
            row["pcds_path"] = str(Path(child_dir.name) / row["pcds_path"])
            row["rgb_path"] = str(Path(child_dir.name) / row["rgb_path"])
            combined_rows.append(row)
            categories[row.get("category", "unknown")] += 1

    combined_manifest = output_dir / "combined_pcds_manifest.jsonl"
    write_jsonl(combined_manifest, combined_rows)

    summary = {
        "output_dir": str(output_dir),
        "combined_manifest": str(combined_manifest),
        "env_ids": args.env_ids,
        "num_samples_per_env": args.num_samples,
        "camera_width": args.camera_width,
        "camera_height": args.camera_height,
        "num_points": args.num_points,
        "output_samples": len(combined_rows),
        "categories": dict(sorted(categories.items())),
        "env_summaries": env_summaries,
        "errors": errors,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "README.md").write_text(
        "\n".join(
            [
                "# ManiSkill PCDS 토크나이저 학습 데이터셋",
                "",
                "이 폴더는 ManiSkill `obs_mode=\"pointcloud\"`에서 직접 받은 point cloud를 PCDS 토크나이저 학습용으로 정리한 데이터셋입니다.",
                "",
                "중요 파일:",
                "",
                "- `combined_pcds_manifest.jsonl`: 여러 ManiSkill task의 PCDS manifest를 하나로 합친 학습용 manifest",
                "- `<env_id>/pcds/*.npz`: 정규화된 `1024 x (x, y, z, r, g, b)` PCDS",
                "- `<env_id>/rgb/*.png`: 원본 확인용 RGB 렌더 이미지",
                "- `<env_id>/previews/*.png`: 일부 샘플의 RGB/PCDS 미리보기",
                "- `summary.json`: 생성된 샘플 수, category 분포, env별 요약",
                "",
                "주의:",
                "",
                "- 이 PCDS는 완전한 3D mesh가 아니라 카메라/센서에서 관측된 visible-surface point cloud입니다.",
                "- 토크나이저 학습에는 `combined_pcds_manifest.jsonl`을 입력으로 사용하면 됩니다.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare a combined ManiSkill PCDS tokenizer dataset.")
    parser.add_argument(
        "--env_ids",
        nargs="+",
        default=["PickCube-v1", "StackCube-v1", "StackPyramid-v1"],
    )
    parser.add_argument("--num_samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--seed_stride", type=int, default=10000)
    parser.add_argument("--camera_width", type=int, default=512)
    parser.add_argument("--camera_height", type=int, default=512)
    parser.add_argument("--render_backend", default="cpu")
    parser.add_argument("--control_mode", default="pd_joint_delta_pos")
    parser.add_argument("--num_points", type=int, default=1024)
    parser.add_argument("--min_valid_points", type=int, default=64)
    parser.add_argument("--preview_count", type=int, default=8)
    parser.add_argument("--target_categories", default="")
    parser.add_argument(
        "--exclude_actor_re",
        default="panda|robot|link|finger|hand|tcp|table|workspace|ground|goal|base|jaw|arm|wrist",
    )
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--continue_on_error", action="store_true", default=True)
    parser.add_argument("--fail_fast", dest="continue_on_error", action="store_false")
    return parser.parse_args()


def main():
    args = parse_args()
    summary = prepare(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
