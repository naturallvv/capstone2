import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def load_rows(root):
    scenes = root / "scenes.jsonl"
    return [
        json.loads(line)
        for line in scenes.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def draw_sample(root, row, camera_name, show_text):
    camera = row["cameras"][camera_name]
    image = Image.open(root / camera["rgb_path"]).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    for obj in row.get("objects", []):
        bbox = obj.get("bbox2d_by_camera", {}).get(camera_name)
        if not bbox:
            continue
        x1, y1, x2, y2 = bbox
        draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=3)
        if show_text:
            label = f"{obj['category']} {obj.get('center_world')}"
            draw.rectangle(draw.textbbox((x1, y1), label, font=font), fill=(0, 0, 0))
            draw.text((x1, y1), label, fill=(255, 255, 255), font=font)

    if show_text:
        draw.rectangle([0, 0, image.width, 14], fill=(0, 0, 0))
        draw.text((4, 2), row["sample_id"], fill=(255, 255, 255), font=font)
    return image


def main():
    parser = argparse.ArgumentParser(description="Create a contact sheet for exported ManiSkill scenes.")
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--camera", default="base_camera")
    parser.add_argument("--num_samples", type=int, default=12)
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--show_text", action="store_true")
    args = parser.parse_args()

    root = Path(args.root)
    rows = load_rows(root)[: args.num_samples]
    images = [draw_sample(root, row, args.camera, args.show_text) for row in rows]
    if not images:
        raise ValueError("No rows to visualize.")

    width, height = images[0].size
    cols = args.cols
    rows_count = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * width, rows_count * height), color=(255, 255, 255))

    for idx, image in enumerate(images):
        x = (idx % cols) * width
        y = (idx // cols) * height
        sheet.paste(image, (x, y))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)
    print(f"Saved visualization to: {output.resolve()}")


if __name__ == "__main__":
    main()
