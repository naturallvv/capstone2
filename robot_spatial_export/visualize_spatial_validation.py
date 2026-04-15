import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


COLORS = [
    (255, 64, 64),
    (64, 180, 255),
    (255, 192, 64),
    (64, 220, 120),
    (192, 128, 255),
]


def load_rows(root):
    scenes = root / "scenes.jsonl"
    return [
        json.loads(line)
        for line in scenes.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def matrix(value):
    arr = np.asarray(value, dtype=np.float64)
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


def world_to_camera(extrinsic_cv, point_world):
    ext = matrix(extrinsic_cv)
    point = np.asarray([*point_world, 1.0], dtype=np.float64)
    if ext.shape == (3, 4):
        return ext @ point
    if ext.shape == (4, 4):
        return (ext @ point)[:3]
    raise ValueError(f"Unsupported extrinsic shape: {ext.shape}")


def project_point(intrinsic_cv, point_camera):
    k = matrix(intrinsic_cv)
    x, y, z = point_camera
    if z <= 1e-8:
        return None
    u = k[0, 0] * x / z + k[0, 2]
    v = k[1, 1] * y / z + k[1, 2]
    return float(u), float(v)


def draw_cross(draw, xy, color, radius=5, width=2):
    x, y = xy
    draw.line([(x - radius, y), (x + radius, y)], fill=color, width=width)
    draw.line([(x, y - radius), (x, y + radius)], fill=color, width=width)
    draw.ellipse(
        [x - radius, y - radius, x + radius, y + radius],
        outline=color,
        width=width,
    )


def read_depth(root, camera):
    depth_path = camera.get("depth_path")
    if not depth_path:
        return None
    path = root / depth_path
    if not path.exists():
        return None
    return np.load(path)


def depth_at(depth, uv):
    if depth is None or uv is None:
        return None
    u, v = int(round(uv[0])), int(round(uv[1]))
    if v < 0 or u < 0 or v >= depth.shape[0] or u >= depth.shape[1]:
        return None
    y1, y2 = max(0, v - 1), min(depth.shape[0], v + 2)
    x1, x2 = max(0, u - 1), min(depth.shape[1], u + 2)
    patch = depth[y1:y2, x1:x2]
    patch = patch[np.isfinite(patch)]
    if patch.size == 0:
        return None
    raw = float(np.median(patch))
    depth_m = raw / 1000.0 if raw > 10.0 else raw
    return raw, depth_m


def make_topdown_entries(objects, params, topdown_frame):
    entries = []
    for obj in objects:
        point_world = np.asarray(obj.get("center_world"), dtype=np.float64)
        if point_world.shape[0] < 3:
            continue
        if topdown_frame == "camera_xz":
            point_camera = world_to_camera(params["extrinsic_cv"], point_world)
            xy = [point_camera[0], point_camera[2]]
        elif topdown_frame == "camera_xy":
            point_camera = world_to_camera(params["extrinsic_cv"], point_world)
            xy = [point_camera[0], point_camera[1]]
        elif topdown_frame == "image_uv":
            point_camera = world_to_camera(params["extrinsic_cv"], point_world)
            uv = project_point(params["intrinsic_cv"], point_camera)
            if uv is None:
                continue
            xy = [uv[0], uv[1]]
        else:
            xy = [point_world[0], point_world[1]]
        entries.append(
            {
                "xy": xy,
                "category": obj.get("category", "object"),
            }
        )
    return entries


def draw_topdown(entries, size=256, axis_limits=None, topdown_frame="world_xy"):
    image = Image.new("RGB", (size, size), (250, 250, 250))
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    points = [
        np.asarray(entry["xy"], dtype=np.float64)
        for entry in entries
    ]
    points = [point for point in points if point.shape[0] >= 2]
    if not points:
        draw.text((8, 8), "No 3D points", fill=(0, 0, 0), font=font)
        return image

    if axis_limits is None:
        xy = np.asarray([[point[0], point[1]] for point in points])
        mins = xy.min(axis=0)
        maxs = xy.max(axis=0)
        center = (mins + maxs) / 2.0
        span = max(float((maxs - mins).max()), 0.20)
        mins = center - span * 0.65
        maxs = center + span * 0.65
    else:
        mins = np.asarray([axis_limits[0], axis_limits[2]], dtype=np.float64)
        maxs = np.asarray([axis_limits[1], axis_limits[3]], dtype=np.float64)

    margin = 28
    plot = (margin, margin, size - margin, size - margin)
    for i in range(5):
        t = i / 4
        x = plot[0] + t * (plot[2] - plot[0])
        y = plot[1] + t * (plot[3] - plot[1])
        draw.line([(x, plot[1]), (x, plot[3])], fill=(225, 225, 225))
        draw.line([(plot[0], y), (plot[2], y)], fill=(225, 225, 225))
    draw.rectangle(plot, outline=(160, 160, 160), width=1)

    def to_px(point):
        px = plot[0] + (point[0] - mins[0]) / (maxs[0] - mins[0]) * (plot[2] - plot[0])
        if topdown_frame in {"camera_xy", "image_uv"}:
            py = plot[1] + (point[1] - mins[1]) / (maxs[1] - mins[1]) * (plot[3] - plot[1])
        else:
            py = plot[3] - (point[1] - mins[1]) / (maxs[1] - mins[1]) * (plot[3] - plot[1])
        return float(px), float(py)

    if topdown_frame == "camera_xz":
        title = "Camera XZ top-down"
        y_axis = "+z depth"
    elif topdown_frame == "camera_xy":
        title = "Camera XY image-plane"
        y_axis = "+y image"
    elif topdown_frame == "image_uv":
        title = "Projected UV image-plane"
        y_axis = "+v image"
    else:
        title = "World XY top-down"
        y_axis = "+y"
    draw.text((8, 6), title, fill=(0, 0, 0), font=font)
    draw.text((size - 22, size - 20), "+x", fill=(80, 80, 80), font=font)
    draw.text((8, 24), y_axis, fill=(80, 80, 80), font=font)

    for idx, entry in enumerate(entries):
        point = np.asarray(entry["xy"], dtype=np.float64)
        if point.shape[0] < 2:
            continue
        color = COLORS[idx % len(COLORS)]
        px, py = to_px(point)
        draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=color, outline=(0, 0, 0))
        draw.text((px + 7, py - 8), entry["category"], fill=(0, 0, 0), font=font)

    return image


def filtered_objects(row, camera_name, target_categories):
    target_categories = set(target_categories or [])
    objects = []
    for obj in row.get("objects", []):
        if target_categories and obj.get("category") not in target_categories:
            continue
        if obj.get("center_world") is None:
            continue
        objects.append(obj)
    return objects


def draw_sample(root, row, camera_name, target_categories, axis_limits, topdown_frame):
    camera = row["cameras"][camera_name]
    rgb = Image.open(root / camera["rgb_path"]).convert("RGB")
    draw = ImageDraw.Draw(rgb)
    font = ImageFont.load_default()
    depth = read_depth(root, camera)

    objects = filtered_objects(row, camera_name, target_categories)
    params = camera.get("params", {})
    lines = [row.get("sample_id", "sample"), "3D spatial validation"]

    for idx, obj in enumerate(objects):
        color = COLORS[idx % len(COLORS)]
        bbox = obj.get("bbox2d_by_camera", {}).get(camera_name)
        point_camera = world_to_camera(params["extrinsic_cv"], obj["center_world"])
        uv = project_point(params["intrinsic_cv"], point_camera)
        depth_value = depth_at(depth, uv)

        if bbox:
            x1, y1, x2, y2 = bbox
            bbox_center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=3)
            draw_cross(draw, bbox_center, (0, 255, 0), radius=3, width=1)
            if uv is not None:
                draw.line([bbox_center, uv], fill=(255, 255, 0), width=1)
        else:
            bbox_center = None

        if uv is not None:
            draw_cross(draw, uv, color, radius=6, width=2)

        pixel_err = None
        if bbox_center is not None and uv is not None:
            pixel_err = float(np.linalg.norm(np.asarray(uv) - np.asarray(bbox_center)))

        lines.append(f"- {obj.get('category', 'object')}")
        lines.append(
            "  world xyz: "
            + ", ".join(f"{float(v):+.3f}" for v in obj["center_world"][:3])
        )
        lines.append(
            "  camera xyz: "
            + ", ".join(f"{float(v):+.3f}" for v in point_camera[:3])
        )
        if uv is not None:
            lines.append(f"  projected uv: {uv[0]:.1f}, {uv[1]:.1f}")
        if pixel_err is not None:
            lines.append(f"  bbox-center error: {pixel_err:.2f}px")
        if depth_value is not None:
            raw, depth_m = depth_value
            dz = depth_m - float(point_camera[2])
            lines.append(f"  depth raw/m: {raw:.1f} / {depth_m:.3f}, dz {dz:+.3f}")

    topdown = draw_topdown(
        make_topdown_entries(objects, params, topdown_frame),
        size=rgb.height,
        axis_limits=axis_limits,
        topdown_frame=topdown_frame,
    )
    info_w = 360
    panel = Image.new("RGB", (rgb.width + topdown.width + info_w, rgb.height), (255, 255, 255))
    panel.paste(rgb, (0, 0))
    panel.paste(topdown, (rgb.width, 0))

    info = ImageDraw.Draw(panel)
    text_x = rgb.width + topdown.width + 10
    y = 10
    for line in lines:
        info.text((text_x, y), line, fill=(0, 0, 0), font=font)
        y += 14

    return panel


def make_sheet(images, cols):
    width, height = images[0].size
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * width, rows * height), (255, 255, 255))
    for idx, image in enumerate(images):
        sheet.paste(image, ((idx % cols) * width, (idx // cols) * height))
    return sheet


def compute_axis_limits(rows, camera_name, target_categories, topdown_frame):
    points = []
    for row in rows:
        params = row["cameras"][camera_name].get("params", {})
        for obj in filtered_objects(row, camera_name, target_categories):
            entries = make_topdown_entries([obj], params, topdown_frame)
            if not entries:
                continue
            point = np.asarray(entries[0]["xy"], dtype=np.float64)
            if point.shape[0] >= 2:
                points.append([point[0], point[1]])
    if not points:
        return None

    xy = np.asarray(points)
    mins = xy.min(axis=0)
    maxs = xy.max(axis=0)
    center = (mins + maxs) / 2.0
    span = max(float((maxs - mins).max()), 0.20)
    mins = center - span * 0.65
    maxs = center + span * 0.65
    return float(mins[0]), float(maxs[0]), float(mins[1]), float(maxs[1])


def compute_metrics(root, rows, camera_name, target_categories):
    pixel_errors = []
    depth_dzs = []

    for row in rows:
        camera = row["cameras"][camera_name]
        params = camera.get("params", {})
        depth = read_depth(root, camera)
        for obj in filtered_objects(row, camera_name, target_categories):
            bbox = obj.get("bbox2d_by_camera", {}).get(camera_name)
            if not bbox:
                continue
            point_camera = world_to_camera(params["extrinsic_cv"], obj["center_world"])
            uv = project_point(params["intrinsic_cv"], point_camera)
            if uv is None:
                continue

            bbox_center = ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)
            pixel_errors.append(float(np.linalg.norm(np.asarray(uv) - np.asarray(bbox_center))))

            depth_value = depth_at(depth, uv)
            if depth_value is not None:
                depth_dzs.append(depth_value[1] - float(point_camera[2]))

    return pixel_errors, depth_dzs


def print_metrics(pixel_errors, depth_dzs):
    if not pixel_errors:
        print("No spatial metrics were computed.")
        return
    pixel_errors = np.asarray(pixel_errors, dtype=np.float64)
    print(
        "Projection error px: "
        f"n={pixel_errors.size}, "
        f"mean={pixel_errors.mean():.3f}, "
        f"median={np.median(pixel_errors):.3f}, "
        f"max={pixel_errors.max():.3f}"
    )
    if depth_dzs:
        depth_dzs = np.asarray(depth_dzs, dtype=np.float64)
        print(
            "Depth dz meters: "
            f"mean={depth_dzs.mean():+.4f}, "
            f"median={np.median(depth_dzs):+.4f}, "
            f"abs_max={np.max(np.abs(depth_dzs)):.4f}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Visualize whether exported 3D centers are spatially consistent."
    )
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--camera", default="base_camera")
    parser.add_argument("--num_samples", type=int, default=8)
    parser.add_argument("--cols", type=int, default=1)
    parser.add_argument(
        "--topdown_frame",
        choices=("world_xy", "camera_xz", "camera_xy", "image_uv"),
        default="world_xy",
        help="world_xy는 시뮬레이터 월드 XY, camera_xz는 카메라 좌우/깊이, camera_xy는 카메라 좌표 x/y, image_uv는 실제 이미지 픽셀 투영입니다.",
    )
    parser.add_argument(
        "--axis_limits",
        nargs=4,
        type=float,
        metavar=("X_MIN", "X_MAX", "Y_OR_Z_MIN", "Y_OR_Z_MAX"),
        help="Top-down 축 범위를 수동으로 고정합니다. world_xy는 x/y, camera_xz는 x/z, camera_xy는 x/y, image_uv는 u/v 순서입니다.",
    )
    parser.add_argument(
        "--target_categories",
        default="",
        help="Comma-separated categories. Empty means all objects.",
    )
    args = parser.parse_args()

    root = Path(args.root)
    target_categories = [
        category.strip()
        for category in args.target_categories.split(",")
        if category.strip()
    ]
    rows = load_rows(root)[: args.num_samples]
    if args.axis_limits:
        axis_limits = args.axis_limits
    elif args.topdown_frame == "image_uv" and rows:
        first_camera = rows[0]["cameras"][args.camera]
        width, height = Image.open(root / first_camera["rgb_path"]).size
        axis_limits = [0.0, float(width), 0.0, float(height)]
    else:
        axis_limits = compute_axis_limits(
            rows,
            args.camera,
            target_categories,
            args.topdown_frame,
        )
    images = [
        draw_sample(
            root,
            row,
            args.camera,
            target_categories,
            axis_limits,
            args.topdown_frame,
        )
        for row in rows
    ]
    if not images:
        raise ValueError("No rows to visualize.")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    make_sheet(images, args.cols).save(output)
    print(f"Saved spatial validation to: {output.resolve()}")
    print_metrics(*compute_metrics(root, rows, args.camera, target_categories))


if __name__ == "__main__":
    main()
