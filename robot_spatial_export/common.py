import json
import re
from pathlib import Path

import numpy as np
from PIL import Image


def to_numpy(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    elif hasattr(value, "cpu") and hasattr(value, "numpy"):
        value = value.cpu().numpy()
    return np.asarray(value)


def to_jsonable(value):
    if value is None:
        return None
    if hasattr(value, "detach") or (hasattr(value, "cpu") and hasattr(value, "numpy")):
        return to_jsonable(to_numpy(value))
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def maybe_unbatch(array):
    array = to_numpy(array)
    if array is None:
        return None
    if array.ndim >= 4 and array.shape[0] == 1:
        return array[0]
    return array


def normalize_rgb(array):
    array = maybe_unbatch(array)
    if array is None:
        return None
    if array.ndim == 4:
        array = array[0]
    if array.shape[-1] > 3:
        array = array[..., :3]
    if np.issubdtype(array.dtype, np.floating):
        max_value = float(np.nanmax(array)) if array.size else 1.0
        if max_value <= 1.0:
            array = array * 255.0
    return np.clip(array, 0, 255).astype(np.uint8)


def save_rgb(array, path):
    rgb = normalize_rgb(array)
    if rgb is None:
        return None
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path)
    return str(path)


def save_depth(array, path):
    depth = maybe_unbatch(array)
    if depth is None:
        return None
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, depth.astype(np.float32))
    return str(path)


def save_segmentation(array, path):
    seg = maybe_unbatch(array)
    if seg is None:
        return None
    if seg.ndim == 3 and seg.shape[-1] == 1:
        seg = seg[..., 0]
    if seg.ndim == 3:
        seg = seg[..., 0]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    seg = seg.astype(np.int64)
    if seg.size and (seg.min() < 0 or seg.max() > np.iinfo(np.uint16).max):
        np.save(path.with_suffix(".npy"), seg)
        return str(path.with_suffix(".npy"))
    Image.fromarray(seg.astype(np.uint16), mode="I;16").save(path)
    return str(path)


def bbox_from_mask(mask):
    mask = to_numpy(mask)
    if mask is None or not np.any(mask):
        return None
    if mask.ndim == 3 and mask.shape[-1] == 1:
        mask = mask[..., 0]
    if mask.ndim > 2:
        mask = np.any(mask, axis=-1)
    ys, xs = np.where(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def sanitize_name(name):
    name = str(name) if name is not None else "unknown"
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")
    return name or "unknown"


def pose_to_dict(pose):
    if pose is None:
        return None
    if hasattr(pose, "p") and hasattr(pose, "q"):
        return {
            "position": to_jsonable(to_numpy(pose.p).reshape(-1)[:3]),
            "quaternion_xyzw_or_wxyz": to_jsonable(to_numpy(pose.q).reshape(-1)[:4]),
        }
    return None


def object_relation_xy(obj_a, obj_b, threshold=0.03):
    pos_a = np.asarray(obj_a.get("center_world") or obj_a.get("center_base") or [])
    pos_b = np.asarray(obj_b.get("center_world") or obj_b.get("center_base") or [])
    if pos_a.shape[0] < 2 or pos_b.shape[0] < 2:
        return None
    dx, dy = pos_a[0] - pos_b[0], pos_a[1] - pos_b[1]
    relations = []
    if abs(dx) > threshold:
        relations.append("right_of" if dx > 0 else "left_of")
    if abs(dy) > threshold:
        relations.append("in_front_of" if dy > 0 else "behind")
    if not relations:
        relations.append("near")
    return {"target": obj_b["id"], "relations": relations}


def add_pairwise_relations(objects):
    for obj in objects:
        rels = []
        for other in objects:
            if other is obj:
                continue
            relation = object_relation_xy(obj, other)
            if relation:
                rels.append(relation)
        obj["relations_xy"] = rels
    return objects


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(to_jsonable(row), ensure_ascii=False) + "\n")
    return str(path)


def build_kyvo_target(
    row,
    camera_name="base_camera",
    target_categories=None,
    require_bbox=False,
):
    target_categories = set(target_categories or [])
    camera = row["cameras"][camera_name]
    included_ids = {
        obj.get("id")
        for obj in row.get("objects", [])
        if not target_categories or obj.get("category") in target_categories
        if not require_bbox or obj.get("bbox2d_by_camera", {}).get(camera_name) is not None
    }
    category_by_id = {
        obj.get("id"): obj.get("category")
        for obj in row.get("objects", [])
    }
    objects = []

    for obj in row.get("objects", []):
        if target_categories and obj.get("category") not in target_categories:
            continue
        bbox = obj.get("bbox2d_by_camera", {}).get(camera_name)
        if require_bbox and bbox is None:
            continue
        relations = []
        for relation in obj.get("relations_xy", []):
            target_id = relation.get("target", "")
            if target_id not in included_ids:
                continue
            relations.append(
                {
                    "target": category_by_id.get(target_id, target_id.rsplit("_", 1)[0]),
                    "type": relation.get("relations", []),
                }
            )
        objects.append(
                {
                    "category": obj.get("category"),
                    "center_world": obj.get("center_world"),
                    "rotation_quat": obj.get("rotation_quat"),
                    "bbox2d": bbox,
                    "relations": relations,
                }
            )

    return {
        "scene_id": row.get("sample_id"),
        "source": row.get("source"),
        "env_id": row.get("env_id"),
        "image": camera.get("rgb_path"),
        "instruction": row.get("instruction"),
        "subtask": row.get("subtask"),
        "camera": {
            "name": camera_name,
            "intrinsic_cv": camera.get("params", {}).get("intrinsic_cv"),
            "extrinsic_cv": camera.get("params", {}).get("extrinsic_cv"),
        },
        "objects": objects,
    }


def write_kyvo_targets(
    path,
    rows,
    camera_name="base_camera",
    target_categories=None,
    require_bbox=False,
):
    targets = [
        build_kyvo_target(
            row,
            camera_name=camera_name,
            target_categories=target_categories,
            require_bbox=require_bbox,
        )
        for row in rows
    ]
    return write_jsonl(path, targets)
