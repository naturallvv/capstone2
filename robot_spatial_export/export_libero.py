import argparse
import os
import re
from pathlib import Path

import numpy as np

from common import (
    add_pairwise_relations,
    sanitize_name,
    save_depth,
    save_rgb,
    save_segmentation,
    to_jsonable,
    write_jsonl,
)


DEFAULT_EXCLUDE_BODY_RE = (
    r"world|floor|table|arena|robot|panda|gripper|finger|base|camera|mount"
)


def get_sim(env):
    current = env
    for _ in range(5):
        sim = getattr(current, "sim", None)
        if sim is not None:
            return sim
        current = getattr(current, "env", None)
        if current is None:
            break
    return None


def body_name(model, body_id):
    if hasattr(model, "body_id2name"):
        return model.body_id2name(body_id)
    names = getattr(model, "body_names", None)
    if names:
        return names[body_id]
    return f"body_{body_id}"


def camera_matrices(sim, camera_name, height, width):
    try:
        from robosuite.utils.camera_utils import (
            get_camera_extrinsic_matrix,
            get_camera_intrinsic_matrix,
        )

        return {
            "intrinsic": get_camera_intrinsic_matrix(
                sim, camera_name, camera_height=height, camera_width=width
            ),
            "extrinsic": get_camera_extrinsic_matrix(sim, camera_name),
        }
    except Exception:
        return {}


def extract_images(obs, sample_dir, sample_id):
    cameras = {}
    for key, value in obs.items():
        if not key.endswith("_image"):
            continue
        camera_name = key[: -len("_image")]
        camera_dir = sample_dir / "cameras" / sanitize_name(camera_name)
        cameras.setdefault(camera_name, {"name": camera_name})
        cameras[camera_name]["rgb_path"] = save_rgb(
            value, camera_dir / f"{sample_id}_{camera_name}_rgb.png"
        )

    for key, value in obs.items():
        if key.endswith("_depth"):
            camera_name = key[: -len("_depth")]
            camera_dir = sample_dir / "cameras" / sanitize_name(camera_name)
            cameras.setdefault(camera_name, {"name": camera_name})
            cameras[camera_name]["depth_path"] = save_depth(
                value, camera_dir / f"{sample_id}_{camera_name}_depth.npy"
            )
        elif key.endswith("_segmentation"):
            camera_name = key[: -len("_segmentation")]
            camera_dir = sample_dir / "cameras" / sanitize_name(camera_name)
            cameras.setdefault(camera_name, {"name": camera_name})
            cameras[camera_name]["segmentation_path"] = save_segmentation(
                value, camera_dir / f"{sample_id}_{camera_name}_segmentation.png"
            )
    return cameras


def extract_objects_from_sim(sim, exclude_body_re):
    if sim is None:
        return []

    objects = []
    pattern = re.compile(exclude_body_re, flags=re.IGNORECASE)
    nbody = int(getattr(sim.model, "nbody", 0))

    for body_id in range(nbody):
        name = body_name(sim.model, body_id)
        if not name or pattern.search(name):
            continue
        position = np.asarray(sim.data.body_xpos[body_id]).reshape(-1)[:3]
        quaternion = np.asarray(sim.data.body_xquat[body_id]).reshape(-1)[:4]
        objects.append(
            {
                "id": sanitize_name(f"{name}_{body_id}"),
                "category": name,
                "body_id": body_id,
                "center_world": position.tolist(),
                "rotation_quat_wxyz": quaternion.tolist(),
                "size": None,
                "bbox2d_by_camera": {},
            }
        )

    return add_pairwise_relations(objects)


def get_num_tasks(task_suite):
    for attr in ("n_tasks", "num_tasks"):
        value = getattr(task_suite, attr, None)
        if value is None:
            continue
        return int(value() if callable(value) else value)
    tasks = getattr(task_suite, "tasks", None)
    if tasks is not None:
        return len(tasks)
    raise AttributeError("Could not infer number of tasks from LIBERO task suite.")


def export_samples(args):
    try:
        from libero.libero import benchmark
        from libero.libero.envs import OffScreenRenderEnv
        from libero.libero.utils import get_libero_path
    except ImportError as exc:
        raise SystemExit(
            "LIBERO is not installed. Install the original LIBERO repo in a "
            "separate Python 3.8 environment first."
        ) from exc

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.suite]()
    out_dir = Path(args.output_dir)
    rows = []

    task_ids = (
        list(range(get_num_tasks(task_suite)))
        if args.task_id < 0
        else [args.task_id]
    )

    for task_id in task_ids:
        task = task_suite.get_task(task_id)
        bddl_file = os.path.join(
            get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
        )
        env_args = {
            "bddl_file_name": bddl_file,
            "camera_heights": args.camera_height,
            "camera_widths": args.camera_width,
            "camera_depths": True,
            "camera_segmentations": "instance",
        }
        env = OffScreenRenderEnv(**env_args)
        try:
            env.seed(args.seed)
            env.reset()
            init_states = task_suite.get_task_init_states(task_id)
            n_init = min(args.num_init_states, len(init_states))
            for init_state_id in range(n_init):
                env.set_init_state(init_states[init_state_id])
                obs, reward, done, info = env.step([0.0] * 7)
                sample_id = f"{args.suite}_task{task_id:03d}_init{init_state_id:03d}"
                sample_dir = out_dir / "samples" / sample_id
                cameras = extract_images(obs, sample_dir, sample_id)

                sim = get_sim(env)
                for camera_name, camera in cameras.items():
                    camera["params"] = to_jsonable(
                        camera_matrices(sim, camera_name, args.camera_height, args.camera_width)
                    )
                objects = extract_objects_from_sim(sim, args.exclude_body_re)

                rows.append(
                    {
                        "sample_id": sample_id,
                        "source": "libero",
                        "suite": args.suite,
                        "task_id": task_id,
                        "task_name": task.name,
                        "instruction": task.language,
                        "subtask": "",
                        "bddl_file": bddl_file,
                        "init_state_id": init_state_id,
                        "cameras": cameras,
                        "objects": objects,
                        "info": to_jsonable(info),
                    }
                )
        finally:
            env.close()

    output_file = out_dir / "scenes.jsonl"
    write_jsonl(output_file, rows)
    print(f"Saved {len(rows)} LIBERO samples to: {output_file.resolve()}")


def main():
    parser = argparse.ArgumentParser(
        description="Export RGB/Depth/Object poses from original LIBERO/robosuite."
    )
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task_id", type=int, default=0, help="-1 exports every task.")
    parser.add_argument("--num_init_states", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--camera_height", type=int, default=256)
    parser.add_argument("--camera_width", type=int, default=256)
    parser.add_argument("--exclude_body_re", default=DEFAULT_EXCLUDE_BODY_RE)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    export_samples(args)


if __name__ == "__main__":
    main()
