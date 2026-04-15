"""Single-sample end-to-end overfit using lookup tokenizers.

This is a presentation sanity check: it proves the full sequence wiring can
produce visible subgoal image and PCDS when the discrete tokenizers can decode
the target faithfully. It is not a production tokenizer or a generalization
experiment.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


BOS = 128000
EOS = 128001
BOIMG = 129466
EOIMG = 129467
OUTSEP = 129470


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def add_paths(root: Path) -> None:
    sys.path.insert(0, str(root / "robot_spatial_export"))
    sys.path.insert(0, str(root / "kyvo"))
    sys.path.insert(0, str(root / "kyvo" / "torchtune"))


def image_to_patches(path: Path, image_size: int, grid: int) -> np.ndarray:
    image = Image.open(path).convert("RGB").resize((image_size, image_size), Image.BICUBIC)
    arr = np.asarray(image, dtype=np.uint8)
    patch = image_size // grid
    patches = []
    for y in range(grid):
        for x in range(grid):
            patches.append(arr[y * patch : (y + 1) * patch, x * patch : (x + 1) * patch].copy())
    return np.stack(patches)


class PatchLookupTokenizer:
    def __init__(self, image_size: int = 256, grid: int = 16):
        self.image_size = image_size
        self.grid = grid
        self.patch_size = image_size // grid
        self.patch_to_id: Dict[bytes, int] = {}
        self.id_to_patch: List[np.ndarray] = []

    def encode(self, path: Path) -> List[int]:
        indices = []
        for patch in image_to_patches(path, self.image_size, self.grid):
            key = patch.tobytes()
            if key not in self.patch_to_id:
                self.patch_to_id[key] = len(self.id_to_patch)
                self.id_to_patch.append(patch)
            indices.append(self.patch_to_id[key])
        return indices

    def decode(self, indices: List[int]) -> Image.Image:
        canvas = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
        for idx, token in enumerate(indices[: self.grid * self.grid]):
            patch = self.id_to_patch[int(token) % len(self.id_to_patch)]
            y = idx // self.grid
            x = idx % self.grid
            canvas[
                y * self.patch_size : (y + 1) * self.patch_size,
                x * self.patch_size : (x + 1) * self.patch_size,
            ] = patch
        return Image.fromarray(canvas)


class PointLookupTokenizer:
    def __init__(self):
        self.point_to_id: Dict[bytes, int] = {}
        self.id_to_point: List[np.ndarray] = []

    def encode(self, points: np.ndarray) -> List[int]:
        indices = []
        for point in points.astype(np.float32):
            key = point.tobytes()
            if key not in self.point_to_id:
                self.point_to_id[key] = len(self.id_to_point)
                self.id_to_point.append(point.copy())
            indices.append(self.point_to_id[key])
        return indices

    def decode(self, indices: List[int]) -> np.ndarray:
        return np.stack([self.id_to_point[int(idx) % len(self.id_to_point)] for idx in indices]).astype(np.float32)


def load_points(path: Path) -> np.ndarray:
    points = np.load(path).astype(np.float32)
    return points[:, :3]


def subsample_points(points: np.ndarray, count: int) -> np.ndarray:
    if len(points) == count:
        return points
    if len(points) > count:
        idx = np.linspace(0, len(points) - 1, count).round().astype(np.int64)
        return points[idx]
    repeat = int(np.ceil(count / max(len(points), 1)))
    return np.tile(points, (repeat, 1))[:count]


def force_len(values: List[int], length: int, fill: int = 0) -> List[int]:
    return values[:length] if len(values) >= length else values + [fill] * (length - len(values))


def build_compact(tokens: List[int]) -> Tuple[Dict[int, int], List[int]]:
    real = sorted(set(tokens))
    return {token: i for i, token in enumerate(real)}, real


def parse_target(tokens: List[int], image_offset: int, pcd_offset: int):
    bo = tokens.index(BOIMG)
    eo = tokens.index(EOIMG, bo + 1)
    eos = tokens.index(EOS, eo + 1)
    text_tokens = tokens[:bo]
    image_tokens = [token - image_offset for token in tokens[bo + 1 : eo]]
    pcd_tokens = [token - pcd_offset for token in tokens[eo + 1 : eos]]
    return text_tokens, image_tokens, pcd_tokens


def plot_camera_frame(ax, points: np.ndarray, title: str, color="depth") -> None:
    x = points[:, 0]
    depth = points[:, 2]
    y_vertical = points[:, 1]
    colors = depth if color == "depth" else color
    ax.scatter(x, depth, y_vertical, s=4, c=colors, cmap="viridis" if color == "depth" else None, depthshade=False)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("x", fontsize=8)
    ax.set_ylabel("z/depth", fontsize=8)
    ax.set_zlabel("y/vertical", fontsize=8)
    ax.tick_params(labelsize=7, pad=1)
    ax.view_init(elev=20, azim=-60)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--final_dir", default="data/final_pipeline")
    parser.add_argument("--base_pretokenized_dir", default="robot_spatial_data/final_pipeline_end_to_end_vq_kyvo_autoreg_smoke/kyvo_pretokenized_vq")
    parser.add_argument("--output_dir", default="robot_spatial_data/final_pipeline_lookup_tokenizer_overfit")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--image_offset", type=int, default=129471)
    parser.add_argument("--pcd_offset", type=int, default=128256)
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--grid", type=int, default=16)
    parser.add_argument("--pcds_points", type=int, default=1024)
    parser.add_argument("--d_model", type=int, default=160)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument(
        "--strict_parse",
        action="store_true",
        help="Fail without fixed-layout fallback when generated delimiter tokens are missing.",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    root = repo_root()
    add_paths(root)
    from overfit_final_pipeline_compact_kyvo import CompactARModel
    from torchtune.models.llama3 import Llama3Tokenizer

    final_dir = root / args.final_dir
    pre_dir = root / args.base_pretokenized_dir
    out_dir = root / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = [json.loads(line) for line in (pre_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    row = manifest[0]
    sid = row["sample_id"]
    text_source = json.loads((pre_dir / "text_source.json").read_text(encoding="utf-8"))[sid]["token_ids"]
    text_target = json.loads((pre_dir / "text_target.json").read_text(encoding="utf-8"))[sid]["token_ids"]

    image_tok = PatchLookupTokenizer(image_size=args.image_size, grid=args.grid)
    source_img_indices = image_tok.encode(root / row["current_image"])
    target_img_indices = image_tok.encode(root / row["subgoal_image"])

    point_tok = PointLookupTokenizer()
    target_points = subsample_points(load_points(root / row["subgoal_pcds"]), args.pcds_points)
    target_pcd_indices = point_tok.encode(target_points)

    prefix = (
        [BOS, BOIMG]
        + [args.image_offset + idx for idx in source_img_indices]
        + [EOIMG]
        + [int(x) for x in text_source]
        + [OUTSEP]
    )
    target = (
        [int(x) for x in text_target]
        + [BOIMG]
        + [args.image_offset + idx for idx in target_img_indices]
        + [EOIMG]
        + [args.pcd_offset + idx for idx in target_pcd_indices]
        + [EOS]
    )
    full = prefix + target
    real_to_compact, compact_to_real = build_compact(full)
    compact = torch.tensor([[real_to_compact[token] for token in full[:-1]]], dtype=torch.long)
    labels = torch.tensor([[real_to_compact[token] for token in full[1:]]], dtype=torch.long)

    model = CompactARModel(
        vocab_size=len(compact_to_real),
        max_seq_len=compact.shape[1] + len(target) + 8,
        d_model=args.d_model,
        nhead=args.heads,
        num_layers=args.layers,
        dim_feedforward=args.d_model * 2,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    log = []
    for step in range(1, args.steps + 1):
        logits = model(compact)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            pred = logits.argmax(dim=-1)
            acc = float((pred == labels).float().mean().item())
        if step == 1 or step % 25 == 0 or acc > 0.999:
            item = {"step": step, "loss": float(loss.item()), "token_acc": acc}
            print(json.dumps(item, ensure_ascii=False))
            log.append(item)
        if acc > 0.999:
            break

    generated = [real_to_compact[token] for token in prefix]
    with torch.no_grad():
        for _ in range(len(target)):
            context = torch.tensor([generated], dtype=torch.long)
            nxt = int(model(context)[0, -1].argmax().item())
            generated.append(nxt)
    generated_real = [compact_to_real[idx] for idx in generated[len(prefix) :]]
    matches = sum(int(a == b) for a, b in zip(generated_real, target))

    parse_mode = "marker_parse"
    try:
        text_tokens, image_indices, pcd_indices = parse_target(generated_real, args.image_offset, args.pcd_offset)
    except ValueError as exc:
        if args.strict_parse:
            summary = {
                "verdict": "strict parse failed",
                "reason": str(exc),
                "note": "The autoregressive output did not contain the required structural delimiter tokens, so no image/PCDS decoding was attempted.",
                "sample_id": sid,
                "ar_exact_match": {"matched": matches, "total": len(target), "ratio": matches / max(len(target), 1)},
                "train_last": log[-1],
                "required_structure": "[sub instruction tokens] <BOIMG> [image tokens] <EOIMG> [PCDS tokens] <EOS>",
                "generated_target_head": generated_real[:80],
            }
            (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            (out_dir / "train_log.jsonl").write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in log) + "\n",
                encoding="utf-8",
            )
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return
        # Very early smoke runs may not emit structural delimiter tokens yet.
        # Keep producing artifacts by slicing the known target layout.
        parse_mode = f"fixed_layout_fallback: {exc}"
        text_len = len(text_target)
        image_len = args.grid * args.grid
        text_tokens = generated_real[:text_len]
        image_start = text_len + 1
        image_end = image_start + image_len
        pcd_start = image_end + 1
        pcd_end = pcd_start + args.pcds_points
        image_indices = [token - args.image_offset for token in generated_real[image_start:image_end]]
        pcd_indices = [token - args.pcd_offset for token in generated_real[pcd_start:pcd_end]]
    image_indices = force_len(image_indices, args.grid * args.grid)
    pcd_indices = force_len(pcd_indices, args.pcds_points)
    generated_image = image_tok.decode(image_indices)
    generated_pcd = point_tok.decode(pcd_indices)
    tokenizer = Llama3Tokenizer(str(root / "llama-3-models" / "Llama3.2-1B-Instruct" / "original" / "tokenizer.model"), max_seq_len=None)
    try:
        generated_text = tokenizer.decode(text_tokens, truncate_at_eos=False, skip_special_tokens=True)
    except Exception as exc:
        generated_text = f"<decode failed: {exc}>"

    image_path = out_dir / "lookup_overfit_generated_subgoal_image.png"
    pcd_path = out_dir / "lookup_overfit_generated_subgoal_pcds.npy"
    preview_path = out_dir / "lookup_overfit_end_to_end_preview.png"
    generated_image.save(image_path)
    np.save(pcd_path, generated_pcd)

    input_image = Image.open(root / row["current_image"]).convert("RGB")
    target_image = Image.open(root / row["subgoal_image"]).convert("RGB")
    fig = plt.figure(figsize=(16, 8), dpi=180, constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.15])
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])
    ax3 = fig.add_subplot(gs[1, 0], projection="3d")
    ax4 = fig.add_subplot(gs[1, 1], projection="3d")
    ax5 = fig.add_subplot(gs[1, 2])
    for ax, image, title in [
        (ax0, input_image, "input current image"),
        (ax1, target_image, "target subgoal image"),
        (ax2, generated_image, "lookup-overfit generated image"),
    ]:
        ax.imshow(image)
        ax.set_title(title, fontsize=12)
        ax.axis("off")
    plot_camera_frame(ax3, target_points, "target PCDS")
    plot_camera_frame(ax4, generated_pcd, "lookup-overfit generated PCDS", color="tab:orange")
    info = [
        "target sub instruction:",
        textwrap.fill(row["target_sub_instruction"], 48),
        "",
        "lookup-overfit generated sub instruction:",
        textwrap.fill(generated_text or "<empty>", 48),
        "",
        f"AR target-token exact match: {matches}/{len(target)}",
        f"train acc(last): {log[-1]['token_acc']:.4f}",
        f"parse mode: {parse_mode}",
        "",
        f"image patch codebook size: {len(image_tok.id_to_patch)}",
        f"PCDS point codebook size: {len(point_tok.id_to_point)}",
        "",
        "note:",
        "Lookup tokenizers are deliberately overfit for a wiring sanity check.",
    ]
    ax5.text(0.0, 0.98, "\n".join(info), va="top", fontsize=8.5)
    ax5.axis("off")
    fig.savefig(preview_path)
    plt.close(fig)

    summary = {
        "verdict": "lookup-tokenizer end-to-end overfit completed",
        "limitation": "This uses single-sample lookup tokenizers, not production VQGAN/VQ-VAE tokenizers. Use only as an architecture wiring sanity check.",
        "sample_id": sid,
        "ar_exact_match": {"matched": matches, "total": len(target), "ratio": matches / max(len(target), 1)},
        "train_last": log[-1],
        "image_patch_codebook_size": len(image_tok.id_to_patch),
        "pcds_point_codebook_size": len(point_tok.id_to_point),
        "target_sub_instruction": row["target_sub_instruction"],
        "generated_sub_instruction": generated_text,
        "parse_mode": parse_mode,
        "outputs": {
            "preview": str(preview_path),
            "generated_image": str(image_path),
            "generated_pcds": str(pcd_path),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "train_log.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in log) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
