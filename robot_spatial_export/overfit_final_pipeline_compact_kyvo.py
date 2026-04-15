"""Overfit the final_pipeline demo sequence with a compact autoregressive model.

This is intentionally not a generalization experiment. It compresses the real
KYVO token ids that appear in the tiny final_pipeline dataset into a compact
temporary vocabulary, overfits those sequences, maps predictions back to real
token ids, and decodes with the existing image/PCDS tokenizers.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


BOS = 128000
EOS = 128001
BOIMG = 129466
EOIMG = 129467
OUTSEP = 129470


@dataclass
class SampleSeq:
    sample_id: str
    prefix: List[int]
    target: List[int]
    full: List[int]


class CompactARModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
    ):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True,
            norm_first=True,
            dropout=0.0,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.output = nn.Linear(d_model, vocab_size)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch, seq_len = tokens.shape
        pos = torch.arange(seq_len, device=tokens.device).unsqueeze(0).expand(batch, -1)
        x = self.token_embedding(tokens) + self.position_embedding(pos)
        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=tokens.device, dtype=torch.bool),
            diagonal=1,
        )
        x = self.transformer(x, mask=mask)
        return self.output(x)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def add_repo_paths(root: Path) -> None:
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "robot_spatial_export"))
    sys.path.insert(0, str(root / "kyvo"))
    sys.path.insert(0, str(root / "kyvo" / "torchtune"))


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def maybe_token_list(entry) -> List[int]:
    if isinstance(entry, dict):
        return [int(x) for x in entry["token_ids"]]
    return [int(x) for x in entry]


def build_sequences(pretokenized_dir: Path, image_offset: int) -> List[SampleSeq]:
    manifest = [json.loads(line) for line in (pretokenized_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    image_source = load_json(pretokenized_dir / "image_source.json")
    image_target = load_json(pretokenized_dir / "image_target.json")
    text_source = load_json(pretokenized_dir / "text_source.json")
    text_target = load_json(pretokenized_dir / "text_target.json")
    three_d_target = load_json(pretokenized_dir / "three_d_target.json")

    samples: List[SampleSeq] = []
    for row in manifest:
        sid = row["sample_id"]
        prefix = (
            [BOS, BOIMG]
            + [image_offset + int(x) for x in maybe_token_list(image_source[sid])]
            + [EOIMG]
            + maybe_token_list(text_source[sid])
            + [OUTSEP]
        )
        target = (
            maybe_token_list(text_target[sid])
            + [BOIMG]
            + [image_offset + int(x) for x in maybe_token_list(image_target[sid])]
            + [EOIMG]
            + maybe_token_list(three_d_target[sid])
            + [EOS]
        )
        samples.append(SampleSeq(sample_id=sid, prefix=prefix, target=target, full=prefix + target))
    return samples


def make_compact_vocab(samples: List[SampleSeq]) -> tuple[Dict[int, int], List[int]]:
    real_tokens = sorted({token for sample in samples for token in sample.full})
    real_to_compact = {token: idx for idx, token in enumerate(real_tokens)}
    compact_to_real = real_tokens
    return real_to_compact, compact_to_real


def pad_compact_batch(samples: List[SampleSeq], real_to_compact: Dict[int, int], pad_id: int, device: torch.device):
    compact = [[real_to_compact[token] for token in sample.full] for sample in samples]
    max_len = max(len(seq) for seq in compact)
    tokens = torch.full((len(compact), max_len - 1), pad_id, dtype=torch.long)
    labels = torch.full((len(compact), max_len - 1), -100, dtype=torch.long)
    for row, seq in enumerate(compact):
        tokens[row, : len(seq) - 1] = torch.tensor(seq[:-1], dtype=torch.long)
        labels[row, : len(seq) - 1] = torch.tensor(seq[1:], dtype=torch.long)
    return tokens.to(device), labels.to(device)


def parse_generated_target(tokens: List[int], image_offset: int, image_vocab: int, pcd_offset: int, pcd_vocab: int):
    boidx = tokens.index(BOIMG) if BOIMG in tokens else len(tokens)
    eoidx = tokens.index(EOIMG, boidx + 1) if EOIMG in tokens[boidx + 1 :] else len(tokens)
    eosidx = tokens.index(EOS, eoidx + 1) if EOS in tokens[eoidx + 1 :] else len(tokens)
    text_tokens = tokens[:boidx]
    image_tokens = tokens[boidx + 1 : eoidx]
    pcd_tokens = tokens[eoidx + 1 : eosidx]
    image_indices = [min(max(token - image_offset, 0), image_vocab - 1) for token in image_tokens]
    pcd_indices = [min(max(token - pcd_offset, 0), pcd_vocab - 1) for token in pcd_tokens]
    return text_tokens, image_indices, pcd_indices


def force_len(values: List[int], length: int, fill: int = 0) -> List[int]:
    if len(values) >= length:
        return values[:length]
    return values + [fill] * (length - len(values))


def plot_camera_frame(ax, points: np.ndarray, title: str, color="depth") -> None:
    points = np.asarray(points, dtype=np.float32)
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
    parser.add_argument("--smoke_dir", default="robot_spatial_data/final_pipeline_end_to_end_vq_kyvo_autoreg_smoke")
    parser.add_argument("--output_dir", default="robot_spatial_data/final_pipeline_compact_overfit")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--image_offset", type=int, default=129471)
    parser.add_argument("--image_vocab", type=int, default=64)
    parser.add_argument("--pcd_offset", type=int, default=128256)
    parser.add_argument("--pcd_vocab", type=int, default=64)
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--image_downsample_factor", type=int, default=16)
    parser.add_argument("--image_code_dim", type=int, default=16)
    parser.add_argument("--pcds_points", type=int, default=1024)
    parser.add_argument("--pcds_code_dim", type=int, default=16)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    root = repo_root()
    add_repo_paths(root)
    from run_bridge_tokenizers_and_kyvo_full_smoke import (
        TextCodec,
        TinyImageVQVAE,
        TinyPCDSVQVAE,
        denormalize_points,
        load_rgb,
        subsample_points,
        load_points,
    )
    from torchtune.models.llama3 import Llama3Tokenizer

    device = torch.device(args.device)
    smoke_dir = (root / args.smoke_dir).resolve()
    output_dir = (root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    pretokenized_dir = smoke_dir / "kyvo_pretokenized_vq"
    samples = build_sequences(pretokenized_dir, args.image_offset)
    real_to_compact, compact_to_real = make_compact_vocab(samples)
    pad_id = len(compact_to_real)
    tokens, labels = pad_compact_batch(samples, real_to_compact, pad_id, device)

    model = CompactARModel(
        vocab_size=pad_id + 1,
        max_seq_len=tokens.shape[1],
        d_model=args.d_model,
        nhead=args.heads,
        num_layers=args.layers,
        dim_feedforward=args.d_model * 2,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    log_rows = []
    for step in range(1, args.steps + 1):
        logits = model(tokens)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            pred = logits.argmax(dim=-1)
            valid = labels != -100
            acc = float((pred[valid] == labels[valid]).float().mean().item())
        if step == 1 or step % 25 == 0 or acc > 0.999:
            row = {"step": step, "loss": float(loss.item()), "token_acc": acc}
            print(json.dumps(row, ensure_ascii=False))
            log_rows.append(row)
        if acc > 0.999:
            break

    # Autoregressive generation for the first sample.
    first = samples[0]
    generated_compact = [real_to_compact[token] for token in first.prefix]
    target_len = len(first.target)
    model.eval()
    with torch.no_grad():
        for _ in range(target_len):
            context = torch.tensor([generated_compact], dtype=torch.long, device=device)
            next_id = int(model(context)[0, -1].argmax().item())
            generated_compact.append(next_id)
    generated_target_real = [
        compact_to_real[idx] if 0 <= idx < len(compact_to_real) else EOS
        for idx in generated_compact[len(first.prefix) :]
    ]
    token_matches = [int(a == b) for a, b in zip(generated_target_real, first.target)]

    tokenizer_path = root / "llama-3-models" / "Llama3.2-1B-Instruct" / "original" / "tokenizer.model"
    text_codec = TextCodec("llama", Llama3Tokenizer(str(tokenizer_path), max_seq_len=None), tokenizer_path, "Llama tokenizer")
    text_tokens, image_indices, pcd_indices = parse_generated_target(
        generated_target_real, args.image_offset, args.image_vocab, args.pcd_offset, args.pcd_vocab
    )
    image_indices = force_len(image_indices, (args.image_size // args.image_downsample_factor) ** 2)
    pcd_indices = force_len(pcd_indices, args.pcds_points)
    generated_text = text_codec.decode(text_tokens)

    image_model = TinyImageVQVAE(args.image_vocab, args.image_code_dim, args.image_downsample_factor).to(device)
    image_model.load_state_dict(torch.load(smoke_dir / "image_vqvae_checkpoint.pt", map_location=device))
    image_model.eval()
    pcd_ckpt = torch.load(smoke_dir / "pcds_vqvae_checkpoint.pt", map_location=device)
    pcd_model = TinyPCDSVQVAE(args.pcd_vocab, args.pcds_code_dim).to(device)
    pcd_model.load_state_dict(pcd_ckpt["model_state_dict"])
    pcd_model.eval()
    xyz_min = pcd_ckpt["xyz_min"].to(device)
    xyz_max = pcd_ckpt["xyz_max"].to(device)

    with torch.no_grad():
        image_idx_tensor = torch.tensor(image_indices, dtype=torch.long, device=device).view(
            1,
            args.image_size // args.image_downsample_factor,
            args.image_size // args.image_downsample_factor,
        )
        generated_image = image_model.decode_indices(image_idx_tensor)[0].clamp(0, 1).cpu()
        pcd_idx_tensor = torch.tensor(pcd_indices, dtype=torch.long, device=device).view(1, args.pcds_points)
        generated_pcd_norm = pcd_model.decode_indices(pcd_idx_tensor)
        generated_pcd = denormalize_points(generated_pcd_norm, xyz_min, xyz_max)[0].cpu().numpy()

    generated_image_path = output_dir / "overfit_generated_subgoal_image.png"
    generated_pcd_path = output_dir / "overfit_generated_subgoal_pcds.npy"
    Image.fromarray((generated_image.permute(1, 2, 0).numpy() * 255).astype(np.uint8)).save(generated_image_path)
    np.save(generated_pcd_path, generated_pcd)

    manifest = [json.loads(line) for line in (pretokenized_dir / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    first_manifest = manifest[0]
    input_image = Image.open(root / first_manifest["current_image"]).convert("RGB")
    target_image = Image.open(root / first_manifest["subgoal_image"]).convert("RGB")
    target_pcd = subsample_points(load_points(root / first_manifest["subgoal_pcds"]), args.pcds_points)

    preview_path = output_dir / "overfit_end_to_end_preview.png"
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
        (ax2, Image.open(generated_image_path).convert("RGB"), "overfit generated image"),
    ]:
        ax.imshow(image)
        ax.set_title(title, fontsize=12)
        ax.axis("off")
    plot_camera_frame(ax3, target_pcd, "target PCDS")
    plot_camera_frame(ax4, generated_pcd, "overfit generated PCDS", color="tab:orange")
    target_text = first_manifest["target_sub_instruction"]
    info = [
        "target sub instruction:",
        textwrap.fill(target_text, 48),
        "",
        "overfit generated sub instruction:",
        textwrap.fill(generated_text or "<empty>", 48),
        "",
        f"AR target-token exact match: {sum(token_matches)}/{len(first.target)}",
        f"teacher-forced train acc(last): {log_rows[-1]['token_acc']:.4f}",
        "",
        "note:",
        "compact vocab overfit demo; real token ids are mapped back before decoding.",
    ]
    ax5.text(0.0, 0.98, "\n".join(info), va="top", fontsize=8.5)
    ax5.axis("off")
    fig.savefig(preview_path)
    plt.close(fig)

    summary = {
        "verdict": "compact autoregressive overfit completed",
        "limitation": "Compact temporary vocab is used for fast overfit demonstration; this is not full KYVO/Llama training.",
        "source_smoke_dir": str(smoke_dir),
        "output_dir": str(output_dir),
        "num_samples_trained": len(samples),
        "compact_vocab_size": len(compact_to_real),
        "pad_id": pad_id,
        "train_tokens_shape": list(tokens.shape),
        "last_log": log_rows[-1],
        "ar_exact_match": {
            "matched": int(sum(token_matches)),
            "total": len(first.target),
            "ratio": float(sum(token_matches) / max(len(first.target), 1)),
        },
        "target_sub_instruction": target_text,
        "generated_sub_instruction": generated_text,
        "outputs": {
            "preview": str(preview_path),
            "generated_image": str(generated_image_path),
            "generated_pcds": str(generated_pcd_path),
        },
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "train_log.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in log_rows) + "\n",
        encoding="utf-8",
    )
    torch.save({"model_state_dict": model.state_dict(), "compact_to_real": compact_to_real, "args": vars(args)}, output_dir / "compact_overfit_model.pt")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
