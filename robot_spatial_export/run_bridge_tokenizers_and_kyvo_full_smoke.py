"""Run tokenizer + KYVO main-path smoke training on the Bridge spoon demo.

This is a structural smoke test, not a quality benchmark:
1. Train a tiny image VQ-VAE on the demo images.
2. Train a tiny PCDS VQ-VAE on the demo point clouds.
3. Build KYVO-compatible pretokenized JSON from those tokenizer outputs.
4. Run a tiny KYVO TransformerDecoder training smoke step.
5. Save reconstruction visualizations and an IO-format preview.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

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
NO_SUB_INSTRUCTION = "<NO_SUB_INSTRUCTION>"


def add_kyvo_paths(repo_root: Path) -> None:
    kyvo_root = repo_root / "kyvo"
    torchtune_root = kyvo_root / "torchtune"
    sys.path.insert(0, str(kyvo_root))
    sys.path.insert(0, str(torchtune_root))


def byte_tokenize(text: str, max_len: int) -> List[int]:
    return [int(byte) + 32 for byte in text.encode("utf-8")[:max_len]]


def byte_detokenize(tokens: List[int]) -> str:
    values = [token - 32 for token in tokens if 32 <= token <= 287]
    if not values:
        return ""
    return bytes(values).decode("utf-8", errors="replace")


class TextCodec:
    """Text tokenizer wrapper used by the smoke pipeline.

    The production path should use the Llama tokenizer. Byte mode only exists as an
    explicit fallback for machines that do not have the tokenizer file yet.
    """

    def __init__(self, mode: str, tokenizer=None, tokenizer_path: Path | None = None, note: str = ""):
        self.mode = mode
        self.tokenizer = tokenizer
        self.tokenizer_path = tokenizer_path
        self.note = note

    def encode(self, text: str, max_len: int) -> List[int]:
        if self.mode == "llama":
            token_ids = self.tokenizer.encode(text, add_bos=False, add_eos=False)
            return [int(token) for token in token_ids[:max_len]]
        return byte_tokenize(text, max_len)

    def decode(self, token_ids: List[int]) -> str:
        if self.mode == "llama":
            return self.tokenizer.decode(
                [int(token) for token in token_ids],
                truncate_at_eos=False,
                skip_special_tokens=True,
            )
        return byte_detokenize(token_ids)

    def summary(self) -> Dict[str, object]:
        return {
            "mode": self.mode,
            "tokenizer_path": str(self.tokenizer_path.resolve()) if self.tokenizer_path else None,
            "note": self.note,
        }


def resolve_llama_tokenizer_path(path_arg: str, repo_root: Path) -> Path:
    path = Path(path_arg)
    if not path.is_absolute():
        path = repo_root / path
    return path


def build_text_codec(args: argparse.Namespace, repo_root: Path) -> TextCodec:
    tokenizer_path = resolve_llama_tokenizer_path(args.llama_tokenizer_path, repo_root)
    if args.text_tokenizer_mode in {"auto", "llama"} and tokenizer_path.exists():
        from torchtune.models.llama3 import Llama3Tokenizer

        tokenizer = Llama3Tokenizer(str(tokenizer_path), max_seq_len=None)
        return TextCodec(
            mode="llama",
            tokenizer=tokenizer,
            tokenizer_path=tokenizer_path,
            note="Using the real Llama 3 tokenizer for text source/target tokens.",
        )

    if args.text_tokenizer_mode == "llama":
        raise FileNotFoundError(
            f"Llama tokenizer was required but not found: {tokenizer_path}"
        )

    return TextCodec(
        mode="byte",
        tokenizer_path=None,
        note=(
            "Byte fallback tokenizer. Use --text_tokenizer_mode llama after "
            f"placing tokenizer.model at {tokenizer_path}."
        ),
    )


def parse_goal_timestep(goal_image: str) -> int:
    return int(Path(goal_image).stem.split("_")[-1])


def load_rgb(path: Path, image_size: int) -> torch.Tensor:
    image = Image.open(path).convert("RGB").resize((image_size, image_size), Image.BICUBIC)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def save_rgb_tensor(tensor: torch.Tensor, path: Path) -> None:
    arr = tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    image = Image.fromarray((arr * 255).astype(np.uint8))
    image.save(path)


def load_points(npz_path: Path) -> np.ndarray:
    if npz_path.suffix == ".npy":
        points = np.load(npz_path)
    else:
        with np.load(npz_path) as data:
            if "points" in data:
                points = data["points"]
            elif "xyz" in data:
                points = data["xyz"]
            else:
                raise KeyError(f"{npz_path} has no points or xyz key")
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"Unexpected point shape for {npz_path}: {points.shape}")
    return points[:, :3]


def subsample_points(points: np.ndarray, count: int) -> np.ndarray:
    if len(points) == count:
        return points
    if len(points) > count:
        indices = np.linspace(0, len(points) - 1, count).round().astype(np.int64)
        return points[indices]
    repeat = int(math.ceil(count / max(len(points), 1)))
    return np.tile(points, (repeat, 1))[:count]


def plot_camera_frame_pcds(ax, points: np.ndarray, title: str, color="depth") -> None:
    """Plot camera-frame PCDS using the same display convention as final_pipeline.

    The stored points are (x, y, z_depth). For human-readable 3D previews, depth
    should be the floor/depth axis and y should be the display vertical axis.
    Plotting raw (x, y, z_depth) makes depth look like object height.
    """
    points = np.asarray(points, dtype=np.float32)
    x = points[:, 0]
    depth = points[:, 2]
    y_vertical = points[:, 1]
    colors = depth if color == "depth" else color
    ax.scatter(x, depth, y_vertical, s=4, c=colors, cmap="viridis" if color == "depth" else None, depthshade=False)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("z/depth")
    ax.set_zlabel("y/vertical")
    ax.view_init(elev=20, azim=-60)


class VectorQuantizer(nn.Module):
    def __init__(self, num_codes: int, code_dim: int, beta: float = 0.25):
        super().__init__()
        self.num_codes = num_codes
        self.code_dim = code_dim
        self.beta = beta
        self.embedding = nn.Embedding(num_codes, code_dim)
        nn.init.uniform_(self.embedding.weight, -1.0 / num_codes, 1.0 / num_codes)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        original_shape = z.shape
        flat = z.reshape(-1, self.code_dim)
        distances = (
            flat.pow(2).sum(dim=1, keepdim=True)
            - 2 * flat @ self.embedding.weight.t()
            + self.embedding.weight.pow(2).sum(dim=1).unsqueeze(0)
        )
        indices = distances.argmin(dim=1)
        quantized = self.embedding(indices).view(original_shape)
        codebook_loss = F.mse_loss(quantized, z.detach())
        commitment_loss = F.mse_loss(z, quantized.detach())
        vq_loss = codebook_loss + self.beta * commitment_loss
        quantized = z + (quantized - z).detach()
        return quantized, indices.view(original_shape[:-1]), vq_loss

    def decode_indices(self, indices: torch.Tensor) -> torch.Tensor:
        return self.embedding(indices)


class TinyImageVQVAE(nn.Module):
    def __init__(self, codebook_size: int, code_dim: int, downsample_factor: int):
        super().__init__()
        if downsample_factor < 2 or downsample_factor & (downsample_factor - 1) != 0:
            raise ValueError("downsample_factor must be a power of two >= 2")

        num_downsample_layers = int(math.log2(downsample_factor))
        encoder_layers: List[nn.Module] = []
        in_channels = 3
        hidden_channels = 32
        for layer_idx in range(num_downsample_layers):
            is_last = layer_idx == num_downsample_layers - 1
            out_channels = code_dim if is_last else hidden_channels
            encoder_layers.append(
                nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1)
            )
            if not is_last:
                encoder_layers.append(nn.ReLU(inplace=True))
            in_channels = out_channels
            hidden_channels = min(hidden_channels * 2, 128)
        self.encoder = nn.Sequential(*encoder_layers)

        self.quantizer = VectorQuantizer(codebook_size, code_dim)
        decoder_layers: List[nn.Module] = []
        in_channels = code_dim
        for layer_idx in range(num_downsample_layers):
            is_last = layer_idx == num_downsample_layers - 1
            out_channels = 3 if is_last else max(32, 128 // (2**layer_idx))
            decoder_layers.append(
                nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1)
            )
            decoder_layers.append(nn.Sigmoid() if is_last else nn.ReLU(inplace=True))
            in_channels = out_channels
        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        z = self.encoder(images).permute(0, 2, 3, 1).contiguous()
        _, indices, _ = self.quantizer(z)
        return indices

    def decode_indices(self, indices: torch.Tensor) -> torch.Tensor:
        zq = self.quantizer.decode_indices(indices).permute(0, 3, 1, 2).contiguous()
        return self.decoder(zq)

    def forward(self, images: torch.Tensor):
        z = self.encoder(images).permute(0, 2, 3, 1).contiguous()
        zq, indices, vq_loss = self.quantizer(z)
        recon = self.decoder(zq.permute(0, 3, 1, 2).contiguous())
        return recon, indices, vq_loss


class TinyPCDSVQVAE(nn.Module):
    def __init__(self, codebook_size: int, code_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, code_dim),
        )
        self.quantizer = VectorQuantizer(codebook_size, code_dim)
        self.decoder = nn.Sequential(
            nn.Linear(code_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 3),
        )

    def encode(self, points: torch.Tensor) -> torch.Tensor:
        z = self.encoder(points)
        _, indices, _ = self.quantizer(z)
        return indices

    def decode_indices(self, indices: torch.Tensor) -> torch.Tensor:
        zq = self.quantizer.decode_indices(indices)
        return self.decoder(zq)

    def forward(self, points: torch.Tensor):
        z = self.encoder(points)
        zq, indices, vq_loss = self.quantizer(z)
        recon = self.decoder(zq)
        return recon, indices, vq_loss


def denormalize_points(points: torch.Tensor, xyz_min: torch.Tensor, xyz_max: torch.Tensor) -> torch.Tensor:
    return points * (xyz_max - xyz_min) + xyz_min


def train_image_vqvae(
    image_paths: List[Path],
    output_dir: Path,
    image_size: int,
    downsample_factor: int,
    codebook_size: int,
    code_dim: int,
    epochs: int,
    lr: float,
    device: torch.device,
) -> Tuple[TinyImageVQVAE, Dict[str, object]]:
    images = torch.stack([load_rgb(path, image_size) for path in image_paths]).to(device)
    model = TinyImageVQVAE(codebook_size, code_dim, downsample_factor).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    losses = []
    for epoch in range(1, epochs + 1):
        recon, _, vq_loss = model(images)
        recon_loss = F.mse_loss(recon, images)
        loss = recon_loss + vq_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append({"epoch": epoch, "loss": float(loss.item()), "recon_loss": float(recon_loss.item())})

    with torch.no_grad():
        recon, indices, _ = model(images)
    codebook_path = output_dir / "image_vqvae_codebook.npy"
    np.save(codebook_path, model.quantizer.embedding.weight.detach().cpu().numpy())
    checkpoint_path = output_dir / "image_vqvae_checkpoint.pt"
    torch.save(model.state_dict(), checkpoint_path)

    preview_path = output_dir / "image_vqvae_reconstruction.png"
    fig, axes = plt.subplots(2, min(5, len(image_paths)), figsize=(12, 5))
    if len(image_paths) == 1:
        axes = np.asarray(axes).reshape(2, 1)
    for i in range(min(5, len(image_paths))):
        axes[0, i].imshow(images[i].detach().cpu().permute(1, 2, 0).numpy())
        axes[0, i].set_title(f"target {i}")
        axes[0, i].axis("off")
        axes[1, i].imshow(recon[i].detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy())
        axes[1, i].set_title(f"recon {i}")
        axes[1, i].axis("off")
    fig.tight_layout()
    fig.savefig(preview_path, dpi=160)
    plt.close(fig)

    return model, {
        "checkpoint": str(checkpoint_path.resolve()),
        "codebook": str(codebook_path.resolve()),
        "preview": str(preview_path.resolve()),
        "tokens_shape_per_image": list(indices.shape[1:]),
        "final_loss": losses[-1],
        "train_log": losses,
    }


def train_pcds_vqvae(
    pcds_paths: List[Path],
    output_dir: Path,
    point_count: int,
    codebook_size: int,
    code_dim: int,
    epochs: int,
    lr: float,
    device: torch.device,
) -> Tuple[TinyPCDSVQVAE, Dict[str, object], torch.Tensor, torch.Tensor]:
    point_sets = [subsample_points(load_points(path), point_count) for path in pcds_paths]
    raw = torch.from_numpy(np.stack(point_sets).astype(np.float32)).to(device)
    xyz_min = raw.reshape(-1, 3).min(dim=0).values
    xyz_max = raw.reshape(-1, 3).max(dim=0).values
    denom = torch.clamp(xyz_max - xyz_min, min=1e-6)
    points = (raw - xyz_min) / denom

    model = TinyPCDSVQVAE(codebook_size, code_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    losses = []
    for epoch in range(1, epochs + 1):
        recon, _, vq_loss = model(points)
        recon_loss = F.mse_loss(recon, points)
        loss = recon_loss + vq_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append({"epoch": epoch, "loss": float(loss.item()), "recon_loss": float(recon_loss.item())})

    with torch.no_grad():
        recon, indices, _ = model(points)
        raw_recon = denormalize_points(recon, xyz_min, xyz_max)

    codebook_path = output_dir / "pcds_vqvae_codebook.npy"
    np.save(codebook_path, model.quantizer.embedding.weight.detach().cpu().numpy())
    checkpoint_path = output_dir / "pcds_vqvae_checkpoint.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "xyz_min": xyz_min.detach().cpu(),
            "xyz_max": xyz_max.detach().cpu(),
        },
        checkpoint_path,
    )

    preview_path = output_dir / "pcds_vqvae_reconstruction.png"
    fig = plt.figure(figsize=(10, 5))
    ax1 = fig.add_subplot(121, projection="3d")
    ax2 = fig.add_subplot(122, projection="3d")
    target_np = raw[0].detach().cpu().numpy()
    recon_np = raw_recon[0].detach().cpu().numpy()
    plot_camera_frame_pcds(ax1, target_np, "target PCDS")
    plot_camera_frame_pcds(ax2, recon_np, "VQ-VAE reconstruction", color="tab:orange")
    fig.tight_layout()
    fig.savefig(preview_path, dpi=160)
    plt.close(fig)

    return model, {
        "checkpoint": str(checkpoint_path.resolve()),
        "codebook": str(codebook_path.resolve()),
        "preview": str(preview_path.resolve()),
        "tokens_shape_per_pcds": list(indices.shape[1:]),
        "xyz_min": xyz_min.detach().cpu().tolist(),
        "xyz_max": xyz_max.detach().cpu().tolist(),
        "final_loss": losses[-1],
        "train_log": losses,
    }, xyz_min.detach(), xyz_max.detach()


def make_episode_samples(episode_dir: Path, processed_episode_dir: Path) -> List[Dict[str, object]]:
    episode = json.loads((episode_dir / "episode.json").read_text(encoding="utf-8"))
    samples = []
    previous_sub_instruction = NO_SUB_INSTRUCTION
    for idx, segment in enumerate(episode["segments"], start=1):
        t_start = int(segment["t_start"])
        t_end = int(segment["t_end"])
        sample_id = f"ep{episode['episode_id']:04d}_sub{idx:02d}_t{t_start:04d}_to_t{t_end:04d}"
        samples.append(
            {
                "sample_id": sample_id,
                "main_instruction": episode["instruction"],
                "previous_sub_instruction": previous_sub_instruction,
                "target_sub_instruction": segment["sub_instruction"],
                "current_image": episode_dir / "frames" / f"frame_{t_start:04d}.png",
                "subgoal_image": episode_dir / "frames" / segment["goal_image"],
                "subgoal_pcds": processed_episode_dir / f"frame_{t_end:04d}_points.npz",
            }
        )
        previous_sub_instruction = segment["sub_instruction"]
    return samples


def make_final_pipeline_samples(final_pipeline_dir: Path, pcd_variant: str) -> List[Dict[str, object]]:
    final_json = final_pipeline_dir / "ep01_final.json"
    payload = json.loads(final_json.read_text(encoding="utf-8"))
    samples = []
    previous_sub_instruction = NO_SUB_INSTRUCTION
    for idx, segment in enumerate(payload["segments"], start=1):
        t_start = int(segment["t_start"])
        t_end = int(segment["t_end"])
        sample_id = f"ep{int(payload['episode_id']):04d}_sub{idx:02d}_t{t_start:04d}_to_t{t_end:04d}"
        pcd_key = "pcd_file_jbf" if pcd_variant == "jbf" else "pcd_file_raw"
        samples.append(
            {
                "sample_id": sample_id,
                "main_instruction": payload["instruction"],
                "previous_sub_instruction": previous_sub_instruction,
                "target_sub_instruction": segment["sub_instruction"],
                "current_image": final_pipeline_dir / "frames" / f"frame_{t_start:04d}.png",
                "subgoal_image": final_pipeline_dir / "frames" / segment["goal_image"],
                "subgoal_pcds": final_pipeline_dir / segment[pcd_key],
                "pcd_variant": pcd_variant,
                "pcd_extraction": segment.get("pcd_extraction", {}),
            }
        )
        previous_sub_instruction = segment["sub_instruction"]
    return samples


def build_kyvo_pretokenized_from_vq(
    samples: List[Dict[str, object]],
    output_dir: Path,
    image_model: TinyImageVQVAE,
    pcds_model: TinyPCDSVQVAE,
    xyz_min: torch.Tensor,
    xyz_max: torch.Tensor,
    args: argparse.Namespace,
    text_codec: TextCodec,
    device: torch.device,
) -> Dict[str, object]:
    pre_dir = output_dir / "kyvo_pretokenized_vq"
    pre_dir.mkdir(parents=True, exist_ok=True)

    text_source: Dict[str, Dict[str, List[int]]] = {}
    text_target: Dict[str, Dict[str, List[int]]] = {}
    image_source: Dict[str, List[int]] = {}
    image_target: Dict[str, List[int]] = {}
    three_d_target: Dict[str, Dict[str, List[int]]] = {}
    manifest_rows = []

    image_model.eval()
    pcds_model.eval()
    denom = torch.clamp(xyz_max.to(device) - xyz_min.to(device), min=1e-6)

    with torch.no_grad():
        for sample in samples:
            sid = str(sample["sample_id"])
            prompt_text = (
                f"MAIN_INSTRUCTION: {sample['main_instruction']}\n"
                f"PREVIOUS_SUB_INSTRUCTION: {sample['previous_sub_instruction']}\n"
                "PREDICT_NEXT_SUBGOAL:"
            )
            text_source[sid] = {"token_ids": text_codec.encode(prompt_text, args.max_text_len)}
            text_target[sid] = {
                "token_ids": text_codec.encode(
                    str(sample["target_sub_instruction"]), args.max_text_len
                )
            }

            current_image = load_rgb(Path(sample["current_image"]), args.image_size).unsqueeze(0).to(device)
            subgoal_image = load_rgb(Path(sample["subgoal_image"]), args.image_size).unsqueeze(0).to(device)
            image_source[sid] = image_model.encode(current_image).reshape(-1).detach().cpu().int().tolist()
            image_target[sid] = image_model.encode(subgoal_image).reshape(-1).detach().cpu().int().tolist()

            raw_points = torch.from_numpy(
                subsample_points(load_points(Path(sample["subgoal_pcds"])), args.pcds_points).astype(np.float32)
            ).unsqueeze(0).to(device)
            points = (raw_points - xyz_min.to(device)) / denom
            pcd_indices = pcds_model.encode(points).reshape(-1).detach().cpu().int().tolist()
            three_d_target[sid] = {
                "token_ids": [args.three_d_token_start + int(idx) for idx in pcd_indices]
            }
            manifest_rows.append({k: str(v) for k, v in sample.items()})

    files = {
        "text_source": pre_dir / "text_source.json",
        "text_target": pre_dir / "text_target.json",
        "image_source": pre_dir / "image_source.json",
        "image_target": pre_dir / "image_target.json",
        "three_d_target": pre_dir / "three_d_target.json",
    }
    payloads = {
        "text_source": text_source,
        "text_target": text_target,
        "image_source": image_source,
        "image_target": image_target,
        "three_d_target": three_d_target,
    }
    for name, path in files.items():
        path.write_text(json.dumps(payloads[name], ensure_ascii=False, indent=2), encoding="utf-8")
    manifest_path = pre_dir / "manifest.jsonl"
    manifest_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in manifest_rows) + "\n",
        encoding="utf-8",
    )
    return {
        "dir": str(pre_dir.resolve()),
        "files": {name: str(path.resolve()) for name, path in files.items()},
        "manifest": str(manifest_path.resolve()),
        "num_samples": len(samples),
        "first_sample": manifest_rows[0] if manifest_rows else None,
        "text_tokenizer": text_codec.summary(),
    }


def load_kyvo_dataset(pretokenized_dir: Path, image_token_offset: int):
    from dataset.multimodal_dataset import ThreeDMLLMDataset

    return ThreeDMLLMDataset(
        task_type="I+T-T+I+3",
        dataset_name="BridgeSubgoal",
        text_source=str(pretokenized_dir / "text_source.json"),
        image_source=str(pretokenized_dir / "image_source.json"),
        three_d_source=None,
        text_target=str(pretokenized_dir / "text_target.json"),
        image_target=str(pretokenized_dir / "image_target.json"),
        three_d_target=str(pretokenized_dir / "three_d_target.json"),
        image_token_offset=image_token_offset,
        no_loss_on_input=True,
        reorder_image_tokens=False,
        load_text_source=True,
        load_image_source=True,
        load_three_d_source=False,
        load_text_target=True,
        load_image_target=True,
        load_three_d_target=True,
    )


def pad_batch(samples: List[Dict[str, List[int]]], device: torch.device) -> Dict[str, torch.Tensor]:
    max_len = max(len(sample["tokens"]) for sample in samples)
    tokens = torch.zeros((len(samples), max_len), dtype=torch.long)
    labels = torch.full((len(samples), max_len), -100, dtype=torch.long)
    for i, sample in enumerate(samples):
        n = len(sample["tokens"])
        tokens[i, :n] = torch.tensor(sample["tokens"], dtype=torch.long)
        labels[i, :n] = torch.tensor(sample["labels"], dtype=torch.long)
    return {"tokens": tokens.to(device), "labels": labels.to(device)}


def train_tiny_kyvo(
    pretokenized_dir: Path,
    image_codebook_path: Path,
    output_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[nn.Module, Dict[str, object]]:
    from models.model_component_builders import llama3_2_clevr3d

    dataset = load_kyvo_dataset(pretokenized_dir, args.image_token_offset)
    samples = [dataset[i] for i in range(min(len(dataset), args.kyvo_batch_size))]
    batch = pad_batch(samples, device)

    previous_default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        model = llama3_2_clevr3d(
            vocab_size=args.base_vocab_size,
            num_layers=args.kyvo_layers,
            num_heads=args.kyvo_heads,
            num_kv_heads=args.kyvo_heads,
            embed_dim=args.kyvo_embed_dim,
            max_seq_len=args.kyvo_max_seq_len,
            intermediate_dim=args.kyvo_intermediate_dim,
            added_tokens_offset=args.added_tokens_offset,
            vqgan_embed_dim=args.image_code_dim,
            vqgan_start_index=args.image_token_offset,
            vqgan_end_index=args.image_token_offset + args.image_codebook_size,
            vqgan_vocab_size=args.image_codebook_size,
            vqgan_codebook_path=str(image_codebook_path),
            image_token_offset=args.image_token_offset,
            use_vqgan_codebook=True,
            use_sin_cos_numbers=False,
            use_sin_cos_plus_learned=False,
        ).to(device=device, dtype=torch.bfloat16)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.kyvo_lr)
        log_rows = []
        for step in range(1, args.kyvo_steps + 1):
            logits = model(batch["tokens"])
            shifted_logits = logits[..., :-1, :].contiguous().float()
            shifted_labels = batch["labels"][..., 1:].contiguous()
            loss = F.cross_entropy(
                shifted_logits.view(-1, shifted_logits.shape[-1]),
                shifted_labels.view(-1),
                ignore_index=-100,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            valid_mask = shifted_labels != -100
            pred = shifted_logits.argmax(dim=-1)
            acc = float((pred[valid_mask] == shifted_labels[valid_mask]).float().mean().item())
            log_rows.append({"step": step, "loss": float(loss.item()), "token_acc": acc})
    finally:
        torch.set_default_dtype(previous_default_dtype)

    checkpoint_path = output_dir / "tiny_kyvo_vq_full_smoke.pt"
    torch.save({"model_state_dict": model.state_dict(), "args": vars(args), "log": log_rows}, checkpoint_path)
    train_log_path = output_dir / "kyvo_train_log.jsonl"
    train_log_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in log_rows) + "\n",
        encoding="utf-8",
    )

    shifted_labels = batch["labels"][0, 1:].detach().cpu().numpy()
    valid_labels = shifted_labels[shifted_labels != -100].astype(int).tolist()
    pred_tokens = pred[0].detach().cpu().numpy()
    pred_valid = pred_tokens[shifted_labels != -100].astype(int).tolist()

    def count_ranges(tokens: Iterable[int]) -> Dict[str, int]:
        counts = {"text": 0, "pcds": 0, "image": 0, "special_or_other": 0}
        for token in tokens:
            if 0 <= token < args.base_vocab_size:
                counts["text"] += 1
            elif args.three_d_token_start <= token < args.image_token_offset:
                counts["pcds"] += 1
            elif args.image_token_offset <= token < args.image_token_offset + args.image_codebook_size:
                counts["image"] += 1
            else:
                counts["special_or_other"] += 1
        return counts

    preview = {
        "first_sample_valid_target_token_count": len(valid_labels),
        "first_sample_target_token_type_counts": count_ranges(valid_labels),
        "first_sample_pred_token_type_counts": count_ranges(pred_valid),
        "first_80_target_tokens": valid_labels[:80],
        "first_80_pred_tokens": pred_valid[:80],
        "format_note": "Prediction quality is not meaningful. This only checks that logits have the expected token-space format.",
    }
    preview_path = output_dir / "kyvo_output_format_preview.json"
    preview_path.write_text(json.dumps(preview, ensure_ascii=False, indent=2), encoding="utf-8")

    return model, {
        "checkpoint": str(checkpoint_path.resolve()),
        "train_log": str(train_log_path.resolve()),
        "format_preview": str(preview_path.resolve()),
        "dataset_len": len(dataset),
        "trained_batch_size": len(samples),
        "batch_tokens_shape": list(batch["tokens"].shape),
        "logits_shape": list(logits.shape),
        "output_vocab_size": int(logits.shape[-1]),
        "final_step": log_rows[-1],
        "input_layout": "BOS + BOIMG + current_image_tokens + EOIMG + main/previous_sub_text + OUTSEP",
        "target_layout": "next_sub_text + BOIMG + subgoal_image_tokens + EOIMG + subgoal_pcds_tokens + EOS",
    }


def sanitize_image_indices(tokens: List[int], offset: int, vocab_size: int, expected_len: int) -> torch.Tensor:
    indices = []
    for token in tokens[:expected_len]:
        if offset <= token < offset + vocab_size:
            indices.append(token - offset)
        else:
            indices.append(0)
    if len(indices) < expected_len:
        indices.extend([0] * (expected_len - len(indices)))
    return torch.tensor(indices, dtype=torch.long)


def sanitize_pcds_indices(tokens: List[int], offset: int, vocab_size: int, expected_len: int) -> torch.Tensor:
    indices = []
    for token in tokens[:expected_len]:
        if offset <= token < offset + vocab_size:
            indices.append(token - offset)
        else:
            indices.append(0)
    if len(indices) < expected_len:
        indices.extend([0] * (expected_len - len(indices)))
    return torch.tensor(indices, dtype=torch.long)


def choose_from_allowed(logits: torch.Tensor, allowed_tokens: torch.Tensor) -> int:
    allowed_scores = logits.index_select(dim=-1, index=allowed_tokens)
    return int(allowed_tokens[int(allowed_scores.argmax().item())].item())


def run_constrained_autoregressive_inference(
    kyvo_model: nn.Module,
    samples: List[Dict[str, object]],
    image_model: TinyImageVQVAE,
    pcds_model: TinyPCDSVQVAE,
    xyz_min: torch.Tensor,
    xyz_max: torch.Tensor,
    pretokenized_dir: Path,
    output_dir: Path,
    args: argparse.Namespace,
    text_codec: TextCodec,
    device: torch.device,
) -> Dict[str, object]:
    """Run prefix-only autoregressive generation and decode outputs.

    This does not feed target tokens. It constrains token ranges per output section so
    the generated sequence can be decoded into text, image tokens, and PCDS tokens.
    """

    with (pretokenized_dir / "text_source.json").open("r", encoding="utf-8") as f:
        text_source = json.load(f)
    with (pretokenized_dir / "image_source.json").open("r", encoding="utf-8") as f:
        image_source = json.load(f)
    with (pretokenized_dir / "text_target.json").open("r", encoding="utf-8") as f:
        text_target = json.load(f)

    first = samples[0]
    sample_id = str(first["sample_id"])
    prefix = (
        [BOS, BOIMG]
        + [args.image_token_offset + int(token) for token in image_source[sample_id]]
        + [EOIMG]
        + [int(token) for token in text_source[sample_id]["token_ids"]]
        + [OUTSEP]
    )

    latent_hw = args.image_size // args.image_downsample_factor
    expected_image_tokens = latent_hw * latent_hw
    expected_pcds_tokens = args.pcds_points

    if text_codec.mode == "llama":
        allowed_text = torch.cat(
            [
                torch.arange(0, args.base_vocab_size, dtype=torch.long, device=device),
                torch.tensor([BOIMG], dtype=torch.long, device=device),
            ]
        )
    else:
        allowed_text = torch.tensor(list(range(32, 288)) + [BOIMG], dtype=torch.long, device=device)
    allowed_image = torch.arange(
        args.image_token_offset,
        args.image_token_offset + args.image_codebook_size,
        dtype=torch.long,
        device=device,
    )
    allowed_pcds = torch.arange(
        args.three_d_token_start,
        args.three_d_token_start + args.pcds_codebook_size,
        dtype=torch.long,
        device=device,
    )

    generated = list(prefix)
    generated_text_tokens: List[int] = []
    generated_image_tokens: List[int] = []
    generated_pcds_tokens: List[int] = []
    forced_events: List[str] = []

    kyvo_model.eval()
    with torch.no_grad():
        for _ in range(args.gen_text_max_tokens):
            token_tensor = torch.tensor([generated], dtype=torch.long, device=device)
            next_token = choose_from_allowed(kyvo_model(token_tensor)[0, -1, :].float(), allowed_text)
            if next_token == BOIMG:
                generated.append(next_token)
                break
            generated_text_tokens.append(next_token)
            generated.append(next_token)
        else:
            generated.append(BOIMG)
            forced_events.append("BOIMG forced after gen_text_max_tokens")

        for _ in range(expected_image_tokens):
            token_tensor = torch.tensor([generated], dtype=torch.long, device=device)
            next_token = choose_from_allowed(kyvo_model(token_tensor)[0, -1, :].float(), allowed_image)
            generated_image_tokens.append(next_token)
            generated.append(next_token)

        generated.append(EOIMG)
        forced_events.append("EOIMG inserted after fixed image token length")

        for _ in range(expected_pcds_tokens):
            token_tensor = torch.tensor([generated], dtype=torch.long, device=device)
            next_token = choose_from_allowed(kyvo_model(token_tensor)[0, -1, :].float(), allowed_pcds)
            generated_pcds_tokens.append(next_token)
            generated.append(next_token)

        generated.append(EOS)
        forced_events.append("EOS inserted after fixed PCDS token length")

    image_indices = sanitize_image_indices(
        generated_image_tokens,
        args.image_token_offset,
        args.image_codebook_size,
        expected_image_tokens,
    ).view(1, latent_hw, latent_hw).to(device)
    pcds_indices = sanitize_pcds_indices(
        generated_pcds_tokens,
        args.three_d_token_start,
        args.pcds_codebook_size,
        expected_pcds_tokens,
    ).view(1, expected_pcds_tokens).to(device)

    with torch.no_grad():
        generated_image = image_model.decode_indices(image_indices)[0]
        generated_pcds_norm = pcds_model.decode_indices(pcds_indices)
        generated_pcds = denormalize_points(generated_pcds_norm, xyz_min.to(device), xyz_max.to(device))[0]

    generated_text = text_codec.decode(generated_text_tokens)
    target_text = text_codec.decode(text_target[sample_id]["token_ids"])
    input_image = load_rgb(Path(first["current_image"]), args.image_size)
    target_image = load_rgb(Path(first["subgoal_image"]), args.image_size)
    target_pcds = torch.from_numpy(
        subsample_points(load_points(Path(first["subgoal_pcds"])), args.pcds_points).astype(np.float32)
    )

    text_path = output_dir / "generated_sub_instruction_autoregressive.txt"
    image_path = output_dir / "generated_subgoal_image_autoregressive.png"
    pcds_path = output_dir / "generated_subgoal_pcds_autoregressive.npy"
    preview_path = output_dir / "kyvo_autoregressive_inference_preview.png"
    result_path = output_dir / "kyvo_autoregressive_inference_result.json"

    text_path.write_text(generated_text, encoding="utf-8")
    save_rgb_tensor(generated_image, image_path)
    np.save(pcds_path, generated_pcds.detach().cpu().numpy())

    fig = plt.figure(figsize=(13, 7))
    ax0 = fig.add_subplot(231)
    ax1 = fig.add_subplot(232)
    ax2 = fig.add_subplot(233)
    ax3 = fig.add_subplot(234, projection="3d")
    ax4 = fig.add_subplot(235, projection="3d")
    ax5 = fig.add_subplot(236)
    ax0.imshow(input_image.permute(1, 2, 0).numpy())
    ax0.set_title("input current image")
    ax0.axis("off")
    ax1.imshow(target_image.permute(1, 2, 0).numpy())
    ax1.set_title("target subgoal image")
    ax1.axis("off")
    ax2.imshow(generated_image.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy())
    ax2.set_title("AR generated image")
    ax2.axis("off")
    target_np = target_pcds.detach().cpu().numpy()
    pred_np = generated_pcds.detach().cpu().numpy()
    plot_camera_frame_pcds(ax3, target_np, "target PCDS")
    plot_camera_frame_pcds(ax4, pred_np, "AR generated PCDS", color="tab:orange")
    ax5.text(
        0.0,
        0.95,
        "target sub instruction:\n"
        f"{target_text}\n\n"
        "autoregressive predicted sub instruction:\n"
        f"{generated_text if generated_text else '<empty>'}\n\n"
        f"forced structure events: {len(forced_events)}",
        va="top",
        fontsize=9,
    )
    ax5.axis("off")
    fig.tight_layout()
    fig.savefig(preview_path, dpi=160)
    plt.close(fig)

    result = {
        "mode": "prefix_only_constrained_autoregressive",
        "uses_target_tokens_as_input": False,
        "limitation": "Tiny model and 5 demo samples only; quality is not meaningful. Token ranges are constrained per output section for decodable multimodal output.",
        "sample_id": sample_id,
        "target_sub_instruction": target_text,
        "predicted_sub_instruction": generated_text,
        "generated_token_counts": {
            "text": len(generated_text_tokens),
            "image": len(generated_image_tokens),
            "pcds": len(generated_pcds_tokens),
            "total_new_tokens_including_forced_delimiters": len(generated) - len(prefix),
        },
        "text_tokenizer": text_codec.summary(),
        "expected_token_counts": {
            "image": expected_image_tokens,
            "pcds": expected_pcds_tokens,
        },
        "forced_events": forced_events,
        "generated_sub_instruction_txt": str(text_path.resolve()),
        "generated_subgoal_image": str(image_path.resolve()),
        "generated_subgoal_pcds": str(pcds_path.resolve()),
        "preview": str(preview_path.resolve()),
        "result_json": str(result_path.resolve()),
        "first_80_generated_tokens_after_prefix": generated[len(prefix) : len(prefix) + 80],
    }
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def run_teacher_forced_inference_preview(
    kyvo_model: nn.Module,
    samples: List[Dict[str, object]],
    image_model: TinyImageVQVAE,
    pcds_model: TinyPCDSVQVAE,
    xyz_min: torch.Tensor,
    xyz_max: torch.Tensor,
    pretokenized_dir: Path,
    output_dir: Path,
    args: argparse.Namespace,
    text_codec: TextCodec,
    device: torch.device,
) -> Dict[str, object]:
    """Save a smoke inference preview from KYVO logits at target positions.

    This uses the full sequence for one forward pass and argmaxes the target positions.
    It is intentionally labeled teacher-forced because it checks output format without the
    cost of slow CPU autoregressive generation.
    """

    dataset = load_kyvo_dataset(pretokenized_dir, args.image_token_offset)
    sample = dataset[0]
    batch = pad_batch([sample], device)

    kyvo_model.eval()
    with torch.no_grad():
        logits = kyvo_model(batch["tokens"])
        predicted_next = logits[:, :-1, :].argmax(dim=-1)[0].detach().cpu().int().tolist()

    shifted_labels = batch["labels"][0, 1:].detach().cpu().int().tolist()
    valid_positions = [idx for idx, label in enumerate(shifted_labels) if label != -100]
    target_tokens = [shifted_labels[idx] for idx in valid_positions]
    predicted_tokens = [predicted_next[idx] for idx in valid_positions]

    target_boimg_idx = target_tokens.index(BOIMG)
    target_eoimg_idx = target_tokens.index(EOIMG)
    target_eos_idx = target_tokens.index(EOS) if EOS in target_tokens else len(target_tokens)

    predicted_text_tokens = predicted_tokens[:target_boimg_idx]
    predicted_image_tokens = predicted_tokens[target_boimg_idx + 1 : target_eoimg_idx]
    predicted_pcds_tokens = predicted_tokens[target_eoimg_idx + 1 : target_eos_idx]

    target_text_tokens = target_tokens[:target_boimg_idx]
    target_image_tokens = target_tokens[target_boimg_idx + 1 : target_eoimg_idx]
    target_pcds_tokens = target_tokens[target_eoimg_idx + 1 : target_eos_idx]

    latent_hw = args.image_size // args.image_downsample_factor
    expected_image_tokens = latent_hw * latent_hw
    image_indices = sanitize_image_indices(
        predicted_image_tokens,
        args.image_token_offset,
        args.image_codebook_size,
        expected_image_tokens,
    ).view(1, latent_hw, latent_hw).to(device)
    pcds_indices = sanitize_pcds_indices(
        predicted_pcds_tokens,
        args.three_d_token_start,
        args.pcds_codebook_size,
        args.pcds_points,
    ).view(1, args.pcds_points).to(device)

    with torch.no_grad():
        generated_image = image_model.decode_indices(image_indices)[0]
        generated_pcds_norm = pcds_model.decode_indices(pcds_indices)
        generated_pcds = denormalize_points(generated_pcds_norm, xyz_min.to(device), xyz_max.to(device))[0]

    first = samples[0]
    input_image = load_rgb(Path(first["current_image"]), args.image_size)
    target_image = load_rgb(Path(first["subgoal_image"]), args.image_size)
    target_pcds = torch.from_numpy(
        subsample_points(load_points(Path(first["subgoal_pcds"])), args.pcds_points).astype(np.float32)
    )

    generated_text = text_codec.decode(predicted_text_tokens)
    target_text = text_codec.decode(target_text_tokens)

    generated_image_path = output_dir / "generated_subgoal_image_teacher_forced.png"
    generated_pcds_path = output_dir / "generated_subgoal_pcds_teacher_forced.npy"
    generated_text_path = output_dir / "generated_sub_instruction_teacher_forced.txt"
    preview_path = output_dir / "kyvo_teacher_forced_inference_preview.png"
    result_path = output_dir / "kyvo_teacher_forced_inference_result.json"

    save_rgb_tensor(generated_image, generated_image_path)
    np.save(generated_pcds_path, generated_pcds.detach().cpu().numpy())
    generated_text_path.write_text(generated_text, encoding="utf-8")

    fig = plt.figure(figsize=(13, 7))
    ax0 = fig.add_subplot(231)
    ax1 = fig.add_subplot(232)
    ax2 = fig.add_subplot(233)
    ax3 = fig.add_subplot(234, projection="3d")
    ax4 = fig.add_subplot(235, projection="3d")
    ax5 = fig.add_subplot(236)
    ax0.imshow(input_image.permute(1, 2, 0).numpy())
    ax0.set_title("input current image")
    ax0.axis("off")
    ax1.imshow(target_image.permute(1, 2, 0).numpy())
    ax1.set_title("target subgoal image")
    ax1.axis("off")
    ax2.imshow(generated_image.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy())
    ax2.set_title("KYVO argmax image")
    ax2.axis("off")
    target_np = target_pcds.detach().cpu().numpy()
    pred_np = generated_pcds.detach().cpu().numpy()
    plot_camera_frame_pcds(ax3, target_np, "target PCDS")
    plot_camera_frame_pcds(ax4, pred_np, "KYVO argmax PCDS", color="tab:orange")
    ax5.text(
        0.0,
        0.95,
        "target sub instruction:\n"
        f"{target_text}\n\n"
        "predicted sub instruction:\n"
        f"{generated_text if generated_text else '<empty/invalid text tokens>'}\n\n"
        "mode: teacher-forced argmax smoke",
        va="top",
        fontsize=9,
    )
    ax5.axis("off")
    fig.tight_layout()
    fig.savefig(preview_path, dpi=160)
    plt.close(fig)

    result = {
        "mode": "teacher_forced_argmax_smoke",
        "limitation": "진짜 autoregressive generation이 아니라, full sequence forward의 target positions argmax로 출력 형식만 확인합니다.",
        "target_sub_instruction": target_text,
        "predicted_sub_instruction": generated_text,
        "target_token_counts": {
            "text": len(target_text_tokens),
            "image": len(target_image_tokens),
            "pcds": len(target_pcds_tokens),
        },
        "predicted_token_counts": {
            "text": len(predicted_text_tokens),
            "image": len(predicted_image_tokens),
            "pcds": len(predicted_pcds_tokens),
        },
        "text_tokenizer": text_codec.summary(),
        "generated_sub_instruction_txt": str(generated_text_path.resolve()),
        "generated_subgoal_image": str(generated_image_path.resolve()),
        "generated_subgoal_pcds": str(generated_pcds_path.resolve()),
        "preview": str(preview_path.resolve()),
        "first_80_predicted_tokens": predicted_tokens[:80],
        "first_80_target_tokens": target_tokens[:80],
    }
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["result_json"] = str(result_path.resolve())
    return result


def save_io_preview(
    samples: List[Dict[str, object]],
    image_model: TinyImageVQVAE,
    pcds_model: TinyPCDSVQVAE,
    xyz_min: torch.Tensor,
    xyz_max: torch.Tensor,
    output_dir: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> str:
    sample = samples[0]
    with torch.no_grad():
        current = load_rgb(Path(sample["current_image"]), args.image_size).unsqueeze(0).to(device)
        subgoal = load_rgb(Path(sample["subgoal_image"]), args.image_size).unsqueeze(0).to(device)
        subgoal_recon = image_model.decode_indices(image_model.encode(subgoal))[0]

        raw_points = torch.from_numpy(
            subsample_points(load_points(Path(sample["subgoal_pcds"])), args.pcds_points).astype(np.float32)
        ).unsqueeze(0).to(device)
        denom = torch.clamp(xyz_max.to(device) - xyz_min.to(device), min=1e-6)
        norm_points = (raw_points - xyz_min.to(device)) / denom
        pcd_recon = denormalize_points(pcds_model.decode_indices(pcds_model.encode(norm_points)), xyz_min.to(device), xyz_max.to(device))

    preview_path = output_dir / "subgoal_io_tokenizer_preview.png"
    fig = plt.figure(figsize=(13, 7))
    ax0 = fig.add_subplot(231)
    ax1 = fig.add_subplot(232)
    ax2 = fig.add_subplot(233)
    ax3 = fig.add_subplot(234, projection="3d")
    ax4 = fig.add_subplot(235, projection="3d")
    ax5 = fig.add_subplot(236)

    ax0.imshow(current[0].detach().cpu().permute(1, 2, 0).numpy())
    ax0.set_title("input current image")
    ax0.axis("off")
    ax1.imshow(subgoal[0].detach().cpu().permute(1, 2, 0).numpy())
    ax1.set_title("target subgoal image")
    ax1.axis("off")
    ax2.imshow(subgoal_recon.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy())
    ax2.set_title("image VQ recon")
    ax2.axis("off")

    target_np = raw_points[0].detach().cpu().numpy()
    recon_np = pcd_recon[0].detach().cpu().numpy()
    plot_camera_frame_pcds(ax3, target_np, "target subgoal PCDS")
    plot_camera_frame_pcds(ax4, recon_np, "PCDS VQ recon", color="tab:orange")
    ax5.text(
        0.0,
        0.95,
        "main instruction:\n"
        f"{sample['main_instruction']}\n\n"
        "previous sub instruction:\n"
        f"{sample['previous_sub_instruction']}\n\n"
        "target next sub instruction:\n"
        f"{sample['target_sub_instruction']}",
        va="top",
        fontsize=9,
    )
    ax5.axis("off")
    fig.tight_layout()
    fig.savefig(preview_path, dpi=160)
    plt.close(fig)
    return str(preview_path.resolve())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_root", default=".")
    parser.add_argument(
        "--final_pipeline_dir",
        default=None,
        help="Use data/final_pipeline style ep01_final.json instead of the older episode.json layout.",
    )
    parser.add_argument("--pcd_variant", choices=["jbf", "raw"], default="jbf")
    parser.add_argument("--episode_dir", default="data/data/sample_ep01_spoon")
    parser.add_argument("--processed_episode_dir", default="data/data/processed/bridge_subset_3d/episode_000001")
    parser.add_argument("--output_dir", default="robot_spatial_data/bridge_spoon_end_to_end_vq_kyvo_autoreg_smoke")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--image_downsample_factor", type=int, default=16)
    parser.add_argument("--image_codebook_size", type=int, default=64)
    parser.add_argument("--image_code_dim", type=int, default=16)
    parser.add_argument("--image_epochs", type=int, default=30)
    parser.add_argument("--image_lr", type=float, default=2e-3)
    parser.add_argument("--pcds_points", type=int, default=128)
    parser.add_argument("--pcds_codebook_size", type=int, default=64)
    parser.add_argument("--pcds_code_dim", type=int, default=16)
    parser.add_argument("--pcds_epochs", type=int, default=60)
    parser.add_argument("--pcds_lr", type=float, default=2e-3)
    parser.add_argument("--max_text_len", type=int, default=192)
    parser.add_argument(
        "--text_tokenizer_mode",
        choices=["auto", "llama", "byte"],
        default="auto",
        help="Use Llama tokenizer when available; byte mode is only a fallback smoke path.",
    )
    parser.add_argument(
        "--llama_tokenizer_path",
        type=str,
        default="./llama-3-models/Llama3.2-1B-Instruct/original/tokenizer.model",
    )
    parser.add_argument("--base_vocab_size", type=int, default=128256)
    parser.add_argument("--added_tokens_offset", type=int, default=128256)
    parser.add_argument("--three_d_token_start", type=int, default=128256)
    parser.add_argument("--image_token_offset", type=int, default=129471)
    parser.add_argument("--kyvo_layers", type=int, default=2)
    parser.add_argument("--kyvo_heads", type=int, default=4)
    parser.add_argument("--kyvo_embed_dim", type=int, default=64)
    parser.add_argument("--kyvo_intermediate_dim", type=int, default=128)
    parser.add_argument("--kyvo_max_seq_len", type=int, default=1024)
    parser.add_argument("--kyvo_steps", type=int, default=30)
    parser.add_argument("--kyvo_batch_size", type=int, default=1)
    parser.add_argument("--kyvo_lr", type=float, default=1e-3)
    parser.add_argument("--gen_text_max_tokens", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    add_kyvo_paths(repo_root)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    text_codec = build_text_codec(args, repo_root)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.final_pipeline_dir:
        samples = make_final_pipeline_samples(Path(args.final_pipeline_dir), args.pcd_variant)
        source_layout = "final_pipeline"
    else:
        samples = make_episode_samples(Path(args.episode_dir), Path(args.processed_episode_dir))
        source_layout = "legacy_episode_json"

    image_paths = []
    for sample in samples:
        image_paths.append(Path(sample["current_image"]))
        image_paths.append(Path(sample["subgoal_image"]))
    # Keep ordering stable while removing duplicates.
    image_paths = list(dict.fromkeys(image_paths))
    pcds_paths = [Path(sample["subgoal_pcds"]) for sample in samples]

    image_model, image_summary = train_image_vqvae(
        image_paths,
        output_dir,
        args.image_size,
        args.image_downsample_factor,
        args.image_codebook_size,
        args.image_code_dim,
        args.image_epochs,
        args.image_lr,
        device,
    )
    pcds_model, pcds_summary, xyz_min, xyz_max = train_pcds_vqvae(
        pcds_paths,
        output_dir,
        args.pcds_points,
        args.pcds_codebook_size,
        args.pcds_code_dim,
        args.pcds_epochs,
        args.pcds_lr,
        device,
    )
    pretokenized_summary = build_kyvo_pretokenized_from_vq(
        samples,
        output_dir,
        image_model,
        pcds_model,
        xyz_min,
        xyz_max,
        args,
        text_codec,
        device,
    )
    kyvo_model, kyvo_summary = train_tiny_kyvo(
        Path(pretokenized_summary["dir"]),
        Path(image_summary["codebook"]),
        output_dir,
        args,
        device,
    )
    inference_summary = run_constrained_autoregressive_inference(
        kyvo_model,
        samples,
        image_model,
        pcds_model,
        xyz_min,
        xyz_max,
        Path(pretokenized_summary["dir"]),
        output_dir,
        args,
        text_codec,
        device,
    )
    io_preview = save_io_preview(
        samples,
        image_model,
        pcds_model,
        xyz_min,
        xyz_max,
        output_dir,
        args,
        device,
    )

    summary = {
        "verdict": "end-to-end tokenizer + KYVO smoke completed",
        "limitation": "Demo 데이터 5개 subgoal만 사용했으므로 품질 평가는 불가능하고, 실행/형식 검증용입니다.",
        "source_episode_dir": str(Path(args.episode_dir).resolve()),
        "limitation_readable": "Demo data has only 5 subgoals, so this is for execution and format validation rather than quality evaluation.",
        "source_processed_episode_dir": str(Path(args.processed_episode_dir).resolve()),
        "source_layout": source_layout,
        "final_pipeline_dir": str(Path(args.final_pipeline_dir).resolve()) if args.final_pipeline_dir else None,
        "pcd_variant": args.pcd_variant if args.final_pipeline_dir else None,
        "output_dir": str(output_dir.resolve()),
        "num_samples": len(samples),
        "text_tokenizer": text_codec.summary(),
        "image_vqvae": image_summary,
        "pcds_vqvae": pcds_summary,
        "kyvo_pretokenized": pretokenized_summary,
        "kyvo_train": kyvo_summary,
        "kyvo_autoregressive_inference": inference_summary,
        "io_preview": io_preview,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
