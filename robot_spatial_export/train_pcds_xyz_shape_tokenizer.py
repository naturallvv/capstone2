import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def read_jsonl(path):
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def resolve_pcds_path(manifest_path, row):
    pcds_path = Path(row["pcds_path"])
    if pcds_path.is_absolute():
        return pcds_path
    return Path(manifest_path).resolve().parent / pcds_path


def resize_points(points, num_points, rng):
    if len(points) == num_points:
        return points
    replace = len(points) < num_points
    indices = rng.choice(len(points), size=num_points, replace=replace)
    return points[indices]


class PCDSManifestDataset(Dataset):
    def __init__(self, manifest_paths, num_points, seed=0, max_samples=None):
        self.rows = []
        for manifest_path in manifest_paths:
            manifest_path = Path(manifest_path).resolve()
            for row in read_jsonl(manifest_path):
                row = dict(row)
                row["_manifest_path"] = str(manifest_path)
                row["_pcds_abs_path"] = str(resolve_pcds_path(manifest_path, row))
                self.rows.append(row)
        if max_samples is not None:
            self.rows = self.rows[: int(max_samples)]
        if not self.rows:
            raise ValueError("No rows were loaded from the provided manifest files.")
        self.num_points = int(num_points)
        self.seed = int(seed)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        with np.load(row["_pcds_abs_path"]) as data:
            points = np.asarray(data["points"], dtype=np.float32)
        points = points[:, :3]
        rng = np.random.default_rng(self.seed + idx)
        points = resize_points(points, self.num_points, rng).astype(np.float32)
        return {
            "points": torch.from_numpy(points),
            "sample_id": row.get("sample_id", str(idx)),
            "category": row.get("category", "unknown"),
            "source_path": row["_pcds_abs_path"],
        }


def gather_by_index(values, indices):
    batch = values.shape[0]
    batch_indices = torch.arange(batch, device=values.device).view(batch, 1, 1)
    batch_indices = batch_indices.expand_as(indices)
    return values[batch_indices, indices]


def gather_centers(values, indices):
    batch = values.shape[0]
    batch_indices = torch.arange(batch, device=values.device).view(batch, 1)
    batch_indices = batch_indices.expand_as(indices)
    return values[batch_indices, indices]


def gather_patch_order(values, order):
    view_shape = [order.shape[0], order.shape[1]] + [1] * (values.dim() - 2)
    index = order.view(*view_shape).expand_as(values)
    return torch.gather(values, dim=1, index=index)


def farthest_point_sample(xyz, num_centers):
    batch, num_points, _ = xyz.shape
    centroids = torch.zeros(batch, num_centers, dtype=torch.long, device=xyz.device)
    distances = torch.full((batch, num_points), 1e10, device=xyz.device)
    centroid = torch.norm(xyz - xyz.mean(dim=1, keepdim=True), dim=-1).argmax(dim=1)
    batch_indices = torch.arange(batch, device=xyz.device)
    for center_idx in range(num_centers):
        centroids[:, center_idx] = centroid
        centroid_xyz = xyz[batch_indices, centroid].view(batch, 1, 3)
        dist = ((xyz - centroid_xyz) ** 2).sum(dim=-1)
        distances = torch.minimum(distances, dist)
        centroid = distances.argmax(dim=1)
    return centroids


def make_local_patches(points, num_patches, patch_size):
    center_indices = farthest_point_sample(points, num_patches)
    centers = gather_centers(points, center_indices)
    dists = torch.cdist(centers, points, p=2)
    knn_indices = dists.topk(k=patch_size, dim=-1, largest=False).indices
    patches = gather_by_index(points, knn_indices)
    patches_local = patches - centers.unsqueeze(2)
    return patches, patches_local, centers, center_indices, knn_indices


def quantize_centers(centers, coord_min, coord_max, xyz_bins):
    coord_min = torch.as_tensor(coord_min, dtype=centers.dtype, device=centers.device)
    coord_max = torch.as_tensor(coord_max, dtype=centers.dtype, device=centers.device)
    span = torch.clamp(coord_max - coord_min, min=1e-6)
    normalized = (centers - coord_min) / span
    token_ids = torch.floor(normalized * xyz_bins).long().clamp(0, xyz_bins - 1)
    decoded = coord_min + (token_ids.to(centers.dtype) + 0.5) * span / xyz_bins
    linear = (
        token_ids[:, :, 0] * xyz_bins * xyz_bins
        + token_ids[:, :, 1] * xyz_bins
        + token_ids[:, :, 2]
    )
    clipped = ((centers < coord_min) | (centers > coord_max)).any(dim=-1)
    return token_ids, decoded, linear, clipped


def dequantize_centers(token_ids, coord_min, coord_max, xyz_bins):
    coord_min = torch.as_tensor(coord_min, dtype=torch.float32, device=token_ids.device)
    coord_max = torch.as_tensor(coord_max, dtype=torch.float32, device=token_ids.device)
    span = torch.clamp(coord_max - coord_min, min=1e-6)
    return coord_min + (token_ids.float() + 0.5) * span / xyz_bins


class XYZShapeVQTokenizer(nn.Module):
    def __init__(
        self,
        num_points=1024,
        num_patches=64,
        patch_size=16,
        hidden_dim=256,
        latent_dim=128,
        codebook_size=512,
        xyz_bins=32,
        coord_min=(-0.8, -0.8, -0.1),
        coord_max=(0.8, 0.8, 0.8),
    ):
        super().__init__()
        self.num_points = int(num_points)
        self.input_dim = 3
        self.num_patches = int(num_patches)
        self.patch_size = int(patch_size)
        self.hidden_dim = int(hidden_dim)
        self.latent_dim = int(latent_dim)
        self.codebook_size = int(codebook_size)
        self.xyz_bins = int(xyz_bins)
        self.coord_min = tuple(float(x) for x in coord_min)
        self.coord_max = tuple(float(x) for x in coord_max)

        self.point_encoder = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.codebook = nn.Embedding(codebook_size, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, patch_size * self.input_dim),
        )
        nn.init.uniform_(self.codebook.weight, -1.0 / self.codebook_size, 1.0 / self.codebook_size)

    def encode_patches(self, patches_local):
        features = self.point_encoder(patches_local)
        return features.max(dim=2).values

    def encode_points(self, points):
        target, target_local, centers, center_indices, knn_indices = make_local_patches(
            points,
            self.num_patches,
            self.patch_size,
        )
        center_ids, centers_q, center_linear, clipped = quantize_centers(
            centers,
            self.coord_min,
            self.coord_max,
            self.xyz_bins,
        )
        order = center_linear.argsort(dim=1)
        target = gather_patch_order(target, order)
        target_local = gather_patch_order(target_local, order)
        centers = gather_patch_order(centers, order)
        centers_q = gather_patch_order(centers_q, order)
        center_ids = gather_patch_order(center_ids, order)
        center_linear = torch.gather(center_linear, dim=1, index=order)
        clipped = torch.gather(clipped, dim=1, index=order)
        center_indices = torch.gather(center_indices, dim=1, index=order)

        latents = self.encode_patches(target_local)
        return {
            "latents": latents,
            "target": target,
            "target_local": target_local,
            "centers": centers,
            "centers_q": centers_q,
            "center_ids": center_ids,
            "center_linear": center_linear,
            "center_clipped": clipped,
            "center_indices": center_indices,
            "knn_indices": knn_indices,
        }

    def quantize_shapes(self, latents):
        flat_latents = latents.reshape(-1, self.latent_dim)
        distances = (
            flat_latents.pow(2).sum(dim=1, keepdim=True)
            - 2 * flat_latents @ self.codebook.weight.t()
            + self.codebook.weight.pow(2).sum(dim=1).unsqueeze(0)
        )
        shape_ids = distances.argmin(dim=1)
        quantized = self.codebook(shape_ids).reshape_as(latents)
        quantized_st = latents + (quantized - latents).detach()
        return quantized, quantized_st, shape_ids.reshape(latents.shape[0], latents.shape[1])

    def decode_shape_latents(self, latents, center_ids):
        local = self.decoder(latents).reshape(
            latents.shape[0],
            self.num_patches,
            self.patch_size,
            self.input_dim,
        )
        centers_q = dequantize_centers(
            center_ids,
            self.coord_min,
            self.coord_max,
            self.xyz_bins,
        ).to(local.dtype)
        recon = local + centers_q.unsqueeze(2)
        return recon, local, centers_q

    def decode_tokens(self, shape_ids, center_ids):
        quantized = self.codebook(shape_ids)
        return self.decode_shape_latents(quantized, center_ids)

    def forward(self, points):
        encoded = self.encode_points(points)
        quantized, quantized_st, shape_ids = self.quantize_shapes(encoded["latents"])
        recon, recon_local, centers_q = self.decode_shape_latents(
            quantized_st,
            encoded["center_ids"],
        )
        return {
            **encoded,
            "shape_ids": shape_ids,
            "quantized": quantized,
            "recon": recon,
            "recon_local": recon_local,
            "decoded_centers_q": centers_q,
        }


@dataclass
class TrainConfig:
    manifests: list
    output_dir: str
    num_points: int = 1024
    num_patches: int = 64
    patch_size: int = 16
    codebook_size: int = 512
    xyz_bins: int = 32
    coord_min: tuple = (-0.8, -0.8, -0.1)
    coord_max: tuple = (0.8, 0.8, 0.8)
    hidden_dim: int = 256
    latent_dim: int = 128
    batch_size: int = 16
    pretrain_epochs: int = 5
    epochs: int = 10
    lr: float = 1e-4
    beta: float = 0.25
    vq_weight: float = 0.1
    train_split: float = 0.9
    seed: int = 0
    device: str = "auto"
    num_workers: int = 0
    preview_count: int = 6
    init_codebook_batches: int = 16
    max_samples: int = None
    auto_bounds: bool = False
    bounds_margin: float = 0.02


def split_dataset(dataset, train_split, seed):
    indices = list(range(len(dataset)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    train_count = max(1, int(len(indices) * train_split))
    if train_count >= len(indices):
        train_count = len(indices) - 1
    return Subset(dataset, indices[:train_count]), Subset(dataset, indices[train_count:])


def choose_device(device):
    if device != "auto":
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_bounds(dataset, margin):
    mins = []
    maxs = []
    for idx in range(len(dataset)):
        points = dataset[idx]["points"].numpy()
        mins.append(points.min(axis=0))
        maxs.append(points.max(axis=0))
    coord_min = np.stack(mins).min(axis=0) - float(margin)
    coord_max = np.stack(maxs).max(axis=0) + float(margin)
    return tuple(coord_min.tolist()), tuple(coord_max.tolist())


def patch_chamfer_loss(pred_xyz, target_xyz):
    batch, patches, patch_size, _ = pred_xyz.shape
    pred = pred_xyz.reshape(batch * patches, patch_size, 3)
    target = target_xyz.reshape(batch * patches, patch_size, 3)
    dists = torch.cdist(pred, target, p=2)
    return dists.min(dim=2).values.mean() + dists.min(dim=1).values.mean()


def make_metrics(model, out):
    shape_counts = torch.bincount(out["shape_ids"].reshape(-1), minlength=model.codebook_size).float()
    center_counts = torch.bincount(
        out["center_linear"].reshape(-1),
        minlength=model.xyz_bins ** 3,
    ).float()
    return {
        "shape_codebook_used": int((shape_counts > 0).sum().item()),
        "shape_codebook_usage_ratio": float(((shape_counts > 0).sum() / model.codebook_size).item()),
        "center_bins_used": int((center_counts > 0).sum().item()),
        "center_bins_usage_ratio": float(((center_counts > 0).sum() / (model.xyz_bins ** 3)).item()),
        "center_clip_ratio": float(out["center_clipped"].float().mean().item()),
    }


def batch_loss(model, points, beta, vq_weight):
    out = model(points)
    recon_loss = patch_chamfer_loss(out["recon"], out["target"])
    center_loss = F.mse_loss(out["centers_q"], out["centers"])
    codebook_loss = F.mse_loss(out["quantized"], out["latents"].detach())
    commitment_loss = F.mse_loss(out["latents"], out["quantized"].detach())
    vq_loss = codebook_loss + beta * commitment_loss
    loss = recon_loss + center_loss + vq_weight * vq_loss
    metrics = {
        "loss": float(loss.detach().cpu()),
        "recon_loss": float(recon_loss.detach().cpu()),
        "center_loss": float(center_loss.detach().cpu()),
        "vq_loss": float(vq_loss.detach().cpu()),
    }
    metrics.update(make_metrics(model, out))
    return loss, metrics


def autoencoder_loss(model, points):
    encoded = model.encode_points(points)
    recon, _, _ = model.decode_shape_latents(encoded["latents"], encoded["center_ids"])
    recon_loss = patch_chamfer_loss(recon, encoded["target"])
    center_loss = F.mse_loss(encoded["centers_q"], encoded["centers"])
    loss = recon_loss + center_loss
    return loss, {
        "loss": float(loss.detach().cpu()),
        "recon_loss": float(recon_loss.detach().cpu()),
        "center_loss": float(center_loss.detach().cpu()),
        "center_clip_ratio": float(encoded["center_clipped"].float().mean().item()),
    }


def run_epoch(model, loader, optimizer, device, config, pretrain=False):
    model.train()
    totals = {}
    batches = 0
    for batch in loader:
        points = batch["points"].to(device)
        optimizer.zero_grad(set_to_none=True)
        if pretrain:
            loss, metrics = autoencoder_loss(model, points)
        else:
            loss, metrics = batch_loss(model, points, config.beta, config.vq_weight)
        loss.backward()
        optimizer.step()
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + float(value)
        batches += 1
    return {key: value / max(1, batches) for key, value in totals.items()}


@torch.no_grad()
def eval_epoch(model, loader, device, config, pretrain=False):
    model.eval()
    totals = {}
    batches = 0
    for batch in loader:
        points = batch["points"].to(device)
        if pretrain:
            loss, metrics = autoencoder_loss(model, points)
        else:
            loss, metrics = batch_loss(model, points, config.beta, config.vq_weight)
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + float(value)
        batches += 1
    return {key: value / max(1, batches) for key, value in totals.items()}


@torch.no_grad()
def init_codebook_from_data(model, loader, device, max_batches, seed):
    latents = []
    model.eval()
    for batch_idx, batch in enumerate(loader):
        if batch_idx >= max_batches:
            break
        encoded = model.encode_points(batch["points"].to(device))
        latents.append(encoded["latents"].reshape(-1, model.latent_dim).detach().cpu())
    if not latents:
        return
    latents = torch.cat(latents, dim=0)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if len(latents) < model.codebook_size:
        indices = torch.randint(len(latents), (model.codebook_size,), generator=generator)
    else:
        indices = torch.randperm(len(latents), generator=generator)[: model.codebook_size]
    model.codebook.weight.copy_(latents[indices].to(device))


def set_equal_3d_axes(ax, points):
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    centers = (mins + maxs) / 2
    radius = max(float((maxs - mins).max()) / 2, 1e-4)
    ax.set_xlim(centers[0] - radius, centers[0] + radius)
    ax.set_ylim(centers[1] - radius, centers[1] + radius)
    ax.set_zlim(centers[2] - radius, centers[2] + radius)


@torch.no_grad()
def save_preview(model, dataset, output_dir, device, count):
    model.eval()
    count = min(count, len(dataset))
    fig = plt.figure(figsize=(8, 4 * count))
    token_preview = []
    for idx in range(count):
        sample = dataset[idx]
        points = sample["points"].unsqueeze(0).to(device)
        out = model(points)
        recon = out["recon"][0].reshape(-1, 3).detach().cpu().numpy()
        target = out["target"][0].reshape(-1, 3).detach().cpu().numpy()
        center_ids = out["center_ids"][0].detach().cpu().numpy().astype(int)
        shape_ids = out["shape_ids"][0].detach().cpu().numpy().astype(int)
        sequence = []
        for patch_idx in range(len(shape_ids)):
            sequence.extend(
                [
                    int(center_ids[patch_idx, 0]),
                    int(center_ids[patch_idx, 1]),
                    int(center_ids[patch_idx, 2]),
                    int(shape_ids[patch_idx]),
                ]
            )
        token_preview.append(
            {
                "sample_id": sample["sample_id"],
                "category": sample["category"],
                "center_xyz_token_ids": center_ids.tolist(),
                "shape_token_ids": shape_ids.tolist(),
                "interleaved_xyz_shape_sequence": sequence,
            }
        )

        ax1 = fig.add_subplot(count, 2, idx * 2 + 1, projection="3d")
        ax2 = fig.add_subplot(count, 2, idx * 2 + 2, projection="3d")
        ax1.scatter(target[:, 0], target[:, 1], target[:, 2], s=2, c="gray", alpha=0.65)
        ax2.scatter(recon[:, 0], recon[:, 1], recon[:, 2], s=2, c=recon[:, 2], cmap="viridis", alpha=0.75)
        ax1.set_title(f"{sample['sample_id']} target")
        ax2.set_title(f"{sample['sample_id']} xyz+shape token reconstruction")
        for ax, pts in [(ax1, target), (ax2, recon)]:
            set_equal_3d_axes(ax, pts)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_zlabel("z")
    fig.tight_layout()
    fig.savefig(output_dir / "reconstruction_preview.png", dpi=150)
    plt.close(fig)
    with (output_dir / "token_preview.json").open("w", encoding="utf-8") as f:
        json.dump(token_preview, f, indent=2)


def save_checkpoint(path, model, optimizer, config, epoch, metrics):
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "config": asdict(config),
        "epoch": int(epoch),
        "metrics": metrics,
        "format": "xyz_center_tokens_plus_shape_vq_tokens",
        "token_schema": {
            "per_patch": ["x_bin", "y_bin", "z_bin", "shape_id"],
            "xyz_bins": config.xyz_bins,
            "shape_codebook_size": config.codebook_size,
            "num_patches": config.num_patches,
            "patch_size": config.patch_size,
        },
    }
    torch.save(checkpoint, path)


def train(config):
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    dataset = PCDSManifestDataset(
        config.manifests,
        config.num_points,
        seed=config.seed,
        max_samples=config.max_samples,
    )
    if config.auto_bounds:
        coord_min, coord_max = compute_bounds(dataset, config.bounds_margin)
        config.coord_min = coord_min
        config.coord_max = coord_max

    train_set, val_set = split_dataset(dataset, config.train_split, config.seed)
    train_loader = DataLoader(
        train_set,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )

    device = choose_device(config.device)
    model = XYZShapeVQTokenizer(
        num_points=config.num_points,
        num_patches=config.num_patches,
        patch_size=config.patch_size,
        hidden_dim=config.hidden_dim,
        latent_dim=config.latent_dim,
        codebook_size=config.codebook_size,
        xyz_bins=config.xyz_bins,
        coord_min=config.coord_min,
        coord_max=config.coord_max,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)

    log_path = output_dir / "train_log.jsonl"
    best_val = math.inf
    best_record = None

    with log_path.open("w", encoding="utf-8") as log_f:
        for epoch in range(1, config.pretrain_epochs + 1):
            train_metrics = run_epoch(model, train_loader, optimizer, device, config, pretrain=True)
            val_metrics = eval_epoch(model, val_loader, device, config, pretrain=True)
            record = {
                "stage": "pretrain",
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
            }
            log_f.write(json.dumps(record) + "\n")
            log_f.flush()

        if config.init_codebook_batches > 0:
            init_codebook_from_data(
                model,
                train_loader,
                device,
                config.init_codebook_batches,
                config.seed,
            )

        for epoch in range(1, config.epochs + 1):
            train_metrics = run_epoch(model, train_loader, optimizer, device, config, pretrain=False)
            val_metrics = eval_epoch(model, val_loader, device, config, pretrain=False)
            record = {
                "stage": "vq",
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
            }
            log_f.write(json.dumps(record) + "\n")
            log_f.flush()
            save_checkpoint(output_dir / "checkpoint_last.pt", model, optimizer, config, epoch, record)
            if val_metrics["loss"] < best_val:
                best_val = val_metrics["loss"]
                best_record = record
                save_checkpoint(output_dir / "checkpoint_best.pt", model, optimizer, config, epoch, record)

    best_checkpoint_path = output_dir / "checkpoint_best.pt"
    if best_checkpoint_path.exists():
        best_checkpoint = torch.load(best_checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(best_checkpoint["model"])

    np.save(output_dir / "shape_codebook.npy", model.codebook.weight.detach().cpu().numpy())
    save_preview(model, dataset, output_dir, device, config.preview_count)

    summary = {
        "config": asdict(config),
        "num_samples": len(dataset),
        "train_samples": len(train_set),
        "val_samples": len(val_set),
        "best": best_record,
        "checkpoint_best": str(best_checkpoint_path.resolve()),
        "shape_codebook": str((output_dir / "shape_codebook.npy").resolve()),
        "preview": str((output_dir / "reconstruction_preview.png").resolve()),
        "token_preview": str((output_dir / "token_preview.json").resolve()),
        "schema": {
            "description": "Each PCDS patch is represented by x/y/z center bin tokens plus one VQ shape token.",
            "per_patch": ["x_bin", "y_bin", "z_bin", "shape_id"],
            "sequence_length": config.num_patches * 4,
            "xyz_bins": config.xyz_bins,
            "center_vocab_per_axis": config.xyz_bins,
            "center_linear_vocab_size": config.xyz_bins ** 3,
            "shape_vocab_size": config.codebook_size,
            "coordinate_frame": "use dataset frame; current ManiSkill exports are world frame",
        },
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Train a PCDS tokenizer with explicit XYZ center tokens and VQ shape tokens."
    )
    parser.add_argument("--manifest", nargs="+", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_points", type=int, default=1024)
    parser.add_argument("--num_patches", type=int, default=64)
    parser.add_argument("--patch_size", type=int, default=16)
    parser.add_argument("--codebook_size", type=int, default=512)
    parser.add_argument("--xyz_bins", type=int, default=32)
    parser.add_argument("--coord_min", nargs=3, type=float, default=(-0.8, -0.8, -0.1))
    parser.add_argument("--coord_max", nargs=3, type=float, default=(0.8, 0.8, 0.8))
    parser.add_argument("--auto_bounds", action="store_true")
    parser.add_argument("--bounds_margin", type=float, default=0.02)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--latent_dim", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--pretrain_epochs", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--beta", type=float, default=0.25)
    parser.add_argument("--vq_weight", type=float, default=0.1)
    parser.add_argument("--train_split", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--preview_count", type=int, default=6)
    parser.add_argument("--init_codebook_batches", type=int, default=16)
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()

    config = TrainConfig(
        manifests=[str(Path(path).resolve()) for path in args.manifest],
        output_dir=str(Path(args.output_dir).resolve()),
        num_points=args.num_points,
        num_patches=args.num_patches,
        patch_size=args.patch_size,
        codebook_size=args.codebook_size,
        xyz_bins=args.xyz_bins,
        coord_min=tuple(args.coord_min),
        coord_max=tuple(args.coord_max),
        auto_bounds=args.auto_bounds,
        bounds_margin=args.bounds_margin,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        batch_size=args.batch_size,
        pretrain_epochs=args.pretrain_epochs,
        epochs=args.epochs,
        lr=args.lr,
        beta=args.beta,
        vq_weight=args.vq_weight,
        train_split=args.train_split,
        seed=args.seed,
        device=args.device,
        num_workers=args.num_workers,
        preview_count=args.preview_count,
        init_codebook_batches=args.init_codebook_batches,
        max_samples=args.max_samples,
    )
    summary = train(config)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
