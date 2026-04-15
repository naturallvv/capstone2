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
    def __init__(self, manifest_paths, num_points, seed=0):
        self.rows = []
        for manifest_path in manifest_paths:
            manifest_path = Path(manifest_path).resolve()
            for row in read_jsonl(manifest_path):
                row = dict(row)
                row["_manifest_path"] = str(manifest_path)
                row["_pcds_abs_path"] = str(resolve_pcds_path(manifest_path, row))
                self.rows.append(row)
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
        rng = np.random.default_rng(self.seed + idx)
        points = resize_points(points, self.num_points, rng).astype(np.float32)
        return {
            "points": torch.from_numpy(points),
            "sample_id": row.get("sample_id", str(idx)),
            "category": row.get("category", "unknown"),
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
    xyz = points[:, :, :3]
    center_indices = farthest_point_sample(xyz, num_patches)
    centers = gather_centers(xyz, center_indices)
    dists = torch.cdist(centers, xyz, p=2)
    knn_indices = dists.topk(k=patch_size, dim=-1, largest=False).indices
    patches = gather_by_index(points, knn_indices)
    patches_local = patches.clone()
    patches_local[:, :, :, :3] = patches_local[:, :, :, :3] - centers.unsqueeze(2)
    return patches, patches_local, centers, center_indices, knn_indices


class LocalPatchVQVAE(nn.Module):
    def __init__(
        self,
        num_points=1024,
        input_dim=6,
        num_patches=64,
        patch_size=16,
        hidden_dim=256,
        latent_dim=128,
        codebook_size=512,
        decode_with_centers=True,
    ):
        super().__init__()
        self.num_points = int(num_points)
        self.input_dim = int(input_dim)
        self.num_patches = int(num_patches)
        self.patch_size = int(patch_size)
        self.latent_dim = int(latent_dim)
        self.codebook_size = int(codebook_size)
        self.decode_with_centers = bool(decode_with_centers)

        self.point_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.center_encoder = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.codebook = nn.Embedding(codebook_size, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, patch_size * input_dim),
        )
        self.reset_parameters()

    def reset_parameters(self):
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
        latents = self.encode_patches(target_local)
        if not self.decode_with_centers:
            latents = latents + self.center_encoder(centers)
        return {
            "latents": latents,
            "target": target,
            "target_local": target_local,
            "centers": centers,
            "center_indices": center_indices,
            "knn_indices": knn_indices,
        }

    def quantize(self, latents):
        flat_latents = latents.reshape(-1, self.latent_dim)
        distances = (
            flat_latents.pow(2).sum(dim=1, keepdim=True)
            - 2 * flat_latents @ self.codebook.weight.t()
            + self.codebook.weight.pow(2).sum(dim=1).unsqueeze(0)
        )
        token_ids = distances.argmin(dim=1)
        quantized = self.codebook(token_ids).reshape_as(latents)
        quantized_st = latents + (quantized - latents).detach()
        return quantized, quantized_st, token_ids.reshape(latents.shape[0], latents.shape[1])

    def decode_latents(self, latents, centers):
        decoded = self.decoder(latents).reshape(
            latents.shape[0],
            self.num_patches,
            self.patch_size,
            self.input_dim,
        )
        local = decoded.clone()
        if self.decode_with_centers:
            decoded = local.clone()
            decoded[:, :, :, :3] = decoded[:, :, :, :3] + centers.unsqueeze(2)
        return decoded, local

    def decode_tokens(self, token_ids, centers=None):
        quantized = self.codebook(token_ids)
        if centers is None:
            centers = torch.zeros(
                token_ids.shape[0],
                token_ids.shape[1],
                3,
                dtype=quantized.dtype,
                device=quantized.device,
            )
        return self.decode_latents(quantized, centers)

    def forward(self, points):
        encoded = self.encode_points(points)
        quantized, quantized_st, token_ids = self.quantize(encoded["latents"])
        recon, recon_local = self.decode_latents(quantized_st, encoded["centers"])
        return {
            **encoded,
            "recon": recon,
            "recon_local": recon_local,
            "quantized": quantized,
            "token_ids": token_ids,
        }


@dataclass
class TrainConfig:
    manifests: list
    output_dir: str
    num_points: int = 1024
    input_dim: int = 6
    num_patches: int = 64
    patch_size: int = 16
    codebook_size: int = 512
    latent_dim: int = 128
    hidden_dim: int = 256
    batch_size: int = 16
    pretrain_epochs: int = 10
    epochs: int = 10
    lr: float = 1e-4
    beta: float = 0.25
    vq_weight: float = 0.1
    rgb_weight: float = 0.1
    train_split: float = 0.9
    seed: int = 0
    device: str = "auto"
    num_workers: int = 0
    preview_count: int = 6
    init_codebook_batches: int = 16
    decode_with_centers: bool = True


def split_dataset(dataset, train_split, seed):
    indices = list(range(len(dataset)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    split_at = max(1, int(len(indices) * train_split))
    if split_at >= len(indices):
        split_at = max(1, len(indices) - 1)
    return Subset(dataset, indices[:split_at]), Subset(dataset, indices[split_at:])


def patch_chamfer_loss(pred_xyz, target_xyz):
    batch, patches, patch_size, _ = pred_xyz.shape
    pred = pred_xyz.reshape(batch * patches, patch_size, 3)
    target = target_xyz.reshape(batch * patches, patch_size, 3)
    dist2 = ((pred.unsqueeze(2) - target.unsqueeze(1)) ** 2).sum(dim=-1)
    pred_to_target = dist2.min(dim=2).values.mean()
    target_to_pred = dist2.min(dim=1).values.mean()
    return pred_to_target + target_to_pred, dist2


def nearest_rgb_loss(pred_rgb, target_rgb, dist2):
    batch_patches, patch_size, _ = pred_rgb.reshape(-1, pred_rgb.shape[-2], 3).shape
    pred = pred_rgb.reshape(batch_patches, patch_size, 3)
    target = target_rgb.reshape(batch_patches, patch_size, 3)
    nn_indices = dist2.argmin(dim=2)
    gathered = torch.gather(target, 1, nn_indices.unsqueeze(-1).expand(-1, -1, 3))
    return F.mse_loss(pred, gathered)


def reconstruction_loss(recon, target, rgb_weight):
    chamfer, dist2 = patch_chamfer_loss(recon[:, :, :, :3], target[:, :, :, :3])
    if recon.shape[-1] > 3:
        rgb_loss = nearest_rgb_loss(recon[:, :, :, 3:6], target[:, :, :, 3:6], dist2)
    else:
        rgb_loss = torch.zeros((), device=recon.device)
    recon_loss = chamfer + rgb_weight * rgb_loss
    return recon_loss, chamfer, rgb_loss


def batch_loss(model, points, beta, vq_weight, rgb_weight):
    out = model(points)
    recon_loss, chamfer, rgb_loss = reconstruction_loss(out["recon"], out["target"], rgb_weight)
    codebook_loss = F.mse_loss(out["quantized"], out["latents"].detach())
    commitment_loss = F.mse_loss(out["latents"], out["quantized"].detach())
    vq_loss = codebook_loss + beta * commitment_loss
    loss = recon_loss + vq_weight * vq_loss

    tokens = out["token_ids"]
    counts = torch.bincount(tokens.reshape(-1), minlength=model.codebook_size).float()
    probs = counts / counts.sum().clamp_min(1)
    perplexity = torch.exp(-(probs[probs > 0] * probs[probs > 0].log()).sum())
    used_codes = (counts > 0).sum()
    return loss, {
        "loss": loss.detach(),
        "chamfer_loss": chamfer.detach(),
        "rgb_loss": rgb_loss.detach(),
        "recon_loss": recon_loss.detach(),
        "vq_loss": vq_loss.detach(),
        "weighted_vq_loss": (vq_weight * vq_loss).detach(),
        "perplexity": perplexity.detach(),
        "used_codes": used_codes.detach(),
    }, out


def autoencoder_loss(model, points, rgb_weight):
    encoded = model.encode_points(points)
    recon, _ = model.decode_latents(encoded["latents"], encoded["centers"])
    recon_loss, chamfer, rgb_loss = reconstruction_loss(recon, encoded["target"], rgb_weight)
    return recon_loss, {
        "loss": recon_loss.detach(),
        "chamfer_loss": chamfer.detach(),
        "rgb_loss": rgb_loss.detach(),
        "recon_loss": recon_loss.detach(),
    }


def mean_metrics(metrics):
    out = {}
    for key in metrics[0].keys():
        values = [float(item[key]) for item in metrics]
        out[key] = float(sum(values) / len(values))
    return out


def run_epoch(model, loader, optimizer, device, config, train, pretrain=False):
    model.train(train)
    metrics = []
    for batch in loader:
        points = batch["points"].to(device)
        with torch.set_grad_enabled(train):
            if pretrain:
                loss, batch_metrics = autoencoder_loss(model, points, config.rgb_weight)
            else:
                loss, batch_metrics, _ = batch_loss(
                    model,
                    points,
                    config.beta,
                    config.vq_weight,
                    config.rgb_weight,
                )
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        metrics.append({k: float(v.detach().cpu()) for k, v in batch_metrics.items()})
    return mean_metrics(metrics)


def init_codebook_from_data(model, loader, device, max_batches, seed):
    if max_batches <= 0:
        return
    model.eval()
    latents = []
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            if batch_idx >= max_batches:
                break
            encoded = model.encode_points(batch["points"].to(device))
            latents.append(encoded["latents"].reshape(-1, model.latent_dim).detach().cpu())
    if not latents:
        return
    latents = torch.cat(latents, dim=0)
    generator = torch.Generator().manual_seed(seed)
    if len(latents) < model.codebook_size:
        indices = torch.randint(len(latents), (model.codebook_size,), generator=generator)
    else:
        indices = torch.randperm(len(latents), generator=generator)[: model.codebook_size]
    with torch.no_grad():
        model.codebook.weight.copy_(latents[indices].to(device))


def equal_axes(ax, xyz):
    mins = xyz.min(axis=0)
    maxs = xyz.max(axis=0)
    centers = (mins + maxs) / 2
    radius = max(float((maxs - mins).max()) / 2, 1e-4)
    ax.set_xlim(centers[0] - radius, centers[0] + radius)
    ax.set_ylim(centers[1] - radius, centers[1] + radius)
    ax.set_zlim(centers[2] - radius, centers[2] + radius)
    ax.set_box_aspect((1, 1, 1))


def save_reconstruction_preview(model, dataset, output_path, device, count):
    count = min(count, len(dataset))
    if count <= 0:
        return
    model.eval()
    fig = plt.figure(figsize=(10, 4 * count), dpi=140)
    for idx in range(count):
        sample = dataset[idx]
        points = sample["points"].unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(points)
            recon = out["recon"].reshape(1, -1, model.input_dim)[0].detach().cpu().numpy()
        target = sample["points"].numpy()
        for col, (title, pcd) in enumerate([("target", target), ("local VQ reconstruction", recon)]):
            ax = fig.add_subplot(count, 2, idx * 2 + col + 1, projection="3d")
            colors = np.clip(pcd[:, 3:6], 0.0, 1.0) if pcd.shape[1] >= 6 else "tab:blue"
            ax.scatter(pcd[:, 0], pcd[:, 1], pcd[:, 2], c=colors, s=3, depthshade=False)
            ax.set_title(f"{sample['sample_id']} {title}")
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_zlabel("z")
            equal_axes(ax, pcd[:, :3])
            ax.view_init(elev=20, azim=-60)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def save_checkpoint(path, model, optimizer, config, epoch, metrics):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": asdict(config),
            "epoch": epoch,
            "metrics": metrics,
        },
        path,
    )


def train(config):
    output_dir = Path(config.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(
        json.dumps(asdict(config), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    device = config.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    dataset = PCDSManifestDataset(config.manifests, config.num_points, seed=config.seed)
    train_set, val_set = split_dataset(dataset, config.train_split, config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_set,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        generator=generator,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        drop_last=False,
    )

    model = LocalPatchVQVAE(
        num_points=config.num_points,
        input_dim=config.input_dim,
        num_patches=config.num_patches,
        patch_size=config.patch_size,
        hidden_dim=config.hidden_dim,
        latent_dim=config.latent_dim,
        codebook_size=config.codebook_size,
        decode_with_centers=config.decode_with_centers,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=1e-4)

    log_path = output_dir / "train_log.jsonl"
    best_val = math.inf
    best_epoch = -1
    with log_path.open("w", encoding="utf-8") as log_file:
        for pretrain_epoch in range(1, config.pretrain_epochs + 1):
            train_metrics = run_epoch(model, train_loader, optimizer, device, config, train=True, pretrain=True)
            val_metrics = run_epoch(model, val_loader, optimizer, device, config, train=False, pretrain=True)
            record = {
                "stage": "pretrain",
                "epoch": pretrain_epoch,
                "device": str(device),
                "num_samples": len(dataset),
                "train_samples": len(train_set),
                "val_samples": len(val_set),
                "train": train_metrics,
                "val": val_metrics,
            }
            print(json.dumps(record, ensure_ascii=False), flush=True)
            log_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            log_file.flush()

        init_codebook_from_data(model, train_loader, device, config.init_codebook_batches, config.seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=1e-4)
        for epoch in range(1, config.epochs + 1):
            train_metrics = run_epoch(model, train_loader, optimizer, device, config, train=True, pretrain=False)
            val_metrics = run_epoch(model, val_loader, optimizer, device, config, train=False, pretrain=False)
            record = {
                "stage": "vq",
                "epoch": epoch,
                "device": str(device),
                "num_samples": len(dataset),
                "train_samples": len(train_set),
                "val_samples": len(val_set),
                "train": train_metrics,
                "val": val_metrics,
            }
            print(json.dumps(record, ensure_ascii=False), flush=True)
            log_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            log_file.flush()

            save_checkpoint(output_dir / "checkpoint_last.pt", model, optimizer, config, epoch, record)
            if val_metrics["loss"] < best_val:
                best_val = val_metrics["loss"]
                best_epoch = epoch
                save_checkpoint(output_dir / "checkpoint_best.pt", model, optimizer, config, epoch, record)

    best_checkpoint_path = output_dir / "checkpoint_best.pt"
    if best_checkpoint_path.exists():
        best_checkpoint = torch.load(best_checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(best_checkpoint["model"])

    np.save(output_dir / "codebook.npy", model.codebook.weight.detach().cpu().numpy())
    save_reconstruction_preview(
        model,
        val_set if len(val_set) else train_set,
        output_dir / "reconstruction_preview.png",
        device,
        config.preview_count,
    )
    summary = {
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "num_samples": len(dataset),
        "train_samples": len(train_set),
        "val_samples": len(val_set),
        "device": str(device),
        "checkpoint_best": str(best_checkpoint_path.resolve()),
        "codebook": str((output_dir / "codebook.npy").resolve()),
        "preview": str((output_dir / "reconstruction_preview.png").resolve()),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a local FPS/kNN patch VQ tokenizer for PCDS point clouds."
    )
    parser.add_argument("--manifest", nargs="+", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_points", type=int, default=1024)
    parser.add_argument("--input_dim", type=int, default=6)
    parser.add_argument("--num_patches", type=int, default=64)
    parser.add_argument("--patch_size", type=int, default=16)
    parser.add_argument("--codebook_size", type=int, default=512)
    parser.add_argument("--latent_dim", type=int, default=128)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--pretrain_epochs", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--beta", type=float, default=0.25)
    parser.add_argument("--vq_weight", type=float, default=0.1)
    parser.add_argument("--rgb_weight", type=float, default=0.1)
    parser.add_argument("--train_split", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--preview_count", type=int, default=6)
    parser.add_argument("--init_codebook_batches", type=int, default=16)
    parser.add_argument(
        "--standalone_decode",
        action="store_true",
        help="Do not reuse target patch centers during decoding; encode center positions into the discrete latent instead.",
    )
    args = parser.parse_args()
    return TrainConfig(
        manifests=[str(Path(path).resolve()) for path in args.manifest],
        output_dir=str(Path(args.output_dir).resolve()),
        num_points=args.num_points,
        input_dim=args.input_dim,
        num_patches=args.num_patches,
        patch_size=args.patch_size,
        codebook_size=args.codebook_size,
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        batch_size=args.batch_size,
        pretrain_epochs=args.pretrain_epochs,
        epochs=args.epochs,
        lr=args.lr,
        beta=args.beta,
        vq_weight=args.vq_weight,
        rgb_weight=args.rgb_weight,
        train_split=args.train_split,
        seed=args.seed,
        device=args.device,
        num_workers=args.num_workers,
        preview_count=args.preview_count,
        init_codebook_batches=args.init_codebook_batches,
        decode_with_centers=not args.standalone_decode,
    )


def main():
    config = parse_args()
    summary = train(config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
