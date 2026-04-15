import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset


PAD = 0
BOS = 1
EOS = 2
MAIN = 3
PREV_SUB = 4
CURRENT_IMAGE = 5
OUTPUT_START = 6
SUB_INSTRUCTION = 7
SUBGOAL_IMAGE = 8
SUBGOAL_PCDS = 9

TEXT_OFFSET = 100
TEXT_VOCAB = 256
IMAGE_OFFSET = 1000
IMAGE_BINS = 16
PCDS_X_OFFSET = 2000


def read_jsonl(path):
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def resolve_path(manifest_path, relative_path):
    path = Path(relative_path)
    if path.is_absolute():
        return path
    return Path(manifest_path).resolve().parent / path


def text_tokens(text, max_len):
    raw = str(text).encode("utf-8")[:max_len]
    return [TEXT_OFFSET + int(byte) for byte in raw]


def image_tokens(path, size):
    image = Image.open(path).convert("L").resize((size, size), Image.BILINEAR)
    values = np.asarray(image, dtype=np.float32)
    bins = np.floor(values / 256.0 * IMAGE_BINS).astype(np.int64)
    bins = np.clip(bins, 0, IMAGE_BINS - 1)
    return (IMAGE_OFFSET + bins.reshape(-1)).astype(np.int64).tolist()


def quantize_xyz(points, xyz_bins, coord_min, coord_max):
    coord_min = np.asarray(coord_min, dtype=np.float32)
    coord_max = np.asarray(coord_max, dtype=np.float32)
    span = np.maximum(coord_max - coord_min, 1e-6)
    normalized = (points - coord_min) / span
    ids = np.floor(normalized * xyz_bins).astype(np.int64)
    return np.clip(ids, 0, xyz_bins - 1)


def pcds_xyz_tokens(path, num_points, xyz_bins, coord_min, coord_max):
    with np.load(path) as data:
        points = np.asarray(data["points"], dtype=np.float32)[:, :3]
    if len(points) > num_points:
        indices = np.linspace(0, len(points) - 1, num_points, dtype=np.int64)
        points = points[indices]
    elif len(points) < num_points:
        repeat = int(np.ceil(num_points / max(1, len(points))))
        points = np.tile(points, (repeat, 1))[:num_points]
    ids = quantize_xyz(points, xyz_bins, coord_min, coord_max)
    tokens = []
    for x_id, y_id, z_id in ids:
        tokens.extend(
            [
                PCDS_X_OFFSET + int(x_id),
                PCDS_X_OFFSET + xyz_bins + int(y_id),
                PCDS_X_OFFSET + xyz_bins * 2 + int(z_id),
            ]
        )
    return tokens


def compute_bounds(rows, manifest_path, margin):
    mins = []
    maxs = []
    for row in rows:
        pcds_path = resolve_path(manifest_path, row["target"]["subgoal_pcds_path"])
        with np.load(pcds_path) as data:
            points = np.asarray(data["points"], dtype=np.float32)[:, :3]
        mins.append(points.min(axis=0))
        maxs.append(points.max(axis=0))
    return (
        (np.stack(mins).min(axis=0) - margin).tolist(),
        (np.stack(maxs).max(axis=0) + margin).tolist(),
    )


class BridgeSubgoalSmokeDataset(Dataset):
    def __init__(self, manifest, image_size, pcds_points, xyz_bins, max_text_len, coord_min, coord_max):
        self.manifest = Path(manifest).resolve()
        self.rows = list(read_jsonl(self.manifest))
        if not self.rows:
            raise ValueError(f"No rows loaded from {self.manifest}")
        self.image_size = int(image_size)
        self.pcds_points = int(pcds_points)
        self.xyz_bins = int(xyz_bins)
        self.max_text_len = int(max_text_len)
        self.coord_min = coord_min
        self.coord_max = coord_max

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        current_image = resolve_path(self.manifest, row["input"]["current_image_path"])
        subgoal_image = resolve_path(self.manifest, row["target"]["subgoal_image_path"])
        subgoal_pcds = resolve_path(self.manifest, row["target"]["subgoal_pcds_path"])

        prefix = (
            [BOS, MAIN]
            + text_tokens(row["main_instruction"], self.max_text_len)
            + [PREV_SUB]
            + text_tokens(row["input"]["previous_sub_instruction"], self.max_text_len)
            + [CURRENT_IMAGE]
            + image_tokens(current_image, self.image_size)
            + [OUTPUT_START]
        )
        output = (
            [SUB_INSTRUCTION]
            + text_tokens(row["target"]["next_sub_instruction"], self.max_text_len)
            + [SUBGOAL_IMAGE]
            + image_tokens(subgoal_image, self.image_size)
            + [SUBGOAL_PCDS]
            + pcds_xyz_tokens(
                subgoal_pcds,
                self.pcds_points,
                self.xyz_bins,
                self.coord_min,
                self.coord_max,
            )
            + [EOS]
        )
        tokens = prefix + output
        labels = [-100] * len(prefix) + output
        return {
            "tokens": torch.tensor(tokens, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "sample_id": row["sample_id"],
            "prefix_len": len(prefix),
            "output_len": len(output),
        }


def collate(batch):
    max_len = max(len(item["tokens"]) for item in batch)
    tokens = torch.full((len(batch), max_len), PAD, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for idx, item in enumerate(batch):
        tokens[idx, : len(item["tokens"])] = item["tokens"]
        labels[idx, : len(item["labels"])] = item["labels"]
    return {
        "tokens": tokens,
        "labels": labels,
        "sample_ids": [item["sample_id"] for item in batch],
        "prefix_lens": [item["prefix_len"] for item in batch],
        "output_lens": [item["output_len"] for item in batch],
    }


class TinyAutoregressiveModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD)
        self.rnn = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def forward(self, tokens):
        embedded = self.embedding(tokens)
        hidden, _ = self.rnn(embedded)
        return self.output(hidden)


@dataclass
class TrainConfig:
    manifest: str
    output_dir: str
    image_size: int = 16
    pcds_points: int = 64
    xyz_bins: int = 16
    max_text_len: int = 96
    embed_dim: int = 64
    hidden_dim: int = 128
    batch_size: int = 2
    epochs: int = 1
    lr: float = 1e-3
    bounds_margin: float = 0.02
    device: str = "auto"


def choose_device(device):
    if device != "auto":
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train(config):
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = Path(config.manifest).resolve()
    rows = list(read_jsonl(manifest))
    coord_min, coord_max = compute_bounds(rows, manifest, config.bounds_margin)
    dataset = BridgeSubgoalSmokeDataset(
        manifest,
        config.image_size,
        config.pcds_points,
        config.xyz_bins,
        config.max_text_len,
        coord_min,
        coord_max,
    )
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, collate_fn=collate)
    vocab_size = PCDS_X_OFFSET + config.xyz_bins * 3
    device = choose_device(config.device)
    model = TinyAutoregressiveModel(vocab_size, config.embed_dim, config.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)

    records = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        losses = []
        for batch in loader:
            tokens = batch["tokens"].to(device)
            labels = batch["labels"].to(device)
            logits = model(tokens)
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, vocab_size),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        records.append({"epoch": epoch, "loss": float(np.mean(losses))})

    first = dataset[0]
    summary = {
        "verdict": "smoke training completed",
        "limitation": "This is a toy autoregressive trainer, not real KYVO/VQGAN/PCDS-tokenizer training.",
        "config": asdict(config),
        "manifest": str(manifest),
        "num_samples": len(dataset),
        "vocab_size": vocab_size,
        "coord_min": coord_min,
        "coord_max": coord_max,
        "sequence_example": {
            "sample_id": first["sample_id"],
            "tokens_len": int(len(first["tokens"])),
            "prefix_len": int(first["prefix_len"]),
            "output_len": int(first["output_len"]),
            "first_64_tokens": first["tokens"][:64].tolist(),
            "labels_around_output_start": first["labels"][first["prefix_len"] - 4 : first["prefix_len"] + 32].tolist(),
        },
        "train_log": records,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with (output_dir / "train_log.jsonl").open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")
    torch.save(
        {
            "model": model.state_dict(),
            "config": asdict(config),
            "summary": summary,
        },
        output_dir / "checkpoint_last.pt",
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run a toy autoregressive smoke training pass on Bridge sub-goal data.")
    parser.add_argument("--manifest", default="robot_spatial_data/bridge_spoon_subgoal_smoke/subgoal_manifest.jsonl")
    parser.add_argument("--output_dir", default="robot_spatial_data/bridge_spoon_subgoal_smoke_train")
    parser.add_argument("--image_size", type=int, default=16)
    parser.add_argument("--pcds_points", type=int, default=64)
    parser.add_argument("--xyz_bins", type=int, default=16)
    parser.add_argument("--max_text_len", type=int, default=96)
    parser.add_argument("--embed_dim", type=int, default=64)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--bounds_margin", type=float, default=0.02)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    config = TrainConfig(**vars(args))
    summary = train(config)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
