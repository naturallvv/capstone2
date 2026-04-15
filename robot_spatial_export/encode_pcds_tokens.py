import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from train_pcds_vq_tokenizer import PCDSManifestDataset, PCDSPatchVQVAE


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    model = PCDSPatchVQVAE(
        num_points=config["num_points"],
        input_dim=config["input_dim"],
        num_patches=config["num_patches"],
        hidden_dim=config["hidden_dim"],
        latent_dim=config["latent_dim"],
        codebook_size=config["codebook_size"],
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, config, checkpoint


def encode(args):
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    model, config, checkpoint = load_model(args.checkpoint, device)
    dataset = PCDSManifestDataset(args.manifest, config["num_points"], seed=args.seed)
    if args.limit > 0:
        dataset_for_loader = Subset(dataset, list(range(min(args.limit, len(dataset)))))
    else:
        dataset_for_loader = dataset

    loader = DataLoader(dataset_for_loader, batch_size=args.batch_size, shuffle=False, num_workers=0)
    rows = []
    recon_dir = Path(args.output).resolve().parent / "recon_npz"
    global_idx = 0
    with torch.no_grad():
        for batch in loader:
            points = batch["points"].to(device)
            out = model(points)
            token_ids = out["token_ids"].detach().cpu().numpy()
            recon = out["recon"].detach().cpu().numpy()
            batch_size = token_ids.shape[0]
            for item_idx in range(batch_size):
                source_row = dataset.rows[global_idx]
                row = {
                    "sample_id": source_row.get("sample_id", str(global_idx)),
                    "category": source_row.get("category", "unknown"),
                    "env_id": source_row.get("env_id"),
                    "pcds_path": source_row.get("pcds_path"),
                    "manifest_path": source_row.get("_manifest_path"),
                    "checkpoint_epoch": int(checkpoint["epoch"]),
                    "num_points": int(config["num_points"]),
                    "num_patches": int(config["num_patches"]),
                    "patch_size": int(config["num_points"] // config["num_patches"]),
                    "codebook_size": int(config["codebook_size"]),
                    "tokens": token_ids[item_idx].astype(int).tolist(),
                }
                if args.save_recon:
                    recon_dir.mkdir(parents=True, exist_ok=True)
                    recon_rel = Path("recon_npz") / f"{row['sample_id']}.npz"
                    np.savez_compressed(recon_dir / f"{row['sample_id']}.npz", points=recon[item_idx])
                    row["recon_path"] = str(recon_rel)
                rows.append(row)
                global_idx += 1

    write_jsonl(args.output, rows)
    used_codes = sorted({token for row in rows for token in row["tokens"]})
    summary = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "output": str(Path(args.output).resolve()),
        "num_rows": len(rows),
        "num_patches": int(config["num_patches"]),
        "patch_size": int(config["num_points"] // config["num_patches"]),
        "codebook_size": int(config["codebook_size"]),
        "used_code_count": len(used_codes),
        "used_codes": used_codes,
        "device": str(device),
    }
    summary_path = Path(args.output).resolve().with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="Encode PCDS npz files into discrete VQ token ids.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--save_recon", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    summary = encode(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
