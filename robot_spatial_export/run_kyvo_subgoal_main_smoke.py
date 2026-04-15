"""KYVO TransformerDecoder 경로에서 sub-goal 출력 smoke 학습 1스텝을 확인한다.

주의: 이 스크립트는 실제 Llama/KYVO checkpoint를 불러오지 않고, KYVO의
TransformerDecoder/멀티모달 embedding/output head를 작은 차원으로 생성해서
forward/loss/backprop이 되는지 확인한다. 발표 전 아키텍처 배선 검증용이다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F


def add_kyvo_paths(repo_root: Path) -> None:
    kyvo_root = repo_root / "kyvo"
    torchtune_root = kyvo_root / "torchtune"
    sys.path.insert(0, str(kyvo_root))
    sys.path.insert(0, str(torchtune_root))


def ensure_codebook(path: Path, vocab_size: int, embed_dim: int, seed: int) -> None:
    if path.exists():
        return
    rng = np.random.default_rng(seed)
    codebook = rng.normal(0.0, 0.02, size=(vocab_size, embed_dim)).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, codebook)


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


def collate_single(sample: Dict[str, List[int]], device: torch.device) -> Dict[str, torch.Tensor]:
    return {
        "tokens": torch.tensor(sample["tokens"], dtype=torch.long, device=device).unsqueeze(0),
        "labels": torch.tensor(sample["labels"], dtype=torch.long, device=device).unsqueeze(0),
    }


def build_tiny_kyvo_model(args: argparse.Namespace, codebook_path: Path):
    from models.model_component_builders import llama3_2_clevr3d

    # KYVO embedding class 내부가 bf16을 기본으로 쓰므로 tiny smoke도 bf16으로 맞춘다.
    with torch.autocast(device_type="cpu", enabled=False):
        model = llama3_2_clevr3d(
            vocab_size=args.base_vocab_size,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
            num_kv_heads=args.num_heads,
            embed_dim=args.embed_dim,
            max_seq_len=args.max_seq_len,
            intermediate_dim=args.intermediate_dim,
            attn_dropout=0.0,
            norm_eps=1e-5,
            rope_base=500_000,
            scale_factor=32,
            added_tokens_offset=args.added_tokens_offset,
            vqgan_embed_dim=args.vqgan_embed_dim,
            vqgan_start_index=args.image_token_offset,
            vqgan_end_index=args.image_token_offset + args.image_vocab_size,
            vqgan_vocab_size=args.image_vocab_size,
            vqgan_codebook_path=str(codebook_path),
            image_token_offset=args.image_token_offset,
            use_vqgan_codebook=True,
            use_sin_cos_numbers=False,
            use_sin_cos_plus_learned=False,
        )
    return model


def run_smoke(args: argparse.Namespace) -> Dict[str, object]:
    repo_root = Path(args.repo_root).resolve()
    add_kyvo_paths(repo_root)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pretokenized_dir = Path(args.pretokenized_dir)

    codebook_path = output_dir / "stub_vqgan_codebook.npy"
    ensure_codebook(
        codebook_path,
        vocab_size=args.image_vocab_size,
        embed_dim=args.vqgan_embed_dim,
        seed=args.seed,
    )

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    dtype = torch.bfloat16

    previous_default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        dataset = load_kyvo_dataset(pretokenized_dir, args.image_token_offset)
        sample = dataset[0]
        batch = collate_single(sample, device)

        model = build_tiny_kyvo_model(args, codebook_path).to(device=device, dtype=dtype)
        model.train()

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        logits = model(batch["tokens"])
        shifted_logits = logits[..., :-1, :].contiguous().float()
        shifted_labels = batch["labels"][..., 1:].contiguous()
        loss = F.cross_entropy(
            shifted_logits.view(-1, shifted_logits.shape[-1]),
            shifted_labels.view(-1),
            ignore_index=-100,
        )
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    finally:
        torch.set_default_dtype(previous_default_dtype)

    output_vocab_size = int(logits.shape[-1])
    valid_label_count = int((shifted_labels != -100).sum().item())
    predicted = shifted_logits.argmax(dim=-1)
    valid_mask = shifted_labels != -100
    accuracy = (
        float((predicted[valid_mask] == shifted_labels[valid_mask]).float().mean().item())
        if valid_label_count > 0
        else 0.0
    )

    checkpoint_path = output_dir / "tiny_kyvo_subgoal_smoke_after_1_step.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "args": vars(args),
            "loss": float(loss.item()),
        },
        checkpoint_path,
    )

    summary = {
        "verdict": "kyvo main model smoke completed",
        "limitation": (
            "실제 Llama checkpoint나 실제 VQGAN/PCDS tokenizer가 아니라, "
            "KYVO TransformerDecoder와 multimodal embedding/head 경로를 tiny 모델로 검증한 결과입니다."
        ),
        "pretokenized_dir": str(pretokenized_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "checkpoint": str(checkpoint_path.resolve()),
        "stub_vqgan_codebook": str(codebook_path.resolve()),
        "dataset_len": len(dataset),
        "sample_token_len": len(sample["tokens"]),
        "sample_label_len": len(sample["labels"]),
        "valid_label_count": valid_label_count,
        "logits_shape": list(logits.shape),
        "output_vocab_size": output_vocab_size,
        "loss_after_one_forward": float(loss.item()),
        "token_accuracy_after_one_step_input_batch": accuracy,
        "task_type": "I+T-T+I+3",
        "input_layout": "BOS + BOIMG + current_image + EOIMG + main/prev_sub_text + OUTSEP",
        "target_layout": "next_sub_instruction + BOIMG + subgoal_image + EOIMG + subgoal_pcds + EOS",
        "note_for_presentation": (
            "이 결과는 새 sub-goal 출력 구조가 KYVO 본체 forward/loss/backprop 경로에 연결될 수 있음을 보여주는 smoke test입니다."
        ),
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_root", default=".")
    parser.add_argument(
        "--pretokenized_dir",
        default="robot_spatial_data/bridge_spoon_subgoal_kyvo_pretokenized_smoke",
    )
    parser.add_argument(
        "--output_dir",
        default="robot_spatial_data/bridge_spoon_subgoal_kyvo_main_smoke",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base_vocab_size", type=int, default=128256)
    parser.add_argument("--added_tokens_offset", type=int, default=128256)
    parser.add_argument("--image_token_offset", type=int, default=129471)
    parser.add_argument("--image_vocab_size", type=int, default=64)
    parser.add_argument("--vqgan_embed_dim", type=int, default=16)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--embed_dim", type=int, default=64)
    parser.add_argument("--intermediate_dim", type=int, default=128)
    parser.add_argument("--max_seq_len", type=int, default=1024)
    return parser.parse_args()


def main() -> None:
    run_smoke(parse_args())


if __name__ == "__main__":
    main()
