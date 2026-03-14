"""Decode a soft prompt checkpoint to discrete tokens via nearest-neighbor search."""

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from optimized_prompting.gcg import nearest_neighbor_decode


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Decode a soft prompt .pt checkpoint to discrete tokens"
    )
    parser.add_argument(
        "checkpoint", type=Path, help="Path to soft prompt .pt checkpoint"
    )
    parser.add_argument(
        "--model", default="facebook/opt-125m", help="Model name (for embedding matrix)"
    )
    args = parser.parse_args()

    # Load checkpoint
    ckpt = torch.load(args.checkpoint, weights_only=False)
    embeddings: torch.Tensor = ckpt["embeddings"]
    print(f"Checkpoint: step={ckpt['step']}, loss={ckpt['loss']:.4f}")

    # Load model (only need the embedding layer)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)
    embed_layer = model.get_input_embeddings()
    assert embed_layer is not None
    embed_matrix: torch.Tensor = embed_layer.weight.detach()  # type: ignore[union-attr]

    # Nearest-neighbor decode
    token_ids = nearest_neighbor_decode(embeddings, embed_matrix)
    text = tokenizer.decode(token_ids, skip_special_tokens=True)

    print(f"Token IDs: {token_ids.tolist()}")
    print(f'Text: "{text}"')


if __name__ == "__main__":
    main()
