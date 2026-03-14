"""CLI for GCG discrete token search."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from optimized_prompting.gcg import gcg_search, nearest_neighbor_decode


def main() -> None:
    parser = argparse.ArgumentParser(description="GCG discrete token search")
    parser.add_argument("dataset", type=Path, help="Path to dataset (JSONL or text file)")
    parser.add_argument("--model", default="facebook/opt-125m", help="Model name")
    parser.add_argument("--initial-checkpoint", type=Path, default=None, help="Soft prompt checkpoint to NN-decode as starting point")
    parser.add_argument("--initial-ids", type=str, default=None, help="Comma-separated initial token IDs")
    parser.add_argument("--num-tokens", type=int, default=20, help="Number of prompt tokens (if no initial IDs given)")
    parser.add_argument("--topk", type=int, default=256, help="Top-k candidates per position")
    parser.add_argument("--batch-size", type=int, default=512, help="Candidate batch size")
    parser.add_argument("--num-steps", type=int, default=500, help="Number of GCG steps")
    parser.add_argument("--device", default="cpu", help="Device")
    parser.add_argument("--dtype", default="float32", help="Dtype")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory")
    args = parser.parse_args()

    # Setup output dir
    if args.output_dir is None:
        timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M")
        output_dir = Path(".experiments") / timestamp / "gcg"
    else:
        output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    print(f"Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=getattr(torch, args.dtype))
    model = model.to(args.device)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load target text
    targets: list[str] = []
    with open(args.dataset) as f:
        if args.dataset.suffix == ".jsonl":
            for line in f:
                targets.append(json.loads(line)["text"])
        else:
            for line in f:
                line_text = line.strip()
                if line_text:
                    targets.append(line_text)
    target_text = "\n".join(targets)
    target_ids = tokenizer.encode(target_text, return_tensors="pt", add_special_tokens=False).squeeze(0)

    # Get initial IDs
    if args.initial_checkpoint:
        print(f"Loading checkpoint: {args.initial_checkpoint}")
        ckpt = torch.load(args.initial_checkpoint, weights_only=False)
        embeddings = ckpt["embeddings"].to(args.device)
        embed_layer = model.get_input_embeddings()
        assert embed_layer is not None
        embed_matrix = embed_layer.weight.detach()
        initial_ids = nearest_neighbor_decode(embeddings, embed_matrix)
        print(f"NN-decoded: {tokenizer.decode(initial_ids, skip_special_tokens=True)!r}")
    elif args.initial_ids:
        initial_ids = torch.tensor([int(x) for x in args.initial_ids.split(",")], dtype=torch.long)
    else:
        # Random initialization
        initial_ids = torch.randint(0, model.config.vocab_size, (args.num_tokens,))
        print(f"Random init: {tokenizer.decode(initial_ids, skip_special_tokens=True)!r}")

    print(f"\n--- GCG Search ({args.num_steps} steps) ---")
    history_path = output_dir / "history.jsonl"

    for step_data in gcg_search(
        model, tokenizer,
        initial_ids=initial_ids,
        target_ids=target_ids,
        topk=args.topk,
        batch_size=args.batch_size,
        num_steps=args.num_steps,
    ):
        step = step_data["step"]
        loss = step_data["loss"]
        text = step_data["text"]
        is_final = step_data.get("final", False)

        if step % 10 == 0 or is_final:
            label = "FINAL" if is_final else f"Step {step}"
            print(f"{label}: loss={loss:.4f} | {text!r}")

        with open(history_path, "a") as f:
            f.write(json.dumps(step_data) + "\n")

    print(f"\nArtifacts saved to {output_dir}")


if __name__ == "__main__":
    main()
