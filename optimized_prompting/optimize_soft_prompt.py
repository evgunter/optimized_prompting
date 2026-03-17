"""CLI for soft prompt optimization."""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from optimized_prompting.config import Config
from optimized_prompting.soft_prompt import SoftPromptOptimizer


def load_targets(path: Path) -> list[str]:
    """Load target texts from a JSONL or text file."""
    texts = []
    with open(path) as f:
        if path.suffix == ".jsonl":
            for line in f:
                texts.append(json.loads(line)["text"])
        else:
            for line in f:
                line = line.strip()
                if line:
                    texts.append(line)
    return texts


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize soft prompt embeddings")
    parser.add_argument("dataset", type=Path, help="Path to dataset (JSONL or text file)")
    parser.add_argument("--model", default="facebook/opt-125m", help="Model name")
    parser.add_argument("--num-tokens", type=int, default=20, help="Number of soft tokens")
    parser.add_argument("--lr", type=float, default=1e-2, help="Learning rate")
    parser.add_argument("--num-steps", type=int, default=100, help="Target total step count")
    parser.add_argument("--device", default="cpu", help="Device")
    parser.add_argument("--dtype", default="float32", help="Dtype")
    parser.add_argument("--checkpoint-every", type=int, default=10, help="Save checkpoint every N steps")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory (default: .experiments/YYYY-mm-DD-HH-MM/soft_prompt/)")
    parser.add_argument("--resume", type=Path, default=None, metavar="CHECKPOINT",
                        help="Path to a checkpoint .pt file to resume from")
    args = parser.parse_args()

    if args.resume and args.output_dir is None:
        parser.error("--output-dir is required when using --resume")

    # Setup output dir
    if args.output_dir is None:
        timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M")
        output_dir = Path(".experiments") / timestamp / "soft_prompt"
    else:
        output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)

    # Load model
    print(f"Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=getattr(torch, args.dtype))
    model = model.to(args.device)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load targets
    targets = load_targets(args.dataset)
    print(f"Loaded {len(targets)} target(s)")

    # Optimize for all targets concatenated with newlines
    target_text = "\n".join(targets)

    optimizer = SoftPromptOptimizer(
        model, tokenizer,
        num_tokens=args.num_tokens,
        device=args.device,
        dtype=getattr(torch, args.dtype),
    )

    # Resume from checkpoint if requested
    resume_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, weights_only=False)
        optimizer.soft_embeddings.data = ckpt["embeddings"].to(args.device)
        resume_step = ckpt["step"] + 1
        print(f"Resumed from checkpoint {args.resume} (step {ckpt['step']}, loss={ckpt['loss']:.4f})")

    remaining_steps = args.num_steps - resume_step
    if remaining_steps <= 0:
        print(f"Already at step {resume_step - 1} >= target {args.num_steps}. Nothing to do.")
        return

    print(f"\n--- Optimizing (steps {resume_step}-{args.num_steps - 1}, {remaining_steps} remaining) ---")
    history_path = output_dir / "history.jsonl"

    if args.resume and history_path.exists():
        with open(history_path) as f:
            existing = [json.loads(l) for l in f]
        overlap = [e for e in existing if e["step"] >= resume_step]
        if overlap:
            print(f"WARNING: history.jsonl has {len(overlap)} entries at step >= {resume_step}. "
                  f"This may indicate a previous interrupted resume. Consider cleaning the file.")

    for step_data in optimizer.optimize(
        target_text=target_text, lr=args.lr, num_steps=remaining_steps, start_step=resume_step,
    ):
        step = step_data["step"]
        loss = step_data["loss"]
        nn_text = step_data["nn_text"]

        # Print progress
        if step % 10 == 0:
            print(f"Step {step}: loss={loss:.4f} | {nn_text!r}")

        # Save history JSONL (every step)
        with open(history_path, "a") as f:
            record = {"step": step, "loss": loss, "nn_text": nn_text, "nn_ids": step_data["nn_ids"]}
            f.write(json.dumps(record) + "\n")

        # Save checkpoint
        if step % args.checkpoint_every == 0 or step == args.num_steps - 1:
            ckpt_path = checkpoint_dir / f"step_{step:04d}.pt"
            torch.save(
                {"step": step, "loss": loss, "embeddings": step_data["embeddings"]},
                ckpt_path,
            )

    print(f"\nArtifacts saved to {output_dir}")


if __name__ == "__main__":
    main()
