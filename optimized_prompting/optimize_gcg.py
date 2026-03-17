"""CLI for GCG discrete token search."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from optimized_prompting.gcg import gcg_search


def main() -> None:
    parser = argparse.ArgumentParser(description="GCG discrete token search")
    parser.add_argument("dataset", type=Path, help="Path to dataset (JSONL or text file)")
    parser.add_argument("--model", default="facebook/opt-125m", help="Model name")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--initial-prompt", type=str, help="Initial prompt text to start from")
    group.add_argument("--random", type=int, metavar="NUM_TOKENS", help="Random initialization with N tokens")
    group.add_argument("--resume", type=Path, metavar="HISTORY_JSONL",
                       help="Path to a history.jsonl file to resume from")
    parser.add_argument("--topk", type=int, default=256, help="Top-k candidates per position")
    parser.add_argument("--batch-size", type=int, default=512, help="Candidate batch size")
    parser.add_argument("--num-steps", type=int, default=500, help="Target total step count")
    parser.add_argument("--device", default="cpu", help="Device")
    parser.add_argument("--dtype", default="float32", help="Dtype")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory")
    args = parser.parse_args()

    if args.resume and args.output_dir is None:
        parser.error("--output-dir is required when using --resume")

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
    resume_step = 0
    if args.resume:
        with open(args.resume) as f:
            entries = [json.loads(l) for l in f]
        last = entries[-1]
        initial_ids = torch.tensor(last["token_ids"], dtype=torch.long)
        resume_step = last["step"] + 1
        print(f"Resumed from {args.resume} (step {last['step']}, loss={last['loss']:.4f})")
    elif args.initial_prompt:
        initial_ids = tokenizer.encode(args.initial_prompt, return_tensors="pt", add_special_tokens=False).squeeze(0)
        print(f"Initial prompt: {args.initial_prompt!r} ({len(initial_ids)} tokens)")
    else:
        initial_ids = torch.randint(0, model.config.vocab_size, (args.random,))
        print(f"Random init ({args.random} tokens): {tokenizer.decode(initial_ids, skip_special_tokens=True)!r}")

    remaining_steps = args.num_steps - resume_step
    if remaining_steps <= 0:
        print(f"Already at step {resume_step - 1} >= target {args.num_steps}. Nothing to do.")
        return

    print(f"\n--- GCG Search (steps {resume_step}-{args.num_steps - 1}, {remaining_steps} remaining) ---")
    history_path = output_dir / "history.jsonl"

    if args.resume and history_path.exists():
        with open(history_path) as f:
            existing = [json.loads(l) for l in f]
        overlap = [e for e in existing if e["step"] >= resume_step]
        if overlap:
            print(f"WARNING: history.jsonl has {len(overlap)} entries at step >= {resume_step}. "
                  f"This may indicate a previous interrupted resume. Consider cleaning the file.")

    for step_data in gcg_search(
        model, tokenizer,
        initial_ids=initial_ids,
        target_ids=target_ids,
        topk=args.topk,
        batch_size=args.batch_size,
        num_steps=remaining_steps,
        start_step=resume_step,
    ):
        step = step_data["step"]
        loss = step_data["loss"]
        text = step_data["text"]

        if step % 10 == 0 or step == args.num_steps - 1:
            print(f"Step {step}: loss={loss:.4f} | {text!r}")

        with open(history_path, "a") as f:
            f.write(json.dumps(step_data) + "\n")

    print(f"\nArtifacts saved to {output_dir}")


if __name__ == "__main__":
    main()
