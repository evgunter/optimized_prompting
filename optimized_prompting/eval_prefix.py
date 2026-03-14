"""Evaluate the loss of a prefix for producing a target continuation."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from optimized_prompting.loss import make_labels


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute the cross-entropy loss for a prefix → target pair",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
examples:
  uv run optimized_prompting/eval_prefix.py target.txt --prefix "Once upon a time,"
  uv run optimized_prompting/eval_prefix.py target.txt --prefix "User: Say the following:\\nAgent: "
  echo "The quick brown fox" > target.txt
  uv run optimized_prompting/eval_prefix.py target.txt --prefix ""  # no prefix (unconditional loss)
""",
    )
    parser.add_argument("dataset", type=Path, help="Path to target text (JSONL or text file)")
    parser.add_argument("--prefix", type=str, required=True, help="Prefix text to evaluate")
    parser.add_argument("--model", default="facebook/opt-125m", help="Model name")
    parser.add_argument("--device", default="cpu", help="Device")
    parser.add_argument("--dtype", default="float32", help="Dtype")
    args = parser.parse_args()

    # Load model
    print(f"Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=getattr(torch, args.dtype))
    model = model.to(args.device)
    model.eval()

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
    target_ids = tokenizer.encode(target_text, return_tensors="pt", add_special_tokens=False).squeeze(0).to(args.device)

    # Tokenize prefix
    if args.prefix:
        prefix_ids = tokenizer.encode(args.prefix, return_tensors="pt", add_special_tokens=False).squeeze(0).to(args.device)
    else:
        prefix_ids = torch.tensor([], dtype=torch.long, device=args.device)

    # Build full input and labels
    input_ids = torch.cat([prefix_ids, target_ids]).unsqueeze(0)
    labels = make_labels(len(prefix_ids), target_ids).unsqueeze(0)

    # Forward pass
    with torch.no_grad():
        outputs = model(input_ids=input_ids, labels=labels)
    loss = outputs.loss
    assert loss is not None

    prefix_display = args.prefix if args.prefix else "(empty)"
    print(f"\nPrefix:  {prefix_display!r}")
    print(f"  tokens: {len(prefix_ids)}")
    print(f"Target:  {target_text!r}")
    print(f"  tokens: {len(target_ids)}")
    print(f"Loss:    {loss.item():.4f}")


if __name__ == "__main__":
    main()
