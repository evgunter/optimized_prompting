(this file is LLM-generated! it seems broadly right but it almost certainly contains mistakes and should not be blindly trusted)

## Overview

This project optimizes soft prompt embeddings using gradient descent, then recovers discrete text tokens from those embeddings using [Greedy Coordinate Gradient (GCG)](https://arxiv.org/abs/2307.15043) search.

The idea: soft prompts (learnable continuous vectors prepended to model input) can be optimized to elicit desired behavior, but they only work on the model they were trained on. Recovering a real text prompt that approximates the soft prompt's effect turns the result back into a plain string — usable with any model, including closed-source APIs.

## How it works

1. **Soft prompt optimization** (`optimized_prompting/soft_prompt.py`). Create learnable embedding vectors and optimize them via gradient descent to minimize next-token prediction loss on a target output. The model weights stay frozen; only the prompt embeddings train. Similar to [prefix tuning](https://arxiv.org/abs/2101.00190).

2. **Nearest-neighbor decoding** (`optimized_prompting/decode_soft_prompt.py`). Project each optimized continuous embedding to its closest token in the vocabulary. This gives a discrete starting point — typically garbled, since most of the continuous embedding's information is lost in the projection, but with enough signal about the target to beat random init.

3. **GCG refinement** (`optimized_prompting/gcg.py`). Starting from the NN-decoded text (or any other init), refine the discrete tokens with [Greedy Coordinate Gradient](https://arxiv.org/abs/2307.15043): compute gradients w.r.t. one-hot token indicators to identify promising substitutions, then evaluate candidates via batched forward passes.

The optimizers are implemented as generators yielding per-step state, so training can be logged, checkpointed, and resumed (`--resume`).

## Usage

Install and run the end-to-end demo:

```bash
pip install -e ".[dev]"
python -m optimized_prompting.demo
```

The demo runs the full pipeline (soft-prompt opt → NN decode → GCG → verify) on `facebook/opt-125m` with a toy pangram target, saving artifacts to `.experiments/<timestamp>/`.

### CLIs

Each stage can also be run individually:

```bash
# Optimize a soft prompt to elicit the contents of target.txt
python optimized_prompting/optimize_soft_prompt.py target.txt --num-steps 100

# GCG search with random init
python optimized_prompting/optimize_gcg.py target.txt --random 20 --num-steps 100

# GCG search from a specific text prompt (e.g. an NN-decoded soft prompt)
python optimized_prompting/optimize_gcg.py target.txt --initial-prompt "your text here"

# Score a candidate prefix against a target (cross-entropy loss)
python optimized_prompting/eval_prefix.py target.txt --prefix "Once upon a time,"

# Decode a soft-prompt .pt checkpoint to discrete tokens
python optimized_prompting/decode_soft_prompt.py path/to/checkpoint.pt
```

All commands default to `facebook/opt-125m` on CPU; pass `--model` and `--device` to change.

## Experiment: warm-start vs random GCG

`.experiments/warm-start-comparison/` compares two GCG initialization strategies: nearest-neighbor decode of a pre-trained soft prompt ("warm") vs. 20 random tokens. Full writeup in `.experiments/warm-start-comparison/report.md`.

Headline result on `facebook/opt-125m` targeting `"The quick brown fox jumps over the lazy dog"`: warm starts begin ~1.5 loss points lower than random, but after 100 GCG steps both converge to statistically indistinguishable final losses (~0.65), and random init has lower variance. Scaling-law sweeps over prompt lengths 2–64 and the analysis scripts live under `analysis/` in that directory.

`benchmarks.md` collects relevant prior work on PEFT / fine-tuning benchmarks for OOD adaptation, used to inform follow-on evaluations.

## Experiment data

The GCG warm-start comparison artifacts under `.experiments/warm-start-comparison/` (run histories and analysis plots, ~135 MB total) are LFS-tracked and excluded from default clones. To fetch them:

```bash
git -c lfs.fetchexclude= lfs pull
```

## Why

Prompting is intuitive, interpretable, and cheap, but it's ad-hoc and hard to improve systematically. Training-based methods (fine-tuning, RL) are effective but expensive and require model access. This approach sits in between: use gradient-based optimization to find better prompts, but output a plain text string at the end.

## Development

```bash
pre-commit install   # sets up ty type checker
pytest tests/        # run tests
```
