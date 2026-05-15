## Overview

This project optimizes soft prompt embeddings using gradient descent, then recovers discrete text tokens from those embeddings using [Greedy Coordinate Gradient (GCG)](https://arxiv.org/abs/2307.15043) search.

The idea: soft prompts (learnable continuous vectors prepended to model input) can be optimized to elicit desired behavior, but they only work with the model they were trained on. By recovering a real text prompt that approximates the soft prompt's effect, the optimized prompt becomes transferable — it can be used with any model, including closed-source APIs.

## How it works

1. **Soft prompt optimization**: Create learnable embedding vectors and optimize them via gradient descent to minimize next-token prediction loss on a target output. This is similar to [prefix tuning](https://arxiv.org/abs/2101.00190) — the model weights stay frozen, only the prompt embeddings are trained.

2. **GCG token recovery**: Given the optimized continuous embeddings, find discrete tokens whose embeddings best reproduce the same model behavior. This uses the Greedy Coordinate Gradient algorithm from [Zou et al. 2023](https://arxiv.org/abs/2307.15043): compute gradients w.r.t. one-hot token indicators to identify promising substitutions, then evaluate candidates via batched forward passes.

3. **Transfer**: The recovered text prompt can be used as a plain string with any model — no special infrastructure required.

## Why

Prompting is intuitive, interpretable, and cheap, but it's ad-hoc and hard to improve systematically. Training-based methods (fine-tuning, RL) are effective but expensive and require model access. This approach sits in between: use gradient-based optimization to find better prompts, but output a plain text string at the end.

## Usage

```bash
pip install -e ".[dev]"
python -m optimized_prompting.demo
```

## Experiment data

The GCG warm-start comparison artifacts under `.experiments/warm-start-comparison/` (run histories and analysis plots, ~135 MB total) are LFS-tracked and excluded from default clones. To fetch them:

```bash
git -c lfs.fetchexclude= lfs pull
```

## Development

```bash
pre-commit install   # sets up ty type checker
pytest tests/        # run tests
```
