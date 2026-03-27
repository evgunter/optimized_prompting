# Warm Start vs Random Start GCG: Experiment Report

## Overview

This experiment compares two initialization strategies for GCG (Greedy Coordinate Gradient) discrete token search:

1. **Warm start**: Initialize GCG from the nearest-neighbor decoded text of a soft prompt optimization
2. **Random start**: Initialize GCG from 20 random tokens

The target text is `"The quick brown fox jumps over the lazy dog"` and the model is `facebook/opt-125m`.

## Methodology

### Phase 1: Soft Prompt Optimization

Three independent soft prompt optimizations were run (100 steps, 20 tokens each). All converged to very low continuous loss (~0.0008-0.0009), but the nearest-neighbor decoded texts differed across runs:

| Run | Final Loss | NN-Decoded Text |
|-----|-----------|----------------|
| 0   | 0.0009    | `Michael fox lazy over get Chris m almost dog sc d Kevin getting You k k quickWhen making 33` |
| 1   | 0.0008    | `22 . How Ar z n lazy dog 32 And 23 Un quick brown fox dog chWhile HowThe` |
| 2   | 0.0008    | `Michael sl Michael Pet CH n 98 jumps h ten le THE quick brown brown dog jumps But kThe` |

**Finding**: The NN-decoded text is **not** consistent across runs. Different random seeds lead to different continuous optima that project to different discrete token sequences. Run 1 was selected for warm starting (lowest loss).

### Phase 2: GCG Experiments

10 independent runs per condition, each with:
- 100 GCG steps (reduced from planned 500 due to ~5s/step on CPU)
- top-k = 256, batch_size = 512

### Phase 3: Results

#### Starting Point (Step 0) Losses

| Condition | Mean | Std | Min | Max |
|-----------|------|-----|-----|-----|
| Warm      | 5.47 | 0.40 | 4.33 | 5.59 |
| Random    | 7.00 | 0.22 | 6.61 | 7.27 |

The warm start provides a **1.5-point lower initial loss** on average. The soft prompt's NN-decoded text, while garbled, encodes enough information about the target to give GCG a significant head start.

Note: The warm start step-0 losses cluster tightly around 5.59 (9 of 10 runs start identically because they use the same initial prompt text; run_0 differs slightly likely due to tokenization of the prompt string).

#### Final Losses (After 100 Steps)

| Condition | Mean | Std | Min | Max |
|-----------|------|-----|-----|-----|
| Warm      | 0.67 | 0.32 | 0.22 | 1.18 |
| Random    | 0.63 | 0.17 | 0.39 | 0.90 |

**Surprise**: Despite starting ~1.5 points lower, warm start does NOT achieve better final losses than random start after 100 GCG steps. The means are nearly identical (0.67 vs 0.63), with warm start slightly worse.

- Welch's t-statistic: 0.28 (not significant)
- Warm start has **higher variance** (std 0.32 vs 0.17) -- some warm runs do very well (0.22) but others do poorly (1.18)
- Random start is more **consistent** -- narrower range of final losses

#### Loss Trajectory Analysis

The interactive plot (`analysis/loss_trajectories.html`) shows:

- Both conditions converge rapidly in the first 20-30 steps
- Warm start trajectories begin lower but show more spread
- Random start trajectories start higher but converge to a tighter cluster
- By step 50-60, the two conditions have largely overlapped

## Interpretation

The warm start from soft prompt NN-decoding provides a clear advantage in initial loss (a 1.5-point head start), but this advantage **does not translate to better final solutions** after 100 GCG steps. Several factors may explain this:

1. **GCG is effective at escaping poor initializations**: 100 steps of GCG with batch_size=512 evaluates ~51,200 candidate swaps, which is enough to find good discrete token sequences regardless of starting point.

2. **The NN-decoded text may bias GCG toward suboptimal local optima**: The warm start text contains fragments of the target mixed with noise (e.g., "lazy dog", "quick brown fox" interspersed with "Michael", "Chris", numbers). GCG may get stuck trying to refine these fragments rather than finding a globally better arrangement.

3. **Higher variance in warm starts**: The warm start's higher variance (std 0.32 vs 0.17) suggests it leads to more diverse exploration paths, some of which are beneficial (best run: 0.22) and some detrimental (worst run: 1.18).

4. **100 steps may be too few**: With 500 steps, the warm start advantage might become more apparent if random starts need more steps to catch up. Alternatively, both conditions might converge to similar losses given enough steps.

## Conclusions

- Soft prompt NN-decoding provides meaningful (though noisy) initializations that lower starting loss by ~22% relative to random
- After 100 GCG steps, this initial advantage vanishes -- final losses are statistically indistinguishable
- Random initialization produces more consistent results (lower variance)
- The warm start strategy's value may lie in reducing the number of GCG steps needed to reach a "good enough" solution, but it does not improve the best achievable loss at convergence

## Experiment Parameters

- Model: `facebook/opt-125m`
- Target: `"The quick brown fox jumps over the lazy dog"`
- Soft prompt: 20 tokens, 100 steps, lr=0.01
- GCG: 100 steps, top-k=256, batch_size=512
- Warm start text: `" 22 . How Ar z n lazy dog 32 And 23 Un quick brown fox dog chWhile HowThe"` (from soft prompt run 1)
- Platform: macOS (CPU), ~5 seconds per GCG step
