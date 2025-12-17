# Clarification: What Soft Prompts Actually Are

## The Key Confusion: Input vs Output Positions

### Traditional Prompting (with real text)
```
Input:  "What's a famous SF landmark?"
Output: "Golden Gate Bridge"

Position timeline:
[0-5: Input tokens] → Model → [6-8: Output tokens]
```

### Soft Prompts (learnable embeddings)
```
Input:  [Learnable embedding vectors at positions 0-9]
Output: Whatever the model predicts AT THOSE SAME POSITIONS

Position timeline:
[0-9: Soft prompt embeddings] → Model → [0-9: Model's predictions for those positions]
                                          ^^^
                                    SAME POSITIONS!
```

## The Critical Insight

**Soft prompts are NOT like regular prompts!**

1. **Regular prompts**:
   - Have actual text tokens ("What's a famous...")
   - Model generates NEW tokens AFTER the prompt
   - Input at positions 0-N, output at positions N+1 onward

2. **Soft prompts**:
   - Are learnable embedding vectors (no corresponding text)
   - Model predicts what tokens SHOULD BE at those positions
   - Input AND output occupy the SAME positions (0-9)

## Why The Confusion Happens

The `generate()` method was written assuming soft prompts work like regular prompts:

```python
# Current (incorrect) assumption:
# Positions 0-9:  Soft prompts (like "What's a famous SF landmark?")
# Positions 10+:  Generated output (like "Golden Gate Bridge")
# So it skips positions 0-9 when decoding

# Reality:
# Positions 0-9:  Soft prompts INPUT → Model predicts "The capital of France is Paris" AT THOSE POSITIONS
# There are no positions 10+ because the model stops at position 9 with EOS
```

## Visual Comparison

### Regular Text Prompt:
```
Step 1: Feed prompt
[What's] [a] [famous] [SF] [landmark?] → Model
  Pos 0   1     2      3       4

Step 2: Model generates AFTER prompt
[What's] [a] [famous] [SF] [landmark?] [Golden] [Gate] [Bridge]
  Pos 0   1     2      3       4         5        6       7
  ^---------INPUT---------------^    ^------OUTPUT-------^
```

### Soft Prompts:
```
Step 1: Feed soft embeddings
[Emb0] [Emb1] [Emb2] ... [Emb9] → Model
 Pos 0   1      2          9

Step 2: Model predicts what SHOULD be at those positions
[The] [capital] [of] [France] [is] [Paris] [EOS] ...
 Pos 0    1       2      3      4      5     6
 ^-----------MODEL OUTPUT AT SAME POSITIONS----------^

The model is essentially answering:
"What tokens best fit these learned embedding patterns?"
```

## The Generation Bug Explained

```python
# What generate() currently does:
generated_ids = model.generate(soft_prompt_embeddings)
# Returns: [token0, token1, ..., token9, EOS]

# Then it incorrectly skips the soft prompt positions:
text = decode(generated_ids[num_soft_tokens:])  # Skips positions 0-9
# Returns: "" (empty, because position 10 is EOS or nothing)

# What it SHOULD do:
text = decode(generated_ids[0:first_eos])  # Decode positions 0 to EOS
# Returns: "The capital of France is Paris"
```

## Why This Matters For Your Use Case

For your toy example, you want:
- Soft prompts that output "The capital of France is Paris"
- This means the model should predict those tokens AT positions 0-9
- The current decoding skips those positions, thinking they're "input"
- But they're actually the output you care about!

## The Fundamental Difference

**Regular prompts**: Input and output are SEQUENTIAL
- Positions 0-N: Input text
- Positions N+1+: Output text

**Soft prompts (without context)**: Input and output are OVERLAPPING
- Positions 0-N: Soft embeddings (input)
- Positions 0-N: Predicted tokens (output)
- Same positions, different representations!

**Soft prompts (with context - Approach 2)**: Hybrid
- Positions 0-N: Soft embeddings (input, no output)
- Positions N+1-M: Context text (input)
- Positions N+1-M: Predicted continuation (output)

This is why Approach 2 works better with current generate() - it has actual positions after the soft prompts to decode!