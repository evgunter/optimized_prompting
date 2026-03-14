"""Full pipeline demo: soft prompt optimization -> GCG discrete token recovery."""

from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from optimized_prompting.config import Config
from optimized_prompting.soft_prompt import SoftPromptOptimizer
from optimized_prompting.gcg import nearest_neighbor_decode, gcg_search


def run_demo(config: Config | None = None) -> dict:
    """Run the full optimization pipeline.

    1. Load model + tokenizer
    2. Optimize soft prompt embeddings
    3. Nearest-neighbor decode to get initial discrete tokens
    4. Refine with GCG search
    5. Verify by generating from recovered prompt

    Args:
        config: Pipeline configuration. Uses defaults if None.

    Returns:
        Dict with pipeline results.
    """
    if config is None:
        config = Config()

    # Create experiment directory
    exp_dir = Path(".experiments") / datetime.now().strftime("%Y-%m-%d-%H-%M")
    exp_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model: {config.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name, torch_dtype=config.torch_dtype
    ).to(config.torch_device)  # type: ignore[arg-type]

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    target_text = "The quick brown fox jumps over the lazy dog"
    context_text = None

    # Step 1: Soft prompt optimization
    print(f"\n--- Soft Prompt Optimization ({config.num_steps} steps) ---")
    optimizer = SoftPromptOptimizer(
        model, tokenizer,
        num_tokens=config.num_soft_tokens,
        device=config.torch_device,
        dtype=config.torch_dtype,
    )
    result = optimizer.optimize(
        target_text=target_text,
        context_text=context_text,
        lr=config.learning_rate,
        num_steps=config.num_steps,
        verbose=True,
        experiment_dir=exp_dir,
    )
    print(f"Final soft prompt loss: {result['final_loss']:.4f}")

    # Step 2: Nearest-neighbor decode
    soft_embeddings = optimizer.get_embeddings()
    embed_layer = model.get_input_embeddings()
    assert embed_layer is not None
    embed_matrix = embed_layer.weight.detach()
    nn_ids = nearest_neighbor_decode(soft_embeddings, embed_matrix)
    nn_text = tokenizer.decode(nn_ids, skip_special_tokens=True)

    # Step 3: GCG refinement
    target_ids = tokenizer.encode(target_text, return_tensors="pt", add_special_tokens=False).squeeze(0)
    print(f"\n--- GCG Search ({config.gcg_steps} steps) ---")
    print(f"Initializing from nearest-neighbor projection of soft prompt")
    gcg_ids, gcg_losses = gcg_search(
        model, tokenizer,
        initial_ids=nn_ids,
        target_ids=target_ids,
        context_ids=None,
        topk=config.gcg_topk,
        batch_size=config.gcg_batch_size,
        num_steps=config.gcg_steps,
        verbose=True,
        experiment_dir=exp_dir,
    )
    gcg_text = tokenizer.decode(gcg_ids, skip_special_tokens=True)
    print(f"GCG recovered prompt: {gcg_text!r}")
    print(f"GCG final loss: {gcg_losses[-1]:.4f}")

    # Step 4: Verify by generating
    print("\n--- Verification ---")
    input_text = tokenizer.decode(gcg_ids, skip_special_tokens=False)
    inputs = tokenizer(input_text, return_tensors="pt").to(config.torch_device)
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=50, do_sample=False)
    generated_text = tokenizer.decode(gen[0], skip_special_tokens=True)
    print(f"Generated from recovered prompt: {generated_text!r}")

    print(f"\nExperiment artifacts saved to: {exp_dir}")

    return {
        "soft_prompt_result": result,
        "nn_text": nn_text,
        "gcg_text": gcg_text,
        "gcg_losses": gcg_losses,
        "generated_text": generated_text,
        "experiment_dir": str(exp_dir),
    }


if __name__ == "__main__":
    run_demo()
