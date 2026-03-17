"""Full pipeline demo: soft prompt optimization -> GCG discrete token recovery."""

import json
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from optimized_prompting.config import Config
from optimized_prompting.soft_prompt import SoftPromptOptimizer
from optimized_prompting.gcg import nearest_neighbor_decode, gcg_search
from optimized_prompting.loss import prompt_loss


def run_demo(config: Config | None = None) -> dict:
    """Run the full optimization pipeline.

    1. Load model + tokenizer
    2. Optimize soft prompt embeddings
    3. Use nearest-neighbor decoded tokens from the generator
    4. Refine with GCG search
    5. Verify by generating from recovered prompt

    Args:
        config: Pipeline configuration. Uses defaults if None.

    Returns:
        Dict with pipeline results.
    """
    if config is None:
        config = Config()

    # Setup experiment directory
    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M")
    experiment_dir = Path(".experiments") / timestamp
    experiment_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model: {config.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name, torch_dtype=config.torch_dtype
    ).to(config.torch_device)  # type: ignore[arg-type]

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    target_text = "The quick brown fox jumps over the lazy dog"

    # Step 1: Soft prompt optimization
    print(f"\n--- Soft Prompt Optimization ({config.num_steps} steps) ---")
    optimizer = SoftPromptOptimizer(
        model, tokenizer,
        num_tokens=config.num_soft_tokens,
        device=config.torch_device,
        dtype=config.torch_dtype,
    )

    soft_prompt_dir = experiment_dir / "soft_prompt"
    soft_prompt_dir.mkdir(exist_ok=True)
    checkpoint_dir = soft_prompt_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    history_path = soft_prompt_dir / "history.jsonl"

    last_step = None
    for step_data in optimizer.optimize(target_text=target_text, lr=config.learning_rate, num_steps=config.num_steps):
        step = step_data["step"]
        loss = step_data["loss"]
        nn_text = step_data["nn_text"]
        last_step = step_data

        if step % 10 == 0:
            print(f"Step {step}: loss={loss:.4f} | {nn_text!r}")

        with open(history_path, "a") as f:
            record = {"step": step, "loss": loss, "nn_text": nn_text, "nn_ids": step_data["nn_ids"]}
            f.write(json.dumps(record) + "\n")

        if step % 10 == 0 or step == config.num_steps - 1:
            torch.save(
                {"step": step, "loss": loss, "embeddings": step_data["embeddings"]},
                checkpoint_dir / f"step_{step:04d}.pt",
            )

    assert last_step is not None
    nn_ids = torch.tensor(last_step["nn_ids"])
    nn_text = last_step["nn_text"]
    print(f"Final loss: {last_step['loss']:.4f}")

    # Step 2: GCG refinement
    target_ids = tokenizer.encode(target_text, return_tensors="pt", add_special_tokens=False).squeeze(0)
    print(f"\n--- GCG Search ({config.gcg_steps} steps) ---")
    init_loss = prompt_loss(model, nn_ids, target_ids)
    print(f"Initializing from text: {nn_text!r} (loss={init_loss:.4f})")

    gcg_dir = experiment_dir / "gcg"
    gcg_dir.mkdir(exist_ok=True)
    gcg_history_path = gcg_dir / "history.jsonl"

    last_gcg = None
    for step_data in gcg_search(
        model, tokenizer,
        initial_ids=nn_ids,
        target_ids=target_ids,
        topk=config.gcg_topk,
        batch_size=config.gcg_batch_size,
        num_steps=config.gcg_steps,
    ):
        step = step_data["step"]
        loss = step_data["loss"]
        text = step_data["text"]
        last_gcg = step_data

        if step % 10 == 0 or step == config.gcg_steps - 1:
            print(f"GCG step {step}: loss={loss:.4f} | {text!r}")

        with open(gcg_history_path, "a") as f:
            f.write(json.dumps(step_data) + "\n")

    assert last_gcg is not None
    gcg_ids = torch.tensor(last_gcg["token_ids"])
    gcg_text = last_gcg["text"]

    # Step 3: Verify
    print("\n--- Verification ---")
    input_text = tokenizer.decode(gcg_ids, skip_special_tokens=False)
    inputs = tokenizer(input_text, return_tensors="pt").to(config.torch_device)
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=50, do_sample=False)
    generated_text = tokenizer.decode(gen[0], skip_special_tokens=True)
    print(f"Generated from recovered prompt: {generated_text!r}")

    print(f"\nExperiment artifacts saved to {experiment_dir}")

    return {
        "nn_text": nn_text,
        "gcg_text": gcg_text,
        "generated_text": generated_text,
        "experiment_dir": str(experiment_dir),
    }


if __name__ == "__main__":
    run_demo()
