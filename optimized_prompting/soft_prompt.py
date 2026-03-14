"""Soft prompt optimization via gradient descent on continuous embeddings."""

import json
from pathlib import Path

import torch
import torch.nn as nn
from torch import Tensor
from transformers import PreTrainedModel, PreTrainedTokenizerBase
from transformers.modeling_outputs import CausalLMOutput

from optimized_prompting.loss import make_labels


class SoftPromptOptimizer:
    """Optimizes continuous soft prompt embeddings to steer model generation."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        num_tokens: int = 20,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.num_tokens = num_tokens
        self.device = torch.device(device)
        self.dtype = dtype

        hidden_size = model.config.hidden_size
        self.embed_layer = model.get_input_embeddings()

        # Freeze all model parameters
        for param in model.parameters():
            param.requires_grad = False

        # Initialize soft embeddings
        self.soft_embeddings = nn.Parameter(
            torch.randn(num_tokens, hidden_size, device=self.device, dtype=self.dtype) * 0.02
        )

    def get_inputs_embeds(self, input_ids: Tensor | None = None) -> Tensor:
        """Build inputs_embeds by concatenating soft embeddings with optional input embeddings.

        Args:
            input_ids: Optional token IDs to embed and append after soft embeddings.

        Returns:
            Tensor of shape (1, num_soft + num_input, hidden_size).
        """
        soft = self.soft_embeddings.unsqueeze(0)  # (1, num_tokens, hidden)
        if input_ids is not None:
            if input_ids.dim() == 1:
                input_ids = input_ids.unsqueeze(0)
            input_embeds = self.embed_layer(input_ids)
            return torch.cat([soft, input_embeds], dim=1)
        return soft

    def forward(self, input_ids: Tensor | None = None, labels: Tensor | None = None) -> CausalLMOutput:
        """Forward pass through the model with soft prompt embeddings prepended.

        Args:
            input_ids: Optional token IDs to append after soft embeddings.
            labels: Optional labels for loss computation.

        Returns:
            CausalLMOutput from the model.
        """
        inputs_embeds = self.get_inputs_embeds(input_ids)
        batch_size, seq_len, _ = inputs_embeds.shape
        attention_mask = torch.ones(batch_size, seq_len, device=self.device, dtype=torch.long)

        kwargs = dict(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=False,
        )
        if labels is not None:
            if labels.dim() == 1:
                labels = labels.unsqueeze(0)
            kwargs["labels"] = labels

        return self.model(**kwargs)

    def optimize(
        self,
        target_text: str,
        context_text: str | None = None,
        lr: float = 1e-2,
        num_steps: int = 100,
        verbose: bool = False,
        experiment_dir: Path | None = None,
        checkpoint_every: int = 10,
    ) -> dict:
        """Optimize soft embeddings to produce target_text.

        Args:
            target_text: Text the model should generate.
            context_text: Optional context to prepend to target during training.
            lr: Learning rate.
            num_steps: Number of optimization steps.
            verbose: Print loss every 10 steps.
            experiment_dir: Optional directory to save checkpoints and loss history.
            checkpoint_every: Save embedding checkpoint every N steps.

        Returns:
            Dict with 'losses', 'best_loss', 'final_loss'.
        """
        target_ids = self.tokenizer.encode(target_text, return_tensors="pt", add_special_tokens=False).squeeze(0).to(self.device)

        context_ids = None
        if context_text is not None:
            context_ids = self.tokenizer.encode(context_text, return_tensors="pt", add_special_tokens=False).squeeze(0).to(self.device)

        # Build the sequence that follows the soft prompt
        if context_ids is not None:
            suffix_ids = torch.cat([context_ids, target_ids])
        else:
            suffix_ids = target_ids

        # Labels: -100 for soft tokens + context, real IDs for target
        num_prompt = self.num_tokens + (len(context_ids) if context_ids is not None else 0)
        labels = make_labels(num_prompt, target_ids)

        optimizer = torch.optim.Adam([self.soft_embeddings], lr=lr)
        losses = []
        best_loss = float("inf")

        if experiment_dir is not None:
            checkpoint_dir = experiment_dir / "soft_prompt_checkpoints"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)

        for step in range(num_steps):
            optimizer.zero_grad()
            outputs = self.forward(input_ids=suffix_ids, labels=labels)
            loss = outputs.loss
            assert loss is not None
            loss.backward()
            torch.nn.utils.clip_grad_norm_([self.soft_embeddings], 1.0)
            optimizer.step()

            loss_val = loss.item()
            losses.append(loss_val)
            best_loss = min(best_loss, loss_val)

            if verbose and step % 10 == 0:
                print(f"Step {step}: loss={loss_val:.4f}")

            if experiment_dir is not None:
                # Append loss to JSONL every step
                loss_path = experiment_dir / "soft_prompt_loss.jsonl"
                with open(loss_path, "a") as f:
                    record = {"step": step, "loss": loss_val}
                    f.write(json.dumps(record) + "\n")

                # Save checkpoint every checkpoint_every steps and at the final step
                is_final = step == num_steps - 1
                if step % checkpoint_every == 0 or is_final:
                    ckpt_path = checkpoint_dir / f"step_{step:04d}.pt"
                    torch.save(
                        {"step": step, "loss": loss_val, "embeddings": self.soft_embeddings.detach().clone()},
                        ckpt_path,
                    )

        return {"losses": losses, "best_loss": best_loss, "final_loss": losses[-1]}

    def generate(
        self,
        input_text: str | None = None,
        max_new_tokens: int = 50,
        **kwargs,
    ) -> str:
        """Generate text using the optimized soft prompt.

        Args:
            input_text: Optional text to append after soft prompt.
            max_new_tokens: Maximum tokens to generate.

        Returns:
            Generated text as a string.
        """
        input_ids = None
        if input_text is not None:
            input_ids = self.tokenizer.encode(input_text, return_tensors="pt", add_special_tokens=False).squeeze(0).to(self.device)

        with torch.no_grad():
            inputs_embeds = self.get_inputs_embeds(input_ids)
            batch_size, seq_len, _ = inputs_embeds.shape
            attention_mask = torch.ones(batch_size, seq_len, device=self.device, dtype=torch.long)

            outputs = self.model.generate(  # type: ignore[operator]
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                **kwargs,
            )

        # The generate output includes the full sequence; decode only new tokens
        assert isinstance(outputs, torch.Tensor)
        generated_ids = outputs[0][seq_len:] if outputs.shape[1] > seq_len else outputs[0]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True)

    def get_embeddings(self) -> Tensor:
        """Return a detached copy of the soft embeddings."""
        return self.soft_embeddings.detach().clone()
