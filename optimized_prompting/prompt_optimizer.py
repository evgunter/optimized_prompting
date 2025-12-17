"""
Prompt optimization functionality.

This module provides the core optimization logic for training
prompt activations to generate desired outputs.
"""

from typing import Optional, List, Dict, Any, Tuple
import torch
import torch.nn as nn
from einops import rearrange

from .activation_manager import ActivationManager
from .model_adapters import ModelAdapter
from .config import PromptOptimizationConfig
from .exceptions import OptimizationError, UninitializedError


class PromptOptimizer:
    """
    Handles optimization of prompt activations.

    This class implements the training loop and optimization logic
    for learning prompt activations that generate desired outputs.
    """

    def __init__(self, activation_manager: ActivationManager,
                 model_adapter: ModelAdapter,
                 model: nn.Module,
                 tokenizer,
                 config: PromptOptimizationConfig):
        """
        Initialize the prompt optimizer.

        Args:
            activation_manager: Manager containing activations to optimize.
            model_adapter: Adapter for the model architecture.
            model: The language model to use for optimization.
            tokenizer: Tokenizer for encoding target text.
            config: Configuration for optimization.
        """
        self.activation_manager = activation_manager
        self.model_adapter = model_adapter
        self.model = model
        self.tokenizer = tokenizer
        self.config = config

        # Ensure model is in eval mode (we're not training the model itself)
        self.model.eval()

    def compute_loss(self, model_outputs, target_ids: torch.Tensor,
                    prompt_length: int) -> torch.Tensor:
        """
        Compute cross-entropy loss for predicting target tokens.

        Args:
            model_outputs: Output from the model forward pass.
            target_ids: Target token IDs to optimize towards.
            prompt_length: Number of prompt tokens.

        Returns:
            Cross-entropy loss tensor.

        Raises:
            OptimizationError: If loss computation fails.
        """
        try:
            logits = model_outputs.logits
            loss_fct = nn.CrossEntropyLoss()

            # If we have no continuation, use the last prompt position to predict the first target token
            if logits.shape[1] <= prompt_length:
                # Use last position of prompt to predict first target token
                last_logits = logits[:, -1, :]  # [batch_size, vocab_size]
                first_target = target_ids[:, 0]  # [batch_size]
                loss = loss_fct(last_logits, first_target)
                return loss

            # Extract continuation logits (skip prompt tokens)
            continuation_logits = logits[:, prompt_length:, :]
            continuation_length = continuation_logits.shape[1]
            target_length = target_ids.shape[1]

            if continuation_length <= 0:
                # No continuation tokens to compute loss on
                return torch.tensor(0.0, device=logits.device, requires_grad=True)

            # Handle length mismatches
            if continuation_length > target_length:
                # Pad target with EOS tokens
                pad_length = continuation_length - target_length
                eos_padding = torch.full(
                    (target_ids.shape[0], pad_length),
                    self.tokenizer.eos_token_id,
                    device=target_ids.device,
                    dtype=target_ids.dtype,
                )
                padded_target = torch.cat([target_ids, eos_padding], dim=1)
                relevant_targets = padded_target
            elif target_length > continuation_length:
                # Truncate target to match continuation
                relevant_targets = target_ids[:, :continuation_length]
            else:
                # Lengths match
                relevant_targets = target_ids

            # Compute loss
            loss = loss_fct(
                rearrange(continuation_logits, "batch seq vocab -> (batch seq) vocab"),
                rearrange(relevant_targets, "batch seq -> (batch seq)"),
            )

            return loss

        except Exception as e:
            raise OptimizationError(f"Failed to compute loss: {e}")

    def _create_activation_hooks(self, continuation_ids: Optional[torch.Tensor] = None
                                ) -> List[Tuple[nn.Module, Any]]:
        """
        Create forward hooks for injecting custom activations.

        Args:
            continuation_ids: Optional continuation token IDs.

        Returns:
            List of (module, hook_handle) tuples.
        """
        hooks = []
        layers = self.model_adapter.get_layers()

        for layer_idx, layer in enumerate(layers):
            def create_hook_fn(idx):
                """Create a hook function for a specific layer."""
                def hook_fn(module, input, output):
                    # Extract hidden states from output
                    if isinstance(output, tuple):
                        hidden_states = output[0]
                    else:
                        hidden_states = output

                    # Get custom activations for this layer
                    # This should always succeed if the model and activations are configured correctly
                    custom_activations = self.activation_manager.get_layer_activation(idx)

                    # Inject custom activations
                    batch_size = hidden_states.shape[0]
                    device = hidden_states.device

                    # Expand activations to batch size
                    expanded_activations = custom_activations.unsqueeze(0).expand(
                        batch_size, -1, -1
                    ).to(device)

                    # Combine prompt and continuation activations
                    if continuation_ids is not None and continuation_ids.shape[1] > 0:
                        prompt_len = self.activation_manager.num_tokens
                        total_len = hidden_states.shape[1]

                        if total_len > prompt_len:
                            # Concatenate our activations with the continuation
                            new_hidden_states = torch.cat([
                                expanded_activations,
                                hidden_states[:, prompt_len:]
                            ], dim=1)
                        else:
                            new_hidden_states = expanded_activations[:, :total_len]
                    else:
                        # Just use our activations
                        new_hidden_states = expanded_activations

                    # Preserve output format
                    if isinstance(output, tuple):
                        return (new_hidden_states,) + output[1:]
                    else:
                        return new_hidden_states

                return hook_fn

            hook_handle = layer.register_forward_hook(create_hook_fn(layer_idx))
            hooks.append((layer, hook_handle))

        return hooks

    def _forward_with_hooks(self, input_ids: Optional[torch.Tensor] = None,
                           attention_mask: Optional[torch.Tensor] = None):
        """
        Run forward pass with activation injection hooks.

        Args:
            input_ids: Optional continuation input IDs.
            attention_mask: Optional attention mask.

        Returns:
            Model outputs.
        """
        # Register hooks
        hooks = self._create_activation_hooks(input_ids)

        try:
            # Prepare inputs
            if input_ids is not None:
                # Create dummy prompt tokens and concatenate
                prompt_ids = torch.zeros(
                    input_ids.shape[0],
                    self.activation_manager.num_tokens,
                    dtype=input_ids.dtype,
                    device=input_ids.device,
                )
                full_input_ids = torch.cat([prompt_ids, input_ids], dim=1)

                if attention_mask is not None:
                    prompt_mask = torch.ones_like(prompt_ids)
                    full_attention_mask = torch.cat([prompt_mask, attention_mask], dim=1)
                else:
                    full_attention_mask = torch.ones_like(full_input_ids)
            else:
                # Prompt-only mode
                full_input_ids = torch.zeros(
                    1, self.activation_manager.num_tokens,
                    dtype=torch.long,
                    device=self.config.device
                )
                full_attention_mask = torch.ones_like(full_input_ids)

            # Run model
            outputs = self.model(
                input_ids=full_input_ids,
                attention_mask=full_attention_mask,
                output_hidden_states=True,
                use_cache=False,
            )

            return outputs

        finally:
            # Always remove hooks
            for _, hook_handle in hooks:
                hook_handle.remove()

    def optimize(self, target_text: str,
                learning_rate: Optional[float] = None,
                num_steps: Optional[int] = None,
                verbose: bool = True) -> Dict[str, Any]:
        """
        Optimize activations to generate target text.

        Args:
            target_text: Text to optimize towards.
            learning_rate: Learning rate (uses config default if None).
            num_steps: Number of optimization steps.
            verbose: Whether to print progress.

        Returns:
            Dictionary with optimization results including losses.

        Raises:
            UninitializedError: If activations not initialized.
            OptimizationError: If optimization fails.
        """
        if self.activation_manager.state.value == "uninitialized":
            raise UninitializedError(
                "Cannot optimize uninitialized activations. "
                "Call initialize() first."
            )

        # Use defaults from config if not specified
        learning_rate = learning_rate or self.config.learning_rate
        num_steps = num_steps or 100

        # Tokenize target text
        target_tokens = self.tokenizer(
            target_text, return_tensors="pt"
        ).input_ids.to(self.config.device)

        # Create optimizer for activations
        optimizer = torch.optim.Adam(
            self.activation_manager.get_all_activations(),
            lr=learning_rate
        )

        # Track optimization metrics
        losses = []
        best_loss = float('inf')
        best_step = 0

        for step in range(num_steps):
            optimizer.zero_grad()

            # Forward pass with custom activations
            outputs = self._forward_with_hooks(
                torch.tensor([[]], dtype=torch.long, device=self.config.device)
            )

            # Compute loss
            loss = self.compute_loss(
                outputs,
                target_tokens,
                self.activation_manager.num_tokens
            )

            # Backward pass
            loss.backward()
            optimizer.step()

            # Track metrics
            loss_value = loss.item()
            losses.append(loss_value)

            if loss_value < best_loss:
                best_loss = loss_value
                best_step = step

            # Print progress
            if verbose and (step == 0 or (step + 1) % 10 == 0 or step == num_steps - 1):
                print(f"Step {step + 1}/{num_steps}, Loss: {loss_value:.4f}")

        # Mark activations as optimized
        self.activation_manager.mark_as_optimized()

        return {
            "losses": losses,
            "best_loss": best_loss,
            "best_step": best_step,
            "final_loss": losses[-1] if losses else None,
        }

    def generate(self, max_new_tokens: int = 50,
                temperature: float = 0.7,
                top_p: float = 0.9,
                do_sample: bool = True) -> str:
        """
        Generate text using current activations.

        Args:
            max_new_tokens: Maximum number of tokens to generate.
            temperature: Sampling temperature.
            top_p: Nucleus sampling parameter.
            do_sample: Whether to use sampling or greedy decoding.

        Returns:
            Generated text string.

        Raises:
            UninitializedError: If activations not initialized.
            OptimizationError: If generation fails.
        """
        try:
            # Use a small continuation trigger
            continuation_start = self.tokenizer.encode(
                " ", add_special_tokens=False, return_tensors="pt"
            ).to(self.config.device)

            # Forward pass with hooks
            outputs = self._forward_with_hooks(continuation_start)

            # Generate from the output embeddings
            generated_ids = self.model.generate(
                inputs_embeds=outputs.hidden_states[-1],
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.pad_token_id,
            )

            # Decode generated tokens
            generated_text = self.tokenizer.decode(
                generated_ids[0], skip_special_tokens=True
            )

            return generated_text

        except Exception as e:
            raise OptimizationError(f"Failed to generate text: {e}")