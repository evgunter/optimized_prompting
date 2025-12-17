"""
Soft prompt optimization using learnable embeddings.

This module implements soft prompt optimization where learnable embeddings
are prepended to the input sequence, allowing full gradient flow through
all layers of the model.
"""

from typing import Optional, Dict, Any, List
import torch
import torch.nn as nn
from einops import rearrange

from .activation_manager import ActivationManager
from .model_adapters import ModelAdapter
from .config import PromptOptimizationConfig
from .exceptions import OptimizationError, UninitializedError


class SoftPromptOptimizer:
    """
    Optimizes soft prompts using learnable embeddings.

    Instead of replacing activations with hooks, this approach:
    1. Creates learnable embedding parameters
    2. Prepends them to the input embeddings
    3. Lets gradients flow naturally through the model
    """

    def __init__(self,
                 model: nn.Module,
                 model_adapter: ModelAdapter,
                 tokenizer,
                 config: PromptOptimizationConfig,
                 num_tokens: int):
        """
        Initialize the soft prompt optimizer.

        Args:
            model: The language model to optimize with.
            model_adapter: Adapter for model-specific operations.
            tokenizer: Tokenizer for text encoding.
            config: Optimization configuration.
            num_tokens: Number of soft prompt tokens.
        """
        self.model = model
        self.model_adapter = model_adapter
        self.tokenizer = tokenizer
        self.config = config
        self.num_tokens = num_tokens

        # Get model dimensions
        self.hidden_size = model_adapter.get_hidden_size()

        # Initialize soft prompt embeddings (learnable parameters)
        self.soft_embeddings = nn.Parameter(
            torch.randn(num_tokens, self.hidden_size,
                       device=config.device, dtype=config.dtype) * 0.02
        )

        # Keep model in eval mode (we're only training the soft prompt)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    def get_inputs_embeds(self, input_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Prepare input embeddings - soft prompts fully replace the input.

        Args:
            input_ids: Optional continuation token IDs (only used if we want to append after soft prompts).

        Returns:
            Soft prompt embeddings (potentially with continuation appended).
        """
        batch_size = 1 if input_ids is None else input_ids.shape[0]

        # Expand soft embeddings to batch size
        soft_embeds_expanded = self.soft_embeddings.unsqueeze(0).expand(
            batch_size, -1, -1
        )

        # By default, soft prompts fully replace the input
        # Only concatenate with continuation if explicitly provided
        if input_ids is not None and input_ids.shape[1] > 0:
            # Get embeddings for the continuation tokens
            embed_layer = self.model_adapter.get_embedding_layer()
            continuation_embeds = embed_layer(input_ids)

            # Concatenate soft prompts with continuation
            combined_embeds = torch.cat([soft_embeds_expanded, continuation_embeds], dim=1)
        else:
            # Just use soft prompts as the full input
            combined_embeds = soft_embeds_expanded

        return combined_embeds

    def forward(self, input_ids: Optional[torch.Tensor] = None,
                attention_mask: Optional[torch.Tensor] = None):
        """
        Forward pass through model with soft prompts.

        Args:
            input_ids: Optional continuation token IDs.
            attention_mask: Optional attention mask for continuation.

        Returns:
            Model outputs.
        """
        # Get combined embeddings
        inputs_embeds = self.get_inputs_embeds(input_ids)

        # Prepare attention mask
        batch_size = inputs_embeds.shape[0]
        total_length = inputs_embeds.shape[1]

        if attention_mask is not None:
            # Prepend ones for soft prompt positions
            soft_prompt_mask = torch.ones(
                batch_size, self.num_tokens,
                device=attention_mask.device,
                dtype=attention_mask.dtype
            )
            full_attention_mask = torch.cat([soft_prompt_mask, attention_mask], dim=1)
        else:
            # All ones
            full_attention_mask = torch.ones(
                batch_size, total_length,
                device=inputs_embeds.device,
                dtype=torch.long
            )

        # Forward pass through model using embeddings directly
        outputs = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=full_attention_mask,
            output_hidden_states=True,
            use_cache=False
        )

        return outputs

    def compute_loss(self, model_outputs, target_ids: torch.Tensor) -> torch.Tensor:
        """
        Compute loss for soft prompt optimization.

        Args:
            model_outputs: Model outputs from forward pass.
            target_ids: Target token IDs.

        Returns:
            Cross-entropy loss.
        """
        logits = model_outputs.logits

        # We want the soft prompt to predict the target
        # Use the last position of the soft prompt to predict the first target token
        soft_prompt_logits = logits[:, self.num_tokens - 1, :]
        first_target = target_ids[:, 0]

        loss = nn.CrossEntropyLoss()(soft_prompt_logits, first_target)

        # Optionally, compute loss over multiple positions
        if target_ids.shape[1] > 1 and logits.shape[1] > self.num_tokens:
            # Additional loss for subsequent positions
            for i in range(1, min(target_ids.shape[1], logits.shape[1] - self.num_tokens)):
                pos_logits = logits[:, self.num_tokens + i - 1, :]
                pos_target = target_ids[:, i]
                loss += nn.CrossEntropyLoss()(pos_logits, pos_target)

        return loss

    def optimize(self, target_text: str,
                context_text: Optional[str] = None,
                learning_rate: float = 0.01,
                num_steps: int = 100,
                verbose: bool = True) -> Dict[str, Any]:
        """
        Optimize soft prompts to generate target text.

        Args:
            target_text: Target text to optimize towards.
            context_text: Optional context to append after soft prompts (for context-based training).
            learning_rate: Learning rate for optimization.
            num_steps: Number of optimization steps.
            verbose: Whether to print progress.

        Returns:
            Optimization results dictionary.
        """
        # Tokenize target
        target_tokens = self.tokenizer(
            target_text, return_tensors="pt", add_special_tokens=False
        )["input_ids"].to(self.config.device)

        # Tokenize context if provided
        if context_text:
            context_tokens = self.tokenizer(
                context_text, return_tensors="pt", add_special_tokens=False
            )["input_ids"].to(self.config.device)
        else:
            context_tokens = None

        # Create optimizer for soft embeddings only
        optimizer = torch.optim.Adam([self.soft_embeddings], lr=learning_rate)

        losses = []
        best_loss = float('inf')

        for step in range(num_steps):
            optimizer.zero_grad()

            if context_text and context_tokens is not None:
                # Context-based training: soft prompts + context should predict target
                outputs = self.forward(input_ids=context_tokens)

                # Get logits after soft prompts
                logits = outputs.logits
                if logits.shape[1] > self.num_tokens:
                    context_logits = logits[:, self.num_tokens:, :]

                    # Create targets: context should predict target
                    full_sequence = torch.cat([context_tokens, target_tokens], dim=1)
                    targets = full_sequence[:, 1:]  # Shift for next-token prediction

                    min_len = min(context_logits.shape[1], targets.shape[1])
                    if min_len > 0:
                        loss = nn.CrossEntropyLoss()(
                            context_logits[:, :min_len].reshape(-1, logits.shape[-1]),
                            targets[:, :min_len].reshape(-1)
                        )
                    else:
                        loss = self.compute_loss(outputs, target_tokens)
                else:
                    loss = self.compute_loss(outputs, target_tokens)
            else:
                # Original training: soft prompts directly predict target
                outputs = self.forward()
                loss = self.compute_loss(outputs, target_tokens)

            # Backward pass
            loss.backward()

            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_([self.soft_embeddings], max_norm=1.0)

            # Optimizer step
            optimizer.step()

            # Track progress
            loss_value = loss.item()
            losses.append(loss_value)

            if loss_value < best_loss:
                best_loss = loss_value

            if verbose and (step == 0 or (step + 1) % 10 == 0 or step == num_steps - 1):
                print(f"Step {step + 1}/{num_steps}, Loss: {loss_value:.4f}")

        return {
            "losses": losses,
            "best_loss": best_loss,
            "final_loss": losses[-1] if losses else None
        }

    def generate(self, max_new_tokens: int = 50,
                temperature: float = 0.7,
                top_p: float = 0.9,
                do_sample: bool = True,
                prime_with_target: bool = False,
                decode_soft_prompt_positions: bool = False) -> str:
        """
        Generate text using optimized soft prompts.

        Args:
            max_new_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            top_p: Nucleus sampling probability.
            do_sample: Whether to use sampling.
            prime_with_target: If True, start generation with a space to avoid immediate EOS.
            decode_soft_prompt_positions: If True, decode predictions at soft prompt positions.
                Set to True when soft prompts are trained to directly output target text.
                Set to False when soft prompts are used as context for generation.

        Returns:
            Generated text string.
        """
        with torch.no_grad():
            if prime_with_target:
                # Add a continuation token to avoid immediate EOS
                # The soft prompts are trained to output specific text,
                # so we need to prime generation
                prime_ids = self.tokenizer.encode(" ", add_special_tokens=False, return_tensors="pt").to(self.config.device)
                inputs_embeds = self.get_inputs_embeds(prime_ids)
            else:
                # Get soft prompt embeddings only
                inputs_embeds = self.get_inputs_embeds()

            # Generate from soft prompts
            generated_ids = self.model.generate(
                inputs_embeds=inputs_embeds,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

            # Decode the generated text
            if decode_soft_prompt_positions:
                # Decode including soft prompt positions (for direct optimization)
                # This is for when soft prompts are trained to directly output target text
                # Find first EOS token to avoid decoding past it
                eos_positions = (generated_ids[0] == self.tokenizer.eos_token_id).nonzero()
                if len(eos_positions) > 0:
                    end_pos = eos_positions[0].item()
                    generated_text = self.tokenizer.decode(
                        generated_ids[0][:end_pos],
                        skip_special_tokens=True
                    )
                else:
                    generated_text = self.tokenizer.decode(
                        generated_ids[0],
                        skip_special_tokens=True
                    )
            else:
                # Skip soft prompt positions (for context-based generation)
                if prime_with_target:
                    # Skip soft prompt positions and prime token
                    start_idx = self.num_tokens + 1
                else:
                    # Skip soft prompt positions
                    start_idx = self.num_tokens

                if generated_ids.shape[1] > start_idx:
                    generated_text = self.tokenizer.decode(
                        generated_ids[0][start_idx:],
                        skip_special_tokens=True
                    )
                else:
                    # If nothing generated beyond prompts
                    generated_text = ""

            return generated_text

    def get_soft_embeddings(self) -> torch.Tensor:
        """Get the current soft prompt embeddings."""
        return self.soft_embeddings.detach().clone()

    def decode_soft_prompt(self) -> str:
        """
        Attempt to decode soft prompts to text using nearest neighbors.

        Returns:
            Approximate text representation of soft prompts.
        """
        with torch.no_grad():
            # Get embedding matrix from model
            embed_layer = self.model_adapter.get_embedding_layer()
            if hasattr(embed_layer, 'weight'):
                embed_matrix = embed_layer.weight  # [vocab_size, hidden_size]
            else:
                return "[Cannot decode - no embedding matrix]"

            # Compute cosine similarity
            soft_norm = torch.nn.functional.normalize(self.soft_embeddings, p=2, dim=-1)
            embed_norm = torch.nn.functional.normalize(embed_matrix, p=2, dim=-1)

            similarities = torch.matmul(soft_norm, embed_norm.T)  # [num_tokens, vocab_size]

            # Get nearest tokens
            nearest_tokens = torch.argmax(similarities, dim=-1)

            # Decode
            decoded = self.tokenizer.decode(nearest_tokens, skip_special_tokens=True)

            return decoded