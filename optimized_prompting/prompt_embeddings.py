"""
Simplified OptimizablePromptEmbeddings using only soft prompts.

This version removes the problematic hook-based optimization in favor
of the correct soft prompt approach with proper gradient flow.
"""

from typing import Optional, Dict, Any
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import PromptOptimizationConfig
from .model_adapters import ModelAdapter, create_model_adapter, ModelType
from .soft_prompt_optimizer import SoftPromptOptimizer
from .exceptions import (
    InitializationError,
    ModelLoadingError,
    SerializationError,
    UninitializedError
)


class OptimizablePromptEmbeddings(nn.Module):
    """
    Simplified class for optimizable soft prompt embeddings.

    This version only uses soft prompts (learnable embeddings) which
    provide proper gradient flow, unlike the hook-based approach.
    """

    def __init__(self, config: PromptOptimizationConfig):
        """
        Initialize with configuration.

        Args:
            config: Configuration object with all parameters.
        """
        super().__init__()
        self.config = config

        # Model components
        self.model: Optional[nn.Module] = None
        self.tokenizer: Optional[Any] = None
        self.model_adapter: Optional[ModelAdapter] = None
        self.soft_prompt_optimizer: Optional[SoftPromptOptimizer] = None

        # Initialize model if specified
        if config.model_name:
            self._load_model()

    @classmethod
    def from_text(
        cls,
        text: str,
        model_name: str = "facebook/opt-125m",
        device: Optional[torch.device] = None,
        num_tokens: int = 20
    ) -> "OptimizablePromptEmbeddings":
        """
        Create from text with automatic soft prompt initialization.

        Args:
            text: Initial text (not used for soft prompts, kept for compatibility).
            model_name: Name of the model to use.
            device: Device to use (default: auto-detect).
            num_tokens: Number of soft prompt tokens to use.

        Returns:
            Initialized OptimizablePromptEmbeddings instance.
        """
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Create config
        config = PromptOptimizationConfig(
            model_name=model_name,
            device=device
            # model_type will be auto-detected
        )

        # Create instance
        instance = cls(config)

        # Enable soft prompts by default
        instance.enable_soft_prompts(num_tokens=num_tokens)

        return instance

    def _load_model(self) -> None:
        """Load model and tokenizer."""
        if not self.config.model_name:
            raise ModelLoadingError("No model name specified in config.")

        try:
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            # Load model
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config.model_name,
                torch_dtype=self.config.dtype
            )
            self.model.eval()
            self.model.to(self.config.device)

            # Create model adapter (auto-detect type from model name)
            from .model_adapters import detect_model_type
            model_type = detect_model_type(self.config.model_name)
            self.model_adapter = create_model_adapter(
                model_type, self.model
            )

            # Update config with model info
            if hasattr(self.model.config, 'hidden_size'):
                self.config.hidden_size = self.model.config.hidden_size
            if hasattr(self.model.config, 'num_hidden_layers'):
                self.config.num_layers = self.model.config.num_hidden_layers

        except Exception as e:
            raise ModelLoadingError(f"Failed to load model {self.config.model_name}: {e}")

    def enable_soft_prompts(self, num_tokens: int = 20) -> None:
        """
        Enable soft prompt optimization.

        Args:
            num_tokens: Number of soft prompt tokens to use.
        """
        if not self.model or not self.tokenizer:
            raise UninitializedError("Model must be loaded before enabling soft prompts.")

        # Create soft prompt optimizer
        self.soft_prompt_optimizer = SoftPromptOptimizer(
            model=self.model,
            tokenizer=self.tokenizer,
            model_adapter=self.model_adapter,
            config=self.config,
            num_tokens=num_tokens
        )

    def optimize(
        self,
        target_text: str,
        context_text: Optional[str] = None,
        learning_rate: Optional[float] = None,
        num_steps: Optional[int] = None,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Optimize soft prompts to generate target text.

        Args:
            target_text: Text to optimize towards.
            context_text: Context to append after soft prompts (RECOMMENDED).
                         Without context, soft prompts may not generate meaningful output.
            learning_rate: Learning rate for optimization.
            num_steps: Number of optimization steps.
            verbose: Whether to print progress.

        Returns:
            Dictionary with optimization results.

        Example:
            >>> embeddings.optimize(
            ...     target_text=" is the capital of France",
            ...     context_text="Paris",
            ...     learning_rate=0.05,
            ...     num_steps=100
            ... )
        """
        if not self.soft_prompt_optimizer:
            raise UninitializedError(
                "Soft prompts not enabled. Call enable_soft_prompts() first."
            )

        if not context_text:
            print("⚠️  Warning: Optimizing without context may not produce meaningful results.")
            print("   Consider providing context_text for better generation.")

        return self.soft_prompt_optimizer.optimize(
            target_text,
            context_text,
            learning_rate or self.config.learning_rate,
            num_steps or 100,
            verbose
        )

    def generate(
        self,
        input_text: Optional[str] = None,
        max_new_tokens: int = 50,
        temperature: float = 0.7,
        top_p: float = 0.9,
        do_sample: bool = True
    ) -> str:
        """
        Generate text using optimized soft prompts.

        Args:
            input_text: Optional input text to append after soft prompts.
            max_new_tokens: Maximum number of tokens to generate.
            temperature: Sampling temperature.
            top_p: Nucleus sampling parameter.
            do_sample: Whether to use sampling or greedy decoding.

        Returns:
            Generated text string.
        """
        if not self.soft_prompt_optimizer:
            raise UninitializedError(
                "Soft prompts not enabled. Call enable_soft_prompts() first."
            )

        # If input text provided, use it as context
        if input_text:
            input_ids = self.tokenizer(
                input_text,
                return_tensors="pt",
                add_special_tokens=False
            )["input_ids"].to(self.config.device)

            # Forward with soft prompts + input
            outputs = self.soft_prompt_optimizer.forward(input_ids=input_ids)

            # Generate from combined embeddings
            generated_ids = self.model.generate(
                inputs_embeds=outputs.hidden_states[-1],
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )

            # When using inputs_embeds, generate returns only new tokens
            # Not the input positions, so we decode everything
            text = self.tokenizer.decode(
                generated_ids[0],
                skip_special_tokens=True
            )
        else:
            # Use the standard generate method
            text = self.soft_prompt_optimizer.generate(
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample
            )

        return text

    def save(self, path: str) -> None:
        """
        Save soft prompts to file.

        Args:
            path: Path to save file.
        """
        if not self.soft_prompt_optimizer:
            raise UninitializedError("No soft prompts to save.")

        state = {
            'config': self.config.__dict__,
            'num_tokens': self.soft_prompt_optimizer.num_tokens,
            'soft_embeddings': self.soft_prompt_optimizer.soft_embeddings.detach().cpu(),
            'model_name': self.config.model_name
        }

        torch.save(state, path)

    @classmethod
    def load(cls, path: str, device: Optional[torch.device] = None) -> "OptimizablePromptEmbeddings":
        """
        Load soft prompts from file.

        Args:
            path: Path to saved file.
            device: Device to load to.

        Returns:
            Loaded instance.
        """
        state = torch.load(path, map_location='cpu', weights_only=False)

        # Create config
        config = PromptOptimizationConfig(**state['config'])
        if device is not None:
            config.device = device

        # Create instance
        instance = cls(config)

        # Enable soft prompts with saved embeddings
        instance.enable_soft_prompts(num_tokens=state['num_tokens'])
        instance.soft_prompt_optimizer.soft_embeddings.data = state['soft_embeddings'].to(config.device)

        return instance

    def get_soft_embeddings(self) -> Optional[torch.Tensor]:
        """Get the current soft prompt embeddings."""
        if self.soft_prompt_optimizer:
            return self.soft_prompt_optimizer.get_soft_embeddings()
        return None

    def __repr__(self) -> str:
        """String representation."""
        parts = [f"OptimizablePromptEmbeddings("]
        if self.config.model_name:
            parts.append(f"  model='{self.config.model_name}'")
        if self.soft_prompt_optimizer:
            parts.append(f"  soft_prompts={self.soft_prompt_optimizer.num_tokens} tokens")
        parts.append(f"  device={self.config.device}")
        parts.append(")")
        return "\n".join(parts)