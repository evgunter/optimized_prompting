"""
Refactored OptimizablePromptEmbeddings class.

This module provides the main interface for working with optimizable
prompt embeddings, now using a cleaner architecture with separated concerns.
"""

from typing import Optional, Dict, Any
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from .activation_manager import ActivationManager, ActivationState
from .config import PromptOptimizationConfig
from .model_adapters import ModelAdapter, create_model_adapter, ModelType
from .prompt_optimizer import PromptOptimizer
from .soft_prompt_optimizer import SoftPromptOptimizer
from .text_decoder import TextDecoder, ArgmaxDecoder, create_decoder
from .exceptions import (
    InitializationError,
    ModelLoadingError,
    SerializationError,
    UninitializedError
)


class OptimizablePromptEmbeddings(nn.Module):
    """
    Main class for optimizable prompt embeddings.

    This refactored version delegates responsibilities to specialized
    components while providing a clean, unified API.
    """

    def __init__(self, config: PromptOptimizationConfig):
        """
        Initialize with configuration.

        Args:
            config: Configuration object with all parameters.
        """
        super().__init__()
        self.config = config

        # Initialize components
        self.activation_manager = ActivationManager(
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            device=config.device,
            dtype=config.dtype,
        )

        # Model components (initialized lazily or in from_text)
        self.model: Optional[nn.Module] = None
        self.tokenizer: Optional[Any] = None
        self.model_adapter: Optional[ModelAdapter] = None
        self.optimizer: Optional[PromptOptimizer] = None
        self.soft_prompt_optimizer: Optional[SoftPromptOptimizer] = None
        self.use_soft_prompts: bool = False
        self.decoder: Optional[TextDecoder] = None

    @classmethod
    def from_text(cls, text: str, model_name: str,
                 device: Optional[torch.device] = None,
                 dtype: torch.dtype = torch.float32,
                 use_cache: bool = True) -> "OptimizablePromptEmbeddings":
        """
        Create from a text prompt, extracting initial activations.

        Args:
            text: The text prompt to initialize from.
            model_name: Name of the model to use.
            device: Device to use for computation.
            dtype: Data type for tensors.
            use_cache: Whether to use KV cache when extracting activations.

        Returns:
            Initialized OptimizablePromptEmbeddings instance.

        Raises:
            ModelLoadingError: If model loading fails.
            InitializationError: If initialization fails.
        """
        try:
            # Create configuration
            config = PromptOptimizationConfig.from_model_name(
                model_name=model_name,
                device=device,
                dtype=dtype,
                seed_prompt=text,
            )

            # Create instance
            instance = cls(config)

            # Load model and tokenizer
            instance._load_model_and_tokenizer()

            # Tokenize the prompt
            inputs = instance.tokenizer(text, return_tensors="pt").to(config.device)
            input_ids = inputs["input_ids"]
            num_tokens = input_ids.shape[1]

            # Initialize activation manager with correct number of tokens
            instance.activation_manager.initialize(num_tokens)

            # Extract activations from model
            with torch.no_grad():
                outputs = instance.model(
                    input_ids=input_ids,
                    output_hidden_states=True,
                    use_cache=use_cache,
                )

                # Copy hidden states to activation manager
                hidden_states = outputs.hidden_states
                activations_list = [
                    hidden_state[0] for hidden_state in hidden_states
                ]

                # Re-initialize with actual activations
                instance.activation_manager = ActivationManager(
                    hidden_size=config.hidden_size,
                    num_layers=config.num_layers,
                    device=config.device,
                    dtype=config.dtype,
                )
                instance.activation_manager.initialize_from_tensors(activations_list)

            # Initialize decoder and optimizer
            instance._initialize_components()

            return instance

        except Exception as e:
            raise InitializationError(f"Failed to create from text: {e}")

    @classmethod
    def from_config(cls, config: PromptOptimizationConfig,
                   initialize_random: bool = False) -> "OptimizablePromptEmbeddings":
        """
        Create from configuration with optional random initialization.

        Args:
            config: Configuration object.
            initialize_random: Whether to randomly initialize activations.

        Returns:
            OptimizablePromptEmbeddings instance.
        """
        instance = cls(config)

        if config.model_type != ModelType.DUMMY:
            instance._load_model_and_tokenizer()

        if initialize_random and config.num_tokens:
            instance.activation_manager.initialize(config.num_tokens)

        if instance.model and instance.tokenizer:
            instance._initialize_components()

        return instance

    def _load_model_and_tokenizer(self) -> None:
        """
        Load the model and tokenizer based on configuration.

        Raises:
            ModelLoadingError: If loading fails.
        """
        if self.config.model_type == ModelType.DUMMY:
            # For dummy model, create adapter but no real model/tokenizer
            self.model_adapter = create_model_adapter(
                ModelType.DUMMY,
                None,
                hidden_size=self.config.hidden_size,
                num_layers=self.config.num_layers,
                vocab_size=self.config.vocab_size,
            )
            # Create a minimal dummy tokenizer
            class DummyTokenizer:
                def __init__(self):
                    self.eos_token_id = 0
                    self.pad_token_id = 0

                def encode(self, text, **kwargs):
                    return torch.tensor([[1, 2, 3]])

                def decode(self, ids, **kwargs):
                    return "dummy text"

            self.tokenizer = DummyTokenizer()
            return

        try:
            # Load real model and tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config.model_name,
                dtype=self.config.dtype,
                device_map=self.config.device,
            )
            self.model.eval()
            self.model.to(self.config.device)

            # Create model adapter
            self.model_adapter = create_model_adapter(
                self.config.model_type, self.model
            )

        except Exception as e:
            raise ModelLoadingError(
                f"Failed to load model {self.config.model_name}: {e}"
            )

    def _initialize_components(self) -> None:
        """Initialize decoder and optimizer components."""
        if self.model_adapter and self.tokenizer:
            self.decoder = ArgmaxDecoder(
                self.activation_manager,
                self.model_adapter,
                self.tokenizer,
            )

        if self.model and self.model_adapter and self.tokenizer:
            self.optimizer = PromptOptimizer(
                self.activation_manager,
                self.model_adapter,
                self.model,
                self.tokenizer,
                self.config,
            )

    def enable_soft_prompts(self, num_tokens: Optional[int] = None) -> None:
        """
        Enable soft prompt optimization mode.

        Args:
            num_tokens: Number of soft prompt tokens. If None, uses current num_tokens.
        """
        if not self.model or not self.tokenizer:
            raise UninitializedError("Model and tokenizer must be loaded first")

        num_tokens = num_tokens or self.activation_manager.num_tokens
        if not num_tokens:
            raise ValueError("num_tokens must be specified")

        self.soft_prompt_optimizer = SoftPromptOptimizer(
            model=self.model,
            model_adapter=self.model_adapter,
            tokenizer=self.tokenizer,
            config=self.config,
            num_tokens=num_tokens
        )
        self.use_soft_prompts = True

    def build_from_prompt(self, prompt_text: str) -> torch.Tensor:
        """
        Initialize activations from a text prompt.

        Args:
            prompt_text: Text to initialize from.

        Returns:
            Input token IDs.

        Raises:
            InitializationError: If initialization fails.
        """
        if not self.tokenizer:
            raise InitializationError(
                "Cannot build from prompt without a tokenizer"
            )

        self.config.seed_prompt = prompt_text

        # Tokenize
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.config.device)
        input_ids = inputs["input_ids"]
        num_tokens = input_ids.shape[1]

        # Initialize activation manager
        self.activation_manager.initialize(num_tokens)

        return input_ids

    def forward(self, extra_input_ids: Optional[torch.Tensor] = None,
               attention_mask: Optional[torch.Tensor] = None):
        """
        Forward pass using the optimized activations.

        Args:
            extra_input_ids: Optional continuation token IDs.
            attention_mask: Optional attention mask.

        Returns:
            Model outputs.

        Raises:
            UninitializedError: If not properly initialized.
        """
        if not self.optimizer:
            raise UninitializedError(
                "Optimizer not initialized. Load a model first."
            )

        return self.optimizer._forward_with_hooks(extra_input_ids, attention_mask)

    def optimize(self, target_text: str,
                context_text: Optional[str] = None,
                learning_rate: Optional[float] = None,
                num_steps: Optional[int] = None,
                verbose: bool = True) -> Dict[str, Any]:
        """
        Optimize activations to generate target text.

        Args:
            target_text: Text to optimize towards.
            context_text: Optional context for soft prompt training (improves generation).
            learning_rate: Learning rate for optimization.
            num_steps: Number of optimization steps.
            verbose: Whether to print progress.

        Returns:
            Dictionary with optimization results.

        Raises:
            UninitializedError: If not properly initialized.
        """
        if self.use_soft_prompts and self.soft_prompt_optimizer:
            # Use soft prompt optimization (with optional context)
            return self.soft_prompt_optimizer.optimize(
                target_text,
                context_text,
                learning_rate or self.config.learning_rate,
                num_steps or 100,
                verbose
            )
        elif self.optimizer:
            # Use traditional hook-based optimization (ignores context)
            return self.optimizer.optimize(
                target_text, learning_rate, num_steps, verbose
            )
        else:
            raise UninitializedError(
                "No optimizer available. Load a model and optionally enable soft prompts."
            )

    def to_text(self, method: str = "cosine") -> str:
        """
        Convert activations to text using specified method.

        Args:
            method: Decoding method. Options:
                - "cosine": Find closest tokens using cosine similarity with embedding matrix (default)
                - "argmax": Use LM head to predict next tokens (not for reconstruction)

        Returns:
            Decoded text.

        Raises:
            UninitializedError: If not properly initialized.
        """
        if self.use_soft_prompts and self.soft_prompt_optimizer:
            # Decode soft prompts
            return self.soft_prompt_optimizer.decode_soft_prompt()
        elif self.model_adapter and self.tokenizer:
            # Decode traditional activations
            decoder = create_decoder(
                method, self.activation_manager, self.model_adapter, self.tokenizer
            )
            return decoder.decode()
        else:
            raise UninitializedError(
                "Model adapter or tokenizer not initialized."
            )

    def generate(self, max_new_tokens: int = 50,
                temperature: float = 0.7,
                top_p: float = 0.9,
                do_sample: bool = True,
                decode_soft_prompt_positions: bool = False) -> str:
        """
        Generate text using the optimized activations.

        Args:
            max_new_tokens: Maximum number of tokens to generate.
            temperature: Sampling temperature.
            top_p: Nucleus sampling parameter.
            do_sample: Whether to use sampling or greedy decoding.
            decode_soft_prompt_positions: For soft prompts, whether to decode the
                soft prompt positions themselves (True for direct optimization)
                or skip them (False for context-based generation).

        Returns:
            Generated text string.

        Raises:
            UninitializedError: If optimizer not initialized.
        """
        if self.use_soft_prompts and self.soft_prompt_optimizer:
            return self.soft_prompt_optimizer.generate(
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                decode_soft_prompt_positions=decode_soft_prompt_positions
            )
        elif self.optimizer:
            return self.optimizer.generate(
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample
            )
        else:
            raise UninitializedError(
                "No optimizer available. Load a model and optionally enable soft prompts."
            )

    def clone(self) -> "OptimizablePromptEmbeddings":
        """
        Create a deep copy of this instance.

        Returns:
            Cloned instance.
        """
        new_config = PromptOptimizationConfig.deserialize(self.config.serialize())
        new_instance = OptimizablePromptEmbeddings(new_config)

        # Clone activation manager
        new_instance.activation_manager = self.activation_manager.clone()

        # Share model components (they're not modified)
        new_instance.model = self.model
        new_instance.tokenizer = self.tokenizer
        new_instance.model_adapter = self.model_adapter

        # Re-initialize components with new activation manager
        if new_instance.model and new_instance.tokenizer:
            new_instance._initialize_components()

        return new_instance

    def save(self, path: str) -> None:
        """
        Save activations and configuration to file.

        Args:
            path: Path to save to.
        """
        state_dict = {
            "config": self.config.serialize(),
            "activation_manager": self.activation_manager.serialize(),
        }
        torch.save(state_dict, path)

    @classmethod
    def load(cls, path: str,
            device: Optional[torch.device] = None) -> "OptimizablePromptEmbeddings":
        """
        Load from saved file.

        Args:
            path: Path to load from.
            device: Device to load to.

        Returns:
            Loaded instance.
        """
        state_dict = torch.load(path, map_location=device)

        # Load configuration
        config_dict = state_dict["config"]
        if device:
            config_dict["device"] = device
        config = PromptOptimizationConfig.deserialize(config_dict)

        # Create instance
        instance = cls(config)

        # Load activation manager
        instance.activation_manager = ActivationManager.deserialize(
            state_dict["activation_manager"]
        )

        # Load model if not dummy
        if config.model_type != ModelType.DUMMY:
            instance._load_model_and_tokenizer()
            instance._initialize_components()

        return instance

    @property
    def hidden_size(self) -> int:
        """Get hidden size from config."""
        return self.config.hidden_size

    @property
    def num_layers(self) -> int:
        """Get number of layers from config."""
        return self.config.num_layers

    @property
    def num_tokens(self) -> Optional[int]:
        """Get number of tokens from activation manager."""
        return self.activation_manager.num_tokens

    @property
    def device(self) -> torch.device:
        """Get device from config."""
        return self.config.device

    @property
    def activations(self) -> Optional[nn.ParameterList]:
        """Get activations from manager."""
        if self.activation_manager.state == ActivationState.UNINITIALIZED:
            return None
        return self.activation_manager.get_all_activations()