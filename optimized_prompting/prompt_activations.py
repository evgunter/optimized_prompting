"""
Module for working with optimizable prompt activations.

This module provides functionality to create, manipulate, and optimize
cached prompt activations from language models, specifically designed
to work with the Llama v3 architecture.
"""

from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer


class OptimizablePromptActivations(nn.Module):
    """
    A class for storing and optimizing prompt activations.

    This class stores the activations from a prompt in a way that allows them
    to be optimized using gradient-based methods. It can be initialized from
    a text prompt using the Llama v3 architecture.
    """

    def __init__(
        self,
        hidden_size: int,
        num_layers: int,
        num_tokens: Optional[int] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ):
        """
        Initialize an empty OptimizablePromptActivations object.

        Args:
            hidden_size: The hidden size of the model
            num_layers: The number of layers in the model
            num_tokens: The number of tokens in the prompt (can be set later)
            device: The device to store the activations on
            dtype: The data type to use for the activations
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_tokens = num_tokens
        self.device = device if device is not None else torch.device("cpu")
        self.dtype = dtype

        # Initialize activations if num_tokens is provided
        if num_tokens is not None:
            self._initialize_activations()

    def _initialize_activations(self):
        """Initialize the activation tensors with random values."""
        # Create a parameter for each layer's activations
        # Shape: [num_tokens, hidden_size]
        self.activations = nn.ParameterList(
            [
                nn.Parameter(
                    torch.randn(
                        self.num_tokens,
                        self.hidden_size,
                        device=self.device,
                        dtype=self.dtype,
                    )
                )
                for _ in range(self.num_layers)
            ]
        )

        # Initialize with small random values
        for activation in self.activations:
            nn.init.normal_(activation, mean=0.0, std=0.02)

    @classmethod
    def from_text(
        cls,
        text: str,
        model_name: str = "meta-llama/Llama-3-8B",
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
        use_cache: bool = True,
    ) -> "OptimizablePromptActivations":
        """
        Create an OptimizablePromptActivations object from a text prompt.

        Args:
            text: The text prompt to use
            model_name: The name of the model to use (default: Llama-3-8B)
            device: The device to use for computation
            dtype: The data type to use for the activations
            use_cache: Whether to use the KV cache when running the model

        Returns:
            An OptimizablePromptActivations object initialized with the
            activations from the text prompt
        """
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load the model and tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype, device_map=device
        )

        # Tokenize the text
        inputs = tokenizer(text, return_tensors="pt").to(device)
        input_ids = inputs["input_ids"]
        num_tokens = input_ids.shape[1]

        # Get model configuration
        hidden_size = model.config.hidden_size
        num_layers = model.config.num_hidden_layers

        # Create the activations object
        activations_obj = cls(
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_tokens=num_tokens,
            device=device,
            dtype=dtype,
        )

        # Run the model and extract activations
        with torch.no_grad():
            outputs = model(
                input_ids=input_ids,
                output_hidden_states=True,
                use_cache=use_cache,
            )

            # Extract hidden states
            hidden_states = outputs.hidden_states

            # Copy the hidden states to our parameters
            for layer_idx, layer_hidden_states in enumerate(
                hidden_states[1:]
            ):  # Skip the embedding layer
                activations_obj.activations[layer_idx].data.copy_(
                    layer_hidden_states[0]
                )

        return activations_obj

    def forward(
        self,
        model: nn.Module,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Use the optimizable activations with a model to generate a prediction.

        This method injects the stored activations into the model's forward pass
        and returns the model's output.

        Args:
            model: The model to use for prediction
            input_ids: Optional input IDs to append after the prompt
            attention_mask: Optional attention mask for the input IDs

        Returns:
            The model's output logits
        """
        # For Llama models, we need to inject our activations into the transformer layers
        # We'll use hooks to replace the hidden states at each layer
        
        hooks = []
        self._layer_counter = 0
        
        def create_hook(layer_idx):
            def hook_fn(module, input, output):
                # For Llama models, the output is a tuple (hidden_states, ...)
                if isinstance(output, tuple):
                    hidden_states = output[0]
                else:
                    hidden_states = output
                
                # Get batch size and sequence length from the current hidden states
                batch_size = hidden_states.shape[0]
                device = hidden_states.device
                
                # Prepare our custom activations
                if layer_idx < len(self.activations):
                    custom_activations = self.activations[layer_idx].to(device)
                    
                    # Handle the case where input_ids are provided (continuation)
                    if input_ids is not None and input_ids.shape[1] > 0:
                        # We're continuing from our prompt activations
                        prompt_len = self.num_tokens
                        total_len = prompt_len + input_ids.shape[1]
                        
                        # Create a tensor to hold both prompt and continuation
                        combined_hidden = torch.zeros(
                            batch_size, total_len, self.hidden_size,
                            device=device, dtype=hidden_states.dtype
                        )
                        
                        # Fill in our optimized prompt activations
                        combined_hidden[:, :prompt_len] = custom_activations.unsqueeze(0).expand(batch_size, -1, -1)
                        
                        # Fill in the continuation part from the model's output
                        if hidden_states.shape[1] > prompt_len:
                            combined_hidden[:, prompt_len:] = hidden_states[:, prompt_len:]
                        
                        new_hidden_states = combined_hidden[:, :hidden_states.shape[1]]
                    else:
                        # We're only using our prompt activations
                        seq_len = min(hidden_states.shape[1], self.num_tokens)
                        new_hidden_states = custom_activations[:seq_len].unsqueeze(0).expand(batch_size, -1, -1)
                    
                    # Preserve the output format
                    if isinstance(output, tuple):
                        return (new_hidden_states,) + output[1:]
                    else:
                        return new_hidden_states
                
                return output
            
            return hook_fn
        
        # Register hooks on all transformer layers
        # Handle different model architectures
        if hasattr(model, 'model') and hasattr(model.model, 'layers'):
            # Llama-style models
            layers = model.model.layers
        elif hasattr(model, 'model') and hasattr(model.model, 'decoder') and hasattr(model.model.decoder, 'layers'):
            # OPT-style models
            layers = model.model.decoder.layers
        elif hasattr(model, 'transformer') and hasattr(model.transformer, 'h'):
            # GPT2-style models
            layers = model.transformer.h
        else:
            raise ValueError(f"Unsupported model architecture: {type(model).__name__}")
        
        for i, layer in enumerate(layers):
            hook = layer.register_forward_hook(create_hook(i))
            hooks.append(hook)
        
        try:
            # Prepare inputs
            if input_ids is not None:
                # If we have additional input_ids, we need to create dummy prompt tokens
                prompt_ids = torch.zeros(
                    input_ids.shape[0], self.num_tokens, 
                    dtype=input_ids.dtype, device=input_ids.device
                )
                full_input_ids = torch.cat([prompt_ids, input_ids], dim=1)
                
                if attention_mask is not None:
                    prompt_mask = torch.ones_like(prompt_ids)
                    full_attention_mask = torch.cat([prompt_mask, attention_mask], dim=1)
                else:
                    full_attention_mask = torch.ones_like(full_input_ids)
            else:
                # Just use dummy tokens for the prompt
                full_input_ids = torch.zeros(
                    1, self.num_tokens,
                    dtype=torch.long, device=self.device
                )
                full_attention_mask = torch.ones_like(full_input_ids)
            
            # Run the model
            outputs = model(
                input_ids=full_input_ids,
                attention_mask=full_attention_mask,
                output_hidden_states=True,
                use_cache=False  # Disable KV cache for simplicity
            )
            
            return outputs
            
        finally:
            # Always remove hooks
            for hook in hooks:
                hook.remove()

    def clone(self) -> "OptimizablePromptActivations":
        """Create a deep copy of this OptimizablePromptActivations object."""
        new_obj = OptimizablePromptActivations(
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            num_tokens=self.num_tokens,
            device=self.device,
            dtype=self.dtype,
        )

        # Copy the activations
        new_obj.activations = nn.ParameterList(
            [nn.Parameter(activation.clone()) for activation in self.activations]
        )

        return new_obj

    def to_text(
        self,
        model_name: str = "meta-llama/Llama-3-8B",
        device: Optional[torch.device] = None,
        optimization_steps: int = 100,
        learning_rate: float = 0.01,
    ) -> str:
        """
        Convert the optimized activations back to text.

        This method attempts to find a text prompt that would produce
        activations similar to the optimized ones.

        Args:
            model_name: The name of the model to use
            device: The device to use for computation
            optimization_steps: Number of optimization steps
            learning_rate: Learning rate for optimization

        Returns:
            A text prompt that approximates the optimized activations
        """
        # This is a placeholder implementation
        # In a real implementation, we would use techniques similar to those in
        # "Universal and Transferable Adversarial Attacks on Aligned Language Models"
        # to find a text prompt that produces activations close to our optimized ones
        raise NotImplementedError(
            "Converting optimized activations back to text is not yet implemented"
        )

    def optimize(
        self,
        model: nn.Module,
        target_text: str,
        learning_rate: float = 0.01,
        num_steps: int = 100,
        device: Optional[torch.device] = None,
        verbose: bool = True,
    ) -> "OptimizablePromptActivations":
        """
        Optimize the activations using gradient descent to produce a target output.

        This method uses gradient descent to modify the stored activations
        to maximize the likelihood of generating the target text when used
        with the provided model.

        Args:
            model: The model to use for optimization
            target_text: The target text to optimize towards
            learning_rate: Learning rate for optimization
            num_steps: Number of optimization steps
            device: The device to use for computation
            verbose: Whether to print progress information

        Returns:
            Self, with optimized activations
        """
        if device is None:
            device = self.device

        # Ensure model is in evaluation mode
        model.eval()
        model.to(device)

        # Tokenize the target text
        tokenizer = AutoTokenizer.from_pretrained(model.config._name_or_path)
        target_ids = tokenizer(target_text, return_tensors="pt").input_ids.to(device)

        # Create optimizer
        optimizer = torch.optim.Adam(self.activations, lr=learning_rate)

        # Optimization loop
        for step in range(num_steps):
            optimizer.zero_grad()

            # Forward pass through the model using our activations
            # This is a simplified implementation; in practice, you would need to
            # modify the model's forward pass to accept custom activations
            outputs = self._forward_with_activations(model, target_ids[:, :-1])
            logits = outputs.logits

            # Calculate loss (cross-entropy between logits and target tokens)
            loss = nn.CrossEntropyLoss()(
                logits.view(-1, logits.size(-1)), target_ids[:, 1:].view(-1)
            )

            # Backward pass
            loss.backward()
            optimizer.step()

            # Print progress
            if verbose and (step == 0 or (step + 1) % 10 == 0 or step == num_steps - 1):
                print(f"Step {step + 1}/{num_steps}, Loss: {loss.item():.4f}")

        return self

    def _forward_with_activations(
        self, model: nn.Module, input_ids: torch.Tensor
    ) -> torch.Tensor:
        """
        Run a forward pass through the model using our custom activations.

        This is a wrapper around the forward method for backward compatibility.

        Args:
            model: The model to use
            input_ids: Input token IDs

        Returns:
            The model's output
        """
        # Simply delegate to the forward method
        return self.forward(model, input_ids=input_ids)

    def save(self, path: str):
        """
        Save the optimized activations to a file.

        Args:
            path: The path to save the activations to
        """
        state_dict = {
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "num_tokens": self.num_tokens,
            "activations": [activation.data for activation in self.activations],
        }
        torch.save(state_dict, path)

    @classmethod
    def load(
        cls, path: str, device: Optional[torch.device] = None
    ) -> "OptimizablePromptActivations":
        """
        Load optimized activations from a file.

        Args:
            path: The path to load the activations from
            device: The device to load the activations to

        Returns:
            An OptimizablePromptActivations object with the loaded activations
        """
        state_dict = torch.load(path, map_location=device)

        obj = cls(
            hidden_size=state_dict["hidden_size"],
            num_layers=state_dict["num_layers"],
            num_tokens=state_dict["num_tokens"],
            device=device,
        )

        # Load the activations
        obj.activations = nn.ParameterList(
            [
                nn.Parameter(
                    activation.to(device if device is not None else torch.device("cpu"))
                )
                for activation in state_dict["activations"]
            ]
        )

        return obj
