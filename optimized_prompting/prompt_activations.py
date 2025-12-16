"""
Module for working with optimizable prompt embeddings and activations.

This module provides functionality to create, manipulate, and optimize
cached prompt embeddings and activations from language models, designed
to work with various transformer architectures.
"""

from typing import Optional, Tuple

import numpy as np
import torch
from einops import einsum, rearrange, repeat
from transformers import AutoModelForCausalLM
from transformers import AutoTokenizer


def compute_loss(model_outputs, target_ids, prompt_length, tokenizer, device):
    """
    Compute the cross-entropy loss for the continuation tokens only.

    The model output contains both prompt activations and continuation tokens.
    We only want to optimize based on how well the continuation matches our target.

    Process:
    1. Extract continuation logits (skip prompt tokens)
    2. Pad shorter sequence to match longer one using appropriate tokens
    3. Compute cross-entropy loss on aligned sequences

    Args:
        model_outputs: Model outputs containing logits for full sequence
        target_ids: Target token IDs to optimize towards
        prompt_length: Number of tokens in the prompt (to skip when computing loss)
        tokenizer: Tokenizer instance for accessing special tokens like EOS
        device: Device to place tensors on

    Returns:
        Cross-entropy loss computed only on continuation tokens
    """
    logits = model_outputs.logits
    loss_fct = torch.nn.CrossEntropyLoss()

    # Extract continuation logits (skip prompt tokens)
    # The logits sequence is: [prompt_tokens, continuation_tokens]
    # We only compute loss on the continuation part
    continuation_logits = logits[:, prompt_length:, :]
    # TODO: verify if this actually contained the prompt in the first place
    print(f"\ncontinuation_logits.shape: {continuation_logits.shape}")
    print(f"\nlogits.shape: {logits.shape}")

    target_continuation = target_ids

    continuation_length = continuation_logits.shape[1]
    target_length = target_continuation.shape[1]

    if continuation_length <= 0:
        # No continuation tokens to compute loss on
        return torch.tensor(0.0, device=device, requires_grad=True)

    # Handle length mismatches with padding
    if continuation_length > target_length:
        # Continuation is longer than target - pad target with EOS tokens
        # This encourages the model to generate EOS when target sequence ends
        pad_length = continuation_length - target_length
        eos_padding = torch.full(
            (target_continuation.shape[0], pad_length),
            tokenizer.eos_token_id,
            device=device,
            dtype=target_continuation.dtype,
        )
        padded_target = torch.cat([target_continuation, eos_padding], dim=1)
        relevant_logits = continuation_logits
        relevant_targets = padded_target

    elif target_length > continuation_length:
        # Target is longer than continuation - truncate target to match continuation
        # We can only compute loss on the tokens the model actually generated
        relevant_logits = continuation_logits
        relevant_targets = target_continuation[:, :continuation_length]

    else:
        # Lengths match - use as-is
        relevant_logits = continuation_logits
        relevant_targets = target_continuation

    # Compute cross-entropy loss using einops for cleaner reshaping
    loss = loss_fct(
        rearrange(relevant_logits, "batch seq vocab -> (batch seq) vocab"),
        rearrange(relevant_targets, "batch seq -> (batch seq)"),
    )
    return loss


def get_device():
    """
    Get the device to use for computation.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class OptimizablePromptEmbeddings(torch.nn.Module):
    """
    A class for storing and optimizing prompt embeddings and activations.

    This class stores the embeddings and hidden states from a prompt in a way that allows them
    to be optimized using gradient-based methods. It can be initialized from
    a text prompt using various transformer architectures.
    """

    def __init__(
        self,
        hidden_size: int,
        num_layers: int,
        model_name: str = "meta-llama/Llama-3.2-1B",
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
        load_model: bool = True,
    ):
        """
        Initialize an empty OptimizablePromptEmbeddings object.

        Args:
            hidden_size: The hidden size of the model
            num_layers: The number of layers in the model
            device: The device to store the activations on
            dtype: The data type to use for the activations
            load_model: Whether to load the model and tokenizer (set to False for dummy mode)
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.device = device if device is not None else get_device()
        self.model_name = model_name
        self.dtype = dtype
        self.load_model = load_model

        # Activations are uninitialized until build_from_prompt is called
        # You must call build_from_prompt(prompt_text) before using this object
        self.seed_prompt = "UNINITIALIZED"
        self.num_tokens = "UNINITIALIZED"
        self.activations = "UNINITIALIZED"

        # Initialize tokenizer and model only if requested
        if load_model:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, torch_dtype=self.dtype, device_map=device
            )
            self.model.eval()
            self.model.to(self.device)
        else:
            self.tokenizer = None
            self.model = None

    def build_from_prompt(self, prompt_text: str):
        """
        Initialize the activations from a text prompt.

        This tokenizes the prompt text to determine num_tokens and initializes
        the activations. Must be called before using the object.

        Args:
            prompt_text: The text prompt to use
        """
        if self.tokenizer is None:
            raise RuntimeError(
                "Cannot build from prompt without a tokenizer. "
                "Create the object with load_model=True or provide a tokenizer."
            )

        self.seed_prompt = prompt_text

        # Tokenize the text to get num_tokens
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.device)
        input_ids = inputs["input_ids"]
        self.num_tokens = input_ids.shape[1]

        # Initialize activations with random values
        self._initialize_activations()

        return input_ids

    def _initialize_activations(self):
        """Initialize the activation tensors with random values."""
        # Create a parameter for embeddings and each layer's activations
        # Shape: [num_tokens, hidden_size]
        # Note: We now store num_layers + 1 tensors (embeddings + all layer outputs)
        self.activations = torch.nn.ParameterList(
            [
                torch.nn.Parameter(
                    torch.randn(
                        self.num_tokens,
                        self.hidden_size,
                        device=self.device,
                        dtype=self.dtype,
                    )
                )
                for _ in range(self.num_layers + 1)  # +1 for embeddings
            ]
        )

        # Initialize with small random values
        for activation in self.activations:
            torch.nn.init.normal_(activation, mean=0.0, std=0.02)

    @classmethod
    def from_text(
        cls,
        text: str,
        model_name: str,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
        use_cache: bool = True,
    ) -> "OptimizablePromptEmbeddings":
        """
        Create an OptimizablePromptEmbeddings object from a text prompt.

        This method:
        1. Creates the object (loads model/tokenizer)
        2. Tokenizes the prompt via build_from_prompt()
        3. Runs the model to extract actual hidden states from the prompt

        Args:
            text: The text prompt to use
            model_name: The name of the model to use
            device: The device to use for computation
            dtype: The data type to use for the activations
            use_cache: Whether to use the KV cache when running the model

        Returns:
            An OptimizablePromptEmbeddings object initialized with the
            activations from the text prompt
        """
        actual_device = device if device is not None else get_device()

        # Load config to get model dimensions (lightweight, doesn't load weights)
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(model_name)
        hidden_size = config.hidden_size
        num_layers = config.num_hidden_layers

        # Create the activations object (loads model and tokenizer)
        activations_obj = cls(
            hidden_size=hidden_size,
            num_layers=num_layers,
            model_name=model_name,
            device=actual_device,
            dtype=dtype,
            load_model=True,
        )

        # Tokenize the prompt and initialize activations
        input_ids = activations_obj.build_from_prompt(text)

        # Run the model and extract actual activations from the prompt
        with torch.no_grad():
            outputs = activations_obj.model(
                input_ids=input_ids,
                output_hidden_states=True,
                use_cache=use_cache,
            )

            # Extract hidden states
            hidden_states = outputs.hidden_states

            # Copy the hidden states to our parameters (including embeddings)
            for layer_idx, layer_hidden_states in enumerate(hidden_states):
                activations_obj.activations[layer_idx].data.copy_(
                    layer_hidden_states[0]
                )

        return activations_obj

    def _get_model_layers(self, model: torch.nn.Module) -> list:
        """
        Get the transformer layers from a model, handling different architectures.

        This method encapsulates model-specific logic for accessing layers.

        Args:
            model: The transformer model

        Returns:
            List of transformer layer modules

        Raises:
            ValueError: If the model architecture is not supported
        """
        # Try different model architectures
        if hasattr(model, "model") and hasattr(model.model, "layers"):
            # Llama-style models (LlamaForCausalLM)
            return model.model.layers
        elif (
            hasattr(model, "model")
            and hasattr(model.model, "decoder")
            and hasattr(model.model.decoder, "layers")
        ):
            # OPT-style models (OPTForCausalLM)
            return model.model.decoder.layers
        elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
            # GPT2-style models (GPT2LMHeadModel)
            return model.transformer.h
        elif (
            hasattr(model, "bert")
            and hasattr(model.bert, "encoder")
            and hasattr(model.bert.encoder, "layer")
        ):
            # BERT-style models (BertModel)
            return model.bert.encoder.layer
        else:
            raise ValueError(
                f"Unsupported model architecture: {type(model).__name__}. "
                f"Expected one of: Llama, OPT, GPT2, or BERT style models."
            )

    def _create_activation_hook(
        self, layer_idx: int, input_ids: Optional[torch.Tensor]
    ):
        """
        Create a forward hook function for injecting activations at a specific layer.

        This method encapsulates the hook logic that is common across model types.

        Args:
            layer_idx: The index of the layer to hook
            input_ids: Optional input IDs for continuation

        Returns:
            A hook function that can be registered on a model layer
        """

        def hook_fn(module, input, output):
            # Extract hidden states from output (handling tuple vs tensor)
            if isinstance(output, tuple):
                hidden_states = output[0]
            else:
                hidden_states = output

            # Get dimensions
            batch_size = hidden_states.shape[0]
            device = hidden_states.device

            # Only process if we have activations for this layer
            # Note: layer_idx is transformer layer index, we need to offset by 1 for embeddings
            activation_idx = layer_idx + 1  # +1 because activations[0] is embeddings
            if activation_idx >= len(self.activations):
                return output

            # Get our custom activations for this layer
            custom_activations = self.activations[activation_idx].to(device)

            # Compute the new hidden states
            if input_ids is not None and input_ids.shape[1] > 0:
                # Continuation mode: combine prompt activations with model's continuation
                new_hidden_states = self._combine_prompt_and_continuation(
                    custom_activations, hidden_states, batch_size, device
                )
            else:
                # Prompt-only mode: just use our activations
                seq_len = min(hidden_states.shape[1], self.num_tokens)
                new_hidden_states = repeat(
                    custom_activations[:seq_len],
                    "seq hidden -> batch seq hidden",
                    batch=batch_size,
                )

            # Preserve the output format (tuple vs tensor)
            if isinstance(output, tuple):
                return (new_hidden_states,) + output[1:]
            else:
                return new_hidden_states

        return hook_fn

    def _combine_prompt_and_continuation(
        self,
        custom_activations: torch.Tensor,
        model_hidden_states: torch.Tensor,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Combine custom prompt activations with model-generated continuation activations.

        Args:
            custom_activations: Our optimized prompt activations
            model_hidden_states: The model's computed hidden states
            batch_size: Batch size
            device: Device to create tensors on

        Returns:
            Combined hidden states tensor
        """
        prompt_len = self.num_tokens
        total_len = model_hidden_states.shape[1]

        # Create combined tensor
        combined_hidden = torch.zeros(
            batch_size,
            total_len,
            self.hidden_size,
            device=device,
            dtype=model_hidden_states.dtype,
        )

        # Fill in our prompt activations
        combined_hidden[:, :prompt_len] = repeat(
            custom_activations, "seq hidden -> batch seq hidden", batch=batch_size
        )

        # Fill in continuation from model if available
        if total_len > prompt_len:
            combined_hidden[:, prompt_len:] = model_hidden_states[:, prompt_len:]

        return combined_hidden

    def forward(
        self,
        extra_input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Use the optimizable activations with the associated model to generate a prediction.

        This method injects the stored activations into the model's forward pass
        and returns the model's output.

        Args:
            extra_input_ids: Optional input IDs to append after the prompt
            attention_mask: Optional attention mask for the input IDs

        Returns:
            The model's output logits
        """
        # TODO: check if this is correct--i don't know how the hooks work exactly, but this is supposed to use the current optimized embeddings
        # as if they were real embeddings, and then generate a continuation from that.

        # Get model layers (model-specific logic)
        layers = self._get_model_layers(self.model)

        # Register hooks on each layer
        hooks = []
        for i, layer in enumerate(layers):
            hook_fn = self._create_activation_hook(i, extra_input_ids)
            hook = layer.register_forward_hook(hook_fn)
            hooks.append(hook)

        try:
            # Prepare input tensors
            full_input_ids, full_attention_mask = self._prepare_inputs(
                extra_input_ids, attention_mask
            )

            # Run the model forward pass
            outputs = self.model(
                input_ids=full_input_ids,
                attention_mask=full_attention_mask,
                output_hidden_states=True,
                use_cache=False,  # Disable KV cache for simplicity
            )

            return outputs

        finally:
            # Always clean up hooks
            for hook in hooks:
                hook.remove()

    def _prepare_inputs(
        self, input_ids: Optional[torch.Tensor], attention_mask: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Prepare input tensors for the model forward pass.

        Args:
            input_ids: Optional continuation input IDs
            attention_mask: Optional attention mask

        Returns:
            Tuple of (full_input_ids, full_attention_mask)
        """
        if input_ids is not None:
            # Create dummy prompt tokens and concatenate with continuation
            prompt_ids = torch.zeros(
                input_ids.shape[0],
                self.num_tokens,
                dtype=input_ids.dtype,
                device=input_ids.device,
            )
            full_input_ids = torch.cat([prompt_ids, input_ids], dim=1)

            # Create attention mask
            if attention_mask is not None:
                prompt_mask = torch.ones_like(prompt_ids)
                full_attention_mask = torch.cat([prompt_mask, attention_mask], dim=1)
            else:
                full_attention_mask = torch.ones_like(full_input_ids)
        else:
            # Just dummy tokens for prompt-only mode
            full_input_ids = torch.zeros(
                1, self.num_tokens, dtype=torch.long, device=self.device
            )
            full_attention_mask = torch.ones_like(full_input_ids)

        return full_input_ids, full_attention_mask

    def clone(self) -> "OptimizablePromptEmbeddings":
        """Create a copy of this OptimizablePromptEmbeddings object.

        The activations are deep copied, but the model and tokenizer are shared
        between the original and cloned objects (shallow copy). This is intentional
        since models are large and expensive to copy, and they are not modified
        during optimization.

        Returns:
            A new OptimizablePromptEmbeddings object with cloned activations and
            shared model/tokenizer references.
        """
        new_obj = OptimizablePromptEmbeddings(
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            device=self.device,
            dtype=self.dtype,
            model_name=self.model_name,
            load_model=self.load_model,
        )

        # Copy the num_tokens and activations
        if self.num_tokens != "UNINITIALIZED":
            new_obj.num_tokens = self.num_tokens
            new_obj.activations = torch.nn.ParameterList(
                [torch.nn.Parameter(activation.clone()) for activation in self.activations]
            )

        new_obj.model = self.model
        new_obj.tokenizer = self.tokenizer

        return new_obj

    def argmax_decode(self) -> str:
        """
        Decode the activations back into text by finding the closest tokens in embedding space.
        """
        lm_logits = self.model.lm_head(self.get_embeddings_no_grad()[-1])
        argmax_tokens = torch.argmax(lm_logits, dim=-1)
        return self.tokenizer.decode(argmax_tokens, skip_special_tokens=True)

    def get_embeddings(self) -> torch.Tensor:
        """
        Get the embeddings for any supported architecture of model.
        """
        # Get the embedding layer based on model architecture
        if hasattr(self.model, "model") and hasattr(self.model.model, "embed_tokens"):
            # Llama-style models
            embed_layer = self.model.model.embed_tokens
        elif (
            hasattr(self.model, "model")
            and hasattr(self.model.model, "decoder")
            and hasattr(self.model.model.decoder, "embed_tokens")
        ):
            # OPT-style models
            embed_layer = self.model.model.decoder.embed_tokens
        elif hasattr(self.model, "transformer") and hasattr(
            self.model.transformer, "wte"
        ):
            # GPT2-style models
            embed_layer = self.model.transformer.wte
        elif hasattr(self.model, "get_input_embeddings"):
            # Generic fallback
            embed_layer = self.model.get_input_embeddings()
        else:
            raise ValueError(
                f"Cannot find embedding layer for model type: {type(self.model)}"
            )
        return embed_layer.weight

    def get_embeddings_no_grad(self) -> torch.Tensor:
        """same as get_embeddings, but detached"""
        return torch.tensor(self.get_embeddings().detach().numpy())

    def get_activations_no_grad(self) -> torch.Tensor:
        """same as get_activations, but detached"""
        return torch.tensor(self.activations[0].detach().numpy())

    # TODO remove
    def argmax_decode_old(self) -> str:
        """
        Decode the activations back into text by finding the closest tokens in embedding space.

        This method finds the token embeddings that are closest to our optimized
        activations using cosine similarity. This gives direct feedback about what
        tokens the optimized embeddings represent without going through the full model.

        Returns:
            The decoded text string
        """
        token_embeddings = self.get_embeddings_no_grad()

        # Get the learned embeddings (first element in activations)
        # Shape: [num_tokens, hidden_size]
        learned_embeddings = self.get_activations_no_grad()

        # Normalize token embeddings and learned embeddings for cosine similarity
        # Shape: [vocab_size, hidden_size]
        norm_token_embeddings = torch.nn.functional.normalize(
            token_embeddings, p=2, dim=-1
        )
        # Shape: [num_tokens, hidden_size]
        norm_learned_embeddings = torch.nn.functional.normalize(
            learned_embeddings, p=2, dim=-1
        )

        # TODO remove
        print(f"\nnorm_token_embeddings.shape: {norm_token_embeddings.shape}")
        print(f"\nnorm_learned_embeddings.shape: {norm_learned_embeddings.shape}")

        # Compute cosine similarity between each activation and all embeddings
        similarities = einsum(
            norm_learned_embeddings,
            norm_token_embeddings,
            "num_tokens hidden, vocab_size hidden -> num_tokens vocab_size",
        )

        # Find the token with highest similarity for each position
        closest_token_ids = torch.argmax(similarities, dim=-1)

        # Decode the tokens back to text
        decoded_text = self.tokenizer.decode(
            closest_token_ids, skip_special_tokens=True
        )

        return decoded_text

    def to_text(
        self,
        optimization_steps: int = 100,
        learning_rate: float = 0.01,
    ) -> str:
        """
        Convert the optimized activations back to text.

        This method attempts to find a text prompt that would produce
        activations similar to the optimized ones.

        Args:
            optimization_steps: Number of optimization steps
            learning_rate: Learning rate for optimization

        Returns:
            A text prompt that approximates the optimized activations
        """
        # TODO: use techniques like those in
        # "Universal and Transferable Adversarial Attacks on Aligned Language Models"
        # to find a text prompt that produces activations close to our optimized ones
        #
        # for now, use the argmax decoder as a baseline
        return self.argmax_decode()

    def optimize(
        self,
        target_text: str,
        learning_rate: float = 0.01,
        num_steps: int = 100,
        verbose: bool = True,
    ) -> "OptimizablePromptEmbeddings":
        """
        Optimize the activations using gradient descent to produce a target output.

        This method uses gradient descent to modify the stored activations
        to maximize the likelihood of generating the target text when used
        with the provided model.

        Args:
            target_text: The target text to optimize towards
            learning_rate: Learning rate for optimization
            num_steps: Number of optimization steps
            verbose: Whether to print progress information

        Returns:
            Self, with optimized activations
        """

        # Ensure model is in evaluation mode
        self.model.eval()

        # Tokenize the target text
        target_ids = self.tokenizer(target_text, return_tensors="pt").input_ids.to(
            self.device
        )

        # Create optimizer
        optimizer = torch.optim.Adam(self.activations, lr=learning_rate)

        # Optimization loop
        for step in range(num_steps):
            optimizer.zero_grad()

            # Forward pass through the model using our activations
            # This is a simplified implementation; in practice, you would need to
            # modify the model's forward pass to accept custom activations
            outputs = self._forward_with_activations(target_ids[:, :-1])
            logits = outputs.logits

            # Calculate loss (cross-entropy between logits and target tokens)
            loss = torch.nn.CrossEntropyLoss()(
                rearrange(logits, "batch seq vocab -> (batch seq) vocab"),
                rearrange(target_ids[:, 1:], "batch seq -> (batch seq)"),
            )

            # Backward pass
            loss.backward()
            optimizer.step()

            # Print progress
            if verbose and (step == 0 or (step + 1) % 10 == 0 or step == num_steps - 1):
                print(f"Step {step + 1}/{num_steps}, Loss: {loss.item():.4f}")

        return self

    def _forward_with_activations(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Run a forward pass through the model using our custom activations.

        This is a wrapper around the forward method for backward compatibility.

        Args:
            input_ids: Input token IDs

        Returns:
            The model's output
        """
        # Simply delegate to the forward method
        return self.forward(extra_input_ids=input_ids)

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
    ) -> "OptimizablePromptEmbeddings":
        """
        Load optimized activations from a file.

        Args:
            path: The path to load the activations from
            device: The device to load the activations to

        Returns:
            An OptimizablePromptEmbeddings object with the loaded activations
        """
        state_dict = torch.load(path, map_location=device)

        obj = cls(
            hidden_size=state_dict["hidden_size"],
            num_layers=state_dict["num_layers"],
            device=device,
        )

        # Set num_tokens and load the activations
        obj.num_tokens = state_dict["num_tokens"]
        obj.activations = torch.nn.ParameterList(
            [
                torch.nn.Parameter(
                    activation.to(device if device is not None else torch.device("cpu"))
                )
                for activation in state_dict["activations"]
            ]
        )

        return obj
