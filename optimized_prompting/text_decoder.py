"""
Text decoding functionality for optimized prompts.

This module provides functionality to decode optimized activation
tensors back into text representations.
"""

from typing import Optional
import torch
from einops import einsum

from .activation_manager import ActivationManager
from .model_adapters import ModelAdapter
from .exceptions import DecodingError, UninitializedError


class TextDecoder:
    """
    Handles decoding of activation tensors back to text.

    This class provides methods to convert optimized activation tensors
    back into text tokens using various decoding strategies.
    """

    def __init__(self, activation_manager: ActivationManager,
                 model_adapter: ModelAdapter,
                 tokenizer):
        """
        Initialize the text decoder.

        Args:
            activation_manager: Manager containing the activations to decode.
            model_adapter: Adapter for the model architecture.
            tokenizer: Tokenizer for encoding/decoding text.
        """
        self.activation_manager = activation_manager
        self.model_adapter = model_adapter
        self.tokenizer = tokenizer

    def argmax_decode(self) -> str:
        """
        Decode activations to text using argmax over vocabulary.

        This method uses the language model head to compute logits
        and then takes the argmax to find the most likely tokens.

        Returns:
            Decoded text string.

        Raises:
            UninitializedError: If activations are not initialized.
            DecodingError: If decoding fails.
        """
        try:
            # Get the embeddings (last layer activations)
            embeddings = self.activation_manager.get_embeddings()

            # Get the LM head from the model
            lm_head = self.model_adapter.get_lm_head()
            if lm_head is None:
                raise DecodingError(
                    "Model does not have a language modeling head for decoding"
                )

            # Compute logits using the LM head
            with torch.no_grad():
                # Use the last layer's activations for decoding
                # TODO: Consider using activations from different layers
                last_layer_idx = self.activation_manager.num_layers - 1
                last_layer_activations = self.activation_manager.get_layer_activation(
                    last_layer_idx
                )

                # Pass through LM head to get logits
                logits = lm_head(last_layer_activations)

                # Take argmax to get token IDs
                token_ids = torch.argmax(logits, dim=-1)

                # Decode token IDs to text
                decoded_text = self.tokenizer.decode(
                    token_ids, skip_special_tokens=True
                )

            return decoded_text

        except UninitializedError:
            raise
        except Exception as e:
            raise DecodingError(f"Failed to decode activations: {e}")

    def cosine_similarity_decode(self) -> str:
        """
        Decode activations using cosine similarity with embedding matrix.

        This method finds the tokens whose embeddings are most similar
        to the optimized activation vectors.

        Returns:
            Decoded text string.

        Raises:
            UninitializedError: If activations are not initialized.
            DecodingError: If decoding fails.
        """
        try:
            # Get the embedding layer and extract weight matrix
            embedding_layer = self.model_adapter.get_embedding_layer()
            if not hasattr(embedding_layer, "weight"):
                raise DecodingError(
                    "Embedding layer does not have a weight matrix"
                )

            token_embeddings = embedding_layer.weight.detach()

            # Get the learned embeddings (first element in activations)
            learned_embeddings = self.activation_manager.get_embeddings().detach()

            # Normalize for cosine similarity
            norm_token_embeddings = torch.nn.functional.normalize(
                token_embeddings, p=2, dim=-1
            )
            norm_learned_embeddings = torch.nn.functional.normalize(
                learned_embeddings, p=2, dim=-1
            )

            # Compute cosine similarity
            similarities = einsum(
                norm_learned_embeddings,
                norm_token_embeddings,
                "num_tokens hidden, vocab_size hidden -> num_tokens vocab_size",
            )

            # Find the token with highest similarity for each position
            closest_token_ids = torch.argmax(similarities, dim=-1)

            # Decode to text
            decoded_text = self.tokenizer.decode(
                closest_token_ids, skip_special_tokens=True
            )

            return decoded_text

        except UninitializedError:
            raise
        except Exception as e:
            raise DecodingError(f"Failed to decode using cosine similarity: {e}")

    def to_text(self, method: str = "argmax") -> str:
        """
        Convert activations to text using specified method.

        Args:
            method: Decoding method to use ("argmax" or "cosine").

        Returns:
            Decoded text string.

        Raises:
            ValueError: If method is not recognized.
            UninitializedError: If activations are not initialized.
            DecodingError: If decoding fails.
        """
        if method == "argmax":
            return self.argmax_decode()
        elif method == "cosine":
            return self.cosine_similarity_decode()
        else:
            raise ValueError(
                f"Unknown decoding method: {method}. "
                "Supported methods: 'argmax', 'cosine'"
            )

    def decode_with_perturbation(self, noise_scale: float = 0.05,
                                 method: str = "argmax") -> str:
        """
        Decode activations with added noise for robustness testing.

        Args:
            noise_scale: Scale of random noise to add.
            method: Decoding method to use.

        Returns:
            Decoded text string.

        Raises:
            UninitializedError: If activations are not initialized.
            DecodingError: If decoding fails.
        """
        # Clone the activation manager to avoid modifying original
        temp_manager = self.activation_manager.clone()

        # Add noise to activations
        with torch.no_grad():
            for activation in temp_manager.get_all_activations():
                noise = torch.randn_like(activation) * noise_scale
                activation.data += noise

        # Create temporary decoder with perturbed activations
        temp_decoder = TextDecoder(
            temp_manager, self.model_adapter, self.tokenizer
        )

        return temp_decoder.to_text(method=method)