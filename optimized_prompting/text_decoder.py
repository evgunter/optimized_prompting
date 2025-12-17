"""
Text decoding functionality for optimized prompts.

This module provides abstract and concrete implementations for decoding
optimized activation tensors back into text representations.
"""

from abc import ABC, abstractmethod
from typing import Any
import torch
from einops import einsum

from .activation_manager import ActivationManager
from .model_adapters import ModelAdapter
from .exceptions import DecodingError, UninitializedError


class TextDecoder(ABC):
    """
    Abstract base class for text decoders.

    Decoders convert optimized activation tensors back into text tokens.
    """

    def __init__(self, activation_manager: ActivationManager,
                 model_adapter: ModelAdapter,
                 tokenizer: Any):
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

    @abstractmethod
    def decode(self) -> str:
        """
        Decode activations to text.

        Returns:
            Decoded text string.

        Raises:
            UninitializedError: If activations are not initialized.
            DecodingError: If decoding fails.
        """
        pass


class ArgmaxDecoder(TextDecoder):
    """
    Decodes activations using argmax over vocabulary logits.

    Uses the language model head to compute logits from activations,
    then takes the argmax to find the most likely tokens.
    """

    def decode(self) -> str:
        """
        Decode activations to text using argmax over vocabulary.

        Returns:
            Decoded text string.

        Raises:
            UninitializedError: If activations are not initialized.
            DecodingError: If decoding fails.
        """
        try:
            lm_head = self.model_adapter.get_lm_head()
            if lm_head is None:
                raise DecodingError(
                    "Model does not have a language modeling head for decoding"
                )

            with torch.no_grad():
                # Use the last layer's activations for decoding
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
        except DecodingError:
            raise
        except Exception as e:
            raise DecodingError(f"Failed to decode activations: {e}")


class CosineSimilarityDecoder(TextDecoder):
    """
    Decodes activations using cosine similarity with embedding matrix.

    Finds the tokens whose embeddings are most similar to the
    optimized activation vectors.
    """

    def decode(self) -> str:
        """
        Decode activations using cosine similarity with embeddings.

        Returns:
            Decoded text string.

        Raises:
            UninitializedError: If activations are not initialized.
            DecodingError: If decoding fails.
        """
        try:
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
            # TODO: Consider using torch.matmul for potentially better performance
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
        except DecodingError:
            raise
        except Exception as e:
            raise DecodingError(f"Failed to decode using cosine similarity: {e}")


def create_decoder(method: str, activation_manager: ActivationManager,
                   model_adapter: ModelAdapter, tokenizer: Any) -> TextDecoder:
    """
    Factory function to create appropriate decoder based on method name.

    Args:
        method: Decoding method ("argmax" or "cosine").
        activation_manager: Manager containing the activations.
        model_adapter: Adapter for the model architecture.
        tokenizer: Tokenizer for text encoding/decoding.

    Returns:
        TextDecoder instance.

    Raises:
        ValueError: If method is not recognized.
    """
    decoders = {
        "argmax": ArgmaxDecoder,
        "cosine": CosineSimilarityDecoder,
    }

    if method not in decoders:
        raise ValueError(
            f"Unknown decoding method: {method}. "
            f"Supported methods: {', '.join(decoders.keys())}"
        )

    return decoders[method](activation_manager, model_adapter, tokenizer)
