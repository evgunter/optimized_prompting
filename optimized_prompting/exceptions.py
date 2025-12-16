"""
Custom exception classes for the optimized prompting library.

This module defines all custom exceptions used throughout the library,
following the principle of explicit error handling over silent failures.
"""


class OptimizedPromptingError(Exception):
    """Base exception for all optimized prompting errors."""
    pass


class InitializationError(OptimizedPromptingError):
    """Raised when there's an error during initialization."""
    pass


class ActivationError(OptimizedPromptingError):
    """Raised when there's an error with activation handling."""
    pass


class OptimizationError(OptimizedPromptingError):
    """Raised when there's an error during optimization."""
    pass


class SerializationError(OptimizedPromptingError):
    """Raised when there's an error during save/load operations."""
    pass


class ModelLoadingError(OptimizedPromptingError):
    """Raised when there's an error loading a model."""
    pass


class TokenizationError(OptimizedPromptingError):
    """Raised when there's an error during tokenization."""
    pass


class DecodingError(OptimizedPromptingError):
    """Raised when there's an error during text decoding."""
    pass


class ConfigurationError(OptimizedPromptingError):
    """Raised when there's an error with configuration."""
    pass


class UninitializedError(OptimizedPromptingError):
    """Raised when attempting to use uninitialized components."""
    pass