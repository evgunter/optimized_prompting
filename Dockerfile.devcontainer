# Use Python 3.11 as base image (matching your pyproject.toml requirements)
FROM python:3.11-slim

# Set working directory to /code (must match workspaceFolder in devcontainer.json)
# This ensures the cached .venv directory is in the right location
# Cache bust: 2024-12-18-v2
WORKDIR /code

# Install system dependencies
# Updated: 2024-12-18 to fix uv path issue
RUN apt-get update && apt-get install -y \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv
# Using the official installation script for the latest version
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
# Add uv to PATH (installed to /root/.local/bin by default)
ENV PATH="/root/.local/bin:${PATH}"

# Copy dependency files first for better caching
# These files change less frequently than source code
COPY pyproject.toml uv.lock ./

# Run uv sync to install dependencies
# This layer will be cached as long as pyproject.toml and uv.lock don't change
# The .venv will be created at /code/.venv
RUN /root/.local/bin/uv sync --frozen --no-install-project

# Copy the rest of the application
# This is done after uv sync so that code changes don't invalidate the dependency cache
COPY . .

# Install the project itself (in editable mode for development)
RUN /root/.local/bin/uv sync --frozen

# Set Python path to include the virtual environment created by uv
ENV PATH="/code/.venv/bin:${PATH}"
ENV VIRTUAL_ENV="/code/.venv"

# Default command
CMD ["/bin/bash"]