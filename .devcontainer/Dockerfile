# Use Python 3.11 as base image (matching your pyproject.toml requirements)
FROM python:3.11-slim

# Set working directory
WORKDIR /workspace

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv
# Using the official installation script for the latest version
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.cargo/bin:${PATH}"

# Copy dependency files first for better caching
# These files change less frequently than source code
COPY pyproject.toml uv.lock ./

# Run uv sync to install dependencies
# This layer will be cached as long as pyproject.toml and uv.lock don't change
RUN uv sync --frozen --no-install-project

# Copy the rest of the application
# This is done after uv sync so that code changes don't invalidate the dependency cache
COPY . .

# Install the project itself (in editable mode for development)
RUN uv sync --frozen

# Set Python path to include the virtual environment created by uv
ENV PATH="/workspace/.venv/bin:${PATH}"
ENV VIRTUAL_ENV="/workspace/.venv"

# Default command
CMD ["/bin/bash"]