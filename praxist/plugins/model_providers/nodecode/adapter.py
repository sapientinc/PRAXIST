"""Executable Nodecode model provider plugin."""

from __future__ import annotations

from praxist.core.modeling import ModelProviderAdapter


def create_provider() -> ModelProviderAdapter:
    """Manifest entrypoint for the Nodecode model-provider adapter."""
    return ModelProviderAdapter("model_provider:nodecode", api_format="openai_compatible")
