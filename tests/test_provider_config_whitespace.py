"""Regression tests for whitespace-only provider configuration values."""

from backend.app.config import Settings
from backend.app.router.policy import is_ollama_configured, is_openai_configured


def test_whitespace_only_ollama_model_is_not_configured() -> None:
    settings = Settings(OLLAMA_MODEL="   ")

    assert is_ollama_configured(settings) is False


def test_whitespace_only_openai_credentials_are_not_configured() -> None:
    settings = Settings(
        OPENAI_API_KEY="   ",
        OPENAI_MODEL="gpt-4o-mini",
    )

    assert is_openai_configured(settings) is False


def test_whitespace_only_openai_model_is_not_configured() -> None:
    settings = Settings(
        OPENAI_API_KEY="test-key",
        OPENAI_MODEL="   ",
    )

    assert is_openai_configured(settings) is False
