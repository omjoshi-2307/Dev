"""Regression tests for centralized application configuration."""

import pytest
from pydantic import ValidationError

from backend.app.config import Settings
from backend.app.router.enums import PrivacyLevel, ProviderName


def test_router_configuration_defaults_are_privacy_first() -> None:
    settings = Settings(_env_file=None)

    assert settings.router_default_privacy_level is PrivacyLevel.LOCAL_ONLY
    assert settings.router_default_provider is ProviderName.AUTO
    assert settings.router_allow_fallback is False


@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("DEV_ROUTER_DEFAULT_PRIVACY_LEVEL", "LOCAL_ONLY", PrivacyLevel.LOCAL_ONLY),
        ("DEV_ROUTER_DEFAULT_PROVIDER", "OPENAI", ProviderName.OPENAI),
        ("DEV_ROUTER_DEFAULT_PROVIDER", "OLLAMA", ProviderName.OLLAMA),
        ("DEV_ROUTER_DEFAULT_PROVIDER", "AUTO", ProviderName.AUTO),
    ],
)
def test_router_configuration_normalizes_valid_enum_values(
    field: str, value: str, expected: PrivacyLevel | ProviderName
) -> None:
    settings = Settings(_env_file=None, **{field: value})

    actual = (
        settings.router_default_privacy_level
        if field == "DEV_ROUTER_DEFAULT_PRIVACY_LEVEL"
        else settings.router_default_provider
    )
    assert actual is expected


def test_router_configuration_rejects_cloud_as_implicit_privacy_default() -> None:
    with pytest.raises(ValidationError, match="Default privacy level must be 'local_only'"):
        Settings(_env_file=None, DEV_ROUTER_DEFAULT_PRIVACY_LEVEL="cloud_allowed")


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        (
            "DEV_ROUTER_DEFAULT_PRIVACY_LEVEL",
            "unknown",
            "Invalid privacy level",
        ),
        (
            "DEV_ROUTER_DEFAULT_PROVIDER",
            "unknown",
            "Invalid provider",
        ),
    ],
)
def test_router_configuration_rejects_unknown_enum_values(
    field: str, value: str, message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        Settings(_env_file=None, **{field: value})
