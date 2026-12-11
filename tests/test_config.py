import pytest

from agent_lab.config import ConfigError, load_settings


def valid_environment() -> dict[str, str]:
    return {
        "AGENT_API_KEY": "secret-value",
        "AGENT_MODEL": "test-model",
        "AGENT_BASE_URL": "https://example.test/v1",
        "AGENT_MAX_ROUNDS": "4",
        "AGENT_TIMEOUT_SECONDS": "12.5",
    }


def test_load_settings_from_environment() -> None:
    settings = load_settings(env_file=None, environ=valid_environment())

    assert settings.api_key == "secret-value"
    assert settings.model == "test-model"
    assert settings.base_url == "https://example.test/v1"
    assert settings.max_rounds == 4
    assert settings.timeout_seconds == 12.5


def test_missing_required_settings_are_reported_together() -> None:
    with pytest.raises(ConfigError, match="AGENT_API_KEY、AGENT_MODEL"):
        load_settings(env_file=None, environ={})


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("AGENT_MAX_ROUNDS", "0"),
        ("AGENT_MAX_ROUNDS", "not-a-number"),
        ("AGENT_TIMEOUT_SECONDS", "-1"),
        ("AGENT_TIMEOUT_SECONDS", "nan"),
    ],
)
def test_invalid_numeric_settings_are_rejected(name: str, value: str) -> None:
    environment = valid_environment()
    environment[name] = value

    with pytest.raises(ConfigError):
        load_settings(env_file=None, environ=environment)


def test_settings_repr_never_contains_api_key() -> None:
    settings = load_settings(env_file=None, environ=valid_environment())

    assert "secret-value" not in repr(settings)
