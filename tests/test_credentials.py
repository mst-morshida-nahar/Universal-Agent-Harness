import os

from universal_agent_harness.credentials import EnvironmentCredentialProvider


def test_environment_credential_provider_reads_only_the_named_environment_key(monkeypatch):
    monkeypatch.setenv("TEST_GITHUB_TOKEN", "secret-value")
    monkeypatch.setenv("OTHER_PROVIDER_TOKEN", "other-secret")
    provider = EnvironmentCredentialProvider("TEST_GITHUB_TOKEN")

    assert provider() == "secret-value"


def test_environment_credential_provider_returns_none_when_unset(monkeypatch):
    monkeypatch.delenv("TEST_MISSING_TOKEN", raising=False)

    assert EnvironmentCredentialProvider("TEST_MISSING_TOKEN")() is None


def test_environment_credential_provider_rejects_invalid_environment_names():
    import pytest

    with pytest.raises(ValueError):
        EnvironmentCredentialProvider("")
    with pytest.raises(ValueError):
        EnvironmentCredentialProvider("BAD-NAME")
