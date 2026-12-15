from pathlib import Path

import pytest
from pydantic import ValidationError

from whats_for_dinner.config import Settings


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Keep a developer's real .env and shell variables out of these tests
    monkeypatch.chdir(tmp_path)
    for name in ("DATABASE_URL", "OPENAI_API_KEY", "CHAT_MODEL", "TOP_K"):
        monkeypatch.delenv(name, raising=False)


def test_settings_are_read_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:secret@db:5432/recipes")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("TOP_K", "5")

    settings = Settings.model_validate({})

    assert settings.database_url.get_secret_value() == "postgresql://user:secret@db:5432/recipes"
    assert settings.openai_api_key.get_secret_value() == "sk-test"
    assert settings.top_k == 5
    assert settings.chat_model == "gpt-4o-mini"


def test_settings_are_read_from_env_file(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(
        "DATABASE_URL=postgresql://user:secret@db:5432/recipes\nOPENAI_API_KEY=sk-from-file\n"
    )

    settings = Settings.model_validate({})

    assert settings.openai_api_key.get_secret_value() == "sk-from-file"


def test_settings_fail_without_secrets() -> None:
    with pytest.raises(ValidationError):
        Settings.model_validate({})


def test_secrets_are_hidden_from_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:secret@db:5432/recipes")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    rendered = repr(Settings.model_validate({}))

    assert "secret@db" not in rendered
    assert "sk-test" not in rendered
