from pathlib import Path

import pytest
from haystack.document_stores.errors import DocumentStoreError

from whats_for_dinner import cli
from whats_for_dinner.recipes.errors import NoRecipesFoundError


async def fail_with_database_error(zip_path: Path) -> int:
    raise DocumentStoreError("connection refused")


async def fail_with_empty_archive(zip_path: Path) -> int:
    raise NoRecipesFoundError(f"No .txt files in {zip_path}")


async def succeed(zip_path: Path) -> int:
    return 20


@pytest.fixture
def ingest_command(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["whats-for-dinner", "ingest", "--zip-path", "recipes.zip"])


@pytest.mark.usefixtures("ingest_command")
def test_unreachable_database_exits_with_a_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "run_ingest", fail_with_database_error)

    with pytest.raises(SystemExit) as exit_info:
        cli.main()

    assert "docker compose up -d" in str(exit_info.value.code)


@pytest.mark.usefixtures("ingest_command")
def test_data_problem_exits_with_its_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "run_ingest", fail_with_empty_archive)

    with pytest.raises(SystemExit) as exit_info:
        cli.main()

    assert str(exit_info.value.code) == "Ingestion failed: No .txt files in recipes.zip"


@pytest.mark.usefixtures("ingest_command")
def test_success_reports_the_count(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "run_ingest", succeed)

    cli.main()

    assert capsys.readouterr().out == "Ingested 20 recipes from recipes.zip\n"
