"""Tests for paper vs live .env resolution."""

from pathlib import Path

import pytest

from core.env_loader import bootstrap_env, resolve_env_file


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / ".env").write_text("ALPACA_API_KEY=default\n")
    (tmp_path / ".env.live").write_text("ALPACA_API_KEY=live\n")
    (tmp_path / ".env.paper").write_text("ALPACA_API_KEY=paper\n")
    return tmp_path


def test_resolve_env_file_default(root: Path) -> None:
    assert resolve_env_file(root, []) == root / ".env"


def test_resolve_env_file_cli_flag(root: Path) -> None:
    assert resolve_env_file(root, ["live", "--env-file", ".env.paper"]) == Path(".env.paper")


def test_resolve_env_file_cli_equals(root: Path) -> None:
    assert resolve_env_file(root, ["--env-file=.env.live"]) == Path(".env.live")


def test_resolve_env_file_env_var(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REGIME_TRADER_ENV_FILE", str(root / ".env.paper"))
    assert resolve_env_file(root, ["--env-file", ".env.live"]) == root / ".env.paper"


def test_bootstrap_env_loads_file(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ALPACA_API_KEY", raising=False)
    path = bootstrap_env(root, ["--env-file", str(root / ".env.live")])
    assert path == root / ".env.live"
    import os

    assert os.getenv("ALPACA_API_KEY") == "live"
