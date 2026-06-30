"""Load Alpaca credentials from the correct .env file for paper vs live runs."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv


def resolve_env_file(root: Path, argv: list[str] | None = None) -> Path:
    """Pick env file: REGIME_TRADER_ENV_FILE, --env-file, or default .env."""
    explicit = os.getenv("REGIME_TRADER_ENV_FILE", "").strip()
    if explicit:
        return Path(explicit)

    args = argv if argv is not None else sys.argv[1:]
    for i, arg in enumerate(args):
        if arg == "--env-file" and i + 1 < len(args):
            return Path(args[i + 1])
        if arg.startswith("--env-file="):
            return Path(arg.split("=", 1)[1])
    return root / ".env"


def bootstrap_env(root: Path, argv: list[str] | None = None) -> Path:
    """Load dotenv before broker imports. Returns path loaded (may be missing)."""
    path = resolve_env_file(root, argv)
    if path.is_file():
        load_dotenv(path, override=True)
    return path
