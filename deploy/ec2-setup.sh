#!/usr/bin/env bash
# Bootstrap Regime Trader on Ubuntu EC2.
# Ubuntu 26.04 ships Python 3.14 only; hmmlearn needs 3.12 — we use uv to install it.
set -euo pipefail

APP_DIR="${APP_DIR:-$HOME/Regime-trader}"
cd "$APP_DIR"

echo "==> System packages"
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
  git rsync build-essential libffi-dev curl ca-certificates

install_uv() {
  if command -v uv >/dev/null 2>&1; then
    return
  fi
  curl -LsSf https://astral.sh/uv/install.sh | sh
  # shellcheck disable=SC1091
  source "$HOME/.local/bin/env" 2>/dev/null || export PATH="$HOME/.local/bin:$PATH"
}

pick_python() {
  if [[ -n "${PYTHON:-}" ]]; then
    echo "${PYTHON}"
    return
  fi
  for candidate in python3.12 python3.11; do
    if command -v "${candidate}" >/dev/null 2>&1; then
      echo "${candidate}"
      return
    fi
  done
  echo ""
}

PY="$(pick_python)"
rm -rf .venv

if [[ -n "${PY}" ]]; then
  echo "==> Virtualenv via ${PY}"
  "${PY}" -m venv .venv
  .venv/bin/pip install --upgrade pip wheel
  .venv/bin/pip install -r requirements.txt
else
  echo "==> No python3.12 in apt (Ubuntu 26.04) — using uv for CPython 3.12"
  install_uv
  uv python install 3.12
  uv venv --python 3.12 .venv
  uv pip install -r requirements.txt
fi

if [[ ! -f .env ]]; then
  cp .env.example .env
  echo ""
  echo "Created .env from .env.example — edit before live trading:"
  echo "  nano $APP_DIR/.env"
fi

echo "==> Preflight"
set +e
.venv/bin/python scripts/live_preflight.py
PREFLIGHT=$?
set -e

echo ""
.venv/bin/python --version
echo "Setup complete. Activate: source $APP_DIR/.venv/bin/activate"
echo "Dry-run:  .venv/bin/python main.py live --dry-run --wait-market-open"
if [[ $PREFLIGHT -ne 0 ]]; then
  echo "(Preflight reported issues — check .env and models/hmm/)"
fi
