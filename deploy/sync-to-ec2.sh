#!/usr/bin/env bash
# Sync project from your Mac/laptop to EC2 (run locally).
# Usage: ./deploy/sync-to-ec2.sh ubuntu@ec2-host
#        SSH_KEY=~/.ssh/my.pem ./deploy/sync-to-ec2.sh ubuntu@1.2.3.4
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 user@ec2-host [remote-dir]"
  echo "Example: $0 ubuntu@1.2.3.4"
  echo "Set SSH_KEY to override the .pem path (default: deploy/regime-trader-ec2.pem)."
  exit 1
fi

REMOTE="${1}"
REMOTE_DIR="${2:-Regime-trader}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEPLOY_DIR="$(cd "$(dirname "$0")" && pwd)"

if [[ -n "${SSH_KEY:-}" ]]; then
  KEY="${SSH_KEY}"
elif [[ -f "${DEPLOY_DIR}/regime-trader-ec2.pem" ]]; then
  KEY="${DEPLOY_DIR}/regime-trader-ec2.pem"
else
  echo "No SSH key found. Set SSH_KEY or place regime-trader-ec2.pem in deploy/"
  exit 1
fi
chmod 400 "${KEY}" 2>/dev/null || true
RSYNC_SSH=(ssh -i "${KEY}" -o StrictHostKeyChecking=accept-new)

rsync -avz --delete -e "${RSYNC_SSH[*]}" \
  --exclude '.venv/' \
  --exclude '.env' \
  --exclude '*.pem' \
  --exclude 'deploy/keys/' \
  --exclude '.git/' \
  --exclude '__pycache__/' \
  --exclude '.pytest_cache/' \
  --exclude 'results/' \
  --exclude '*.log' \
  --exclude '.DS_Store' \
  --exclude 'state_snapshot.json' \
  --exclude 'trading_halted.lock' \
  "$ROOT/" "${REMOTE}:~/${REMOTE_DIR}/"

echo ""
echo "Synced to ${REMOTE}:~/${REMOTE_DIR}/"
echo "On EC2: cd ~/${REMOTE_DIR} && bash deploy/ec2-setup.sh"
echo "Secrets:"
echo "  scp -i ${KEY} .env ${REMOTE}:~/${REMOTE_DIR}/.env"
echo "  scp -i ${KEY} models/hmm/*.pkl ${REMOTE}:~/${REMOTE_DIR}/models/hmm/"
