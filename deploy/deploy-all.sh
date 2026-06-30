#!/usr/bin/env bash
# Full deploy: sync code, copy .env + HMM models, bootstrap venv, enable systemd service.
# Usage: ./deploy/deploy-all.sh ubuntu@ec2-host
#        SSH_KEY=~/.ssh/my.pem ./deploy/deploy-all.sh ubuntu@1.2.3.4
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 user@ec2-host [remote-dir]"
  echo "Example: SSH_KEY=~/.ssh/regime-trader-ec2.pem $0 ubuntu@ec2-54-196-233-42.compute-1.amazonaws.com"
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

if [[ ! -f "${ROOT}/.env.live" ]]; then
  echo "Missing ${ROOT}/.env.live — create it from .env.example (live keys) before deploying."
  exit 1
fi

chmod 400 "${KEY}" 2>/dev/null || true
SSH=(ssh -F /dev/null -i "${KEY}" -o StrictHostKeyChecking=accept-new)
SCP=(scp -F /dev/null -i "${KEY}" -o StrictHostKeyChecking=accept-new)
RSYNC_SSH=(ssh -F /dev/null -i "${KEY}" -o StrictHostKeyChecking=accept-new)

echo "==> Sync code to ${REMOTE}:~/${REMOTE_DIR}/"
rsync -avz --delete -e "${RSYNC_SSH[*]}" \
  --exclude '.venv/' \
  --exclude '.env' \
  --exclude '.env.paper' \
  --exclude '.env.live' \
  --exclude '*.pem' \
  --exclude 'deploy/keys/' \
  --exclude '.git/' \
  --exclude '__pycache__/' \
  --exclude '.pytest_cache/' \
  --exclude 'results/' \
  --exclude '*.log' \
  --exclude '.DS_Store' \
  --exclude 'state_snapshot.json' \
  --exclude 'state_snapshot_live.json' \
  --exclude 'state_snapshot_paper.json' \
  --exclude 'dashboard_state_live.json' \
  --exclude 'dashboard_state_paper.json' \
  --exclude 'trading_halted.lock' \
  --exclude 'trading_halted_live.lock' \
  --exclude 'trading_halted_paper.lock' \
  "$ROOT/" "${REMOTE}:~/${REMOTE_DIR}/"

echo "==> Copy .env"
"${SCP[@]}" "${ROOT}/.env.live" "${REMOTE}:~/${REMOTE_DIR}/.env.live"
if [[ -f "${ROOT}/.env.paper" ]]; then
  "${SCP[@]}" "${ROOT}/.env.paper" "${REMOTE}:~/${REMOTE_DIR}/.env.paper"
fi
# Legacy single-file fallback
"${SCP[@]}" "${ROOT}/.env.live" "${REMOTE}:~/${REMOTE_DIR}/.env"

if compgen -G "${ROOT}/hmm_models/*.pkl" > /dev/null; then
  MODEL_SRC="${ROOT}/hmm_models"
elif compgen -G "${ROOT}/models/hmm/*.pkl" > /dev/null; then
  MODEL_SRC="${ROOT}/models/hmm"
else
  MODEL_SRC=""
fi

if [[ -n "${MODEL_SRC}" ]]; then
  echo "==> Copy HMM models to hmm_models/"
  "${SSH[@]}" "${REMOTE}" "mkdir -p ~/${REMOTE_DIR}/hmm_models"
  "${SCP[@]}" "${MODEL_SRC}/"*.pkl "${REMOTE}:~/${REMOTE_DIR}/hmm_models/"
else
  echo "==> No local HMM pickles — run train-only on EC2 if preflight fails"
fi

echo "==> Bootstrap Python venv on EC2"
"${SSH[@]}" "${REMOTE}" "cd ~/${REMOTE_DIR} && bash deploy/ec2-setup.sh"

echo "==> Install dual systemd services (live + paper)"
"${SSH[@]}" "${REMOTE}" bash -s -- "${REMOTE_DIR}" <<'REMOTE_SCRIPT'
set -euo pipefail
REMOTE_DIR="${1}"
APP="$HOME/${REMOTE_DIR}"
# Stop legacy single unit if it was running (avoid duplicate live bot with regime-trader-live)
sudo systemctl stop regime-trader.service 2>/dev/null || true
START=1 bash "$APP/deploy/install-dual-services.sh"
sleep 2
sudo systemctl status regime-trader-live regime-trader-paper --no-pager -l | head -30
REMOTE_SCRIPT

echo ""
echo "Deploy complete (dual paper + live)."
echo "Tail logs:"
echo "  ${SSH[*]} ${REMOTE} 'sudo journalctl -u regime-trader-live -f'"
echo "  ${SSH[*]} ${REMOTE} 'sudo journalctl -u regime-trader-paper -f'"
