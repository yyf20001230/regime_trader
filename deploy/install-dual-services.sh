#!/usr/bin/env bash
# Install paper + live systemd units on EC2 (run over SSH after deploy).
# Does not start services unless START=1.
set -euo pipefail

APP_DIR="${APP_DIR:-$HOME/Regime-trader}"
START="${START:-0}"

cd "$APP_DIR"

for unit in regime-trader-live.service regime-trader-paper.service; do
  sudo cp "deploy/${unit}" "/etc/systemd/system/"
  sudo sed -i "s|/home/ubuntu/Regime-trader|${APP_DIR}|g" "/etc/systemd/system/${unit}"
done

# Backward-compatible alias: regime-trader → live
sudo cp deploy/regime-trader-live.service /etc/systemd/system/regime-trader.service
sudo sed -i "s|/home/ubuntu/Regime-trader|${APP_DIR}|g" /etc/systemd/system/regime-trader.service

sudo systemctl daemon-reload
sudo systemctl enable regime-trader-live.service regime-trader-paper.service regime-trader.service

if [[ "${START}" == "1" ]]; then
  sudo systemctl restart regime-trader-live.service regime-trader-paper.service
fi

echo "Installed:"
echo "  regime-trader-live.service   (LIVE — .env.live + settings.yaml)"
echo "  regime-trader-paper.service  (PAPER — .env.paper + settings-paper.yaml)"
echo "  regime-trader.service      (alias → live)"
echo ""
echo "Start both:  START=1 bash deploy/install-dual-services.sh"
echo "Status:      sudo systemctl status regime-trader-live regime-trader-paper"
echo "Logs:        sudo journalctl -u regime-trader-paper -f"
