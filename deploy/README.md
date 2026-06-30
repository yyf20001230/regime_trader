# Deploy Regime Trader on AWS EC2

Run the live trading loop (`main.py live`) on a small always-on instance. Outbound HTTPS to Alpaca is enough; you do not need to open inbound ports except SSH.

## 1. Launch EC2

| Setting | Recommendation |
|--------|----------------|
| AMI | **Ubuntu 22.04 / 24.04 LTS** recommended; **26.04** works via `uv` (installs Python 3.12 for `hmmlearn`) |
| Instance type | **t3.small** (2 vCPU, 2 GB) — enough for daily bars + websocket |
| Storage | **20 GB** gp3 |
| Key pair | Create/download `.pem` for SSH — store on your Mac only (see below) |
| Security group | Inbound **SSH (22)** from **your IP only**; no other inbound rules |

**SSH key storage:** Keep the `.pem` in `~/.ssh/` (e.g. `~/.ssh/regime-trader-ec2.pem`), not in this repo. `*.pem` is gitignored, but keys must never be pushed to GitHub. If a key was ever committed, delete it from git history and create a new EC2 key pair.
| IAM role | Optional; Alpaca uses API keys in `.env`, not AWS APIs |

Enable **Auto-assign public IP** (or use a bastion/VPN) so you can SSH. For production, prefer a private subnet + SSM Session Manager instead of open SSH.

## 2. Copy code from your machine

From the project root on your laptop:

```bash
chmod +x deploy/sync-to-ec2.sh deploy/ec2-setup.sh
./deploy/sync-to-ec2.sh ubuntu@YOUR_EC2_PUBLIC_DNS
```

Copy secrets and trained models separately (never commit `.env`):

```bash
scp -i ~/.ssh/regime-trader-ec2.pem .env.live ubuntu@YOUR_EC2_PUBLIC_DNS:~/Regime-trader/.env.live
scp -i ~/.ssh/regime-trader-ec2.pem .env.paper ubuntu@YOUR_EC2_PUBLIC_DNS:~/Regime-trader/.env.paper
scp -i ~/.ssh/regime-trader-ec2.pem hmm_models/*.pkl ubuntu@YOUR_EC2_PUBLIC_DNS:~/Regime-trader/hmm_models/
```

For a single legacy `.env` (live only), copy `.env.live` to `.env` on the server or use `deploy/deploy-all.sh`.

## 3. Bootstrap on the instance

```bash
ssh -i your-key.pem ubuntu@YOUR_EC2_PUBLIC_DNS
cd ~/Regime-trader
bash deploy/ec2-setup.sh
nano .env.live   # ALPACA_API_KEY, ALPACA_SECRET_KEY, ALPACA_PAPER=false (live)
# optional: nano .env.paper  # paper keys, ALPACA_PAPER=true
source .venv/bin/activate
python scripts/live_preflight.py
```

If HMM pickles are missing on the server:

```bash
python main.py train-only   # uses symbols from config/settings.yaml
```

Dry-run once before real orders:

```bash
python main.py live --dry-run --wait-market-open
# Ctrl+C to stop
```

## 4. Run as a systemd service

```bash
sudo cp deploy/regime-trader.service /etc/systemd/system/
# If app path is not /home/ubuntu/Regime-trader, fix WorkingDirectory and paths:
sudo sed -i "s|/home/ubuntu/Regime-trader|$HOME/Regime-trader|g" /etc/systemd/system/regime-trader.service
sudo systemctl daemon-reload
sudo systemctl enable regime-trader
sudo systemctl start regime-trader
sudo journalctl -u regime-trader -f
```

Edit the service file before enabling if you want `--dry-run` or a custom symbol list:

```ini
ExecStart=.../python main.py live --wait-market-open --dry-run
# or
ExecStart=.../python main.py live --wait-market-open --symbols SPY QQQ
```

### Managing the service (start / stop / status)

Run these on the EC2 instance over SSH. Closing your Mac terminal does **not** stop the bot when it runs under systemd.

**Check status** (running, stopped, recent log lines):

```bash
sudo systemctl status regime-trader
```

**Start** (and enable auto-start on reboot — first time only):

```bash
sudo systemctl enable regime-trader
sudo systemctl start regime-trader
```

**Start again** after a manual stop (service already enabled):

```bash
sudo systemctl start regime-trader
```

**Stop** the bot now (service stays installed; will start again on reboot if still enabled):

```bash
sudo systemctl stop regime-trader
```

**Stop and disable auto-start on reboot**:

```bash
sudo systemctl stop regime-trader
sudo systemctl disable regime-trader
```

**Restart** after config or code changes:

```bash
sudo systemctl restart regime-trader
```

**Follow logs** (live tail; `Ctrl+C` only exits the log view, not the service):

```bash
sudo journalctl -u regime-trader -f
```

| Goal | Commands |
|------|----------|
| Is it running? | `sudo systemctl status regime-trader` |
| Run in background | `sudo systemctl start regime-trader` |
| Stop now | `sudo systemctl stop regime-trader` |
| Stop + no reboot auto-start | `stop` then `sudo systemctl disable regime-trader` |
| Start on every boot | `sudo systemctl enable regime-trader` |

Stopping the service does **not** stop the EC2 instance — you still pay for compute until you **Stop instance** in the AWS console.

## 5. Dual paper + live on one EC2 instance

Run **two independent bots** on the same server: one systemd unit for your **live** Alpaca account and one for **paper**. Each has its own credentials, config, state snapshot, halt lock, and log directory — they do not share `.env` or `state_snapshot.json`.

| Unit | Config | Env file | State |
|------|--------|----------|-------|
| `regime-trader-live.service` | `config/settings.yaml` | `.env.live` | `state_snapshot_live.json`, `dashboard_state_live.json` |
| `regime-trader-paper.service` | `config/settings-paper.yaml` | `.env.paper` | `state_snapshot_paper.json`, `dashboard_state_paper.json` |
| `regime-trader.service` | *(alias → live)* | `.env.live` | same as live |

**Local setup** (before first dual deploy):

```bash
cp .env.example .env.live    # live Alpaca keys, ALPACA_PAPER=false, ALPACA_LIVE_CONFIRMED=true
cp .env.example .env.paper     # paper keys, ALPACA_PAPER=true
```

Copy both env files to EC2:

```bash
scp -i ~/.ssh/regime-trader-ec2.pem .env.live ubuntu@YOUR_HOST:~/Regime-trader/.env.live
scp -i ~/.ssh/regime-trader-ec2.pem .env.paper ubuntu@YOUR_HOST:~/Regime-trader/.env.paper
```

**Install both units** (on EC2, after code sync):

```bash
cd ~/Regime-trader
bash deploy/install-dual-services.sh          # install + enable, do not start
START=1 bash deploy/install-dual-services.sh  # install + start/restart both
```

**Manage separately:**

```bash
sudo systemctl status regime-trader-live regime-trader-paper
sudo systemctl restart regime-trader-live
sudo systemctl stop regime-trader-paper
sudo journalctl -u regime-trader-paper -f
sudo journalctl -u regime-trader-live -f
```

Halt trading for one mode only:

```bash
touch ~/Regime-trader/trading_halted_live.lock    # live only
touch ~/Regime-trader/trading_halted_paper.lock   # paper only
```

`deploy/deploy-all.sh` still installs the single **live** alias unit (`regime-trader.service`) for backward compatibility. Switch to dual units with `install-dual-services.sh` when ready.

## 6. Going from paper to live

1. Use **dual mode**: keep paper on `regime-trader-paper` with `.env.paper` / `settings-paper.yaml`, and live on `regime-trader-live` with `.env.live` / `settings.yaml`.
2. **Single-file mode**: keep `broker.paper_trading: true` in config and `ALPACA_PAPER=true` in `.env` until paper behavior looks correct.
3. For real money: set paper flags to false, set live Alpaca keys in `.env.live` (or `.env`), and follow Alpaca’s live account requirements. The broker client requires explicit live confirmation (`ALPACA_LIVE_CONFIRMED` / confirm phrase) — see `broker/alpaca_client.py`.
4. Restart: `sudo systemctl restart regime-trader-live` (or `regime-trader` alias)

## 7. Updates

After local changes:

```bash
./deploy/sync-to-ec2.sh ubuntu@YOUR_HOST
ssh ubuntu@YOUR_HOST 'cd ~/Regime-trader && source .venv/bin/activate && pip install -r requirements.txt && sudo systemctl restart regime-trader'
```

## Troubleshooting

| Issue | Fix |
|-------|-----|
| Preflight HMM MISSING | `train-only` or `scp` pickles to `hmm_models/` |
| Alpaca auth error | Check `.env` keys; paper vs live URL must match `ALPACA_PAPER` |
| Process exits when market closed | Use `--wait-market-open` (default in systemd unit) |
| Instance time wrong | `sudo timedatectl set-timezone America/New_York` |

## Cost note

A `t3.small` in `us-east-1` is roughly **$15–20/month** on-demand. Stop the instance when you only need backtests locally, or use a cron/Lambda pattern later if you move to scheduled daily runs only.
