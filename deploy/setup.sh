#!/usr/bin/env bash
set -euo pipefail

# Run once on an Oracle Cloud Always Free Ampere A1 Ubuntu ARM64 VM:
#   bash deploy/setup.sh

echo "==> Updating apt packages and installing prerequisites..."
sudo apt-get update -y
sudo apt-get install -y ca-certificates curl gnupg lsb-release git certbot sqlite3

if ! command -v docker >/dev/null 2>&1; then
  echo "==> Installing Docker Engine & Docker Compose plugin for Ubuntu $(dpkg --print-architecture)..."
  sudo install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
  sudo chmod a+r /etc/apt/keyrings/docker.gpg
  echo \
    "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu \
    $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | \
    sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
  sudo apt-get update -y
  sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
fi

sudo systemctl enable --now docker
if ! id -nG "$USER" | grep -qw docker; then
  sudo usermod -aG docker "$USER"
  echo "Added $USER to docker group (log out and back in if running docker without sudo)."
fi

echo "==> Creating persistent host storage directories under /opt/finbase..."
sudo mkdir -p /opt/finbase/data /opt/finbase/backups /etc/letsencrypt
sudo chown -R "$USER":"$USER" /opt/finbase

# Add 2 GB swapfile if not already configured (extra safety for ARM64 PyTorch peak build/load)
if [ "$(swapon --show | wc -l)" -eq 0 ]; then
  echo "==> Creating 2 GB swapfile..."
  sudo fallocate -l 2G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  if ! grep -q '^/swapfile ' /etc/fstab; then
    echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
  fi
fi

echo "==> Opening HTTP (80) and HTTPS (443) in Ubuntu firewall..."
if command -v ufw >/dev/null 2>&1; then
  sudo ufw allow OpenSSH >/dev/null 2>&1 || true
  sudo ufw allow 80/tcp >/dev/null 2>&1 || true
  sudo ufw allow 443/tcp >/dev/null 2>&1 || true
  sudo ufw --force enable >/dev/null 2>&1 || true
fi

# Oracle Cloud Ubuntu images often ship default iptables REJECT rules blocking 80/443
if command -v iptables >/dev/null 2>&1; then
  for port in 80 443; do
    if ! sudo iptables -C INPUT -p tcp --dport "$port" -m state --state NEW -j ACCEPT 2>/dev/null; then
      sudo iptables -I INPUT 5 -p tcp --dport "$port" -m state --state NEW -j ACCEPT || true
    fi
  done
  if command -v netfilter-persistent >/dev/null 2>&1; then
    sudo netfilter-persistent save >/dev/null 2>&1 || true
  fi
fi

echo "==> Setup complete. Remember to also open TCP 80 and 443 in Oracle Cloud VCN Security List."
