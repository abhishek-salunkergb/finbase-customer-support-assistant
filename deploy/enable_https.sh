#!/usr/bin/env bash
set -euo pipefail

# Provision Let's Encrypt HTTPS for FinBase once your domain DNS A-record points to this Oracle VM.
# Usage: bash deploy/enable_https.sh finbase.yourdomain.com you@example.com

if [ "$#" -ne 2 ]; then
  echo "Usage: bash deploy/enable_https.sh <domain> <email>"
  exit 1
fi

DOMAIN="$1"
EMAIL="$2"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p ./deploy/certbot

echo "==> Requesting Let's Encrypt certificate for $DOMAIN..."
sudo certbot certonly --webroot \
  -w "$ROOT_DIR/deploy/certbot" \
  -d "$DOMAIN" \
  --email "$EMAIL" \
  --agree-tos \
  --no-eff-email \
  --non-interactive

echo "==> Generating deploy/nginx/ssl.conf for $DOMAIN..."
sed "s/__DOMAIN__/$DOMAIN/g" deploy/nginx/ssl.conf.template > deploy/nginx/ssl.conf

if grep -q '^FINBASE_NGINX_CONF=' .env; then
  sed -i 's|^FINBASE_NGINX_CONF=.*|FINBASE_NGINX_CONF="./deploy/nginx/ssl.conf"|' .env
else
  echo 'FINBASE_NGINX_CONF="./deploy/nginx/ssl.conf"' >> .env
fi

if grep -q '^CORS_ORIGINS=' .env; then
  sed -i "s|^CORS_ORIGINS=.*|CORS_ORIGINS=\"https://$DOMAIN\"|" .env
else
  echo "CORS_ORIGINS=\"https://$DOMAIN\"" >> .env
fi

DOCKER_CMD="docker"
if ! docker info >/dev/null 2>&1; then
  DOCKER_CMD="sudo docker"
fi

echo "==> Reloading containers with TLS enabled..."
$DOCKER_CMD compose up -d --force-recreate frontend backend

echo "==> HTTPS enabled! Verify: https://$DOMAIN/health"
