#!/usr/bin/env bash
set -euo pipefail

# Build and launch FinBase Docker Compose stack idempotently.
# Usage: bash deploy/deploy.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [ ! -f .env ]; then
  echo "ERROR: .env not found in $ROOT_DIR."
  echo "Copy deploy/.env.production.example to .env and set GOOGLE_API_KEY (or GEMINI_API_KEY) first."
  exit 1
fi

set -a
# shellcheck disable=SC1091
source .env
set +a

if [ -z "${GOOGLE_API_KEY:-}" ] && [ -z "${GEMINI_API_KEY:-}" ]; then
  echo "ERROR: GOOGLE_API_KEY or GEMINI_API_KEY must be set in .env before deploying."
  exit 1
fi

DATA_DIR="${FINBASE_DATA_DIR:-./deploy/persistent_data}"
mkdir -p "$DATA_DIR" ./deploy/certbot

if [ ! -d "${FINBASE_LETSENCRYPT_DIR:-/etc/letsencrypt}" ]; then
  sudo mkdir -p "${FINBASE_LETSENCRYPT_DIR:-/etc/letsencrypt}"
fi

DOCKER_CMD="docker"
if ! docker info >/dev/null 2>&1; then
  DOCKER_CMD="sudo docker"
fi

echo "==> Building and starting FinBase containers (persistent data: $DATA_DIR)..."
$DOCKER_CMD compose up -d --build --remove-orphans

echo "==> Waiting for /health and /api/v1/knowledge/health..."
for i in $(seq 1 40); do
  if curl -fsS http://127.0.0.1/health >/dev/null 2>&1; then
    echo "Health check OK:"
    curl -fsS http://127.0.0.1/health
    echo ""
    curl -fsS http://127.0.0.1/api/v1/knowledge/health
    echo ""
    echo "==> FinBase deployment is up!"
    exit 0
  fi
  sleep 3
done

echo "ERROR: FinBase failed health check within 120s. Inspect logs with: $DOCKER_CMD compose logs --tail=100"
exit 1
