#!/usr/bin/env bash
set -euo pipefail

# Back up persistent SQLite, Qdrant, and BM25 indexes safely.
# Usage: bash deploy/backup.sh

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

DATA_DIR="${FINBASE_DATA_DIR:-/opt/finbase/data}"
BACKUP_DIR="/opt/finbase/backups"
mkdir -p "$BACKUP_DIR"

if [ ! -d "$DATA_DIR" ]; then
  echo "ERROR: Persistent data directory not found: $DATA_DIR"
  exit 1
fi

STAMP="$(date -u +%Y%m%d_%H%M%SZ)"
STAGE_DIR="$(mktemp -d)"
ARCHIVE_PATH="$BACKUP_DIR/finbase_backup_${STAMP}.tar.gz"

cleanup() {
  rm -rf "$STAGE_DIR"
}
trap cleanup EXIT

cp -a "$DATA_DIR" "$STAGE_DIR/data"

# Consistent SQLite snapshot if sqlite3 is installed on host
DB_SRC="$DATA_DIR/data/structured/finbase_policies.db"
DB_DST="$STAGE_DIR/data/data/structured/finbase_policies.db"
if [ -f "$DB_SRC" ] && command -v sqlite3 >/dev/null 2>&1; then
  sqlite3 "$DB_SRC" ".backup '$DB_DST'"
  rm -f "${DB_DST}-shm" "${DB_DST}-wal"
fi

tar -czf "$ARCHIVE_PATH" -C "$STAGE_DIR" data
echo "Backup created: $ARCHIVE_PATH ($(du -h "$ARCHIVE_PATH" | cut -f1))"

# Retain the 7 most recent backups
ls -1t "$BACKUP_DIR"/finbase_backup_*.tar.gz 2>/dev/null | tail -n +8 | xargs -r rm -f
