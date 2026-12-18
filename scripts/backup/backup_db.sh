#!/usr/bin/env bash
#
# backup_db.sh — LOXO production database backup (Samuel round-8 §6 / round-12 §6)
#
# Takes a portable logical dump of the Azure PostgreSQL database and uploads it to
# a private Blob container in your own Storage Account. No account keys are used
# or stored: the upload authenticates with the App Service's MANAGED IDENTITY
# (`--auth-mode login`), so this must run FROM INSIDE Azure (the LOXO App Service
# host, or an Azure job with the same identity), which is also the only place
# that can reach the firewalled database.
#
# It reads every value from the environment — NOTHING secret is hard-coded:
#   DATABASE_URL          required. The production connection string (already set
#                         on the App Service). Never echoed by this script.
#   BACKUP_ACCOUNT        required. Storage Account name (e.g. loxobackups1234).
#   BACKUP_CONTAINER      optional. Blob container (default: db-dumps).
#   BACKUP_PREFIX         optional. Blob name prefix (default: loxo).
#
# Exit status is non-zero on any failure, so a scheduler (Container Apps Job /
# WebJob / cron) records a failed run instead of silently skipping a backup.
#
set -euo pipefail

: "${DATABASE_URL:?set DATABASE_URL (the production connection string)}"
: "${BACKUP_ACCOUNT:?set BACKUP_ACCOUNT (your Storage Account name)}"
CONTAINER="${BACKUP_CONTAINER:-db-dumps}"
PREFIX="${BACKUP_PREFIX:-loxo}"

for bin in pg_dump az; do
  command -v "$bin" >/dev/null 2>&1 || { echo "ERROR: '$bin' not found on PATH" >&2; exit 2; }
done

STAMP="$(date -u +%Y%m%d-%H%M%S)"
NAME="${PREFIX}-${STAMP}.dump"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
OUT="$TMP/$NAME"

echo "[backup_db] $(date -u +%FT%TZ) — dumping database (custom format)…"
# --format=custom → compressed, selective-restore capable.
# --no-owner / --no-privileges → restorable into any target role.
pg_dump --format=custom --no-owner --no-privileges --file "$OUT" "$DATABASE_URL"
SIZE="$(wc -c < "$OUT" | tr -d ' ')"
echo "[backup_db] dump written: $NAME (${SIZE} bytes)"

echo "[backup_db] uploading to ${BACKUP_ACCOUNT}/${CONTAINER}/${NAME} via managed identity…"
az storage blob upload \
  --auth-mode login \
  --account-name "$BACKUP_ACCOUNT" \
  --container-name "$CONTAINER" \
  --name "$NAME" \
  --file "$OUT" \
  --no-progress \
  --only-show-errors
echo "[backup_db] OK — uploaded ${NAME}"

# Lightweight manifest line so the newest backup is easy to find when restoring.
az storage blob upload \
  --auth-mode login \
  --account-name "$BACKUP_ACCOUNT" \
  --container-name "$CONTAINER" \
  --name "LATEST.txt" \
  --file <(printf '%s\n' "$NAME") \
  --overwrite \
  --no-progress \
  --only-show-errors 2>/dev/null || true

echo "[backup_db] done."
