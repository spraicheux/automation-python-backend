#!/usr/bin/env bash
#
# restore_db.sh — restore a LOXO database dump (Samuel round-8 §6 / round-12 §6)
#
# Downloads a dump produced by backup_db.sh from the Blob container and restores
# it into a TARGET database. By design it NEVER defaults the target to
# production: you must pass TARGET_DATABASE_URL explicitly, and the script
# refuses to run until you type the target host to confirm — so a restore cannot
# silently overwrite the live database.
#
# Environment / arguments:
#   TARGET_DATABASE_URL   required. Where to restore (a throwaway/staging DB for a
#                         test restore, or a freshly-created server for real DR).
#   BACKUP_ACCOUNT        required. Storage Account name.
#   BACKUP_CONTAINER      optional. Container (default: db-dumps).
#   $1                    optional. Dump blob name to restore; default: the name
#                         recorded in LATEST.txt (the most recent backup).
#   FORCE=1               optional. Skip the interactive confirmation (for an
#                         automated test-restore into a known throwaway DB only).
#
set -euo pipefail

: "${TARGET_DATABASE_URL:?set TARGET_DATABASE_URL (NEVER production — a throwaway/new server)}"
: "${BACKUP_ACCOUNT:?set BACKUP_ACCOUNT (your Storage Account name)}"
CONTAINER="${BACKUP_CONTAINER:-db-dumps}"

for bin in pg_restore az psql; do
  command -v "$bin" >/dev/null 2>&1 || { echo "ERROR: '$bin' not found on PATH" >&2; exit 2; }
done

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

BLOB="${1:-}"
if [ -z "$BLOB" ]; then
  echo "[restore_db] no dump name given — reading LATEST.txt…"
  az storage blob download --auth-mode login --account-name "$BACKUP_ACCOUNT" \
    --container-name "$CONTAINER" --name "LATEST.txt" --file "$TMP/LATEST.txt" \
    --no-progress --only-show-errors
  BLOB="$(tr -d '[:space:]' < "$TMP/LATEST.txt")"
fi
[ -n "$BLOB" ] || { echo "ERROR: could not determine which dump to restore" >&2; exit 2; }

# Safety gate: show the target host and require confirmation before writing.
TARGET_HOST="$(printf '%s' "$TARGET_DATABASE_URL" | sed -E 's#^[^@]*@([^:/]+).*#\1#')"
echo "[restore_db] restore '$BLOB' INTO host: $TARGET_HOST"
if [ "${FORCE:-0}" != "1" ]; then
  read -r -p "Type the target host '$TARGET_HOST' to confirm the restore: " ANS
  [ "$ANS" = "$TARGET_HOST" ] || { echo "aborted (confirmation did not match)"; exit 1; }
fi

echo "[restore_db] downloading $BLOB…"
az storage blob download --auth-mode login --account-name "$BACKUP_ACCOUNT" \
  --container-name "$CONTAINER" --name "$BLOB" --file "$TMP/$BLOB" \
  --no-progress --only-show-errors

echo "[restore_db] restoring into target…"
# --clean --if-exists → drop existing objects first so a re-restore is idempotent.
pg_restore --no-owner --no-privileges --clean --if-exists \
  --dbname "$TARGET_DATABASE_URL" "$TMP/$BLOB"

echo "[restore_db] restore complete. Parity check (key tables):"
psql "$TARGET_DATABASE_URL" -At -c \
  "select 'offer_items', count(*) from offer_items
   union all select 'source_files', count(*) from source_files
   union all select 'price_events', count(*) from price_events;" \
  2>/dev/null || echo "  (run your own row-count parity vs production to verify)"
echo "[restore_db] done."
