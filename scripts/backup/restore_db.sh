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
# Safeguards (Samuel round-12.1 §4):
#   • NEVER restores into production — if the target host matches PROD_DB_HOST /
#     PROD_DATABASE_URL the script refuses outright and FORCE cannot bypass it.
#   • Verification is real: a restore that cannot be read, that leaves a key table
#     empty/missing, or (with VERIFY_SOURCE_DATABASE_URL) whose row counts differ
#     from the source is reported as a FAILED verification and exits non-zero —
#     success is never printed for an unsuccessful reconciliation.
#
# Environment / arguments:
#   TARGET_DATABASE_URL          required. Where to restore — an ISOLATED/throwaway
#                                DB for a test restore, or a freshly-created server
#                                for real DR. NEVER production.
#   PROD_DATABASE_URL/PROD_DB_HOST recommended. The production URL or host; the
#                                script refuses if TARGET matches it.
#   BACKUP_ACCOUNT               required. Storage Account name.
#   BACKUP_CONTAINER             optional. Container (default: db-dumps).
#   VERIFY_SOURCE_DATABASE_URL   optional. A source/production (read-only) DB to
#                                compare row counts against — for the final
#                                isolated-restore test on an actual prod backup.
#   $1                           optional. Dump blob name; default: LATEST.txt.
#   FORCE=1                       optional. Skip the interactive host confirmation
#                                (for an automated test-restore into a known
#                                throwaway DB only). Does NOT bypass the
#                                production refusal above.
#
set -euo pipefail

: "${TARGET_DATABASE_URL:?set TARGET_DATABASE_URL (NEVER production — a throwaway/new server)}"
: "${BACKUP_ACCOUNT:?set BACKUP_ACCOUNT (your Storage Account name)}"
CONTAINER="${BACKUP_CONTAINER:-db-dumps}"

# ── Hard safeguard: NEVER restore into production (Samuel round-12.1 §4) ──────
# Checked FIRST, before any download or write. Export the production URL/host
# (PROD_DATABASE_URL or PROD_DB_HOST) in the same shell; if the target host
# matches production the script REFUSES outright — this refusal is explicit and
# CANNOT be bypassed by FORCE=1. A restore always goes into an isolated/throwaway
# database, never the live server.
TARGET_HOST="$(printf '%s' "$TARGET_DATABASE_URL" | sed -E 's#^[^@]*@([^:/]+).*#\1#')"
PROD_HOST="${PROD_DB_HOST:-}"
if [ -z "$PROD_HOST" ] && [ -n "${PROD_DATABASE_URL:-}" ]; then
  PROD_HOST="$(printf '%s' "$PROD_DATABASE_URL" | sed -E 's#^[^@]*@([^:/]+).*#\1#')"
fi
if [ -n "$PROD_HOST" ] && [ "$TARGET_HOST" = "$PROD_HOST" ]; then
  echo "REFUSING: target host '$TARGET_HOST' is the PRODUCTION database." >&2
  echo "          This script never restores into production. Point" >&2
  echo "          TARGET_DATABASE_URL at an isolated/throwaway server." >&2
  exit 3
fi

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

# ── Verification: an UNSUCCESSFUL reconciliation is a FAILED verification ─────
# (Samuel round-12.1 §4). The script exits NON-ZERO — never reporting success —
# when the restore cannot be read, a key table is missing/empty, or (when a
# source/production DB is given for comparison) the row counts do not match.
echo "[restore_db] verifying restore…"
_counts() {
  psql "$1" -At -F'|' -c \
    "select 'offer_items', count(*) from offer_items
     union all select 'source_files', count(*) from source_files
     union all select 'price_events', count(*) from price_events
     order by 1;"
}
TGT_COUNTS="$(_counts "$TARGET_DATABASE_URL")" || {
  echo "FAILED VERIFICATION: cannot read the restored tables (restore is not trustworthy)" >&2
  exit 4
}
echo "$TGT_COUNTS" | sed 's/^/  restored  /'

VERIFY_OK=1
while IFS='|' read -r _tbl _cnt; do
  if ! printf '%s' "$_cnt" | grep -Eq '^[0-9]+$' || [ "$_cnt" -eq 0 ]; then
    echo "FAILED VERIFICATION: table '$_tbl' is missing or empty after restore" >&2
    VERIFY_OK=0
  fi
done <<EOF
$TGT_COUNTS
EOF

# Optional parity vs an actual production/source DB: set VERIFY_SOURCE_DATABASE_URL
# (e.g. a read-only production connection) for the final isolated-restore test —
# any count difference is a FAILED verification.
if [ -n "${VERIFY_SOURCE_DATABASE_URL:-}" ]; then
  SRC_COUNTS="$(_counts "$VERIFY_SOURCE_DATABASE_URL")" || {
    echo "FAILED VERIFICATION: cannot read VERIFY_SOURCE_DATABASE_URL for comparison" >&2
    exit 4
  }
  if [ "$TGT_COUNTS" != "$SRC_COUNTS" ]; then
    echo "FAILED VERIFICATION: restored row counts do NOT match the source:" >&2
    diff <(printf '%s\n' "$SRC_COUNTS") <(printf '%s\n' "$TGT_COUNTS") >&2 || true
    VERIFY_OK=0
  else
    echo "  parity vs source: MATCH"
  fi
fi

if [ "$VERIFY_OK" != "1" ]; then
  echo "[restore_db] VERIFICATION FAILED — the restore is NOT trustworthy." >&2
  exit 4
fi
echo "[restore_db] verification PASSED. Restore complete."
