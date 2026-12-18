# LOXO database backup — Azure setup (precise steps)

Samuel round-12 §6. This is the exact, minimal setup for a portable, self-owned
backup of the production database, plus the runnable scripts that do the work
(`backup_db.sh`, `restore_db.sh`, in this folder).

There are **two layers**. Layer 1 is already on and needs nothing. Layer 2 is the
owned, portable copy you asked for; it needs **one** short setup, below.

---

## Layer 1 — managed point-in-time backups (already on, zero setup)

Azure Database for PostgreSQL **Flexible Server** takes automated backups by
default and supports **point-in-time restore** within its retention window.

- **Your action:** none required. Optionally, in the Azure portal → the Postgres
  server → **Backup and restore**, raise retention from the default 7 days toward
  35 if you want a longer window.
- **Restore:** a few clicks in the portal create a new server at a chosen time.
- **Cost:** backup storage up to 100% of the (small) DB size is included.

---

## Layer 2 — portable dump in your own Storage Account (the deliverable)

A `pg_dump` you fully own, uploaded to a private Blob container. Authentication is
by the App Service's **managed identity** — **no account keys or connection
strings are shared or stored**.

### Recommended resource names

| Resource | Recommended name | Notes |
|---|---|---|
| Resource group | `whatsapp-automation-backend_group` | the existing LOXO group |
| Storage Account | `loxobackups<4-digits>` | must be globally unique, 3–24 lowercase letters/digits — add digits if `loxobackups` is taken |
| Blob container | `db-dumps` | **private** (no anonymous access) |
| Role grant | `Storage Blob Data Contributor` | to the App Service managed identity, scoped to the Storage Account |

### One-time setup (az CLI — paste these; nothing here is chargeable beyond the storage account itself, which is well under €1/month)

```bash
RG=whatsapp-automation-backend_group
APP=whatsapp-automation-backend-app
SA=loxobackups0001          # <- pick a globally-unique name
LOC=francecentral

# 1. Storage account (StorageV2, local-redundant, TLS1.2+, no public blob access)
az storage account create -g "$RG" -n "$SA" -l "$LOC" \
  --sku Standard_LRS --kind StorageV2 --min-tls-version TLS1_2 \
  --allow-blob-public-access false

# 2. Private container
az storage container create --account-name "$SA" --name db-dumps --auth-mode login

# 3. Ensure the App Service has a system-assigned managed identity
az webapp identity assign -g "$RG" -n "$APP"

# 4. Grant that identity write access to the Storage Account (no keys shared)
PRINCIPAL=$(az webapp identity show -g "$RG" -n "$APP" --query principalId -o tsv)
SCOPE=$(az storage account show -g "$RG" -n "$SA" --query id -o tsv)
az role assignment create --assignee "$PRINCIPAL" \
  --role "Storage Blob Data Contributor" --scope "$SCOPE"

# 5. (optional) Retention: delete dumps older than 400 days automatically
az storage account management-policy create --account-name "$SA" --policy '{
  "rules":[{"name":"expire-old-dumps","enabled":true,"type":"Lifecycle",
    "definition":{"filters":{"blobTypes":["blockBlob"],"prefixMatch":["loxo-"]},
      "actions":{"baseBlob":{"delete":{"daysAfterModificationGreaterThan":400}}}}}]}'
```

That is the whole setup. The only value the scripts need afterwards is the
Storage Account name (`BACKUP_ACCOUNT`).

### Running the backup

On the App Service host (or any Azure job that carries the same managed identity),
with `DATABASE_URL` already in the environment:

```bash
BACKUP_ACCOUNT=loxobackups0001 bash scripts/backup/backup_db.sh
```

Each run writes `loxo-YYYYMMDD-HHMMSS.dump` to the `db-dumps` container and
updates `LATEST.txt`. Schedule it **daily** with whichever runner you prefer:

- an **Azure Container Apps Job** (cron), or
- a **WebJob** on the existing App Service (nothing new to provision), or
- a cron entry on the host.

A dump of this database is a few MB–tens of MB.

### Restoring (or test-restoring)

Restore **never** targets production by default — you pass the target explicitly
and confirm the host:

```bash
# test restore into a throwaway/staging database:
TARGET_DATABASE_URL='postgresql://user:pass@throwaway-host:5432/loxo' \
BACKUP_ACCOUNT=loxobackups0001 \
bash scripts/backup/restore_db.sh            # restores the newest dump (LATEST.txt)

# or restore a specific dump:
TARGET_DATABASE_URL='...'; BACKUP_ACCOUNT=loxobackups0001 \
bash scripts/backup/restore_db.sh loxo-20261223-0300.dump
```

The script downloads the dump, runs `pg_restore --clean --if-exists`, then prints
row counts for `offer_items`, `source_files` and `price_events` so you can parity-
check against production.

### Permissions summary (what you are granting)

- **One** RBAC assignment: the App Service managed identity → *Storage Blob Data
  Contributor*, scoped to the Storage Account. Nothing else. No account keys, no
  connection strings, no SAS tokens leave Azure.
- The container is **private**; encryption at rest is on by default.

### Cost

- Blob storage at LRS is ≈ €0.02 /GB-month; at this DB size the backup store is
  **well under €1/month**, even keeping a year of daily dumps. Egress applies only
  when you download a dump.
