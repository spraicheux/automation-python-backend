#!/bin/bash
# Production startup for the single Azure App Service container.
#
# Replicates the exact inline appCommandLine params (celery solo worker +
# gunicorn), but SUPERVISES the Celery worker: if it ever exits — a transient
# Redis blip, an OOM, or a code error — it is restarted instead of being left
# silently dead while gunicorn keeps serving. On 2026-11-08 an unsupervised
# `celery … &` died at boot and ingestion was down (jobs queued, nothing
# processed) until a manual redeploy. This loop prevents that class of outage.
#
# Azure appCommandLine is set to: bash start-prod.sh

set -u

# ── Supervised Celery worker (background) ───────────────────────────────────
# Pool + concurrency are env-driven so a server upgrade (Samuel 2026-12-07: B3,
# 4 parallel imports) is an Azure app-setting flip, not a code change. Defaults
# preserve today's single-stream behaviour exactly (solo pool, concurrency 1).
# For parallelism set CELERY_POOL=prefork and CELERY_WORKER_CONCURRENCY=4 — the
# recompute lock (core/recompute_lock.py) activates at concurrency > 1, and
# prefork keeps the per-process globals (usage metering, Excel singleton)
# isolated. Do NOT use a threads/gevent pool: those share the process and would
# break per-job usage metering.
CELERY_POOL="${CELERY_POOL:-solo}"
CELERY_WORKER_CONCURRENCY="${CELERY_WORKER_CONCURRENCY:-1}"
export CELERY_WORKER_CONCURRENCY
(
  while true; do
    echo "[start-prod] starting celery worker (pool=$CELERY_POOL concurrency=$CELERY_WORKER_CONCURRENCY)..."
    celery -A core.celery_app.celery_app worker --loglevel=info \
      --pool="$CELERY_POOL" --concurrency="$CELERY_WORKER_CONCURRENCY" || true
    echo "[start-prod] celery worker exited (code $?); restarting in 3s"
    sleep 3
  done
) &

# ── Gunicorn / FastAPI (foreground — keeps the container alive) ──────────────
exec gunicorn main:app -k uvicorn.workers.UvicornWorker --bind=0.0.0.0:8000 --workers=1
