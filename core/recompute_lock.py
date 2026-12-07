"""Serialise the two global recompute steps when the worker runs jobs in
parallel (Samuel 2026-12-07 — B3 upgrade, prefork pool, concurrency 4).

Why only these two steps need a lock
------------------------------------
Best Prices / benchmarks / Alerts are computed LIVE from offer_items at read
time (api/alerts.py, api/records.py, api/events.py) — there is no persisted
"best price" column. Every per-job DB write is scoped to the job's own rows
(delete-and-reinsert by job_id). So two parallel imports of DIFFERENT files
touch disjoint rows and can never corrupt product matching, Best Prices or
Alerts, and two imports of the SAME file cannot both run (the duplicate-filename
guard). The only shared-state operations are the two steps that read the WHOLE
offer_items table and then write a DERIVED artifact:

  • record_price_events  — the price-change history (price_events table);
  • _sync_basis_from_twin — cross-source "basis unstated" price seeding.

Under true parallelism, two jobs in the same product group could read-skew those
(an event computed against a stale prior best, or a half-written twin set). This
advisory lock serialises just those two steps so the derived history stays
correct.

Safety
------
• At concurrency == 1 (today's solo pool) this is a NO-OP — the lock is never
  taken — so it changes nothing until the box is upgraded to run jobs in
  parallel.
• Best-effort: any lock error is swallowed and the wrapped step still runs, so
  the pipeline can never deadlock or fail because of the lock. A Postgres
  session-level advisory lock is released on connection close even if unlock is
  somehow missed.
"""
from __future__ import annotations

import contextlib
import logging
import os

logger = logging.getLogger(__name__)

# Stable, arbitrary key identifying the "global recompute" critical section.
_LOCK_KEY = 831007


def _parallel() -> bool:
    """True when the worker is configured to run more than one job at a time.
    Driven by CELERY_WORKER_CONCURRENCY (the Azure app setting the B3 upgrade
    flips); defaults to 1 so the lock is dormant until then."""
    try:
        return int(os.getenv("CELERY_WORKER_CONCURRENCY", "1")) > 1
    except (TypeError, ValueError):
        return False


@contextlib.contextmanager
def recompute_lock():
    """Hold a Postgres advisory lock for the duration of a global recompute step,
    but only when the worker runs in parallel. No-op (and never raises) otherwise."""
    if not _parallel():
        yield
        return
    conn = None
    locked = False
    try:
        from core.database import get_engine
        from sqlalchemy import text
        conn = get_engine().connect().execution_options(isolation_level="AUTOCOMMIT")
        conn.execute(text("SELECT pg_advisory_lock(:k)"), {"k": _LOCK_KEY})
        locked = True
    except Exception as e:  # noqa: BLE001 — never block the pipeline on the lock
        logger.warning(f"recompute_lock: could not acquire advisory lock, "
                       f"proceeding unlocked: {e}")
    try:
        yield
    finally:
        if conn is not None:
            try:
                if locked:
                    from sqlalchemy import text
                    conn.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": _LOCK_KEY})
            except Exception as e:  # noqa: BLE001
                logger.warning(f"recompute_lock: unlock failed (lock releases on "
                               f"connection close): {e}")
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
