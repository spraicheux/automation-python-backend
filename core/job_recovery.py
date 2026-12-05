"""core/job_recovery.py

Self-healing safety net for the intake pipeline.

The failure it fixes
---------------------
`enqueue_offer` records a dashboard-visible "queued" intake row and then hands
the job to the Celery broker. If that hand-off never lands (a transient Redis/
broker blip), the row used to sit at "queued" forever — the file was silently
lost, never processed, never retried. That is exactly what stranded Samuel's
09:39–09:51 batch.

The fix
-------
`enqueue_offer` now flags a job "delivered" the instant the broker accepts it.
This sweeper runs every couple of minutes (from the in-app scheduler in
main.py, like the credit resumer) and re-enqueues any job that is:

  * still "queued" (or failed purely because the enqueue could not reach the
    queue), AND
  * NOT flagged delivered — so it never actually reached the broker and cannot
    already be running (recovery can never double-run a live job → no
    duplicates, no wasted OpenAI credits), AND
  * older than a short grace (a delivered job flips to "processing" in
    seconds), AND
  * still has its saved payload, AND
  * under the per-job attempt cap.

It also tidies terminal rows: a job that was parked "OpenAI out of credits" and
later resumed to "done" should not keep showing the stale outage error.
"""
from __future__ import annotations

import calendar
import logging
import re
import time
from typing import Any, Dict, Optional, Set, Tuple

from core.redis_client import redis_manager
from core.intake_log import list_intakes, update_intake
from core.ingest_service import was_delivered, mark_delivered

logger = logging.getLogger(__name__)

_SWEEP_ATTEMPTS_KEY = "intake:sweep_attempts:"
_SWEEP_ATTEMPTS_TTL = 7 * 24 * 3600
_MAX_ATTEMPTS = 5
# A delivered job moves queued → processing within seconds; wait a little longer
# than a worker poll before deciding a non-delivered "queued" row is an orphan.
_ORPHAN_GRACE_SECONDS = 180
# Before auto-retrying a genuinely FAILED job, give Celery's own in-task retry
# (max_retries=2, backoff up to ~2 min) time to finish so we never double-run.
_FAILED_RETRY_GRACE_SECONDS = 300
# A job stuck in "processing" this long with NO live worker on it (the active_ids
# guard below) was hard-killed — OOM or an Azure container recycle. Recover it fast
# instead of waiting out the 100-min broker (acks_late) redelivery window: that long
# wait is exactly what left Valehaven on a stale "PROCESSING" for ~1h46m before a
# fresh worker ran it in seconds (Samuel 2026-12-01). 20 min is well under the broker
# window yet above any transient inspection blip. Safety rests on the active_ids
# guard (never re-enqueue a job a live worker is holding) and the per-phase heartbeat
# that keeps a progressing job's updated_at fresh; the done-guard in
# process_document_task makes the broker's later redelivery a no-op, so recovering
# early never double-extracts.
_STUCK_PROCESSING_SECONDS = 20 * 60
# When we have CONFIRMED there is no worker alive at all (ping answered by nobody
# while the broker is reachable), a job stuck "processing" is definitively not
# running — nothing can be. Recover it after a short grace rather than the long
# stuck window: this is the P1 fix for the dead-single-worker blind spot that used
# to need a manual flush + recycle (Samuel 2026-12). The grace is a hair above the
# supervisor's respawn time so a worker blinking out and straight back in isn't
# treated as gone.
_DEAD_WORKER_GRACE_SECONDS = 180
_UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def _broker_reachable(celery_app) -> bool:
    """True if we can talk to the Redis broker at all — the same read
    /debug/worker uses. Lets us tell 'no worker is alive' (broker up, nobody
    answers) apart from 'we can't see anything' (broker down)."""
    try:
        with celery_app.connection_for_read() as conn:
            conn.default_channel.client.llen("celery")
        return True
    except Exception:
        return False


def _worker_snapshot(celery_app) -> Tuple[Optional[Set[str]], Optional[bool]]:
    """Probe the worker fleet. Returns (active_ids, any_worker_alive):

      active_ids       — job_ids currently running on a live worker; None when a
                         worker answered ping but its active-task list could not be
                         read (treat as 'might be running anything').
      any_worker_alive — True  : at least one worker answered ping (fleet is up),
                         False : NOBODY answered ping AND the broker is reachable,
                                 i.e. there is definitively no worker running
                                 anything (a dead single worker),
                         None  : we could not tell (broker unreachable / probe
                                 failed) — stay hands-off.

    ping is served by the worker's control thread even when every task slot is
    busy, so ping=None means 'no worker process', not 'worker busy' — which is
    exactly what lets us safely recover a job off a confirmed-dead worker."""
    ping = None
    active = None
    try:
        insp = celery_app.control.inspect(timeout=3)
        if insp is not None:
            ping = insp.ping()
            active = insp.active()
    except Exception:
        ping = None
        active = None

    if ping:  # at least one worker responded → fleet is up
        if active is None:
            return None, True  # alive, but can't read its tasks → be cautious
        ids: Set[str] = set()
        for tasks in active.values():
            for t in (tasks or []):
                a = t.get("args")
                if isinstance(a, (list, tuple)) and a:
                    ids.add(str(a[0]))
                elif isinstance(a, str):
                    m = _UUID_RE.search(a)
                    if m:
                        ids.add(m.group(0))
        return ids, True

    # Nobody answered ping. Reachable broker ⇒ confirmed no worker; else unknown.
    if _broker_reachable(celery_app):
        return set(), False
    return None, None


def _r():
    if redis_manager.use_redis and redis_manager.client:
        return redis_manager.client
    return None


def _age_seconds(iso: str) -> float:
    try:
        t = calendar.timegm(time.strptime(iso, "%Y-%m-%dT%H:%M:%SZ"))
        return max(0.0, time.time() - t)
    except Exception:
        return 0.0


def _attempts(job_id: str) -> int:
    r = _r()
    if not r:
        return 0
    try:
        return int(r.get(_SWEEP_ATTEMPTS_KEY + job_id) or 0)
    except Exception:
        return 0


def _bump_attempts(job_id: str) -> None:
    r = _r()
    if not r:
        return
    try:
        r.incr(_SWEEP_ATTEMPTS_KEY + job_id)
        r.expire(_SWEEP_ATTEMPTS_KEY + job_id, _SWEEP_ATTEMPTS_TTL)
    except Exception:
        pass


def _is_enqueue_failure(entry: Dict) -> bool:
    """A 'failed' row we created ourselves because the broker was unreachable —
    safe to auto-retry. A genuine extraction failure is left alone (Celery's own
    retry already covered it; we don't silently replay real errors)."""
    err = (entry.get("error") or "").lower()
    return "could not reach the processing queue" in err


# A slow/timeout failure replays the SAME long extraction and will likely time
# out again, hogging the single worker from everyone else — so it gets far fewer
# retries than a transient crash.
_TIMEOUT_MAX_ATTEMPTS = 2


def _retry_cap(entry: Dict) -> int:
    err = (entry.get("error") or "").lower()
    if "timed out" in err or "time limit" in err:
        return _TIMEOUT_MAX_ATTEMPTS
    return _MAX_ATTEMPTS


def sweep_stuck_jobs() -> Dict[str, int]:
    """Re-enqueue orphaned jobs and tidy stale terminal errors. Returns a small
    summary {scanned, requeued, cleaned}. Safe to call repeatedly."""
    from core.job_store import load_job_payload

    scanned = requeued = cleaned = 0
    try:
        from workers.celery_tasks import process_document_task
        from core.celery_app import celery_app
    except Exception as e:
        logger.warning(f"job sweep: cannot import task: {e}")
        return {"scanned": 0, "requeued": 0, "cleaned": 0}

    # Snapshot the worker fleet: which job_ids are in flight, and whether ANY
    # worker is alive at all (vs the broker simply being unreachable). We never
    # re-enqueue a job a live worker holds; but a job stuck on a confirmed-dead
    # worker IS now recovered (P1), instead of waiting on a manual recycle.
    active_ids, any_worker_alive = _worker_snapshot(celery_app)

    for entry in list_intakes(limit=300):
        scanned += 1
        job_id = entry.get("job_id")
        status = entry.get("status")
        if not job_id:
            continue

        # Tidy: a resumed/retried job that finished should not keep an old error.
        if status == "done" and entry.get("error"):
            update_intake(job_id, clear_error=True)
            cleaned += 1
            continue

        age = _age_seconds(entry.get("updated_at") or entry.get("received_at") or "")

        # Decide whether, and why, this job should be re-enqueued. Every path is
        # safe to replay: idempotent re-processing clears any prior rows for the
        # job_id and writes ONE clean set (see workers.processor.process_offer).
        reason: Optional[str] = None
        if status == "queued":
            # Orphan: the broker hand-off never landed. Only safe to replay when
            # it was never delivered (else it is in flight / will be redelivered).
            if was_delivered(job_id) or age < _ORPHAN_GRACE_SECONDS:
                continue
            reason = "orphaned-queued"
        elif status == "failed" and _is_enqueue_failure(entry):
            # Our own "could not reach the queue" failure — same as an orphan.
            if was_delivered(job_id) or age < _ORPHAN_GRACE_SECONDS:
                continue
            reason = "enqueue-failed"
        elif status in ("failed", "error"):
            # A genuine extraction failure (timeout, soft-limit, exhausted Celery
            # retries, or a crash). Never abandon it — auto-retry, bounded by the
            # attempt cap. Wait out Celery's own in-task retry first so we don't
            # double-run, and never replay a timeout past the cap (it would just
            # time out again and hog the single worker).
            if age < _FAILED_RETRY_GRACE_SECONDS:
                continue
            reason = "failed-retry"
        elif status == "processing":
            # Stuck and hard-killed ⇒ re-enqueue. Two safe cases, by worker state:
            #  • a worker fleet is alive and this job_id is NOT among its active
            #    tasks → orphaned (broker redelivery pending); recover once past
            #    the long stuck window.
            #  • NOBODY is alive while the broker is reachable (P1: the old
            #    active_ids=None blind spot — a dead single worker the UI still
            #    shows "processing"). Nothing can be running it, so recover after a
            #    short grace instead of waiting on a human recycle.
            # Stay hands-off only when we truly can't tell (broker unreachable) or a
            # live worker is/ might be on this job. The done-guard + same-job_id
            # idempotent write make any later redelivery a no-op, so recovery can
            # never double-extract or duplicate rows.
            if any_worker_alive is True:
                if active_ids is None or job_id in active_ids:
                    continue  # running, or fleet's tasks unreadable — leave it
                if age < _STUCK_PROCESSING_SECONDS:
                    continue
                reason = "stuck-processing"
            elif any_worker_alive is False:
                if age < _DEAD_WORKER_GRACE_SECONDS:
                    continue
                reason = "stuck-processing-no-worker"
            else:
                continue  # broker unreachable / undeterminable — don't touch
        else:
            continue

        if _attempts(job_id) >= _retry_cap(entry):
            # Tried hard and it still won't complete — stop replaying (don't hog
            # the worker / burn credits forever). A stuck "processing" row that
            # has exhausted its retries is parked as "failed" so it stops being
            # re-scanned and is visibly actionable, instead of looking live.
            if status == "processing":
                redis_manager.set_job_status(job_id, "failed")
                update_intake(job_id, status="failed",
                              error="stuck in processing; auto-recovery exhausted — needs manual review")
            continue

        payload = load_job_payload(job_id)
        if not payload:
            # Nothing to retry from (expired, or predates file storage).
            continue

        _bump_attempts(job_id)
        try:
            # Same job_id ⇒ the SAME intake row is updated (no clutter) and the
            # idempotent write path guarantees exactly one clean result set.
            process_document_task.delay(job_id, payload)
            mark_delivered(job_id)
            update_intake(job_id, status="queued", clear_error=True)
            requeued += 1
            logger.info(f"job sweep: recovered {reason} job {job_id} "
                        f"({entry.get('source_filename')}) attempt "
                        f"{_attempts(job_id)}/{_MAX_ATTEMPTS}")
        except Exception as e:
            logger.warning(f"job sweep: re-enqueue failed for {job_id}: {e}")

    if requeued or cleaned:
        logger.info(f"job sweep: scanned={scanned} requeued={requeued} cleaned={cleaned}")
    return {"scanned": scanned, "requeued": requeued, "cleaned": cleaned}


def recover_job(job_id: str) -> Dict[str, Any]:
    """Manually re-run ONE intake job by id — the dashboard "Re-run" button.

    Reuses the sweeper's safe re-enqueue path: the SAME job_id, so the idempotent
    write in process_document_task clears any prior rows for the job and writes
    exactly one clean set, and the done-guard makes a later broker redelivery a
    no-op — a re-run can never create duplicates however many times it happens.

    Unlike the automatic sweep it bypasses the age grace and the attempt cap (a
    human is explicitly asking), but it KEEPS the live-worker guard: it refuses
    when a worker is actually holding this job right now, so a click during real
    processing can never double-run it. It also refuses a job that is already
    done or whose saved payload has expired."""
    from core.celery_app import celery_app
    from core.job_store import load_job_payload

    r = _r()
    if not r:
        return {"ok": False, "error": "storage unavailable"}

    entry = None
    for e in list_intakes(limit=300):
        if e.get("job_id") == job_id:
            entry = e
            break
    if not entry:
        return {"ok": False, "error": "job not found in the intake feed"}

    status = entry.get("status")
    if status == "done":
        return {"ok": False, "error": "already completed — nothing to re-run"}

    # Live-worker guard. Refuse only when a worker is (or might be) running THIS
    # job: fleet up and the job is among its active tasks, or fleet up but its
    # task list is unreadable (can't rule it out). A dead worker (set(), False) or
    # an undeterminable broker (None) means nothing is running it → safe to replay.
    active_ids, any_worker_alive = _worker_snapshot(celery_app)
    if any_worker_alive is True and (active_ids is None or job_id in active_ids):
        return {"ok": False, "error": "this job is currently running — let it finish"}

    payload = load_job_payload(job_id)
    if not payload:
        return {"ok": False, "error": "the original file payload has expired — cannot re-run"}

    # A manual re-run clears the auto-sweep attempt counter so an explicit human
    # ask is never blocked by the cap. Duplicate-safety does not rely on the cap.
    try:
        r.delete(_SWEEP_ATTEMPTS_KEY + job_id)
    except Exception:
        pass

    try:
        from workers.celery_tasks import process_document_task
        process_document_task.delay(job_id, payload)
        mark_delivered(job_id)
        update_intake(job_id, status="queued", clear_error=True)
        logger.info(f"manual re-run: re-enqueued job {job_id} ({entry.get('source_filename')})")
        return {"ok": True, "job_id": job_id, "status": "queued"}
    except Exception as e:
        logger.warning(f"manual re-run: re-enqueue failed for {job_id}: {e}")
        return {"ok": False, "error": f"could not re-enqueue: {e}"}
