"""recon93 — P1 fix: the stuck-processing sweeper recovers a job off a
confirmed-DEAD single worker instead of waiting on a manual flush + recycle.

Background (Samuel 2026-12): on the B1 tier the one Celery worker can be
hard-killed (OOM / container recycle), leaving a job stuck "processing" with a
stale UI. The old sweeper only re-enqueued a stuck job when it could PROVE no
worker held it via Celery `inspect`; when the worker was entirely dead, inspect
returned nothing (active_ids=None) and the sweeper did nothing — so the job sat
forever until a human recycled the worker.

The fix gives the sweeper a tri-state view of the fleet (_worker_snapshot):
  • a worker answered ping                      → any_worker_alive=True
  • nobody answered AND the broker is reachable → any_worker_alive=False  (RECOVER)
  • nobody answered AND the broker is down      → any_worker_alive=None   (hands-off)

These tests use fakes only — no Celery, no Redis, no network.
"""
import sys
import time
import types

import core.job_recovery as jr


# --------------------------------------------------------------------------
# Fakes for the Celery control/broker surface _worker_snapshot probes.
# --------------------------------------------------------------------------
class _FakeInspect:
    def __init__(self, ping, active):
        self._ping, self._active = ping, active

    def ping(self):
        return self._ping

    def active(self):
        return self._active


class _FakeControl:
    def __init__(self, insp):
        self._insp = insp

    def inspect(self, timeout=3):
        return self._insp


class _FakeChannel:
    class client:
        @staticmethod
        def llen(_q):
            return 0


class _FakeConnCtx:
    def __init__(self, ok):
        self.ok = ok

    def __enter__(self):
        if not self.ok:
            raise RuntimeError("broker unreachable")
        return types.SimpleNamespace(default_channel=_FakeChannel())

    def __exit__(self, *a):
        return False


class FakeCelery:
    def __init__(self, ping=None, active=None, broker_ok=True):
        self.control = _FakeControl(_FakeInspect(ping, active))
        self._broker_ok = broker_ok

    def connection_for_read(self):
        return _FakeConnCtx(self._broker_ok)


# --------------------------------------------------------------------------
# _worker_snapshot tri-state
# --------------------------------------------------------------------------
def test_snapshot_worker_alive_with_active_task():
    app = FakeCelery(ping={"w1": {"ok": "pong"}},
                     active={"w1": [{"args": ["job-123", {"p": 1}]}]})
    ids, alive = jr._worker_snapshot(app)
    assert alive is True
    assert ids == {"job-123"}


def test_snapshot_worker_alive_args_as_string_uuid():
    jid = "0c118d6f-a2c5-4fae-994f-3a4e9ce69cc6"
    app = FakeCelery(ping={"w1": {"ok": "pong"}},
                     active={"w1": [{"args": f"('{jid}', {{}})"}]})
    ids, alive = jr._worker_snapshot(app)
    assert alive is True and ids == {jid}


def test_snapshot_worker_alive_but_active_unreadable():
    # ping answered, but active() came back None → cautious (ids=None, alive=True)
    app = FakeCelery(ping={"w1": {"ok": "pong"}}, active=None)
    ids, alive = jr._worker_snapshot(app)
    assert alive is True and ids is None


def test_snapshot_no_worker_but_broker_up():
    # THE P1 CASE: nobody answers ping, broker reachable → confirmed no worker.
    app = FakeCelery(ping=None, broker_ok=True)
    ids, alive = jr._worker_snapshot(app)
    assert alive is False and ids == set()


def test_snapshot_empty_ping_dict_is_no_worker():
    app = FakeCelery(ping={}, broker_ok=True)
    ids, alive = jr._worker_snapshot(app)
    assert alive is False and ids == set()


def test_snapshot_broker_down_is_unknown():
    app = FakeCelery(ping=None, broker_ok=False)
    ids, alive = jr._worker_snapshot(app)
    assert alive is None and ids is None


# --------------------------------------------------------------------------
# sweep_stuck_jobs decision, with every collaborator faked.
# --------------------------------------------------------------------------
def _iso_ago(secs):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - secs))


def _install_sweep_fakes(monkeypatch, *, snapshot, entries, attempts=0):
    """Wire sweep_stuck_jobs to fakes and return the list of delay() calls."""
    delays = []

    fake_tasks = types.ModuleType("workers.celery_tasks")
    fake_tasks.process_document_task = types.SimpleNamespace(
        delay=lambda job_id, payload: delays.append(job_id))
    fake_celery_mod = types.ModuleType("core.celery_app")
    fake_celery_mod.celery_app = object()
    monkeypatch.setitem(sys.modules, "workers.celery_tasks", fake_tasks)
    monkeypatch.setitem(sys.modules, "core.celery_app", fake_celery_mod)

    # load_job_payload is imported INSIDE sweep_stuck_jobs from core.job_store,
    # so patch it at its source module (not on jr).
    import core.job_store as js
    monkeypatch.setattr(js, "load_job_payload", lambda jid: {"job_id": jid})

    monkeypatch.setattr(jr, "_worker_snapshot", lambda _app: snapshot)
    monkeypatch.setattr(jr, "list_intakes", lambda limit=300: list(entries))
    monkeypatch.setattr(jr, "was_delivered", lambda jid: False)
    monkeypatch.setattr(jr, "mark_delivered", lambda jid: None)
    monkeypatch.setattr(jr, "update_intake", lambda *a, **k: None)
    monkeypatch.setattr(jr, "_attempts", lambda jid: attempts)
    monkeypatch.setattr(jr, "_bump_attempts", lambda jid: None)
    return delays


def _processing_entry(job_id="job-stuck", age=3600):
    return {"job_id": job_id, "status": "processing",
            "updated_at": _iso_ago(age), "received_at": _iso_ago(age + 60),
            "source_filename": "Valehaven_VH1201.xlsx", "error": None}


def test_sweeper_recovers_job_on_dead_worker(monkeypatch):
    # No worker alive, broker up, stuck well past the dead-worker grace → RECOVER.
    delays = _install_sweep_fakes(
        monkeypatch, snapshot=(set(), False), entries=[_processing_entry(age=3600)])
    out = jr.sweep_stuck_jobs()
    assert delays == ["job-stuck"], delays
    assert out["requeued"] == 1


def test_sweeper_waits_out_dead_worker_grace(monkeypatch):
    # Confirmed no worker, but only 60s stale — under the 180s grace → leave it
    # (guards against treating a momentary respawn gap as a death).
    delays = _install_sweep_fakes(
        monkeypatch, snapshot=(set(), False), entries=[_processing_entry(age=60)])
    out = jr.sweep_stuck_jobs()
    assert delays == [] and out["requeued"] == 0


def test_sweeper_hands_off_when_broker_unreachable(monkeypatch):
    # Unknown fleet state (broker down) → never touch a processing job.
    delays = _install_sweep_fakes(
        monkeypatch, snapshot=(None, None), entries=[_processing_entry(age=3600)])
    out = jr.sweep_stuck_jobs()
    assert delays == [] and out["requeued"] == 0


def test_sweeper_leaves_job_a_live_worker_holds(monkeypatch):
    # A live worker is running this very job → must not double-run it.
    delays = _install_sweep_fakes(
        monkeypatch, snapshot=({"job-stuck"}, True),
        entries=[_processing_entry(job_id="job-stuck", age=3600)])
    out = jr.sweep_stuck_jobs()
    assert delays == [] and out["requeued"] == 0


def test_sweeper_recovers_orphan_on_live_fleet_past_long_window(monkeypatch):
    # Fleet alive but NOT running this job, stale past the 20-min stuck window →
    # orphaned off the broker; still recovered by the pre-existing path.
    delays = _install_sweep_fakes(
        monkeypatch, snapshot=(set(), True),
        entries=[_processing_entry(job_id="orphan", age=25 * 60)])
    out = jr.sweep_stuck_jobs()
    assert delays == ["orphan"] and out["requeued"] == 1


def test_sweeper_live_fleet_respects_long_window(monkeypatch):
    # Fleet alive, job not running, but only 5 min stale — under the 20-min window
    # (a live worker may yet pick it up via broker redelivery) → leave it.
    delays = _install_sweep_fakes(
        monkeypatch, snapshot=(set(), True),
        entries=[_processing_entry(job_id="orphan", age=5 * 60)])
    out = jr.sweep_stuck_jobs()
    assert delays == [] and out["requeued"] == 0
