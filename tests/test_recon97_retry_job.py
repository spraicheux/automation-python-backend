"""recon97 — P5: the one-click "Re-run" button Samuel asked for.

core.job_recovery.recover_job manually re-enqueues ONE intake job by id, reusing
the self-healing sweeper's safe path: the SAME job_id (idempotent — the write in
process_document_task clears prior rows and writes one clean set, so a re-run can
never duplicate), while REFUSING a job a live worker is actively holding (no
double-run), one already done, or one whose payload has expired.

Pure unit tests — the Celery/worker/Redis/payload dependencies are stubbed.
"""
import core.job_recovery as jr


class _FakeRedis:
    def __init__(self):
        self.deleted = []
    def delete(self, k):
        self.deleted.append(k)


def _setup(monkeypatch, *, intakes, snapshot, payload):
    fake = _FakeRedis()
    calls = {"delay": [], "delivered": [], "intake": []}
    monkeypatch.setattr(jr, "_r", lambda: fake)
    monkeypatch.setattr(jr, "list_intakes", lambda limit=300: intakes)
    monkeypatch.setattr(jr, "_worker_snapshot", lambda app: snapshot)
    monkeypatch.setattr(jr, "mark_delivered", lambda jid: calls["delivered"].append(jid))
    monkeypatch.setattr(jr, "update_intake",
                        lambda jid, **kw: calls["intake"].append((jid, kw)))
    monkeypatch.setattr("core.job_store.load_job_payload", lambda jid: payload)

    class _Task:
        def delay(self, jid, pl):
            calls["delay"].append((jid, pl))
    monkeypatch.setattr("workers.celery_tasks.process_document_task", _Task())
    return fake, calls


def test_not_found(monkeypatch):
    _setup(monkeypatch, intakes=[], snapshot=(set(), False), payload={"x": 1})
    out = jr.recover_job("job-A")
    assert out["ok"] is False and "not found" in out["error"]


def test_already_done_refused(monkeypatch):
    _setup(monkeypatch, intakes=[{"job_id": "job-A", "status": "done"}],
           snapshot=(set(), False), payload={"x": 1})
    out = jr.recover_job("job-A")
    assert out["ok"] is False and "completed" in out["error"]


def test_currently_running_refused(monkeypatch):
    # Fleet up and THIS job is active → never double-run it.
    _, calls = _setup(monkeypatch, intakes=[{"job_id": "job-A", "status": "processing"}],
                      snapshot=({"job-A"}, True), payload={"x": 1})
    out = jr.recover_job("job-A")
    assert out["ok"] is False and "currently running" in out["error"]
    assert calls["delay"] == []  # not re-enqueued


def test_worker_up_tasks_unreadable_refused(monkeypatch):
    # Fleet up but active list unreadable (None) → can't rule it out → refuse.
    _, calls = _setup(monkeypatch, intakes=[{"job_id": "job-A", "status": "failed"}],
                      snapshot=(None, True), payload={"x": 1})
    out = jr.recover_job("job-A")
    assert out["ok"] is False and calls["delay"] == []


def test_payload_expired_refused(monkeypatch):
    _setup(monkeypatch, intakes=[{"job_id": "job-A", "status": "failed"}],
           snapshot=(set(), False), payload=None)
    out = jr.recover_job("job-A")
    assert out["ok"] is False and "expired" in out["error"]


def test_dead_worker_happy_path(monkeypatch):
    # No worker alive (set(), False) → nothing running it → safe to replay.
    fake, calls = _setup(monkeypatch,
                         intakes=[{"job_id": "job-A", "status": "processing",
                                   "source_filename": "f.txt"}],
                         snapshot=(set(), False), payload={"x": 1})
    out = jr.recover_job("job-A")
    assert out["ok"] is True and out["status"] == "queued"
    assert calls["delay"] == [("job-A", {"x": 1})]       # same job_id, same payload
    assert "job-A" in calls["delivered"]
    assert any(kw.get("status") == "queued" and kw.get("clear_error")
               for _, kw in calls["intake"])
    assert jr._SWEEP_ATTEMPTS_KEY + "job-A" in fake.deleted  # attempt cap reset


def test_worker_up_other_job_active_allowed(monkeypatch):
    # Fleet up but running a DIFFERENT job → this one is safe to re-run.
    _, calls = _setup(monkeypatch,
                      intakes=[{"job_id": "job-A", "status": "failed"}],
                      snapshot=({"job-OTHER"}, True), payload={"x": 1})
    out = jr.recover_job("job-A")
    assert out["ok"] is True and calls["delay"] == [("job-A", {"x": 1})]
