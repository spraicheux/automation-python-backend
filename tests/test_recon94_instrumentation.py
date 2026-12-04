"""recon94 — P2 diagnosis instrumentation: phase + peak-RSS breadcrumbs.

A worker OOM-killed mid-stage dies by SIGKILL with no traceback, so nothing is
logged at the moment of death. The fix stamps the current phase and peak RSS onto
the intake row at each heavy trailing stage, so the LAST breadcrumb a vanished job
wrote localises where the memory blew (duplicate-heavy text path, Samuel 2026-12).

Pure unit tests — no Celery, no real Redis, no network.
"""
import json

import core.intake_log as il
import workers.processor as proc


class _FakeRedis:
    def __init__(self):
        self.store = {}
        self.zset = {}

    def get(self, k):
        return self.store.get(k)

    def set(self, k, v, ex=None):
        self.store[k] = v

    def zadd(self, k, mapping):
        self.zset.setdefault(k, {}).update(mapping)

    def zcard(self, k):
        return len(self.zset.get(k, {}))

    def zrange(self, k, a, b):
        return []


def test_peak_rss_mb_is_nonnegative_float():
    v = proc._peak_rss_mb()
    assert isinstance(v, float)
    assert v >= 0.0


def test_update_intake_stores_note(monkeypatch):
    fake = _FakeRedis()
    monkeypatch.setattr(il, "_r", lambda: fake)
    # seed an entry
    il.record_intake("job-1", channel="whatsapp", source_filename="x.txt")
    il.update_intake("job-1", status="processing", note="reconcile·peakRSS=512.0MB")
    entry = json.loads(fake.get("intake:entry:job-1"))
    assert entry["status"] == "processing"
    assert entry["note"] == "reconcile·peakRSS=512.0MB"


def test_update_intake_note_truncated(monkeypatch):
    fake = _FakeRedis()
    monkeypatch.setattr(il, "_r", lambda: fake)
    il.record_intake("job-2", channel="whatsapp", source_filename="x.txt")
    il.update_intake("job-2", note="z" * 500)
    entry = json.loads(fake.get("intake:entry:job-2"))
    assert len(entry["note"]) == 200


def test_update_intake_without_note_leaves_it_absent(monkeypatch):
    fake = _FakeRedis()
    monkeypatch.setattr(il, "_r", lambda: fake)
    il.record_intake("job-3", channel="whatsapp", source_filename="x.txt")
    il.update_intake("job-3", status="done")
    entry = json.loads(fake.get("intake:entry:job-3"))
    assert "note" not in entry or entry.get("note") is None


def test_heartbeat_with_phase_writes_breadcrumb(monkeypatch):
    calls = []
    # _heartbeat does a local `from core.intake_log import update_intake`, so patch
    # the attribute on the source module.
    monkeypatch.setattr(il, "update_intake",
                        lambda job_id, **kw: calls.append((job_id, kw)))
    proc._heartbeat("job-x", "reconcile")
    assert calls, "heartbeat should call update_intake"
    job_id, kw = calls[0]
    assert job_id == "job-x"
    assert kw.get("status") == "processing"
    assert "reconcile" in (kw.get("note") or "")
    assert "peakRSS=" in (kw.get("note") or "")


def test_heartbeat_without_phase_sends_no_note(monkeypatch):
    calls = []
    monkeypatch.setattr(il, "update_intake",
                        lambda job_id, **kw: calls.append((job_id, kw)))
    proc._heartbeat("job-y")
    assert calls and calls[0][1].get("note") is None
    assert calls[0][1].get("status") == "processing"


def test_heartbeat_never_raises(monkeypatch):
    # Even if update_intake blows up, the pipeline must not see it.
    def _boom(*a, **k):
        raise RuntimeError("redis down")
    monkeypatch.setattr(il, "update_intake", _boom)
    proc._heartbeat("job-z", "finalize")  # must not raise
