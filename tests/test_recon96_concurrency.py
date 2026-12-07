"""recon96 — P3: pin worker concurrency serial by default on the B1 box.

Two heavy jobs resident at once on the single B1 worker (a duplicate-rich
self-check + reconcile pass is memory-hungry) hard-killed the process and left a
job frozen on "processing" for ~1h46m (Samuel Valehaven stall, 2026-12-04). The
Celery worker now defaults to concurrency=1 instead of 2, so only one job is in
memory at a time. It stays env-tunable (CELERY_WORKER_CONCURRENCY) so a bigger
tier can parallelise again, and worker_code_probe now reports the LIVE effective
pool size so the deploy can be verified without a re-ingest.

Pure unit tests — no Celery worker, no real Redis, no network.
"""
import importlib
import os

import pytest


def _reload_celery_app(monkeypatch, env_value):
    """Reload core.celery_app with CELERY_WORKER_CONCURRENCY set/unset and return
    the resolved worker_concurrency. Reloads afterwards are harmless (config is
    recomputed each import)."""
    import core.celery_app as ca
    if env_value is None:
        monkeypatch.delenv("CELERY_WORKER_CONCURRENCY", raising=False)
    else:
        monkeypatch.setenv("CELERY_WORKER_CONCURRENCY", env_value)
    importlib.reload(ca)
    return ca.celery_app.conf.worker_concurrency


def test_default_concurrency_is_serial(monkeypatch):
    # No env var -> serial (1), the B1-safe default.
    assert _reload_celery_app(monkeypatch, None) == 1


def test_env_var_overrides_default(monkeypatch):
    # A bigger tier can still opt back into parallel processing.
    assert _reload_celery_app(monkeypatch, "2") == 2
    assert _reload_celery_app(monkeypatch, "4") == 4


def test_probe_reports_effective_concurrency(monkeypatch):
    # worker_code_probe must surface the live pool size so a serial-pin deploy is
    # verifiable, and must carry the recon96 build marker.
    monkeypatch.delenv("CELERY_WORKER_CONCURRENCY", raising=False)
    import core.celery_app as ca
    importlib.reload(ca)
    import workers.celery_tasks as ct
    importlib.reload(ct)
    out = ct.worker_code_probe()
    # The probe must carry a build marker and surface the live pool size. Assert
    # the marker shape, not a frozen literal, so the test doesn't go stale every
    # deploy (it previously pinned "recon96" and broke at recon98/recon99).
    assert isinstance(out["build"], str) and out["build"].startswith("recon")
    assert "worker_concurrency" in out
    assert out["worker_concurrency"] == 1


def _restore(monkeypatch):
    # Leave the module tree on the real (env-unset) config for later tests.
    monkeypatch.delenv("CELERY_WORKER_CONCURRENCY", raising=False)
    import core.celery_app as ca
    importlib.reload(ca)
    import workers.celery_tasks as ct
    importlib.reload(ct)


@pytest.fixture(autouse=True)
def _cleanup(monkeypatch):
    yield
    _restore(monkeypatch)
