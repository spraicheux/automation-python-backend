"""recon155 — AI cost-cap hardening (Samuel 2026-12-25 review-2 §5).

The acceptance test found the cost cap "disabled by default". This locks in the
hardened guardrail, all without any real API call:
  * SAFE DEFAULT — the paid AI fallback is refused unless explicitly authorised;
  * PER-DOCUMENT cap — an oversized document is refused before any call;
  * SIMULTANEOUS PROCESSING — atomic admission control so N concurrent documents
    cannot collectively over-admit the process-wide budget;
  * the existing per-document in-flight cap still refuses further calls.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from core import cost_guard as cg


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ("AI_FALLBACK_AUTHORISED", "AI_SPEND_CAP_USD", "AI_SPEND_CAP_TOTAL_USD"):
        monkeypatch.delenv(k, raising=False)
    cg.reset_global_spend()
    yield
    cg.reset_global_spend()


# ── safe default ──────────────────────────────────────────────────────────────
def test_fallback_not_authorised_by_default():
    assert cg.fallback_authorised() is False
    ok, est, why = cg.authorise_fallback(20)
    assert ok is False and est > 0 and "not authorised" in why


def test_authorised_small_document_allowed(monkeypatch):
    monkeypatch.setenv("AI_FALLBACK_AUTHORISED", "1")
    ok, est, why = cg.authorise_fallback(10)
    assert ok is True and "authorised" in why


# ── per-document cap ────────────────────────────────────────────────────────
def test_per_document_cap_refuses_oversized(monkeypatch):
    monkeypatch.setenv("AI_FALLBACK_AUTHORISED", "1")
    monkeypatch.setenv("AI_SPEND_CAP_USD", "1.00")
    ok, est, why = cg.authorise_fallback(60)      # est ~$1.47 > $1.00
    assert ok is False and est > 1.00 and "per-document" in why


# ── process-wide admission control under concurrency ─────────────────────────
def test_simultaneous_processing_cannot_overspend(monkeypatch):
    monkeypatch.setenv("AI_FALLBACK_AUTHORISED", "1")
    monkeypatch.setenv("AI_SPEND_CAP_TOTAL_USD", "2.00")
    per_doc = cg.estimate_usd(20)                 # ~$0.49
    N = 12

    def admit(_):
        ok, _est, _why = cg.authorise_fallback(20)
        return ok

    with ThreadPoolExecutor(max_workers=N) as ex:
        results = list(ex.map(admit, range(N)))

    admitted = sum(1 for r in results if r)
    # exactly floor(2.00 / 0.49) = 4 fit; the rest are refused
    assert admitted == int(2.00 // per_doc)
    assert cg.global_reserved_usd() <= 2.00 + 1e-9
    assert admitted < N                            # some were refused


def test_try_reserve_rolls_back_when_over_budget(monkeypatch):
    monkeypatch.setenv("AI_SPEND_CAP_TOTAL_USD", "1.00")
    assert cg.try_reserve(0.60) is True
    assert cg.try_reserve(0.60) is False           # would exceed — refused
    # the refused reservation left the budget untouched
    assert abs(cg.global_reserved_usd() - 0.60) < 1e-9
    assert cg.try_reserve(0.40) is True            # the remaining 0.40 still fits
    assert abs(cg.global_reserved_usd() - 1.00) < 1e-9


def test_no_process_cap_admits_freely(monkeypatch):
    monkeypatch.setenv("AI_FALLBACK_AUTHORISED", "1")
    # no AI_SPEND_CAP_TOTAL_USD → try_reserve always True
    assert cg.try_reserve(999.0) is True
    ok, _est, _why = cg.authorise_fallback(20)
    assert ok is True


# ── telemetry accumulator ────────────────────────────────────────────────────
def test_note_spend_accumulates():
    cg.reset_global_spend()
    assert cg.global_spent_usd() == 0.0
    cg.note_spend(0.25)
    cg.note_spend(0.25)
    assert abs(cg.global_spent_usd() - 0.50) < 1e-9
