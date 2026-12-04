"""recon95 — P2 lightening: de-duplicate the text-path self-check.

The duplicate-heavy TEXT trailing stage ran the full self-check (missed/phantom +
field-accuracy + source-fidelity + review-gate enforcement) up to 3×, which
OOM-killed the B1 worker. The fix keeps ONE authoritative self-check for pure
text — the end-of-pipeline refresh inside _reconcile_text_offer — and skips the
redundant inline pre-reconcile pass (now extracted to _inline_tier2_selfcheck,
still run for every OTHER path).

Flag-identity is preserved because: (a) when reconcile changes rows it does a
delete-and-reinsert that WIPES the inline pass's flags and the final refresh
re-derives them; (b) _enforce_review_gate recomputes from source+rows each call
(additive, dedup-guarded), so running it once at the end flags everything it would
have; (c) _reconcile_text_offer now ALWAYS refreshes — even on no change — so the
single self-check is guaranteed. These tests lock invariant (c) and the skip
plumbing. The byte-identical-flags check on real NQ1201 is a separate prod
reprocess (needs OpenAI credits).
"""
import types

import core.offer_reconcile as orc
import core.database as db
import workers.processor as proc


_SET_RETURNING = {
    "drop_buy_inquiry_rows", "drop_nonproduct_header_rows",
    "merge_same_stock_restatement", "merge_alt_delivery_lots",
    "collapse_identical_commercial_lines", "drop_summary_rows",
}


def _neutralise_reconcile_passes(monkeypatch):
    """Make every offer_reconcile pass a no-op so _reconcile_text_offer sees
    changed==0 and no drops — exercising the no-change branch."""
    for name in dir(orc):
        if name.startswith("_"):
            continue
        fn = getattr(orc, name)
        if not callable(fn):
            continue
        if name in _SET_RETURNING:
            monkeypatch.setattr(orc, name, lambda *a, **k: set())
        else:
            monkeypatch.setattr(orc, name, lambda *a, **k: 0)


def test_reconcile_no_change_still_refreshes_selfcheck(monkeypatch):
    _neutralise_reconcile_passes(monkeypatch)
    calls = []
    monkeypatch.setattr(proc, "_refresh_selfcheck",
                        lambda job_id, src: calls.append((job_id, src)))
    # also neutralise the EUR backfill (no DB)
    monkeypatch.setattr(proc, "_backfill_eur_prices", lambda offers: None)

    proc._reconcile_text_offer([{"product_name": "X", "product_reference": "W01"}],
                               "W01 Widget 1.00 EUR", "job-nochg")

    assert calls == [("job-nochg", "W01 Widget 1.00 EUR")], calls


def test_reconcile_empty_offers_is_noop(monkeypatch):
    calls = []
    monkeypatch.setattr(proc, "_refresh_selfcheck",
                        lambda job_id, src: calls.append((job_id, src)))
    proc._reconcile_text_offer([], "src", "job-empty")
    assert calls == []  # nothing to reconcile → no self-check, no DB touch


def test_inline_tier2_selfcheck_is_best_effort(monkeypatch):
    # The extracted helper must swallow a DB failure (it is wrapped in try/except)
    # so a self-check hiccup never fails the ingest.
    class _BoomSession:
        def query(self, *a, **k):
            raise RuntimeError("db down")

        def close(self):
            pass

    monkeypatch.setattr(db, "get_session_factory", lambda: (lambda: _BoomSession()))
    payload = types.SimpleNamespace(text_body="x", attachments=None)
    # must not raise
    proc._inline_tier2_selfcheck(payload, "x", "job-boom", False)


def test_peak_rss_helper_still_present():
    # recon94 instrumentation must survive the refactor.
    assert callable(proc._peak_rss_mb)
    assert callable(proc._inline_tier2_selfcheck)
