"""recon160 — offer classification for the full-workflow acceptance run
(Samuel review-3 §5 & §6): every extracted row is labelled usable / needs_review
/ incomplete / rejected, so "extracted" is never conflated with "commercially
usable without manual intervention"."""
from datetime import datetime

from scripts.acceptance_workflow_19 import _classify, _coerce_dates, _content_type


def test_usable_needs_price_supplier_and_no_review():
    assert _classify({"product_name": "Aberfeldy 12yo", "price_per_case": 113.4,
                      "supplier_name": "JVH Global", "needs_manual_review": False}) == "usable"


def test_needs_review_when_flagged():
    assert _classify({"product_name": "Aberfeldy 12yo", "price_per_case": 113.4,
                      "supplier_name": "JVH Global", "needs_manual_review": True}) == "needs_review"


def test_incomplete_without_supplier_or_price():
    assert _classify({"product_name": "X", "price_per_case": 10.0,
                      "supplier_name": "Not Found"}) == "incomplete"
    assert _classify({"product_name": "X", "supplier_name": "ACME"}) == "incomplete"


def test_rejected_placeholder_and_completeness_rows():
    assert _classify({"product_name": "⚠ AI fallback not run", "source_type": "cost_cap"}) == "rejected"
    assert _classify({"product_name": "⚠ Completeness check", "source_type": "completeness_warning"}) == "rejected"


def test_coerce_dates_parses_iso_and_nulls_garbage():
    o = {"offer_date": "2026-12-17", "date_received": "Not Found", "document_date": None}
    _coerce_dates(o)
    assert o["offer_date"] == datetime(2026, 12, 17)
    assert o["date_received"] is None
    assert o["document_date"] is None


def test_content_type_by_extension():
    assert "spreadsheet" in _content_type("a.xlsx")
    assert _content_type("b.pdf") == "application/pdf"
