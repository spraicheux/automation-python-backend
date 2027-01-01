"""recon151 — Phase 2 workstream B (OCR / PDF-text parsing) + F (cost guardrail).

Samuel acceptance review RC-2: three image/OCR-route PDFs lost their offers.
Diagnosis showed two were actually TEXT-layer offers in multi-line blocks that the
single-line text parser could not read:

  * WHISKY SPECIALS — "name / 12/70/40 REF T1 / Exworks / Leadtime / qty / €bottle
    / €case" blocks (0 saved on the baseline).
  * Offers Hibiki — "name / Packing: 12 x 70 cl / Price: $675/case / Quantity: …
    / Terms: EXW …" blocks; the line parser read these as rows named "Price".

Deterministic ($0): a pack/size/abv-anchored block parser and a labelled-field
block parser, plus a guard so a bare "Price:" label is never a product name.
"""
import pytest

from core.local_ocr import (extract_priced_text_offers, extract_priced_text_blocks,
                             extract_labeled_offer_blocks)


def _one(offers, name_contains):
    for o in offers:
        if name_contains.lower() in (o.get("product_name") or "").lower():
            return o
    raise AssertionError(f"{name_contains!r} not in {[o.get('product_name') for o in offers]}")


WHISKY = """\
€/BTL €/CASE
Bowmore 10yo dark and
intense Single Malt
12/70/40  REF T1
Exworks Loendersloot
Leadtime: On Stock
85
€ 20,15
€ 241,80
Chivas Regal 18yo
6/70/40  NRF T1
DAP Loendersloot
Leadtime: On Stock
100
€ 29,95
€ 179,70
"""


def test_whisky_multiline_blocks():
    offs = extract_priced_text_offers(WHISKY)
    bow = _one(offs, "Bowmore")
    assert bow["product_name"].startswith("Bowmore")      # header "€/BTL €/CASE" not absorbed
    assert "€/BTL" not in bow["product_name"]
    assert bow["price_per_unit"] == 20.15
    assert bow["price_per_case"] == 241.80                 # 12 x 20.15
    assert bow["units_per_case"] == 12.0
    assert bow["unit_volume_ml"] == 700.0
    assert bow["alcohol_percent"] == 40.0
    assert bow["custom_status"] == "T1"
    assert bow["quantity_bottles"] == 85
    assert bow.get("needs_manual_review") is True
    chivas = _one(offs, "Chivas")
    assert chivas["price_per_unit"] == 29.95 and chivas["units_per_case"] == 6.0


HIBIKI = """\
Dear Partner,
We are pleased to offer the following products:
Hibiki Harmony Master's Select GB
Packing: 12 x 70 cl
Price: $675/case
Quantity: 300 cases
Lead Time: 7 weeks
Terms: EXW Loendersloot
Martell VSOP
Packing: 6 x 50cl
Price: €13.75/bottle
Quantity: 5,000 cases
Terms: EXW Loendersloot
Regards,
Bluebird Enterprises
"""


def test_hibiki_labelled_blocks_not_named_price():
    offs = extract_priced_text_offers(HIBIKI)
    # the RC-2 bug: NO row is named "Price"
    assert not any((o.get("product_name") or "").strip().lower() == "price" for o in offs)
    hib = _one(offs, "Hibiki Harmony")
    assert hib["price_per_case"] == 675.0
    assert hib["currency"] == "USD"
    assert hib["units_per_case"] == 12.0
    assert hib["unit_volume_ml"] == 700.0
    assert hib.get("quantity_case") == 300
    assert hib["incoterm"] == "EXW"
    mar = _one(offs, "Martell")
    assert mar["price_per_unit"] == 13.75 and mar["currency"] == "EUR"


def test_bare_price_label_is_not_an_offer():
    # A stray "Price: €10.00" with no product name above must not become a row.
    offs = extract_priced_text_offers("Totals\nPrice: €10.00\n")
    assert not any((o.get("product_name") or "").strip().lower() == "price" for o in offs)


def test_no_blocks_when_absent():
    assert extract_priced_text_blocks("just some prose with no offers") == []
    assert extract_labeled_offer_blocks("just some prose with no offers") == []


# ───────────────────────── workstream F: cost guardrail ──────────────────────
def test_cost_guard_estimate_and_preflight(monkeypatch):
    from core import cost_guard
    monkeypatch.delenv("AI_SPEND_CAP_USD", raising=False)
    ok, est10, cap, why = cost_guard.preflight(10)
    assert ok is True and est10 > 0 and cap == 0.0          # no cap → allowed, est surfaced
    ok2, est20, _, _ = cost_guard.preflight(20)
    assert est20 > est10                                     # more batches → higher estimate
    # A low per-document cap refuses a large document before any AI runs.
    monkeypatch.setenv("AI_SPEND_CAP_USD", "0.01")
    allowed, est, cap, why = cost_guard.preflight(50)
    assert allowed is False and cap == 0.01 and "exceeds" in why


def test_in_flight_cap_refuses_further_calls(monkeypatch):
    import asyncio
    from core import openai_client as oc
    from core.cost_guard import AICostCapExceeded
    # Authorise the fallback so we exercise the in-flight CAP, not the safe-default
    # authorisation gate the choke point now applies first (Samuel review-3 §4).
    monkeypatch.setenv("AI_FALLBACK_AUTHORISED", "1")
    monkeypatch.setenv("AI_SPEND_CAP_USD", "0.50")
    oc.usage_begin("capjob")
    try:
        # Seed this document's accumulated AI cost above the cap:
        # 100k completion tokens x $10/M (gpt-4o) = $1.00 ≥ $0.50.
        oc._USAGE_ACC["capjob"]["by_model"]["gpt-4o"] = {
            "calls": 1, "prompt_tokens": 0, "completion_tokens": 100_000}
        with pytest.raises(AICostCapExceeded):
            asyncio.run(oc._metered_chat_create(model="gpt-4o", messages=[]))
    finally:
        oc.usage_finish("capjob")
