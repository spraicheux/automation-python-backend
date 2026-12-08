"""recon99 — broad availability detection + 3-state model (Samuel 2026-12-07).

Covers: the expanded UNAVAILABLE vocabulary ("fully allocated", "already
committed", "on hold", "no free stock", …); the PARTIAL and
SUBJECT-TO-CONFIRMATION states; the deliberate exclusion of "subject to unsold /
prior sale" boilerplate; and a regression guard that the two NEW passes flag
NOTHING extra on the real NQ1201 circular (so no good offers are hidden)."""
import pytest

from core.availability import (
    classify_availability,
    available_quantity_from_text,
    UNAVAILABLE,
    PARTIAL,
    SUBJECT_TO_CONFIRMATION,
)
from core import offer_reconcile as rec


# ── classify_availability: synonyms + 3-state + precedence + boilerplate ──────
@pytest.mark.parametrize("text,expected", [
    # UNAVAILABLE — historical wording (must not regress)
    ("All 9 cases reserved in full for another buyer. No stock available for new orders.", UNAVAILABLE),
    ("all 95 cases sold yesterday. Nothing left to offer.", UNAVAILABLE),
    ("Sold out.", UNAVAILABLE),
    ("0 available.", UNAVAILABLE),
    ("Prior parcel closed, no balance; retained for accounts.", UNAVAILABLE),
    # UNAVAILABLE — new synonyms Samuel asked for
    ("Parcel fully allocated to another customer.", UNAVAILABLE),
    ("Stock already committed.", UNAVAILABLE),
    ("Committed to another buyer.", UNAVAILABLE),
    ("Stock on hold for another buyer.", UNAVAILABLE),
    ("No free stock remaining.", UNAVAILABLE),
    ("Entire parcel spoken for.", UNAVAILABLE),
    ("These are pre-sold.", UNAVAILABLE),
    ("Not for sale.", UNAVAILABLE),
    # PARTIAL
    ("Partially reserved; 4 cases available.", PARTIAL),
    ("40 of 95 cases sold, balance offered.", PARTIAL),
    ("Balance of 12 cases available.", PARTIAL),
    ("Limited availability this week.", PARTIAL),
    # SUBJECT TO CONFIRMATION
    ("Availability subject to confirmation.", SUBJECT_TO_CONFIRMATION),
    ("Stock TBC — please confirm availability.", SUBJECT_TO_CONFIRMATION),
    ("Availability to be confirmed.", SUBJECT_TO_CONFIRMATION),
    # Boilerplate / normal → None (MUST NOT flag)
    ("Subject to unsold.", None),
    ("Valid through 15 December 2026 unless a ticket gives a different date. Subject to unsold.", None),
    ("Subject to prior sale.", None),
    ("71 cases, EUR 11.04/case, EXW Breda, T2.", None),
])
def test_classify(text, expected):
    assert classify_availability(text) == expected


def test_precedence_unavailable_beats_confirm():
    # A sold-out line that also says "confirm availability" is simply unavailable.
    assert classify_availability("Sold out — please confirm availability.") == UNAVAILABLE


def test_available_quantity_extraction():
    assert available_quantity_from_text("Balance of 12 cases available.") == 12
    assert available_quantity_from_text("only 7 bottles free") == 7
    assert available_quantity_from_text("71 cases, EUR 11.04/case") is None


# ── flag functions on synthetic offers ───────────────────────────────────────
def _line_offer(name, price, qty):
    return {"product_name": name, "price_per_case": float(price), "quantity_case": qty}


def test_flag_unavailable_new_synonym():
    src = "W30 — Foobar Gin 700ml, 10 cases, EUR 20/case. Parcel fully allocated to another customer."
    offers = [_line_offer("Foobar Gin", 20, 10)]
    n = rec.flag_no_available_stock(offers, src)
    assert n == 1
    o = offers[0]
    assert o["needs_manual_review"] is True
    assert o.get("quantity_case") is None            # unavailable → qty cleared
    assert any("reserved" in f.lower() or "sold out" in f.lower() for f in o["error_flags"])


def test_flag_partial_with_explicit_figure_retains_qty_in_comparison():
    # Samuel 2026-12-08 (point 3) — an explicit, unit-bearing free quantity is
    # RETAINED as the available quantity and kept in active comparison; no review
    # gate for partiality alone (an unreliable line is still excluded by its own
    # price/currency/basis check). Supersedes the recon99 behaviour, which flagged
    # every partial line for review even when the free figure was explicit.
    src = "W31 — Baz Vodka 1L, 12 cases, EUR 30/case. Partially reserved; 4 cases available."
    offers = [_line_offer("Baz Vodka", 30, 12)]
    assert rec.flag_no_available_stock(offers, src) == 0     # not unavailable
    assert rec.flag_partial_availability(offers, src) == 1
    o = offers[0]
    assert o.get("needs_manual_review") is not True          # kept in comparison
    assert o.get("quantity_case") == 4.0                     # retained free figure
    assert o.get("quantity_unit") == "cases"
    assert "retained as the available quantity" in (o.get("commercial_conditions") or "")


def test_flag_subject_to_confirmation_keeps_price():
    src = "W32 — Qux Rum 700ml, 8 cases, EUR 40/case. Availability subject to confirmation."
    offers = [_line_offer("Qux Rum", 40, 8)]
    assert rec.flag_no_available_stock(offers, src) == 0
    assert rec.flag_partial_availability(offers, src) == 0
    assert rec.flag_availability_subject_to_confirmation(offers, src) == 1
    o = offers[0]
    assert o["needs_manual_review"] is True
    assert o.get("price_per_case") == 40.0                   # price kept
    assert any("subject to confirmation" in f for f in o["error_flags"])


def test_boilerplate_does_not_flag_subject():
    # The circular's blanket "Subject to unsold" must not flag the row.
    src = "W33 — Zap Ale 330ml, 20 cases, EUR 12/case, EXW Breda. Subject to unsold."
    offers = [_line_offer("Zap Ale", 12, 20)]
    assert rec.flag_availability_subject_to_confirmation(offers, src) == 0
    assert offers[0].get("needs_manual_review") in (None, False)


# ── Regression: the two NEW passes flag NOTHING extra on the real NQ1201 ──────
_NQ1201 = """
W01 — Alderwick Estuary Pils 330ml 5.0%, 24 loose cans/case. 71 cases, EUR 11.04/case, EXW Breda, T2.
W13 — BUY REQUEST: Ironmere Cognac VS 700ml 40%. Looking for 100 cases, target EUR 15/bottle delivered Lyon. We have none for sale.
W14 — Brindlewater Vodka 1L 40%, 12/case. Previous EUR 34.80/case EXW Breda T2, all 95 cases sold yesterday. Nothing left to offer.
W16 — Marshline Pale Ale 330ml 4.8%,24/case,31 cases, EUR 11.52/case EXW Breda. Customs paperwork pending; do not assume T2 from nearby offers.
W18 — Rivermark Amber Ale 330ml 5.1%,24/case. 44 cases at EUR 12 per case EXW Breda T2, new quote 1 December 2026.
"""


def test_nq1201_new_passes_flag_nothing_extra():
    # The header carries "Subject to unsold" boilerplate; none of these live rows
    # should be flagged by the PARTIAL or SUBJECT passes. (W14 is handled by the
    # UNAVAILABLE pass, not these two; W13 is a buy request handled elsewhere.)
    rows = [
        _line_offer("Alderwick Estuary Pils", 11.04, 71),
        _line_offer("Rivermark Amber Ale", 12, 44),
        _line_offer("Marshline Pale Ale", 11.52, 31),
    ]
    assert rec.flag_partial_availability(rows, _NQ1201) == 0
    assert rec.flag_availability_subject_to_confirmation(rows, _NQ1201) == 0
    for r in rows:
        assert r.get("needs_manual_review") in (None, False)
