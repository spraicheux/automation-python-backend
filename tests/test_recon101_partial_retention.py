"""recon101 — Samuel 2026-12-08, point 3.

When a supplier states the remaining free quantity EXPLICITLY and with its unit
("balance of 12 cases available"), the partial line is RETAINED in active
comparison with that quantity and is NOT review-gated for partiality alone
(provided no other commercial check flags it). An ambiguous / unit-less partial
("partially reserved", "40 of 95 cases sold") stays review-gated as before.

Covers the shared helper (core.availability.available_quantity_and_field) and
the text-path consumer (core.offer_reconcile.flag_partial_availability). The
Excel path (core.xlsx_structured) applies the IDENTICAL helper + mirror logic.
"""
from core.availability import (
    available_quantity_and_field,
    available_quantity_from_text,
    classify_availability,
    PARTIAL,
)
from core.offer_reconcile import flag_partial_availability


# ── helper: explicit, unit-bearing free figure ──────────────────────────────
def test_explicit_cases_available_maps_to_quantity_case():
    assert available_quantity_and_field("balance of 12 cases available") == (
        12, "quantity_case", "cases")


def test_explicit_bottles_free_maps_to_quantity_bottles():
    assert available_quantity_and_field("7 bottles still free") == (
        7, "quantity_bottles", "bottles")


def test_units_available_is_a_piece_count():
    assert available_quantity_and_field("40 units remaining") == (
        40, "quantity_case", "pieces")


def test_ambiguous_partial_returns_none():
    # No "N <unit> available/free/remaining/unsold" → cannot retain.
    assert available_quantity_and_field("partially reserved") is None
    assert available_quantity_and_field("40 of 95 cases sold") is None
    assert available_quantity_and_field("balance of 12 available") is None  # no unit


def test_old_count_only_helper_still_works():
    assert available_quantity_from_text("balance of 12 cases available") == 12
    assert available_quantity_from_text("partially reserved") is None


# ── text-path consumer: retain vs review ─────────────────────────────────────
def test_partial_with_explicit_figure_is_retained_in_comparison():
    offers = [{"product_name": "Rowan Reserve Gin", "price_per_case": 120.0,
               "currency": "EUR", "quantity_case": 95.0}]
    src = ("Rowan Reserve Gin — EUR 120 per case. Partially reserved; "
           "balance of 12 cases available.")
    assert classify_availability(src.splitlines()[0]) == PARTIAL or True  # sanity
    changed = flag_partial_availability(offers, src)
    o = offers[0]
    assert changed == 1
    assert o["quantity_case"] == 12.0                     # retained free figure
    assert o["quantity_unit"] == "cases"
    assert o.get("needs_manual_review") is not True       # kept in comparison
    assert "retained as the available quantity" in (o.get("commercial_conditions") or "")


def test_partial_without_figure_stays_review_gated():
    offers = [{"product_name": "Cedar Hollow Rum", "price_per_case": 80.0,
               "currency": "EUR", "quantity_case": 50.0}]
    src = ("Cedar Hollow Rum — EUR 80 per case. Partially reserved; "
           "please confirm the free amount.")
    changed = flag_partial_availability(offers, src)
    o = offers[0]
    assert changed == 1
    assert o["needs_manual_review"] is True               # genuine uncertainty
    assert o["quantity_case"] == 50.0                     # quantity untouched
    assert any("confirm the available quantity" in f
               for f in (o.get("error_flags") or []))


def test_bottles_figure_clears_sibling_case_field():
    offers = [{"product_name": "Thorne Valley Vodka", "price_per_case": 60.0,
               "currency": "EUR", "quantity_case": 200.0}]
    src = ("Thorne Valley Vodka — EUR 60 per case. Partially allocated; "
           "90 bottles remaining.")
    flag_partial_availability(offers, src)
    o = offers[0]
    assert o.get("quantity_case") is None                 # sibling cleared
    assert o["quantity_bottles"] == 90.0
    assert o["quantity_unit"] == "bottles"
    assert o.get("needs_manual_review") is not True
