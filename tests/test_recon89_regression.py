"""recon89 regression guard (Samuel 2026-12-02, Northbridge NQ1201 W08 Rookmere).

recon87/88 fixed core.reconcile so a price-on-request / basis-unconfirmed row
(Rookmere "Desk figure GBP 4.90 ... unit not confirmed") joins its own ticket line
via the ref-match (Pass 0 / Pass 0b) instead of being reported as a phantom
"stored row with no source line / over-split".

But that join only fires when the CALLER passes the row's `product_reference`.
workers/processor.py has TWO reconciliation writers:
  * `_refresh_selfcheck`                     — always passed the ref (OK)
  * the inline self-check in `process_offer` — did NOT, so Pass 0/0b were dead
    there and the W08 phantom returned whenever that writer ran last.

recon89 adds the ref to BOTH. This test locks:
  1. the behaviour — reconcile clears the Rookmere phantom WITH the ref and
     (to document why the ref matters) reports it WITHOUT the ref;
  2. the static fact — both call sites in processor.py pass product_reference,
     so the field cannot be silently dropped from one dict again.
No DB, no LLM, no network.
"""
import re
from pathlib import Path

from core.reconcile import reconcile_source_vs_rows

SRC = (
    "NORTHBRIDGE QUAY EXPORTS BV\n"
    "NQ1201 — 1 December 2026\n\n"
    "W08 — Rookmere Dry Gin 700ml 42%, packing six bottles/case. Balance 310. "
    "Desk figure GBP 4.90. Warehouse has not labelled the balance unit; commercial "
    "desk has not confirmed the price unit. Collection Antwerp, delivery term undecided.\n"
)

def _rook(with_ref: bool):
    # The exact shape workers/processor.py builds for the reconciler: a
    # basis-unconfirmed row with NO price field and the quoted amount parked in
    # commercial_conditions.
    row = {
        "brand": "Rookmere", "product_name": "Dry Gin", "currency": "GBP",
        "price_per_unit": None, "price_per_case": None,
        "price_per_unit_eur": None, "price_per_case_eur": None,
        "quantity_case": 310.0, "quantity_bottles": None, "units_per_case": 6.0,
        "unit_volume_ml": 700, "size_weight_g": None, "incoterm": None,
        "location": "Antwerp",
        "commercial_conditions": "as quoted: GBP 4.90 (basis unconfirmed)",
    }
    if with_ref:
        row["product_reference"] = "W08"
        row["supplier_reference"] = None
    return row


def test_w08_phantom_cleared_when_ref_is_passed():
    rec = reconcile_source_vs_rows(SRC, [_rook(with_ref=True)])
    assert rec.get("phantom") == [], rec.get("phantom")   # Rookmere joins its W08 line


def test_w08_phantom_returns_without_ref_documents_why_ref_matters():
    # If a caller ever drops the ref again, the W08-class phantom comes straight
    # back — this is exactly the bug recon89 closes at the second call site.
    rec = reconcile_source_vs_rows(SRC, [_rook(with_ref=False)])
    assert len(rec.get("phantom", [])) == 1


def test_both_processor_reconcile_sites_pass_product_reference():
    src = (Path(__file__).resolve().parent.parent
           / "workers" / "processor.py").read_text()
    # Each row dict handed to reconcile_source_vs_rows must carry the ticket ref.
    # Before recon89 only _refresh_selfcheck did (1 occurrence); the inline
    # self-check in process_offer did not. Both must now.
    occurrences = len(re.findall(r'"product_reference":\s*o\.product_reference', src))
    assert occurrences >= 2, (
        f"only {occurrences} reconcile row-dict(s) pass product_reference; a call "
        "site is blind to the ticket ref and the W08 phantom can regress"
    )
