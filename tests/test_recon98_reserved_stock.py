"""recon98 regression guard (Samuel 2026-12-06, Valehaven B07 Fennel Quay Malt).

The deterministic Excel reader's "not sellable stock" detector matched
"reserved for another" and "no stock offered", but MISSED the Valehaven B07
wording:

    "All 9 cases reserved in full for another buyer. No stock available for
     new orders."

because "reserved IN FULL for another" puts words between "reserved" and "for",
and the source said "no stock AVAILABLE" not "offered". So B07 was stored as an
ACTIVE, priced, comparable offer (EUR 102/case, needs_review=False) — a fully
committed parcel shown as buyable. The text path (offer_reconcile._NO_STOCK_RE)
already caught this wording; recon98 brings the Excel path to parity.

Expected after the fix (matching the sold-out A08 treatment):
  * needs_manual_review = True
  * quantity cleared (0 available for new orders)
  * price RETAINED for reference (a reserved parcel's price is current, unlike a
    historical/former quote which is also retained but marked stale)
  * an availability flag mentioning "reserved"

Control: a genuinely available row on the same sheet stays unflagged (no false
positive). Synthetic workbook — no DB, no LLM, no network.
"""
import openpyxl

from core.xlsx_structured import extract_structured_products


def _products(file_path):
    res = extract_structured_products(file_path)
    return (res.get("products") if isinstance(res, dict) else res) or []


def _ref_map(products):
    return {p.get("product_reference"): p for p in products}


def _build(tmp_path):
    p = tmp_path / "valehaven_reserved.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Desk slips"
    ws.append(["VALEHAVEN / VH1201 / Desk slips", "", "", "", "", "", ""])
    ws.append(["Ticket", "Article", "Pack", "Balance", "Net EUR per case",
               "Delivery", "Desk note"])
    # B07 — reserved in full / no stock available (the bug)
    ws.append(["B07", "Fennel Quay Malt 700 ml 43%", "6 bottles / case",
               "9 cases", "102", "EXW Ghent; T2",
               "All 9 cases reserved in full for another buyer. "
               "No stock available for new orders."])
    # Control — a normal available line must stay green
    ws.append(["B06", "Cinderreach Tonic 200 ml", "12 bottles / case",
               "22 cases", "6.48", "EXW Breda; T2", "Available."])
    # Variant — "fully reserved" phrasing
    ws.append(["B99", "Testmere Gin 700 ml 40%", "6 bottles / case",
               "5 cases", "60", "EXW Breda; T2",
               "This parcel is fully reserved; nothing for new orders."])
    f = str(p)
    wb.save(f)
    return f


def test_b07_reserved_in_full_is_flagged_and_excluded(tmp_path):
    prods = _ref_map(_products(_build(tmp_path)))
    b07 = prods.get("B07")
    assert b07 is not None, "B07 must still be extracted (not dropped)"
    assert b07.get("needs_manual_review") is True
    # quantity cleared: zero available for new orders
    assert not b07.get("quantity_case")
    # price retained for reference (reserved parcel's price is current)
    assert b07.get("price_per_case") in (102, 102.0)
    flags = " ".join(b07.get("error_flags") or []).lower()
    assert "reserved" in flags and ("no" in flags or "zero" in flags)


def test_available_control_row_not_flagged(tmp_path):
    prods = _ref_map(_products(_build(tmp_path)))
    b06 = prods.get("B06")
    assert b06 is not None
    assert not b06.get("needs_manual_review"), "an available line must stay green"
    assert b06.get("quantity_case") in (22, 22.0)


def test_fully_reserved_variant_flagged(tmp_path):
    prods = _ref_map(_products(_build(tmp_path)))
    b99 = prods.get("B99")
    assert b99 is not None
    assert b99.get("needs_manual_review") is True
    assert not b99.get("quantity_case")
