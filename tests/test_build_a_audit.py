"""Build A — Samuel's 2026-12-09 audit (HL1207 / FB1207).

R2: the shared availability classifier must flag the committed / withdrawn /
partial / hold wording in Hillside's "Stock / availability" column and Firth's
WhatsApp lines, with the exact source strings. R1: the supplier must be read
from the covering email subject-lead and signature when no SUPPLIER:/From:
marker exists — anchored on a company designator so a person is never grabbed."""
import pytest

from core.availability import (
    classify_availability, available_quantity_from_text,
    available_quantity_and_field, UNAVAILABLE, PARTIAL, SUBJECT_TO_CONFIRMATION,
)
from core.ingest_service import detect_supplier_from_text


# ── R2: UNAVAILABLE — committed / confirmed-load / withdrawn ─────────────────
@pytest.mark.parametrize("text", [
    # HL1207 E04 — committed under an earlier sale
    "Warehouse shows 48 cases. Dispatch has shipping instructions for the entire lot under an earlier sale",
    # HL1207 E08 — allocation withdrawn
    "22 cases free on the earlier list. Entire allocation subsequently withdrawn by seller",
    # FB1207 W02 — on a confirmed load, nothing can be booked (the headline)
    "54 cs x 6 at EUR 84/cs EXW Rotterdam. Every case is on a confirmed load for an earlier buyer; nothing can be booked here.",
    # generic "all N cases committed"
    "all 54 cases committed to another buyer",
])
def test_unavailable(text):
    assert classify_availability(text) == UNAVAILABLE


# ── R2: PARTIAL — part sold, remainder free ─────────────────────────────────
def test_partial_e03_invoiced_remainder_free():
    t = "100 cases on the floor; 84 invoiced to another buyer; the other 16 are free to book"
    assert classify_availability(t) == PARTIAL
    assert available_quantity_from_text(t) == 16     # shows 16, never 100


def test_partial_w04_only_front_can_be_sold():
    t = "Pallet says 40 cs x 6. Only the front 7 cases can be sold; the rest are awaiting another customer's decision. EUR 138/cs for the 7."
    assert classify_availability(t) == PARTIAL
    # Unit-bearing → retained as the available quantity (active comparison).
    assert available_quantity_and_field(t) == (7, "quantity_case", "cases")


# ── R2: SUBJECT-TO-CONFIRMATION — release conditional on another buyer ──────
def test_hold_e05_release_only_if():
    t = "12 cases pencilled in; sales can release them only if the other buyer steps away"
    assert classify_availability(t) == SUBJECT_TO_CONFIRMATION


# ── R2: negatives — genuinely free / ready stock must NOT be flagged ────────
@pytest.mark.parametrize("text", [
    "40 cases physically free",                       # E01
    "30 cs x 6, all free. EXW Rotterdam EUR 111/cs.", # W01
    "DAP Bordeaux, 24 cs x 6, fully free, EUR 120/cs.",  # W03
    "8 cs x 6 ready to sell. EUR 102/cs.",            # W06
    "18 tester bottles available",                     # E07
    "70 cases free when quoted",                       # E06 (expiry handles it)
    "Subject to unsold.",                              # standing boilerplate
])
def test_not_flagged(text):
    assert classify_availability(text) is None


def test_unavailable_beats_partial_e04():
    # E04 states a full count (48) but is committed → unavailable, not partial.
    assert classify_availability(
        "48 cases. shipping instructions for the entire lot under an earlier sale") == UNAVAILABLE


# ── R1: supplier from subject-lead + signature ──────────────────────────────
def test_supplier_from_subject_lead():
    assert detect_supplier_from_text(
        None, "Hillside Ledger Wholesale HL1207 | Rotterdam / Bordeaux"
    ) == "Hillside Ledger Wholesale"


def test_supplier_from_signature():
    body = ("Hi,\r\n\r\nAttached is HL1207, across the Spirits and Mixed parcels "
            "tabs. Prices are EUR excluding VAT and duty.\r\n\r\nRegards,\r\n"
            "Hillside Ledger Wholesale")
    assert detect_supplier_from_text(body, None) == "Hillside Ledger Wholesale"


def test_supplier_from_first_line_dash_ref():
    body = "Firth & Barrow Wholesale — FB1207\nPrices exclude VAT and duty."
    assert detect_supplier_from_text(body, None) == "Firth & Barrow Wholesale"


def test_explicit_marker_still_wins():
    body = "Supplier: Acme Imports\nRegards,\nSomeone Else Wholesale"
    assert detect_supplier_from_text(body, None) == "Acme Imports"


@pytest.mark.parametrize("body,subject", [
    ("Hi,\n\nSee attached.\n\nRegards,\nJohn Smith", None),   # personal sign-off
    (None, "Weekly Wines Offer"),                             # no ref/sep structure
    ("Please find our latest list attached.", None),         # nothing identifiable
])
def test_supplier_not_overreached(body, subject):
    assert detect_supplier_from_text(body, subject) is None


# ── Reader parity: the structured reader must read the Condition column so the
#    same product shares a Best Prices peer with the WhatsApp reader (retail_state
#    + the partial free quantity), HL1207 E03/E07 (2026-12-09). ────────────────
def test_structured_reader_condition_and_partial(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    from core.xlsx_structured import extract_structured_products
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Spirits"
    ws.append(["Ref", "Product", "Pack", "Condition", "Delivery",
               "Stock / availability", "Offer price EUR", "Price basis", "Valid until"])
    ws.append(["E01", "Kestrel Wharf Dry Gin 70cl 43%", "6 bottles per case",
               "Retail sealed", "EXW Rotterdam", "40 cases physically free",
               "108", "per case", ""])
    ws.append(["E03", "Bay Lantern Malt 70cl 46%", "6 bottles per case",
               "Retail sealed", "EXW Rotterdam",
               "100 cases on the floor; 84 invoiced to another buyer; the other 16 are free to book",
               "144", "per case", ""])
    ws.append(["E07", "Kestrel Wharf Dry Gin 70cl 43%", "Individual bottles",
               "Tester, no retail box", "EXW Rotterdam", "18 tester bottles available",
               "9", "per bottle", ""])
    p = tmp_path / "HL.xlsx"
    wb.save(p)
    rows = extract_structured_products(str(p)) or []
    by = {r.get("product_name", ""): r for r in rows}
    gin = next(r for r in rows if r["product_name"].startswith("Kestrel") and r.get("retail_state") == "retail")
    assert gin["retail_state"] == "retail"            # canonical, matches text path
    tester = next(r for r in rows if r.get("retail_state") == "tester")
    assert "Kestrel" in tester["product_name"]
    bay = next(r for r in rows if r["product_name"].startswith("Bay Lantern"))
    assert bay["retail_state"] == "retail"
    assert bay.get("quantity_case") == 16.0           # 16 free, not the gross 100
