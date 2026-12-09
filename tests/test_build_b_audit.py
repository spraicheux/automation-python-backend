"""Build B — Samuel's 2026-12-09 audit (HL1207 / FB1207), continued.

R3: a "Valid until" column header adjacent to a data row must NOT be captured as
a validity clause. R6: price basis stated as "/tester" or "/shipping case" must
count as a stated basis. E10: an explicit per-bottle price conflicting with the
per-case price is flagged and excluded."""
import pytest


# ── R3: validity-clause false positive on a spreadsheet column header ────────
def test_validity_guard_rejects_product_row():
    from workers.processor import _extract_commercial_conditions
    # The serialised HL1207 sheet puts the empty "Valid until" header right before
    # E01's row — the old regex captured the whole product row as "validity".
    t = ("Valid until E01 Kestrel Wharf Dry Gin 70cl 43% 6 bottles per case "
         "Retail sealed EXW Rotterdam 40 cases physically free 108 per case")
    conds, valid_until, flags = _extract_commercial_conditions(t, None)
    assert conds is None or "Validity" not in conds
    assert not any("validity" in f.lower() for f in flags)


def test_validity_guard_keeps_real_date():
    from workers.processor import _extract_commercial_conditions
    conds, valid_until, flags = _extract_commercial_conditions(
        "Offer valid until 30 November 2026.", None)
    assert conds and "Validity" in conds


# ── R6: "/tester" and "/shipping case" are stated price bases ────────────────
@pytest.mark.parametrize("line", [
    "W07 Kestrel Wharf Dry Gin. 10 individual unboxed testers, all free. EXW Rotterdam EUR 8/tester.",
    "W08 Silver Reed Sparkling Tea 33cl 0.0%, EXW Rotterdam. 6 shipping cases free, 24 cans per case. EUR 13.20/shipping case.",
    "W06 Marsh Spire Vodka, EXW Rotterdam. 8 cs x 6 ready to sell. EUR 102/cs.",
])
def test_basis_stated(line):
    from core.offer_reconcile import _basis_stated_near_price
    assert _basis_stated_near_price(line) is True


def test_basis_absent_stays_false():
    from core.offer_reconcile import _basis_stated_near_price
    # W09 — no firm price, no basis near an amount.
    assert _basis_stated_near_price(
        "W09 Copper Inlet Whisky 70cl 45%, 10 cs x 6 EXW Rotterdam. "
        "Customer said '25' on the call; may be per bottle, waiting on confirmation.") is False


# ── E10: per-case vs explicit per-bottle conflict (structured reader) ────────
def test_e10_price_conflict_flagged(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    from core.xlsx_structured import extract_structured_products
    wb = openpyxl.Workbook(); ws = wb.active; ws.title = "Mixed"
    ws.append(["Ref", "Product", "Pack", "Condition", "Delivery",
               "Stock / availability", "Offer price EUR", "Price basis", "Valid until"])
    ws.append(["E10", "Copper Inlet Whisky 70cl 45%", "6 bottles per case", "Retail sealed",
               "EXW Rotterdam",
               "24 cases physically free. EUR 180/case is the current quote. Sheet shows EUR 26/bottle on the same quote",
               "180", "per case", ""])
    p = tmp_path / "E10.xlsx"; wb.save(p)
    rows = extract_structured_products(str(p)) or []
    r = next(r for r in rows if "Copper Inlet" in r["product_name"])
    assert any("conflict" in f.lower() and "26" in f for f in (r.get("error_flags") or []))
