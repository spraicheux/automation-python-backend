"""recon90 regression guard (Samuel 2026-12-02, Valehaven VH1201 Excel parity — keystone).

The Valehaven workbook exposed that the Excel reader only recognised the
"Dispatch" header dialect. Two more prose dialects fell through:

  * "Desk slips"  (Slip · What is offered · How it comes · Held · Figure ·
    Handover · Desk clarification) scored too few recognised columns, so the
    WHOLE sheet fell to the LLM — which bled per-bottle dollar prices across
    rows and dropped prose quantities.
  * "Late additions" (Item · Description · Presentation · Available · Quotation ·
    Collection / delivery · Instructions) was detected, but "Item" collided with
    "Description" on product_name, so every row lost its identity (name="C01",
    brand="Not Found", no reference).

recon90 maps both dialects and resolves the ambiguous "Item" column (reference
when a product column exists, else the name). It also stops the "per truck"
load-capacity guard from clearing a row's REAL balance when the capacity is a
separate figure (A11: Balance 240 + note "2,640 cases per truck").

These assertions run the REAL deterministic reader (extract_structured_products)
on a synthetic workbook in both dialects — no DB, no LLM, no network.
"""
import openpyxl

from core.xlsx_structured import extract_structured_products, _detect_header_row


def _products(file_path):
    res = extract_structured_products(file_path)
    return (res.get("products") if isinstance(res, dict) else res) or []


def _ref_map(products):
    return {p.get("product_reference"): p for p in products}


def _build(tmp_path):
    p = tmp_path / "valehaven_like.xlsx"
    wb = openpyxl.Workbook()
    # Sheet 1: Desk slips dialect
    ws = wb.active
    ws.title = "Desk slips"
    ws.append(["VALEHAVEN / VH1201 / Desk slips", "", "", "", "", "", ""])
    ws.append(["Slip", "What is offered", "How it comes", "Held", "Figure",
               "Handover", "Desk clarification"])
    ws.append(["B01", "Sable Arc EDP 50 ml retail", "One bottle is the sale unit",
               "17 bottles", "$29 each", "FCA Hull", "CAD or USD awaiting confirmation."])
    ws.append(["B05", "Rookmere Dry Gin 700 ml 42%", "6 bottles per case",
               "Balance 285", "GBP 5.10", "Collection Antwerp",
               "Neither balance unit nor price unit confirmed."])
    ws.append(["B10", "Cedarhaven EDP 100 ml tester", "Individual bottles",
               "8 bottles", "USD 28 per bottle", "FCA Hull", "Tester, genuine USD."])
    # Sheet 2: Late additions dialect
    ws2 = wb.create_sheet("Late additions")
    ws2.append(["VALEHAVEN / VH1201 / Late additions", "", "", "", "", "", ""])
    ws2.append(["Item", "Description", "Presentation", "Available", "Quotation",
                "Collection / delivery", "Instructions"])
    ws2.append(["C01", "Cedarhaven EDP 100 ml retail", "Retail boxed bottles",
                "9 bottles", "USD 35 per bottle", "FCA Hull", "Retail boxed."])
    ws2.append(["C06", "Stonebrook Gin 700 ml 40%", "6 bottles / case", "10 cases",
                "EUR 60 per case", "EXW Breda; T2", "EAN 2001234567893."])
    # Sheet 3: Dispatch dialect with the A11 load-capacity case
    ws3 = wb.create_sheet("Dispatch")
    ws3.append(["VALEHAVEN / VH1201 / Dispatch", "", "", "", "", "", ""])
    ws3.append(["Ticket", "Article", "Pack", "Balance", "Net EUR per case",
                "Delivery", "Desk note"])
    ws3.append(["A11", "Oatfen Lager 500 ml 4.6%", "24 cans / case", "240 cases",
                12.48, "EXW Breda; T2",
                "Load planning: 2,640 cases per truck. MOQ 40 cases."])
    wb.save(p)
    return str(p)


def test_desk_slips_dialect_routes_structured_with_identity(tmp_path):
    prods = _products(_build(tmp_path))
    m = _ref_map(prods)
    # The Desk slips sheet must produce rows (not fall to the LLM) WITH identity.
    assert "B01" in m and "B05" in m and "B10" in m, sorted(m)
    assert "Sable Arc" in (m["B01"].get("product_name") or "")
    # per-bottle dollar figure read from the row's OWN cell, not bled 0.54/102
    assert m["B01"].get("price_per_unit") == 29.0
    assert m["B10"].get("price_per_unit") == 28.0
    # B05 (basis-unconfirmed) is STORED, not dropped
    assert "Rookmere" in (m["B05"].get("product_name") or "")


def test_late_additions_item_is_reference_not_name(tmp_path):
    prods = _products(_build(tmp_path))
    m = _ref_map(prods)
    assert "C01" in m and "C06" in m, sorted(m)
    # "Item" is the ticket ref; "Description" is the real product name.
    assert m["C01"].get("product_name") not in (None, "", "C01")
    assert "Cedarhaven" in (m["C01"].get("product_name") or "")
    assert "Stonebrook" in (m["C06"].get("product_name") or "")


def test_a11_real_balance_kept_despite_per_truck_capacity(tmp_path):
    prods = _products(_build(tmp_path))
    m = _ref_map(prods)
    assert "A11" in m, sorted(m)
    # 240 is the real balance; 2,640/truck is only capacity → the 240 survives.
    assert m["A11"].get("quantity_case") == 240.0
