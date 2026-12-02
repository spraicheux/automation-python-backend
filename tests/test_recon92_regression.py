"""recon92 regression guard (Samuel 2026-12-03, Best Prices validation findings).

Two current-code bugs the cross-supplier Best Prices validation surfaced on the
Valehaven workbook:

  1. Supplier mis-attribution — the structured reader took the first text cell
     above the header (the circular TITLE row "VALEHAVEN / VH1201 / Dispatch")
     as the supplier, so every offer was attributed to "Valehaven / VH1201 /
     Dispatch" instead of the real company on the "Supplier:" line
     ("Valehaven Merchants BV"). Now an explicit Supplier/Vendor/Seller line
     wins; the title row is only a fallback.

  2. retail_state flip on a NEGATED tester — C01 "Cedarhaven EDP 100 ml retail
     … Retail boxed product; not tester" was classified retail_state=tester
     (the bare \btester\b match fired on "not tester", and tester is checked
     before retail), so a retail bottle merged with the testers in Best Prices.
     "not tester" / "non-tester" now asserts retail.

Both run the REAL deterministic reader on a synthetic workbook — no DB/LLM/net.
"""
import openpyxl

from core.xlsx_structured import extract_structured_products


def _products(file_path):
    res = extract_structured_products(file_path)
    return (res.get("products") if isinstance(res, dict) else res) or []


def _by_ref(products):
    return {p.get("product_reference"): p for p in products}


def _build(tmp_path, with_supplier_line=True):
    p = tmp_path / ("vale_sup.xlsx" if with_supplier_line else "vale_nosup.xlsx")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Desk slips"
    if with_supplier_line:
        # Valehaven shape: a non-company TITLE row, then an explicit Supplier line.
        ws.append(["ACME / ZZ1 / Desk slips", "", "", "", "", "", ""])
        ws.append(["Supplier: Acme Fragrance Merchants BV", "Circular ZZ1", "", "", "", "", ""])
    else:
        # Larch-Pier shape: the company itself IS the title row, no Supplier line.
        ws.append(["Portman Trading BV | Stock circular PT-9", "", "", "", "", "", ""])
    ws.append(["Subject to unsold.", "", "", "", "", "", ""])
    ws.append(["Slip", "What is offered", "How it comes", "Held", "Figure",
               "Handover", "Desk clarification"])
    ws.append(["P1", "Lumen Arc EDP 100 ml tester", "Individual bottles", "8 bottles",
               "USD 28 per bottle", "FCA Hull", "Tester presentation, genuine USD."])
    ws.append(["P2", "Lumen Arc EDP 100 ml retail", "Retail boxed bottles", "9 bottles",
               "USD 35 per bottle", "FCA Hull", "Retail boxed product; not tester."])
    wb.save(p)
    return str(p)


def test_supplier_from_explicit_line_not_title(tmp_path):
    prods = _products(_build(tmp_path, with_supplier_line=True))
    sups = {p.get("supplier_name") for p in prods}
    assert sups == {"Acme Fragrance Merchants BV"}, sups
    # the title row must NOT become the supplier
    assert all("ZZ1" not in (p.get("supplier_name") or "") for p in prods)


def test_supplier_title_fallback_when_no_supplier_line(tmp_path):
    # No "Supplier:" line → fall back to the company on the title row above the
    # header (unchanged behaviour for Larch-Pier-style circulars).
    prods = _products(_build(tmp_path, with_supplier_line=False))
    sups = {p.get("supplier_name") for p in prods}
    assert sups == {"Portman Trading BV"}, sups


def test_retail_vs_tester_not_merged(tmp_path):
    m = _by_ref(_products(_build(tmp_path, with_supplier_line=True)))
    assert m["P1"].get("retail_state") == "tester", m["P1"].get("retail_state")
    # "Retail boxed product; not tester" must read RETAIL, never tester
    assert m["P2"].get("retail_state") == "retail", m["P2"].get("retail_state")
    # and therefore a distinct SKU identity from the tester
    assert (m["P1"].get("retail_state") != m["P2"].get("retail_state"))
