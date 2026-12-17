"""recon133 regression guard — Samuel round-7 §4 (Stock report Spirits).

The 'Stock report Spirits 16.01.2025' workbook states stock in BOTTLES — its
quantity column header is "STOCK ON THE FLOOR QUANTITY OF BOTTLES (DOCUMENTS
EAD)" and its price header is "PRICE EUR / BTL / DAP". The cells hold bare
numbers (Absolut Vodka 1L → 1128). The deterministic reader used to default a
unit-less quantity cell to CASES, so all 51 stocked rows were stored as
`quantity_case` — e.g. "1128 cases" of Absolut instead of 1128 bottles.

recon133 makes the generic quantity column honour a unit named in its HEADER
(via _unit_from_header), so a bare count under a "… BOTTLES …" header is stored
as `quantity_bottles`, never defaulted to cases. A plain "Quantity"/"Stock"
header (no unit word) keeps the documented cases default.

Runs the REAL deterministic reader on synthetic workbooks — no DB, no LLM.
"""
import openpyxl

from core.xlsx_structured import extract_structured_products


def _products(file_path):
    res = extract_structured_products(file_path)
    return (res.get("products") if isinstance(res, dict) else res) or []


def _one(products, name_contains):
    for p in products:
        if name_contains.lower() in (p.get("product_name") or "").lower():
            return p
    raise AssertionError(f"{name_contains!r} not found in {[p.get('product_name') for p in products]}")


def _build(tmp_path, qty_header):
    p = tmp_path / "stock.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["2025-01-16"])                       # dated title row above the header
    ws.append(["PRODUCT NAME", "ALCO %", "CAPACITY, L", qty_header,
               "PRICE EUR / BTL / DAP WAREHOUSE"])
    ws.append(["ABSOLUT VODKA 40% 1L", 40, 1, 1128, 8.5])
    ws.append(["BACARDI CARTA BLANCA 37.5% 1L", 37.5, 1, 2700, 6.2])
    wb.save(p)
    return str(p)


def test_bottles_header_stores_quantity_bottles_not_cases(tmp_path):
    """The exact Stock report Spirits scenario: a bottles header + bare counts."""
    prods = _products(_build(
        tmp_path, "STOCK ON THE FLOOR QUANTITY OF BOTTLES (DOCUMENTS EAD)"))
    absolut = _one(prods, "Absolut")
    assert absolut.get("quantity_bottles") == 1128.0, absolut
    assert absolut.get("quantity_case") in (None, 0), absolut
    assert absolut.get("quantity_unit") == "bottles", absolut
    # The whole sheet: nothing lands in quantity_case, every stocked row in bottles.
    assert all(p.get("quantity_case") in (None, 0) for p in prods), \
        [p.get("quantity_case") for p in prods]
    assert sum(1 for p in prods if p.get("quantity_bottles")) == 2


def test_plain_quantity_header_keeps_cases_default(tmp_path):
    """Control — a header naming no unit still defaults to cases (unchanged)."""
    prods = _products(_build(tmp_path, "STOCK ON THE FLOOR QUANTITY"))
    absolut = _one(prods, "Absolut")
    assert absolut.get("quantity_case") == 1128.0, absolut
    assert absolut.get("quantity_bottles") in (None, 0), absolut


def test_cases_header_stores_cases(tmp_path):
    """Control — an explicit cases header stores cases."""
    prods = _products(_build(tmp_path, "QUANTITY (CASES)"))
    absolut = _one(prods, "Absolut")
    assert absolut.get("quantity_case") == 1128.0, absolut
    assert absolut.get("quantity_bottles") in (None, 0), absolut
