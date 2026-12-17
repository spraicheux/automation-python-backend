"""recon134 regression guard — Samuel round-7 §6 (deterministic templating of
recurring supplier spreadsheets, zero AI cost).

Locks in the column dialects added this round so these recurring formats keep
reading deterministically, and guards the EXW-as-price rule so an EXW column of
LOCATION codes is never mistaken for a price.

Runs the REAL deterministic reader on synthetic workbooks — no DB, no LLM.
"""
import openpyxl

from core.xlsx_structured import extract_structured_products, _detect_header_row


def _ws(tmp_path, rows):
    p = tmp_path / "s.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    for r in rows:
        ws.append(r)
    wb.save(p)
    return str(p)


def _one(products, name_contains):
    for p in products:
        if name_contains.lower() in (p.get("product_name") or "").lower():
            return p
    raise AssertionError(f"{name_contains!r} not in {[p.get('product_name') for p in products]}")


def test_spirits_export_btl_case_header(tmp_path):
    """Spirits Export dialect: 'BTL / CASE' → units_per_case; '/ BTL' price basis."""
    path = _ws(tmp_path, [
        ["TYPE - CATEGORY", "DESCRIPTION", "L", "Alc %", "BTL / CASE",
         "PRICE EUR / BTL /DAP THE NETHERLANDS"],
        ["Vodka", "Absolut Blue 1L", 1, 40, 6, 7.15],
        ["Gin", "Bombay Sapphire 1L", 1, 40, 12, 9.20],
    ])
    prods = extract_structured_products(path) or []
    assert len(prods) == 2, prods
    absolut = _one(prods, "Absolut")
    assert absolut.get("units_per_case") == 6, absolut
    assert absolut.get("price_per_unit") == 7.15, absolut   # '/ BTL' basis named


def test_drinks_pricelist_net_contents_and_carton_content(tmp_path):
    """Drinks price list: 'Net contents' → size; 'Carton Content' → units_per_case."""
    path = _ws(tmp_path, [
        ["Description", "Alcohol level in %", "Net contents", "Carton Content", "Net price"],
        ["Heineken Lager", 5.0, "330ml", 24, 0.62],
        ["Coca-Cola", 0.0, "1L", 12, 1.10],
    ])
    prods = extract_structured_products(path) or []
    assert len(prods) == 2, prods
    heineken = _one(prods, "Heineken")
    assert heineken.get("units_per_case") == 24, heineken


def test_exw_numeric_column_is_price(tmp_path):
    """Cosmetics-Stock dialect: a bare 'EXW' column of NUMERIC cells is an
    ex-works price → the sheet reads deterministically."""
    path = _ws(tmp_path, [
        ["EAN", "Brand", "Description", "Stock", "EXW"],
        ["4011100000001", "Nivea", "Creme 100ml", 500, 16.35],
        ["4011100000002", "Nivea", "Shower Gel 250ml", 1200, 1.41],
    ])
    wb = openpyxl.load_workbook(path, read_only=True)
    hdr = _detect_header_row(wb.worksheets[0])
    assert hdr is not None, "EXW-price sheet should now be deterministic"
    fields = set(hdr[1].values())
    assert "_price_value" in fields, fields
    assert "_incoterm_header" not in fields, fields
    prods = extract_structured_products(path) or []
    assert len(prods) == 2, prods


def test_strong4_id_qty_price_product_is_deterministic(tmp_path):
    """Samuel round-11 — a clean 4-column table (EAN + description + qty + price)
    reads deterministically via the strong-4 gate (BCG / MIX Spirits)."""
    path = _ws(tmp_path, [
        ["EAN Code", "Description", "Qty", "Offer Price"],
        ["5000289021234", "Tanqueray Gin 1L", 240, 18.0],
        ["5010103915267", "Johnnie Walker Black 1L", 120, 22.5],
    ])
    wb = openpyxl.load_workbook(path, read_only=True)
    assert _detect_header_row(wb.worksheets[0]) is not None
    prods = extract_structured_products(path) or []
    assert len(prods) == 2, prods


def test_buyer_input_column_keeps_sheet_on_ai(tmp_path):
    """Control — an order template whose only quantity is a BUYER column
    ('Your Order Qty') must NOT be read as a priced stock list (Caudalie)."""
    path = _ws(tmp_path, [
        ["EAN", "Description", "Price", "Your Order Qty"],
        ["3522930000000", "Caudalie Serum 30ml", 24.0, 0],
        ["3522930000017", "Caudalie Cream 50ml", 29.0, 0],
    ])
    wb = openpyxl.load_workbook(path, read_only=True)
    # buyer-input column dropped → only EAN+product+price = 3 fields → not enough
    assert _detect_header_row(wb.worksheets[0]) is None


def test_exw_text_column_stays_location(tmp_path):
    """Control — an 'EXW' column of LOCATION codes ('NL') is NOT a price. With no
    other price column the sheet is correctly left to the AI path, never hijacked
    with the location mis-read as a price (protects W46 / Cosmetics_Offer)."""
    path = _ws(tmp_path, [
        ["EAN", "Brand", "Description", "Stock", "EXW"],
        ["4011100000001", "Nivea", "Creme 100ml", 500, "NL"],
        ["4011100000002", "Nivea", "Shower Gel 250ml", 1200, "NL"],
    ])
    wb = openpyxl.load_workbook(path, read_only=True)
    hdr = _detect_header_row(wb.worksheets[0])
    # No numeric price anywhere → not enough structure → stays on the LLM path.
    assert hdr is None, f"text EXW must not be read as a price: {hdr}"
