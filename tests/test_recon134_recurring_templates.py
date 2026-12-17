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


def test_offer_dap_sku_as_name_and_per_bottle_price(tmp_path):
    """Samuel round-11 — OFFER DAP Loendersloot: the SKU column holds the product
    NAME (no other name column), and 'Price for 1 btl' is a PER-UNIT price (a
    count of 1 is not a case phrase)."""
    path = _ws(tmp_path, [
        ["SKU", "CI", "Quantity in Case", "ALC %", "Stock CS", "Price for 1 btl", "Price for Case"],
        ["Balvenie 12Y Doublewood 0.7", 0.7, 6, 40, 246, 33.26, 199.56],
        ["Glenfiddich 12Y 0.7", 0.7, 6, 40, 120, 20.0, 120.0],
    ])
    prods = extract_structured_products(path) or []
    assert len(prods) == 2, prods
    b = _one(prods, "Balvenie")
    assert "Balvenie" in b.get("product_name", "")          # SKU → product_name
    assert b.get("units_per_case") == 6                      # "Quantity in Case" = pack
    assert b.get("price_per_unit") == 33.26                  # "1 btl" = per-unit, not per-case


def test_match_header_one_bottle_is_per_unit():
    from core.xlsx_structured import _match_header, _norm
    assert _match_header(_norm("Price for 1 btl")) == "price_per_unit"
    assert _match_header(_norm("Price per 6 bottles")) == "price_per_case"
    assert _match_header(_norm("Price for Case")) == "price_per_case"


def test_special_offers_name_and_special_prices(tmp_path):
    """Samuel round-11 — Special Offers: NAME→product_name, CODE→reference,
    SPECIAL PRICES→a bare price (basis unstated → flagged for review, not guessed)."""
    path = _ws(tmp_path, [
        ["CODE", "DEGRE", "VOL", "CASE SIZE", "WITH GB ?", "NAME", "EAN codes",
         "AVAILABLE BTLS", "SPECIAL PRICES", "Requested Bottles"],
        ["64922", 40, 0.7, 6, "WITH", "Soledade 5 Madeiras Cachaca", "7896113900794", 60, 19.05, ""],
        ["54795", 40, 0.7, 6, "WITH", "Soledade Balsamo", "7896113900480", 60, 18.40, ""],
    ])
    prods = extract_structured_products(path) or []
    assert len(prods) == 2, prods
    s = _one(prods, "Soledade 5 Madeiras")
    assert s.get("product_reference") == "64922"             # CODE
    assert s.get("ean_code") == "7896113900794"
    assert s.get("units_per_case") == 6                      # CASE SIZE
    assert s.get("needs_manual_review") is True              # SPECIAL PRICES basis unstated


def test_generic_name_header_does_not_hijack(tmp_path):
    """The bare 'name' synonym maps only on an EXACT header — a 'Contact name'
    column must NOT become the product name."""
    from core.xlsx_structured import _match_header, _norm
    assert _match_header(_norm("NAME")) == "product_name"
    assert _match_header(_norm("Contact name")) != "product_name"
    assert _match_header(_norm("Supplier name")) == "supplier_name"


def test_two_row_merged_header(tmp_path):
    """Samuel round-11 — PRICELIST OFFERS: a header split across two rows
    (Case/Bottle + Price, Available + T2/T1, Ex Bonded + Warehouse). The merge is
    authoritative: the bare 'Euro' column must NOT keep the per-bottle price."""
    path = _ws(tmp_path, [
        ["Product", "content", "alc.vol", "Euro", "Case", "Bottle", "Available", "Ex Bonded"],
        ["", "", "", "", "Price", "Price", "T2/T1", "Warehouse"],
        ["Aalborg Taffel Akvavit", 70, 45, "Euro", 31.5, 5.25, "stock/T2", "Loendersloot"],
        ["Aberfeldy 12y", 70, 40, "Euro", 111, 18.5, "stock/T2", "Loendersloot"],
    ])
    prods = extract_structured_products(path) or []
    assert len(prods) == 2, prods
    a = _one(prods, "Aalborg")
    assert a.get("price_per_case") == 31.5
    assert a.get("price_per_unit") == 5.25          # from the Bottle/Price column, not "Euro"
    assert (a.get("custom_status") or "").upper().find("T2") >= 0
    assert "Loendersloot" in (a.get("location") or "")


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
