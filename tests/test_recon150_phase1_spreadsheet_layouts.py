"""recon150 — Phase 1 workstream A (Samuel acceptance review, approved 2026-12-24).

Three supplier spreadsheet layouts in the 19-document acceptance set extracted
ZERO usable priced rows on the frozen baseline (commit a2e0361). All three are
fixed deterministically ($0 AI) here:

  * Arabian Fragrance — a clean EAN + "EUR PRICE" per-piece catalogue. Two bugs:
    "PRODUCT REF.NR." was read as the product NAME (stealing it from the real
    DESCRIPTION column, leaving the name empty), and "EUR PRICE" mapped to the
    basis-unknown _price_value which was then withheld. 361 lines → 0 saved.
  * CAUDALIE — a cosmetics catalogue: EAN + "FINAL PRICE" per piece, € cell
    format. "FINAL PRICE" was withheld as basis-unknown. 75 lines → 0 saved.
  * PRICELISTOFFERS — the PREMIUM BRANDS multi-currency list: each row reads
    "… Jpy <amt> Usd <amt> Euro <amt>". The generic header detector scored it
    too low and it fell to the AI path, which cost USD 8.53 AND mislabelled the
    JPY amount as EUR (Aalborg "EUR 7622.16"). 747 priced lines.

Runs the REAL deterministic reader on synthetic workbooks — no DB, no LLM.
"""
import openpyxl

from core.xlsx_structured import (extract_structured_products, _match_header,
                                  unreadable_product_sheet_names)


def _products(path):
    res = extract_structured_products(path)
    return (res.get("products") if isinstance(res, dict) else res) or []


def _one(products, name_contains):
    for p in products:
        if name_contains.lower() in (p.get("product_name") or "").lower():
            return p
    raise AssertionError(
        f"{name_contains!r} not in {[p.get('product_name') for p in products]}")


# ───────────────────────── product-ref synonym ──────────────────────────────
def test_product_ref_is_reference_not_name():
    assert _match_header("product ref nr") == "product_reference"
    assert _match_header("product ref no") == "product_reference"
    assert _match_header("product refnr") == "product_reference"
    assert _match_header("product reference") == "product_reference"
    # the real product name column is still the name
    assert _match_header("description") == "product_name"


# ───────────────────────────── Arabian ──────────────────────────────────────
def _build_arabian(tmp_path):
    p = tmp_path / "arabian.xlsx"
    wb = openpyxl.Workbook(); ws = wb.active
    ws.append(["Arabian Fragrance stock and pricelist 2026.12.17"])   # title row
    ws.append(["#", "REF NR", "PRODUCT REF.NR.", "EAN CODE", "BRAND",
               "DESCRIPTION", "SEX", "TYPE", "CATEGORY", "SIZE", "INFO",
               "QTY", "EUR PRICE", "NOTE", "ORDER"])
    ws.append([1, "R1", "PR-100", "6290171002345", "AFNAN",
               "Afnan 9 AM (Yellow)", "M", "EDP", "Fragrance", "100 ml", "",
               50, 17.96, "", ""])
    ws.append([2, "R2", "PR-101", "6290171072836", "AFNAN",
               "9 AM Dive", "M", "EDP", "Fragrance", "100 ml", "",
               30, 21.67, "", ""])
    wb.save(p); return str(p)


def test_arabian_per_piece_catalogue(tmp_path):
    prods = _products(_build_arabian(tmp_path))
    assert len(prods) == 2, [p.get("product_name") for p in prods]
    yellow = _one(prods, "9 AM (Yellow)")
    # name comes from DESCRIPTION, never from a "… REF …" column
    assert yellow["product_name"] == "Afnan 9 AM (Yellow)"
    assert "PR-100" not in (yellow.get("product_name") or "")
    # a reference column populates product_reference (first "ref" column wins)
    assert yellow.get("product_reference") == "R1"
    assert yellow["ean_code"] == "6290171002345"
    # "EUR PRICE" resolves to a per-unit price (per-piece catalogue), EUR
    assert yellow["price_per_unit"] == 17.96
    assert yellow.get("price_per_case") in (None, 0)
    assert yellow["currency"] == "EUR"
    # every row priced, none left for manual review on a basis technicality
    assert all(p.get("price_per_unit") for p in prods)
    assert not any(p.get("needs_manual_review") for p in prods)


# ───────────────────────────── CAUDALIE ─────────────────────────────────────
def _build_caudalie(tmp_path):
    p = tmp_path / "caudalie.xlsx"
    wb = openpyxl.Workbook(); ws = wb.active
    ws.title = "DnA Trade SRL"          # the seller is on the tab, brand in the title
    ws.append(["CAUDALIE"])
    ws.append(["CAUDALIE — MOQ 10."])
    ws.append(["EAN", "DESCRIPTION", "SIZE", "AVAILABLE QTY", "FINAL PRICE",
               "ORDER QTY", "TOTAL ORDER"])
    for ean, name, size, qty, price in [
        ("3522930005612", "Vinoclean Almond Cleansing Milk", "200 ml", 174, 10.75),
        ("3522930005636", "Vinoclean Instant Foaming Cleanser", "50 ml", 136, 7.08),
    ]:
        ws.append([ean, name, size, qty, price, "", ""])
        ws.cell(row=ws.max_row, column=5).number_format = u"€#,##0.00"
    wb.save(p); return str(p)


def test_caudalie_final_price_per_piece(tmp_path):
    prods = _products(_build_caudalie(tmp_path))
    assert len(prods) == 2
    milk = _one(prods, "Almond")
    assert milk["price_per_unit"] == 10.75
    assert milk["currency"] == "EUR"          # from the € cell format
    assert milk["ean_code"] == "3522930005612"
    assert all(p.get("price_per_unit") for p in prods)
    # workstream D: the seller is the company on the tab, NOT the brand "CAUDALIE"
    assert milk["supplier_name"] == "DnA Trade SRL"


# ─────────────────────── PRICELISTOFFERS (PREMIUM BRANDS) ────────────────────
def _build_premium(tmp_path):
    p = tmp_path / "pricelistoffers.xlsx"
    wb = openpyxl.Workbook(); ws = wb.active
    ws.append(["PREMIUM BRANDS   LAST UPDATED PRICE OFFERS", None, None,
               "PHONE: +31", None, None, None, "INFO@PREMIUM"])
    ws.append([None, "2026-12-14"])
    ws.append(["NEW UPDATED OFFERS"])
    ws.append(["cases", "product", "bottl", "cont.", "alch", "details"])
    ws.append([None, None])                                    # blank spacer row
    ws.append([165, "Aalborg Jubilaeum Akvavit", 6, 70, 40, "rf/cl",
               "Jpy", 7622.16, None, "Usd", 47.3928, None, "Euro", 43.68, "stock"])
    ws.append([158, "Aalborg Taffel Akvavit", 6, 70, 41, "rf/cl",
               "Jpy", 5748.03, None, "Usd", 35.7399, None, "Euro", 32.94, "stock"])
    wb.save(p); return str(p)


def test_premium_multicurrency_eur_per_case(tmp_path):
    path = _build_premium(tmp_path)
    prods = _products(path)
    assert len(prods) == 2, [p.get("product_name") for p in prods]
    jub = _one(prods, "Jubilaeum")
    # EUR column is authoritative and PER CASE — never the JPY/USD amounts
    assert jub["price_per_case"] == 43.68
    assert jub["currency"] == "EUR"
    assert jub.get("units_per_case") == 6
    # the JPY (7622.16) and USD (47.3928) amounts must not land in any price field
    for key in ("price_per_unit", "price_per_case"):
        assert jub.get(key) not in (7622.16, 47.3928)
    # the sheet is now READ deterministically — not escalated to the AI fallback
    assert unreadable_product_sheet_names(path) == []
    # workstream D: supplier cleaned of the trailing "… PRICE OFFERS" document type
    assert jub["supplier_name"] == "PREMIUM BRANDS"


# ───────────────────────── workstream D: supplier cleaning ───────────────────
def test_clean_supplier_and_company_detection():
    from core.xlsx_structured import _clean_supplier, _looks_like_company
    assert _clean_supplier("PREMIUM BRANDS   LAST UPDATED PRICE OFFERS") == "PREMIUM BRANDS"
    assert _clean_supplier("Parfum Line Kft.\n1188 Budapest, www.parfumline.hu") == "Parfum Line Kft"
    assert _clean_supplier("Larch Pier Trading BV | Stock circular LP-207") == "Larch Pier Trading BV"
    assert _clean_supplier("Acme Drinks stock and pricelist 2026.12.17") == "Acme Drinks"
    assert _looks_like_company("DnA Trade SRL")
    assert _looks_like_company("Valehaven Merchants BV")
    assert not _looks_like_company("CAUDALIE")


# ───────────── workstream E: honest status + flag unattributed rows ──────────
def test_honest_completion_status():
    from core.completeness import honest_completion_status
    assert honest_completion_status("done", True) == "done_incomplete"
    assert honest_completion_status("completed", True) == "done_incomplete"
    assert honest_completion_status("done", False) == "done"
    assert honest_completion_status("processing", True) == "processing"   # not finished
    assert honest_completion_status("failed", True) == "failed"


def test_priced_row_without_supplier_is_flagged():
    from core.field_check import check_field_accuracy
    base = {"product_name": "Gin 70cl", "price_per_unit": 10.0, "currency": "EUR"}
    # no supplier → flagged
    assert any("no identified supplier" in i
               for i in check_field_accuracy([dict(base, supplier_name="")]))
    # "Not Found" sentinel → flagged
    assert any("no identified supplier" in i
               for i in check_field_accuracy([dict(base, supplier_name="Not Found")]))
    # identified supplier → NOT flagged for that reason
    assert not any("no identified supplier" in i
                   for i in check_field_accuracy([dict(base, supplier_name="DnA Trade SRL")]))


# ─────────────────── gate: drinks keep the safe withhold-and-flag ────────────
def _build_drinks_no_basis(tmp_path):
    """A DRINKS sheet (has ABV) with a single basis-unknown price and no pack must
    NOT be auto-resolved to per-unit — a bare drinks price can still be per-case."""
    p = tmp_path / "drinks.xlsx"
    wb = openpyxl.Workbook(); ws = wb.active
    ws.append(["EAN", "PRODUCT", "ABV", "SIZE", "QTY", "PRICE"])
    ws.append(["5000000000001", "Some Gin 70cl", 40, "70 cl", 100, 25.0])
    wb.save(p); return str(p)


def test_drinks_single_price_still_withheld(tmp_path):
    prods = _products(_build_drinks_no_basis(tmp_path))
    assert len(prods) == 1
    gin = prods[0]
    # per-piece resolution is gated OFF for drinks: no price is guessed, flagged
    assert gin.get("price_per_unit") in (None, 0)
    assert gin.get("price_per_case") in (None, 0)
    assert gin.get("needs_manual_review") is True


# ─────────────────── workstream C: decimal-scale price repair ────────────────
def test_bulldog_decimal_scale_repair():
    """Samuel RC-3: Bulldog Gin stored EUR 1095/bottle for EUR 10.95; the case
    price EUR 65.70 ÷ 6 corroborates 10.95. A ×100 decimal typo is repaired, not
    just flagged."""
    from core.openai_client import clean_product_data
    out = clean_product_data({
        "product_name": "Bulldog London Dry Gin 70cl", "brand": "Bulldog",
        "price_per_unit": 1095.0, "price_per_case": 65.70,
        "units_per_case": 6, "currency": "EUR"})
    assert out["price_per_unit"] == 10.95
    assert out["price_per_case"] == 65.7
    assert out.get("needs_manual_review") is True
    assert any("decimal-scale error" in f for f in (out.get("error_flags") or []))


def test_case_discount_not_mis_repaired():
    """A genuine case discount (ratio near 1, not a power of ten) must be
    preserved and flagged, never 'corrected'."""
    from core.openai_client import clean_product_data
    out = clean_product_data({
        "product_name": "Some Whisky 70cl", "price_per_unit": 12.00,
        "price_per_case": 64.20, "units_per_case": 6, "currency": "EUR"})
    assert out["price_per_unit"] == 12.00          # unchanged
    assert out["price_per_case"] == 64.20
    assert out.get("needs_manual_review") is True
    assert not any("decimal-scale error" in f for f in (out.get("error_flags") or []))
