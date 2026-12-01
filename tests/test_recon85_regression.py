"""Regression tests for Samuel's recon85 round — the five field corrections, each
locked at the function level so the RULE is guarded, not a phrasing. Every case uses
products/wording distinct from the files that exposed the bug.

Fixes under test (all general pipeline code, no per-file special-casing):
  1. An explicit 0.0% ABV is a CONFIRMED value, preserved into the SKU key (A04) —
     clean_product_data used to drop it because 0.0 == 0.
  2. A stated delivery lead time lands in the structured lead_time FIELD (A10/B08/C05),
     and on the text path too (W08) — not only in the conditions text.
  3. A retained as-quoted amount (price stated, basis unconfirmed) is NOT also labelled
     "no price stated in source" (A06).
  4. An unlabelled stock balance keeps the figure and says so — never "quantity left
     blank" when the number is retained (W05).
  5. A row whose own line says it expired sheds the header-validity resolution note so
     it cannot still cite the generic 4-December date (B09/W22).
"""
import os
import tempfile

from openpyxl import Workbook

from core.openai_client import clean_product_data
from core.xlsx_structured import extract_structured_products
from core.normalization import sku_identity
import core.offer_reconcile as rec


# ── 1: explicit 0.0% ABV is preserved and splits identity ───────────────────────
def test_zero_abv_preserved_in_clean():
    for v in (0.0, 0, "0", "0.0"):
        out = clean_product_data({"product_name": "Harbor NA Pilsner", "alcohol_percent": v,
                                  "price_per_case": 8.0, "quantity_case": 10})
        assert out["alcohol_percent"] == 0.0, f"0% ABV dropped for input {v!r}"
    # a genuinely absent value still reads as missing, and a real strength survives
    assert clean_product_data({"product_name": "X", "alcohol_percent": None})["alcohol_percent"] is None
    assert clean_product_data({"product_name": "X", "alcohol_percent": 5.0})["alcohol_percent"] == 5.0


def test_zero_abv_splits_sku_from_full_strength():
    k = dict(brand="Harbor", product_name="Pilsner", unit_volume_ml=330,
             units_per_case=24, category_slug="wines_spirits")
    assert sku_identity(alcohol_percent=0.0, **k) != sku_identity(alcohol_percent=5.0, **k)
    assert "|0.0|" in sku_identity(alcohol_percent=0.0, **k)


# ── 2: lead time → structured FIELD (and text path) ─────────────────────────────
def _wb(path):
    wb = Workbook(); ws = wb.active; ws.title = "Desk"
    ws.append(["HARBOR TRADING BV", "Circular HB-01", "2026-11-26"])
    ws.append(["Ref. / lot", "Description", "Packing", "Warehouse position",
               "Quotation", "Delivery", "Desk notes"])
    ws.append(["L01", "Harbor Pilsner 330 ml 0.0%", "24 × 330 ml", "37 cases",
               "EUR 8.16 / case", "EXW Breda", "Alcohol-free"])
    ws.append(["L02", "Harbor Pilsner 330 ml 5.0%", "24 × 330 ml", "40 cases",
               "EUR 10.56 / case", "EXW Breda", "Lead time 9 days"])
    wb.save(path)


def _rows():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "harbor.xlsx")
        _wb(p)
        return {r.get("product_reference"): r for r in (extract_structured_products(p) or [])}


def test_structured_lead_time_field_populated():
    r = _rows()
    lt = str((r.get("L02") or {}).get("lead_time") or "").strip().lower()
    assert lt not in ("", "not found", "none"), f"lead_time field not set: {lt!r}"
    assert "9" in lt and "day" in lt


def test_structured_zero_abv_from_name():
    r = _rows()
    assert (r.get("L01") or {}).get("alcohol_percent") == 0.0
    assert (r.get("L02") or {}).get("alcohol_percent") == 5.0


def test_text_path_lead_time_field():
    o = {"brand": "Rowan", "product_name": "Ferry Whisky", "price_per_case": 138.0,
         "currency": "EUR", "uid": "a10"}
    rec.capture_lead_time([o], "Rowan Ferry Whisky, 13 cases, EUR 138/case, DAP Lille. "
                                "Lead time 9 days.")
    assert "9" in str(o.get("lead_time") or ""), f"lead_time field not set: {o.get('lead_time')!r}"
    assert "lead time" in (o.get("commercial_conditions") or "").lower()


# ── 3: retained as-quoted amount is not "no price stated" ───────────────────────
def test_as_quoted_amount_not_labelled_no_price():
    from workers.processor import is_valid_offer
    a06 = {"product_name": "Orchard Gin", "brand": "Slate", "price_per_case": None,
           "price_per_unit": None, "currency": "GBP", "quantity_case": 22.0,
           "product_reference": "A06",
           "commercial_conditions": "as quoted: GBP 72 (price basis unconfirmed — "
                                     "per bottle or per case not stated)",
           "error_flags": ["price basis unconfirmed — amount kept as quoted, per-unit "
                           "left blank; confirm the basis against the source"]}
    assert is_valid_offer(a06) is True
    assert not any("no price stated" in str(f).lower() for f in a06.get("error_flags") or [])
    assert a06.get("needs_manual_review") is True


def test_priceless_row_without_quote_still_flagged():
    # control: a row with no price AND no as-quoted amount DOES get the label —
    # the fix narrowed the label, it did not remove it.
    from workers.processor import is_valid_offer
    plain = {"product_name": "Mystery Vodka", "brand": "Acme", "price_per_case": None,
             "price_per_unit": None, "currency": "EUR", "quantity_case": 10.0,
             "product_reference": "Z01", "error_flags": []}
    assert is_valid_offer(plain) is True
    assert any("no price stated" in str(f).lower() for f in plain.get("error_flags") or [])


# ── 4: unlabelled balance keeps the figure, never "quantity left blank" ─────────
def test_unlabelled_balance_note_cites_the_number():
    o = {"brand": "Slate", "product_name": "Orchard Gin", "currency": "GBP",
         "price_per_unit": 4.20, "uid": "w05"}
    src = ("Slate Orchard Gin — warehouse balance 275, GBP 4.20, EXW Antwerp; "
           "warehouse did not label the unit, no unit label.")
    rec.flag_unlabeled_quantity_balance([o], src)
    assert o.get("quantity_case") == 275.0
    assert o.get("quantity_unit") == "unconfirmed"
    flags = " | ".join(str(f) for f in (o.get("error_flags") or []))
    assert "quantity left blank" not in flags.lower()
    assert "275" in flags
    assert o.get("needs_manual_review") is True


# ── 5: expired row sheds the stale header-validity note ─────────────────────────
def test_expired_row_drops_stale_validity_flag():
    o = {"brand": "Hearth", "product_name": "Fen Gin", "price_per_case": 75.0,
         "currency": "EUR", "valid_until": "2026-12-04", "uid": "b09",
         "error_flags": ["validity '4 December 2026' resolved to 2026-12-04 "
                         "(explicit date stated in the offer)"]}
    src = ("Hearth Fen Gin, 29 cases, EUR 75/case, EXW Breda. "
           "This quote expired 25 November 2026. No renewal.")
    rec.flag_expired_offer([o], src)
    assert o.get("valid_until") == "2026-11-25"
    assert o.get("needs_manual_review") is True
    flags = [str(f).lower() for f in (o.get("error_flags") or [])]
    assert not any(f.lstrip().startswith("validity '") for f in flags), \
        f"stale validity-resolution note survived: {o.get('error_flags')}"
    assert any("expired" in f for f in flags)
