"""recon154 — availability / lead-time / customs capture + persistence
(Samuel 2026-12-25 review-2 §4).

Independent testing (PREMIUM BRANDS "PRICELIST OFFERS") found the "Available"
column — a two-row header "Available" / "T2-T1" whose cells read "stock/T2",
"1 week/T2", "2 weeks/T1" — stored WHOLE in custom_status, so:
  * lead_time stayed None (the 1-7 week delay was invisible in its own field);
  * the peer-group key (which includes custom_status) was split, so an in-stock
    T2 line and a 1-week T2 line of the SAME product no longer compared as the
    same customs class.
These tests lock in the deterministic ($0) split: the availability / lead-time
goes to lead_time ("In stock" / "N weeks"), custom_status is reduced to the bare
tier, and an ordinary "T2" / "duty paid" custom_status is left untouched. The
end-to-end case builds a tiny workbook with the real two-row header so the fix is
exercised through the production reader, not just the helper.
"""
import os
import tempfile

from openpyxl import Workbook

from core.xlsx_structured import _split_avail_customs, extract_structured_products


# ── unit: the splitter ──────────────────────────────────────────────────────
def test_split_stock_tier():
    assert _split_avail_customs("stock/T2") == ("In stock", "T2")


def test_split_one_week_tier():
    assert _split_avail_customs("1 week/T2") == ("1 week", "T2")


def test_split_multi_week_tier():
    # the full 1-7 week range Samuel described, and T1
    assert _split_avail_customs("2 weeks/T1") == ("2 weeks", "T1")
    assert _split_avail_customs("7 week/T2") == ("7 weeks", "T2")


def test_split_stock_without_tier():
    # a bare "stock" cell → availability only, no customs tier
    assert _split_avail_customs("stock") == ("In stock", None)


def test_plain_customs_value_is_left_untouched():
    # a normal customs cell carries NO availability/lead-time signal → lead_time
    # None, so the caller keeps the existing custom_status unchanged.
    assert _split_avail_customs("T2") == (None, "T2")
    assert _split_avail_customs("duty paid") == (None, None)
    assert _split_avail_customs("clean") == (None, None)


# ── end-to-end: through the two-row-header reader ─────────────────────────────
def _premium_brands_like_workbook(path):
    wb = Workbook()
    ws = wb.active
    ws.title = "Blad1"
    ws.append(["", "", "PREMIUM BRANDS B.V."])
    ws.append(["2026-12-01"])
    # two-row merged header: row1 labels, row2 sub-labels
    ws.append(["", "Cases", "Product", "bottle", "content", "alc.vol",
               "details", "Euro", "Case", "Bottle", "Available", "Ex Bonded"])
    ws.append(["", "", "", "", "", "", "", "", "Price", "Price", "T2/T1", "Warehouse"])
    # same product, two availability states, same customs tier
    ws.append([29, "cases", "Aberfeldy 12y Goldbar", 6, 70, 40, "rf/cl",
               "Euro", 111, 18.5, "stock/T2", "Loendersloot"])
    ws.append([250, "cases", "Aberfeldy 12y Goldbar", 6, 70, 40, "rf/cl",
               "Euro", 111, 18.5, "1 week/T2", "Loendersloot"])
    # a T1 lead-time line
    ws.append([5, "cases", "Nikka From The Barrel", 6, 50, 51.4, "rf/cl",
               "Euro", 300, 50, "2 weeks/T1", "Loendersloot"])
    wb.save(path)


def test_two_row_header_splits_availability_and_customs():
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "pb.xlsx")
        _premium_brands_like_workbook(f)
        prods = extract_structured_products(f)

    by_lead = {}
    for p in prods:
        by_lead.setdefault((p.get("product_name"), p.get("lead_time")), p)

    ab_stock = by_lead[("Aberfeldy 12y Goldbar", "In stock")]
    ab_week = by_lead[("Aberfeldy 12y Goldbar", "1 week")]
    nikka = by_lead[("Nikka From The Barrel", "2 weeks")]

    # lead time lifted into its own field …
    assert ab_stock["lead_time"] == "In stock"
    assert ab_week["lead_time"] == "1 week"
    assert nikka["lead_time"] == "2 weeks"

    # … customs reduced to the bare tier, so the two Aberfeldy lines share a
    # customs class and differ only by lead time (they compare as one SKU).
    assert ab_stock["custom_status"] == "T2"
    assert ab_week["custom_status"] == "T2"
    assert nikka["custom_status"] == "T1"

    # delivery (warehouse) and quantity still captured
    assert ab_stock["location"] == "Loendersloot"
    assert ab_stock["quantity_case"] == 29
    assert ab_week["quantity_case"] == 250
