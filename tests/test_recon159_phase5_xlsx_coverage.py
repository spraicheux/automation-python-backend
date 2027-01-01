"""recon159 — spreadsheet coverage for Samuel review-3 points 2 & 3.

Point 2: PRICELISTOFFERS.xlsx (the real 747-line Premium Brands multi-currency
list) carries its availability / lead-time ("stock", "1 week", "2 weeks") in a
BLANK-header column, so the lead time was dropped (0/747). It is now mapped and
normalised ("In stock" / "N weeks").

Point 3: Ellesse Beer and Branda are structured price lists that returned 0 rows
because their price columns use the currency-over-basis form ("€/BTL", "€/CS",
"EXW LOE, EUR/cs") that the synonym table could not see.
"""
import openpyxl

from core.xlsx_structured import (extract_structured_products,
                                  _price_header_from_raw, _split_avail_customs)


def _wb(path, header, rows, start_row=1):
    wb = openpyxl.Workbook()
    ws = wb.active
    for j, h in enumerate(header, 1):
        ws.cell(row=start_row, column=j, value=h)
    for i, r in enumerate(rows, start_row + 1):
        for j, v in enumerate(r, 1):
            ws.cell(row=i, column=j, value=v)
    wb.save(path)
    return str(path)


# ── Point 3: currency-over-basis price headers ──
def test_price_header_from_raw():
    assert _price_header_from_raw("€/BTL") == "price_per_unit"
    assert _price_header_from_raw("€/CS") == "price_per_case"
    assert _price_header_from_raw("EUR/cs") == "price_per_case"
    assert _price_header_from_raw("EXW LOE, EUR/cs") == "price_per_case"
    assert _price_header_from_raw("$ / bottle") == "price_per_unit"
    assert _price_header_from_raw("BTL/CS") is None       # a count, not a price
    assert _price_header_from_raw("PRODUCT") is None


def test_ellesse_beer_layout(tmp_path):
    path = _wb(tmp_path / "ellesse.xlsx",
               [None, "PRODUCER", "BRAND / PRODUCT", "CL", "PACKAGING", "EAN",
                "ABV %", "PLATO °P", "BTL/CS", "€/BTL", "€/CS"],
               [[None, "Asahi Group", "Asahi Super Dry", 33, "Glass bottle",
                 "8008440249227", 5, 10.9, 24, 0.87, 20.9],
                [None, "Carlsberg", "Tuborg Green", 66, "Glass bottle",
                 "80059318", 5, 11, 15, 0.59, 8.85]])
    rows = extract_structured_products(path) or []
    assert len(rows) == 2, rows
    a = next(r for r in rows if "asahi" in (r.get("product_name") or "").lower())
    assert a.get("price_per_case") == 20.9
    assert round(a.get("price_per_unit"), 2) == 0.87
    assert a.get("units_per_case") == 24


def test_branda_layout(tmp_path):
    path = _wb(tmp_path / "branda.xlsx",
               ["Description", "REF/NRF", "GB", "CL", "BTL", "Alc, %", "D",
                "Quantity, cases", "EXW LOE, EUR/cs"],
               [["Ardbeg AN OA", "REF", "GB", 70, 6, 46.6, None, 52, 155],
                ["Jim Beam", "REF", None, 75, 12, 40, None, 700, 52.4]])
    rows = extract_structured_products(path) or []
    assert len(rows) == 2, rows
    j = next(r for r in rows if "jim beam" in (r.get("product_name") or "").lower())
    assert j.get("price_per_case") == 52.4
    assert j.get("units_per_case") == 12


# ── Point 2: Premium Brands multi-currency availability column ──
def test_premium_multicurrency_availability_leadtime(tmp_path):
    # Header: cases · product · bottl · cont · alch · details, then per-row
    # currency labels (Jpy/Usd/Euro <amt>) and a BLANK-header availability column.
    header = ["cases", "product", "bottl", "cont.", "alch", "details",
              "", "", "", "", "", "", "", ""]
    def row(cases, name, avail, eur):
        # … Jpy <amt> Usd <amt> Euro <amt> <availability> — availability sits in
        # the blank-header column immediately after the EUR amount (as in the file).
        return [cases, name, 6, 70, 40, "rf/cl", "Jpy", 7000, "Usd", 47,
                None, "Euro", eur, avail]
    path = _wb(tmp_path / "premium.xlsx", header,
               [row(165, "Aalborg Akvavit", "stock", 43.68),
                row(450, "Aberfeldy 12y", "1 week", 122.0),
                row(100, "Aberlour 12y", "2 week", 162.0)],
               start_row=4)
    rows = extract_structured_products(path) or []
    assert len(rows) == 3, [r.get("product_name") for r in rows]
    by = {r.get("product_name"): r for r in rows}
    aal = next(r for r in rows if "aalborg" in (r.get("product_name") or "").lower())
    assert aal.get("lead_time") == "In stock"
    abf = next(r for r in rows if "aberfeldy" in (r.get("product_name") or "").lower())
    assert abf.get("lead_time") == "1 week"
    abl = next(r for r in rows if "aberlour" in (r.get("product_name") or "").lower())
    assert abl.get("lead_time") == "2 weeks"
    assert all(r.get("price_per_case") for r in rows)


def test_split_avail_customs_plain_tokens():
    assert _split_avail_customs("stock") == ("In stock", None)
    assert _split_avail_customs("1 week") == ("1 week", None)
    assert _split_avail_customs("2 week") == ("2 weeks", None)
    assert _split_avail_customs("T2") == (None, "T2")       # plain tier untouched
