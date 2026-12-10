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


# ── R5: E12 disjunction delivery → two co-equal legs, one shared lot ─────────
def test_e12_disjunction_two_legs(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    from core.xlsx_structured import extract_structured_products
    wb = openpyxl.Workbook(); ws = wb.active; ws.title = "Mixed"
    ws.append(["Ref", "Product", "Pack", "Condition", "Delivery",
               "Stock / availability", "Offer price EUR", "Price basis", "Valid until"])
    ws.append(["E12", "Harbor Loom Blended Whisky 70cl 40%", "6 bottles per case",
               "Retail sealed", "EXW Rotterdam or DAP Bordeaux",
               "Single parcel of 12 cases. Choose one delivery option for the same parcel. DAP Bordeaux EUR 156/case",
               "138", "per case EXW Rotterdam", ""])
    p = tmp_path / "E12.xlsx"; wb.save(p)
    legs = [r for r in (extract_structured_products(str(p)) or [])
            if "Harbor Loom" in r.get("product_name", "")]
    by_ic = {r.get("incoterm"): r for r in legs}
    assert set(by_ic) == {"EXW", "DAP"}                       # two legs
    assert by_ic["EXW"].get("price_per_case") == 138.0
    assert by_ic["DAP"].get("price_per_case") == 156.0
    assert by_ic["DAP"].get("location") == "Bordeaux"
    assert by_ic["EXW"].get("quantity_case") == 12.0          # one lot of 12
    assert by_ic["DAP"].get("quantity_case") == 12.0
    assert all("one stock pool" in (r.get("commercial_conditions") or "").lower() for r in legs)


# ── R7: a disjunction in ANOTHER row's text must not contaminate this row's
#       location ("Bordeaux Single" leaked from E12's "Single parcel") ────────
def test_r7_no_cross_row_location_contamination():
    from workers.processor import _apply_round4_shape_fixes
    e02 = {"incoterm": "DAP", "location": "Bordeaux",
           "_raw_row_text": "E02 Kestrel Wharf Dry Gin 70cl 43%, DAP Bordeaux, 20 cases physically free, 126 per case"}
    body = ("E02 Kestrel Wharf Dry Gin, DAP Bordeaux.\n"
            "E12 Harbor Loom Blended Whisky, EXW Rotterdam or DAP Bordeaux. "
            "Single parcel of 12 cases. DAP Bordeaux EUR 156/case")
    _apply_round4_shape_fixes(e02, body)
    assert e02["location"] == "Bordeaux"      # NOT "Bordeaux Single"


# ── R4: ref-completeness — a source ref with no imported row is surfaced ─────
def test_r4_source_ref_count():
    from workers.processor import _source_ref_tokens
    fb = ("Firth & Barrow Wholesale — FB1207\n"
          "W01 ...\nW02 ...\nW03 ...\nW07 ...\nW08 ...\nW09 Copper Inlet, no firm quote yet.")
    refs = _source_ref_tokens(fb)
    assert "W09" in refs and len(refs) == 6
    # a plain correction note carries no refs → no false completeness flag
    assert _source_ref_tokens("Correction to FB1207 W01 only. Replace its price.") == []


# ── Point 2 (2026-12-10): ref-LESS completeness — count priced offer lines in a
#    WhatsApp message that carries NO W01/E01 references, so a dropped PRICED line
#    is still detectable. ───────────────────────────────────────────────────────
def test_refless_completeness_counts_priced_lines():
    from core.completeness import estimate_text_source_rows
    # A realistic WhatsApp offer with NO numbered references, three priced lines.
    msg = ("Hi, this week from the floor:\n"
           "Grey Goose 70cl, 40 cases, EUR 112/case EXW Rotterdam.\n"
           "Bombay 70cl, 24 cases at 96 per case.\n"
           "Tanqueray 1L, 18 cases, € 150/case.\n"
           "Let me know, thanks.")
    est = estimate_text_source_rows(msg)
    assert est["count"] == 3                       # three priced lines, no refs
    assert est["confidence"] in ("medium", "high")
    # A chit-chat line with no price is not counted as an offer line.
    thin = estimate_text_source_rows("Hi, do you have any gin this week? call me on 0470...")
    assert thin["count"] == 0 or thin["confidence"] == "low"
