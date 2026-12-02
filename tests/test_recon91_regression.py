"""recon91 regression guard (Samuel 2026-12-03, Valehaven VH1201 residual pass).

recon90 brought the Excel reader to parity on identity + routing. These are the
per-ticket residuals that survived it — each one a case where the row was either
confidently WRONG (a fabricated or mis-based price, a dropped quantity, an
unflagged conflict/expiry/customs gap) or incomplete. All run the REAL
deterministic reader (extract_structured_products) on a synthetic workbook that
reproduces the three Valehaven dialects — no DB, no LLM, no network.

Residuals fixed (see core/xlsx_structured.py):
  C05  "EUR 12.00 goods per case" → price_per_CASE 12 (was per-unit 12 → the
       live pipeline then fabricated 24×12 = 288), + deposit note.
  B03  "Inner box: 7 candles" + "4 inners + 3 single candles" → 31 pieces (was 4).
  A07  "EUR 48/case … also confirms EUR 9 per bottle … no priority" → 48/6=8 ≠ 9,
       flagged (was silently green).
  B05  "Neither the balance unit nor the unit to which the amount applies has
       been confirmed" → amount as-quoted, per-unit blank, review (twin of W08).
  C10  "Previous quote EUR 48/case cancelled … replacement for the same parcel,
       not additional stock" → quantity 32 kept (the 'same parcel' de-dup rule
       was wrongly dropping it).
  B09  "Customs pending. No T1/T2 confirmation." → review.
  C09  "valid only through 30 November 2026. Not renewed" → expired, review.
  A02  price only in the note "EUR 2.94 per retail six-pack" → case 11.76, per-can
       0.49, review (was no price).
  A05  "Also DAP Lille at EUR 144/case … One parcel; take under either term" →
       co-equal EXW/DAP legs (the DAP leg was dropped).
  B06  bare Figure 6.48 + "the Figure column … is EUR per case" → 6.48/case.
  B04  "did not record the balance unit. Do not assume bars or cases" → review.
"""
import openpyxl

from core.xlsx_structured import extract_structured_products


def _products(file_path):
    res = extract_structured_products(file_path)
    return (res.get("products") if isinstance(res, dict) else res) or []


def _by_ref(products):
    # product_reference → list (A05 is a co-equal pool: two legs share the ref)
    out = {}
    for p in products:
        out.setdefault(p.get("product_reference"), []).append(p)
    return out


def _one(products, ref):
    rows = _by_ref(products).get(ref) or []
    assert rows, f"{ref} not extracted; refs={sorted(_by_ref(products))}"
    return rows[0]


def _build(tmp_path):
    p = tmp_path / "valehaven_residuals.xlsx"
    wb = openpyxl.Workbook()

    # Sheet 1: Dispatch dialect
    ws = wb.active
    ws.title = "Dispatch"
    ws.append(["VALEHAVEN / VH1201 / Dispatch", "", "", "", "", "", ""])
    ws.append(["Ticket", "Article", "Pack", "Balance", "Net EUR per case",
               "Delivery", "Desk note"])
    ws.append(["A02", "Alderwick Estuary Pils 330 ml 5.0%", "4 retail six-packs / case",
               "28 cases", None, "EXW Breda; T2",
               "EUR 2.94 per retail six-pack. Wrapped sixes; loose cans cannot replace this format."])
    ws.append(["A05", "Larchmere Crossing Whisky 700 ml 46%", "6 bottles / case",
               "11 cases + 4 loose bottles", 138, "EXW Ghent; T2",
               "Parcel LC801. Also DAP Lille at EUR 144/case (EUR 24 per loose bottle). "
               "EXW loose bottles EUR 23 each. One parcel; take under either term. Lead time 8 days."])
    ws.append(["A07", "Gorsehaven Rum 700 ml 40%", "6 bottles / case", "24 cases", 48,
               "EXW Antwerp; T2",
               "Supplier also confirms EUR 9 per bottle on this same offer. "
               "No priority between the two quotations."])

    # Sheet 2: Desk slips dialect
    ws2 = wb.create_sheet("Desk slips")
    ws2.append(["VALEHAVEN / VH1201 / Desk slips", "", "", "", "", "", ""])
    ws2.append(["Slip", "What is offered", "How it comes", "Held", "Figure",
                "Handover", "Desk clarification"])
    ws2.append(["B03", "Dovewick Candle 190 g", "Inner box: 7 candles; outer case unspecified",
                "4 inners + 3 single candles", "GBP 6.80 per candle", "FCA Hull",
                "All units are available."])
    ws2.append(["B04", "Mallowfen Soap 90 g", "Loose bars", "Balance 460",
                "USD 1.35 per bar", "FCA Hull",
                "The warehouse did not record the balance unit. Do not assume bars or cases for that count."])
    ws2.append(["B05", "Rookmere Dry Gin 700 ml 42%", "6 bottles per case", "Balance 285",
                "GBP 5.10", "Collection Antwerp",
                "Neither the balance unit nor the unit to which the amount applies has been "
                "confirmed. Delivery term also not agreed."])
    ws2.append(["B06", "Cinderreach Tonic 200 ml", "12 bottles / case", "22 cases", 6.48,
                "EXW Breda; T2",
                "The Figure column for this ticket is EUR per case. EUR 0.54 per bottle x12. "
                "This is a separate parcel from A12."])
    ws2.append(["B09", "Marshline Pale Ale 330 ml 4.8%", "24 cans / case", "37 cases",
                "EUR 12.00 per case", "EXW Breda",
                "Customs pending. No T1/T2 confirmation."])

    # Sheet 3: Late additions dialect
    ws3 = wb.create_sheet("Late additions")
    ws3.append(["VALEHAVEN / VH1201 / Late additions", "", "", "", "", "", ""])
    ws3.append(["Item", "Description", "Presentation", "Available", "Quotation",
                "Collection / delivery", "Instructions"])
    ws3.append(["C05", "Fernhaven Lager 330 ml 4.7%", "24 returnable bottles / case",
                "14 cases", "EUR 12.00 goods per case", "EXW Breda; T2",
                "Refundable container deposit EUR 3.60/case is additional. Goods EUR 0.50/bottle."])
    ws3.append(["C09", "Loomhaven Bitter 500 ml 4.1%", "12 bottles / case", "41 cases",
                "EUR 8.16 per case", "EXW Breda; T2",
                "Quote valid only through 30 November 2026. Not renewed, although transmitted "
                "with this circular."])
    ws3.append(["C10", "Oakbarrow Dry Gin 700 ml 40%", "6 bottles / case", "32 cases",
                "EUR 57 per case", "EXW Antwerp; T2",
                "Previous quote EUR 48/case cancelled. This EUR 57 quote is the replacement "
                "for the same parcel, not additional stock."])
    wb.save(p)
    return str(p)


# ── C05: "goods per case" is a CASE price, never a per-unit 12 (→ 288 fabricated) ─
def test_c05_goods_per_case_is_case_price_not_unit(tmp_path):
    o = _one(_products(_build(tmp_path)), "C05")
    assert o.get("price_per_case") == 12.0, o
    assert o.get("price_per_unit") in (None, 0.5), o   # per-unit never a bare 12
    # deposit surfaced separately, not folded into the goods price
    assert "deposit" in (o.get("commercial_conditions") or "").lower()


# ── B03: inner box of 7 + "4 inners + 3 single" = 31 pieces, per-candle price ───
def test_b03_inner_box_colon_form_expands_to_31(tmp_path):
    o = _one(_products(_build(tmp_path)), "B03")
    assert o.get("quantity_bottles") == 31.0, o
    assert o.get("quantity_unit") == "pieces"
    assert o.get("price_per_unit") == 6.8
    assert not o.get("quantity_case")


# ── A07: case 48 ÷ 6 = 8 ≠ stated 9/bottle → flagged, not silently green ────────
def test_a07_dual_quotation_conflict_flagged(tmp_path):
    o = _one(_products(_build(tmp_path)), "A07")
    assert o.get("price_per_case") == 48.0
    assert o.get("needs_manual_review") is True, o
    assert any("two quotations" in str(f).lower() or "9/bottle" in str(f)
               for f in (o.get("error_flags") or [])), o.get("error_flags")


# ── B05: basis + balance unit both disclaimed → as-quoted, blank, review ────────
def test_b05_basis_unconfirmed_amount_as_quoted(tmp_path):
    o = _one(_products(_build(tmp_path)), "B05")
    assert o.get("price_per_case") is None and o.get("price_per_unit") is None, o
    assert o.get("needs_manual_review") is True
    # the 5.10 is kept visible as-quoted, not dropped
    assert "5.1" in (o.get("commercial_conditions") or "")
    # the balance figure survives, only the unit is flagged unconfirmed
    assert (o.get("quantity_case") or o.get("quantity_bottles")) == 285.0


# ── C10: a superseded-PRICE note must not drop the 32-case balance ──────────────
def test_c10_replacement_price_keeps_quantity(tmp_path):
    o = _one(_products(_build(tmp_path)), "C10")
    assert o.get("quantity_case") == 32.0, o
    assert o.get("price_per_case") == 57.0


# ── B09: customs pending / no T1-T2 → review ────────────────────────────────────
def test_b09_customs_pending_flagged(tmp_path):
    o = _one(_products(_build(tmp_path)), "B09")
    assert o.get("needs_manual_review") is True, o
    assert any("customs" in str(f).lower() for f in (o.get("error_flags") or []))


# ── C09: "valid only through 30 Nov. Not renewed" → expired, review ─────────────
def test_c09_valid_through_not_renewed_is_expired(tmp_path):
    o = _one(_products(_build(tmp_path)), "C09")
    assert o.get("needs_manual_review") is True, o
    assert any("expired" in str(f).lower() for f in (o.get("error_flags") or []))
    assert o.get("valid_until") == "2026-11-30"


# ── A02: price lives in the note (per six-pack) → case 11.76, per-can 0.49 ───────
def test_a02_six_pack_price_from_note(tmp_path):
    o = _one(_products(_build(tmp_path)), "A02")
    assert o.get("price_per_case") == 11.76, o
    assert abs((o.get("price_per_unit") or 0) - 0.49) < 0.01
    assert o.get("units_per_case") == 24.0        # total cans, consistent per-can
    assert o.get("needs_manual_review") is True


# ── A05: "Also DAP Lille … one parcel, either term" → co-equal EXW + DAP legs ────
def test_a05_dual_delivery_leg_emitted(tmp_path):
    legs = _by_ref(_products(_build(tmp_path))).get("A05") or []
    incs = {(l.get("incoterm") or "").upper(): l for l in legs}
    assert set(incs) == {"EXW", "DAP"}, [l.get("incoterm") for l in legs]
    assert incs["EXW"]["price_per_case"] == 138.0
    assert incs["DAP"]["price_per_case"] == 144.0
    # same pool, counted once
    assert all("one stock pool" in (l.get("commercial_conditions") or "").lower()
               for l in legs)


# ── B06: bare Figure resolved by its own note "Figure column … is EUR per case" ──
def test_b06_figure_resolved_as_case_price(tmp_path):
    o = _one(_products(_build(tmp_path)), "B06")
    assert o.get("price_per_case") == 6.48, o
    assert o.get("currency") == "EUR"
    assert not o.get("needs_manual_review")   # basis now confirmed by the note


# ── B04: "did not record the balance unit. Do not assume bars or cases" → review ─
def test_b04_balance_unit_unconfirmed_flagged(tmp_path):
    o = _one(_products(_build(tmp_path)), "B04")
    assert o.get("needs_manual_review") is True, o
    assert o.get("price_per_unit") == 1.35          # per-bar price is clear, kept
    assert "not stated" in (o.get("quantity_unit") or "").lower()
