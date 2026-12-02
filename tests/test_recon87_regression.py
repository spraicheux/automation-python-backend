"""recon87 regression guard (Samuel 2026-12-01, Northbridge NQ1201 WhatsApp blind test).

Six real extraction defects on a fresh circular whose wording the earlier passes did
not cover, plus two controls that must NOT change. Runs the REAL text-reconcile pass
sequence (the same `_rec.*` calls processor._reconcile_text_offer runs, minus the DB
re-save) over the actual source with the observed LLM-level extraction, so the fix is
exercised deterministically — no DB, no LLM, no network.

Correct extraction of clear information is asserted alongside the exclusion of the
genuinely ambiguous rows, which is what the blind test required.
"""
from core import offer_reconcile as _rec
from core import field_check as _fc

SRC = """NORTHBRIDGE QUAY EXPORTS BV
NQ1201 — 1 December 2026

Hi Samuel, today's availability below. Valid through 15 December 2026 unless a ticket gives a different date. Subject to unsold. Customs status is ticket-specific. All stocks below are ours except the item expressly labelled BUY REQUEST.

W01 — Alderwick Estuary Pils 330ml 5.0%, 24 loose cans/case. 71 cases, EUR 11.04/case, EXW Breda, T2.

W02 — Same Alderwick Estuary Pils 330ml 5.0%, but retail wrapped sixes: four six-packs in a case. 33 cases at EUR 2.82 per six-pack, EXW Breda, T2. Customer requires wrapped packs.

W06 — Dovewick Candle 190g, 3 inner boxes of 9 and 4 individual candles. GBP 6.60 each. FCA Hull. No outer case supplied.

W07 — Ternlight Garden Discovery Set, sealed gift set containing three 15ml fragrances. 13 sets available at EUR 23 per set, FCA Ghent. No trade outer case.

W08 — Rookmere Dry Gin 700ml 42%, packing six bottles/case. Balance 310. Desk figure GBP 4.90. Warehouse has not labelled the balance unit; commercial desk has not confirmed the price unit. Collection Antwerp, delivery term undecided.

W11 — Gorsehaven Rum 700ml 40%, six bottles/case. 18 cases. EUR 42 per case and EUR 8 per bottle, EXW Antwerp T2. Both numbers remain on the offer; price desk has not resolved the difference.

W13 — BUY REQUEST: Ironmere Cognac VS 700ml 40%. Looking for 100 cases, target EUR 15/bottle delivered Lyon. We have none for sale.

W15 — Mallowfen Soap 90g. USD 1.25 per bar FCA Hull. Balance 380, unit not entered on warehouse count sheet. Price unit is confirmed; stock unit is not.

W20 — Cedarhaven EDP 100ml TESTER, unboxed. 7 bottles, USD 27/bottle FCA Hull.

W21 — Cedarhaven EDP 100ml RETAIL BOXED, 11 bottles at USD 33/bottle FCA Hull.

W24 — Oakbarrow Dry Gin 700ml40%,6/case. 29 cases at EUR 55.80/case EXW Antwerp T2."""


def _mk(uid, **kw):
    base = dict(uid=uid, brand=None, product_name=None, product_type=None, units_per_case=None,
                quantity_case=None, quantity_bottles=None, quantity_pallets=None, quantity_ftl=None,
                quantity_unit=None, price_per_unit=None, price_per_case=None, price_per_unit_eur=None,
                price_per_case_eur=None, currency=None, incoterm=None, location=None,
                alcohol_percent=None, unit_volume_ml=None, product_reference=None, error_flags=[],
                commercial_conditions="", needs_manual_review=False,
                supplier_name="Northbridge Quay Exports BV")
    base.update(kw)
    return base


def _run(offers, src=SRC):
    r = _rec
    r.repair_case_prices_from_source(offers, src)
    r.fix_currency_from_source_line(offers, src)
    r.resolve_supplier_as_brand(offers, src)
    r.fix_filler_brand(offers, src)
    r.fix_mislabeled_product_reference(offers, src)
    r.assign_reference_from_source(offers, src)
    r.ground_prices_to_source_line(offers, src)
    r.fix_quantity_from_source(offers, src)
    r.recover_tab_table_fields(offers, src)
    r.fix_inner_box_from_text(offers, src)
    r.fix_inner_box_of_n(offers, src)
    r.recover_loose_pieces_qty(offers, src)
    r.recover_loose_bottles_addon(offers, src)
    r.recover_dual_tray_format(offers, src)
    r.fix_multipack_units(offers, src)
    r.reconcile_floor_list(offers, src)
    r.clear_currency_on_request(offers, src)
    r.capture_conditional_incoterm(offers, src)
    r.capture_ftl_quantity(offers, src)
    r.clear_unsourced_incoterm(offers, src)
    r.clear_unsourced_custom_status(offers, src)
    r.fix_disjunction_location(offers, src)
    r.fill_supplier_from_source(offers, src)
    r.apply_superseded_price(offers, src)
    r.honor_retail_unit_price(offers, src)
    r.flag_unconfirmed_basis_unit(offers, src)
    r.flag_no_available_stock(offers, src)
    r.flag_expired_offer(offers, src)
    r.flag_lot_total_conflict(offers, src)
    r.flag_unlabeled_quantity_balance(offers, src)
    r.fix_wrapped_pack_unit_price(offers, src)
    r.clear_contradictory_currency_flag(offers, src)
    r.flag_unstated_price_basis(offers, src)
    r.flag_absent_price_basis(offers, src)
    r.annotate_pack_format(offers, src)
    r.fold_distinct_pack_formats(offers, src)
    r.separate_load_capacity(offers, src)
    r.drop_buy_inquiry_rows(offers, src)
    r.drop_nonproduct_header_rows(offers, src)
    r.merge_same_stock_restatement(offers, src)
    r.merge_alt_delivery_lots(offers, src)
    r.collapse_identical_commercial_lines(offers)
    r.drop_summary_rows(offers)
    r.annotate_whole_lot(offers, src)
    r.capture_row_whole_lot(offers, src)
    r.recover_dropped_identity_tokens(offers, src)
    r.normalize_set_identity_fields(offers, src)
    r.resolve_same_as_reference(offers, src)
    r.capture_lead_time(offers, src)
    r.fill_document_supplier_and_date(offers, src)
    return offers


def _offers():
    return [
        _mk("W01", brand="Alderwick", product_name="Estuary Pils", units_per_case=24, quantity_case=71,
            price_per_unit=0.46, price_per_case=11.04, currency="EUR", incoterm="EXW", location="Breda",
            product_reference="W01", quantity_unit="cases"),
        _mk("W02", brand="Same", product_name="Alderwick Estuary Pils", units_per_case=6, quantity_case=33,
            price_per_unit=1.88, price_per_case=11.28, currency="EUR", incoterm="EXW", location="Breda",
            product_reference="W02", quantity_unit="cases"),
        _mk("W06", brand="Dovewick", product_name="Candle", price_per_unit=6.6, currency="GBP",
            incoterm="FCA", location="Hull", product_reference="W06"),
        _mk("W07", brand="Ternlight", product_name="Garden Discovery Set", quantity_case=13,
            price_per_unit=23, currency="EUR", incoterm="FCA", location="Ghent", product_reference="W07"),
        _mk("W08", brand="Rookmere", product_name="Dry Gin", units_per_case=6, quantity_case=310,
            price_per_unit=8, currency="GBP", incoterm="Not Found", location="Antwerp",
            product_reference="W08", quantity_unit="cases"),
        _mk("W11", brand="Gorsehaven", product_name="Rum", units_per_case=6, quantity_case=18,
            price_per_unit=8, price_per_case=42, currency="EUR", incoterm="EXW", location="Antwerp",
            product_reference="W11", quantity_unit="cases"),
        _mk("W15", brand="Mallowfen", product_name="Soap", product_type="soap", price_per_unit=1.25,
            currency="USD", incoterm="FCA", location="Hull", product_reference="W15"),
        _mk("W20", brand="Cedarhaven", product_name="Cedarhaven", quantity_bottles=7, price_per_unit=27,
            currency="USD", incoterm="FCA", location="Hull", product_reference="W20", quantity_unit="pieces"),
        # ref-less: the extractor dropped W21's ticket; qty 7 bled from W20; "11 bottles" read as pack
        _mk("W21x", brand="Cedarhaven", product_name="Cedarhaven", units_per_case=11, quantity_bottles=7,
            price_per_unit=33, price_per_case=363, currency="USD", incoterm="FCA", location="Hull",
            product_reference="", quantity_unit="pieces"),
        _mk("W24", brand="Oakbarrow", product_name="Dry Gin", units_per_case=6, quantity_case=29,
            price_per_unit=8, price_per_case=55.8, currency="EUR", incoterm="EXW", location="Antwerp",
            product_reference="W24", quantity_unit="cases"),
    ]


def _by(offers):
    d = {o.get("product_reference") or o["uid"]: o for o in offers}
    w21 = next((o for o in offers if o["brand"] == "Cedarhaven" and o.get("price_per_unit") == 33), None)
    if w21:
        d["W21"] = w21
    return d


def _flagtext(o):
    return " || ".join(str(f) for f in (o.get("error_flags") or [])) + " || " + str(o.get("commercial_conditions") or "")


def test_w02_wrapped_sixes_true_pack_and_percan_price_and_real_brand():
    o = _by(_run(_offers()))["W02"]
    assert o["brand"] == "Alderwick"                      # not the filler "Same"
    assert o["product_name"].lower().startswith("estuary")
    assert o["units_per_case"] == 24                      # four six-packs = 24 cans/case
    assert abs(o["price_per_case"] - 11.28) < 0.01
    assert abs(o["price_per_unit"] - 0.47) < 0.01         # per can, not per six-pack (1.88)
    assert "does not match unit" not in _flagtext(o).lower()


def test_w02_wrapped_offer_not_dropped_as_buy_inquiry():
    # "Customer requires wrapped packs" is a packaging stipulation on a SELL offer
    assert "W02" in {o.get("product_reference") for o in _run(_offers())}


def test_w06_inner_box_quantity_not_clobbered_by_trailing_count():
    # "3 inner boxes of 9 and 4 individual candles" = 31, NOT the trailing 4
    o = _by(_run(_offers()))["W06"]
    assert o.get("quantity_bottles") == 31
    assert abs(o.get("price_per_unit") - 6.6) < 0.01


def test_w07_gift_sets_counted_as_sets_not_cases():
    o = _by(_run(_offers()))["W07"]
    assert o.get("quantity_bottles") == 13
    assert not o.get("quantity_case")
    assert o.get("quantity_unit") == "sets"


def test_w08_quotes_real_desk_figure_not_bled_value():
    o = _by(_run(_offers()))["W08"]
    assert "4.9" in _flagtext(o)                          # GBP 4.90, the real desk figure
    assert "GBP 8" not in _flagtext(o)                    # the bled phantom is gone
    assert o.get("quantity_case") == 310                  # balance kept (unconfirmed unit)
    assert o.get("needs_manual_review") is True


def test_w15_per_bar_price_kept_and_balance_kept_as_unconfirmed():
    o = _by(_run(_offers()))["W15"]
    assert abs(o.get("price_per_unit") - 1.25) < 0.001    # price basis is confirmed (per bar)
    assert o.get("quantity_case") == 380                  # the 380 balance is NOT dropped
    assert o.get("quantity_unit") == "unconfirmed"        # only the STOCK unit is unconfirmed
    assert o.get("needs_manual_review") is True


def test_w21_loose_count_from_own_line_not_bled_neighbour():
    o = _by(_run(_offers()))["W21"]
    assert o.get("product_reference") == "W21"            # ticket assigned via set-difference
    assert o.get("quantity_bottles") == 11                # its own "11 bottles", not W20's 7
    assert not o.get("units_per_case")                    # "11 bottles" is not a case pack
    assert not o.get("price_per_case")                    # loose retail — no fabricated case price
    assert abs(o.get("price_per_unit") - 33) < 0.01


def test_w24_unit_price_derived_from_case_no_false_conflict():
    o = _by(_run(_offers()))["W24"]
    assert abs(o.get("price_per_unit") - 9.3) < 0.01      # 55.80 / 6, not the bled 8
    assert abs(o.get("price_per_case") - 55.8) < 0.01
    assert "does not match unit" not in _flagtext(o).lower()
    assert o.get("needs_manual_review") is False          # no real conflict → green


def test_control_w11_genuine_case_vs_bottle_conflict_preserved():
    o = _by(_run(_offers()))["W11"]
    # the source states BOTH "EUR 42 per case" AND "EUR 8 per bottle" → a real conflict
    assert abs(o.get("price_per_unit") - 8) < 0.01
    issues = _fc.check_field_accuracy([o])
    assert any("does not match unit" in i.lower() for i in issues)


def test_control_w20_tester_row_untouched():
    o = _by(_run(_offers()))["W20"]
    assert o.get("quantity_bottles") == 7
    assert abs(o.get("price_per_unit") - 27) < 0.01
    assert o.get("product_reference") == "W20"
