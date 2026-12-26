"""recon157 — commercial-field capture on the PDF-text offer path
(Samuel 2026-12-25 review, point 4 generalised to the free-text PDFs).

Independent testing confirmed the three named price bugs were fixed (recon153),
but the surrounding commercial information a buyer needs — customs tier,
available quantity, delivery terms and lead time — was being dropped on the
free-text PDF offers even though it is plainly stated in the document:

  • Week 51 (one-line offers): the "T2" tier, the "1200 cases available" quantity
    and the "ex Loendersloot" delivery sat on/next to the line but were lost.
  • Whisky Specials (multi-line blocks): the "Leadtime: On Stock / 5-10 Days"
    line and the written-out "Exworks Loendersloot" delivery were lost.

Samuel's principle: a populated price field alone is not a complete offer. These
tests lock the capture in. Every row stays review-gated; nothing is invented.
"""
from core.local_ocr import (extract_priced_text_offers, extract_priced_text_blocks,
                            _lead_time_value, _delivery_from)


# ── Week 51 (PSA Trading) — one-line offers with a trailing availability line ──
WEEK51 = """De: Paul Judd paul@psatrading.co.uk
Objet: Week 51

Please see below some of this week's offers
Johnnie Walker Black 12 x 1 Ltr x 40% T2 € 167.00
1200 cases available ex Loendersloot
Johnnie Walker Black Label 24 x 20cl x 40% T2 € 77.80
250 cases available ex Loendersloot
Grey Goose 6 x 1 Ltr x 40% T2 US$ 105.00
400 cases available ex Loendersloot
"""


def _by_name(offers, needle):
    nl = needle.lower()
    for o in offers:                       # prefer an exact (case-insensitive) match
        if (o.get("product_name") or "").lower() == nl:
            return o
    for o in offers:                       # else first substring match
        if nl in (o.get("product_name") or "").lower():
            return o
    raise AssertionError(f"no offer matching {needle!r} in {[o.get('product_name') for o in offers]}")


def test_week51_price_not_the_customs_digit():
    """Guard (recon153): the 2 of 'T2' is never the price."""
    jw = _by_name(extract_priced_text_offers(WEEK51), "Johnnie Walker Black")
    assert jw["price_per_unit"] == 167.0
    jwbl = _by_name(extract_priced_text_offers(WEEK51), "Johnnie Walker Black Label")
    assert jwbl["price_per_unit"] == 77.8


def test_week51_customs_tier_captured():
    for o in extract_priced_text_offers(WEEK51):
        assert o.get("custom_status") == "T2", o.get("product_name")


def test_week51_quantity_from_trailing_line():
    offers = extract_priced_text_offers(WEEK51)
    assert _by_name(offers, "Johnnie Walker Black")["quantity_case"] == 1200
    assert _by_name(offers, "Johnnie Walker Black Label")["quantity_case"] == 250
    assert _by_name(offers, "Grey Goose")["quantity_case"] == 400


def test_week51_delivery_from_trailing_line():
    jw = _by_name(extract_priced_text_offers(WEEK51), "Johnnie Walker Black")
    assert jw.get("incoterm") == "EXW"
    assert (jw.get("location") or "").lower() == "loendersloot"


def test_week51_trailing_line_not_stolen_from_next_offer():
    """Each offer keeps its OWN trailing quantity — the 250 for JW Black Label is
    not misattributed to JW Black (which must keep 1200)."""
    offers = extract_priced_text_offers(WEEK51)
    assert _by_name(offers, "Johnnie Walker Black")["quantity_case"] == 1200
    assert _by_name(offers, "Johnnie Walker Black Label")["quantity_case"] == 250


# ── Whisky Specials (JVH Global) — multi-line blocks with Leadtime + Exworks ──
WHISKY = """De: JVH Global info@jvh-global.com
Objet: WHISKY SPECIALS

PRODUCT
CASES
Aberfeldy 12yo
6/70/40  GBX REF T2
Exworks Loendersloot
Leadtime: On Stock
360
€ 18,90
€ 113,40
Dimple Golden Selection
6/70/40  REF T2
DAP Loendersloot
Leadtime: 5-10 Days
1260
€ 10,55
€ 63,30
"""


def test_whisky_leadtime_on_stock_captured():
    ab = _by_name(extract_priced_text_blocks(WHISKY), "Aberfeldy")
    assert ab.get("lead_time") == "On Stock"
    assert ab["price_per_unit"] == 18.9


def test_whisky_leadtime_range_days_captured():
    di = _by_name(extract_priced_text_blocks(WHISKY), "Dimple")
    assert di.get("lead_time") == "5-10 Days"


def test_whisky_exworks_written_out_is_delivery():
    ab = _by_name(extract_priced_text_blocks(WHISKY), "Aberfeldy")
    assert ab.get("incoterm") == "EXW"
    assert (ab.get("location") or "").lower() == "loendersloot"


def test_whisky_dap_code_delivery_still_works():
    di = _by_name(extract_priced_text_blocks(WHISKY), "Dimple")
    assert di.get("incoterm") == "DAP"
    assert (di.get("location") or "").lower() == "loendersloot"


# ── helper units ──
def test_lead_time_value_strips_label():
    assert _lead_time_value("Leadtime: On Stock") == "On Stock"
    assert _lead_time_value("Lead time - 5-10 Days") == "5-10 Days"
    assert _lead_time_value("not a lead line") is None


def test_delivery_from_recognises_exworks_and_codes():
    assert _delivery_from("Exworks Loendersloot") == ("EXW", "Loendersloot")
    assert _delivery_from("DAP Loendersloot") == ("DAP", "Loendersloot")
    # a bare "ex <word>" in prose is deliberately NOT a delivery term here
    assert _delivery_from("available ex stock soon") == (None, None)
