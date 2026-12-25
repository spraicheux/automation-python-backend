"""recon153 — PDF-text email-offer extraction accuracy (Samuel 2026-12-25 review).

Independent testing found the PDF-text parser scoring non-offers as offers:
  #1 Standout (Akay): 7 rows named "was" (old promo prices) + a "Minimum order" row;
  #2 Week 51: the "2" from the "T2" customs tag read as the price (real €167 lost);
  #3 Whisky Specials: 19 of 20 (Glenmorangie missed), supplier not taken from header.
These tests lock in the corrected, deterministic ($0) behaviour on synthetic text
that mirrors each real format (the client files are confidential, not in the repo).
"""
from core.local_ocr import (extract_priced_text_offers, extract_akay_offer_blocks,
                            extract_priced_text_blocks, _supplier_from_text)


AKAY = """De: AKAY offers@akay.ie
Objet: Standout spirits deals today
1
Price drop
Jim Beam White 12/75cl/40
T1, EXW Loendersloot
Price down 10%
Available: 5,000 cases (60,000 btl)
USD 4.55/btl
USD 54.60/case (12)
was USD 5.08/btl
Minimum order EUR 15,000 (lines from the same warehouse can be mixed).
Kind regards
Akay Ireland Ltd
"""


def test_akay_block_real_price_not_was_or_moq():
    offers = extract_priced_text_offers(AKAY)
    names = [o["product_name"] for o in offers]
    assert "Jim Beam White" in names
    assert "was" not in names and "Minimum order" not in names
    jb = next(o for o in offers if o["product_name"] == "Jim Beam White")
    assert jb["price_per_unit"] == 4.55           # real per-bottle, not the 5.08 "was"
    assert jb["price_per_case"] == 54.60
    assert jb["currency"] == "USD"
    assert jb["custom_status"] == "T1"
    assert jb.get("needs_manual_review") is True


def test_akay_minimum_order_line_is_not_an_offer():
    # the "Minimum order EUR 15,000" footer must never become a €15 product
    assert all(o["product_name"] != "Minimum order" for o in extract_priced_text_offers(AKAY))
    assert all(round(float(o.get("price_per_unit") or 0), 2) != 15.0
               or o["product_name"] != "Minimum order"
               for o in extract_priced_text_offers(AKAY))


def test_t2_customs_digit_not_read_as_price():
    text = ("De: Paul Judd paul@psatrading.co.uk\n"
            "Johnnie Walker Black 12 x 1 Ltr x 40% T2 € 167.00\n"
            "1200 cases available ex Loendersloot\n"
            "PSA Trading Ltd\n")
    offers = extract_priced_text_offers(text)
    jw = next(o for o in offers if o["product_name"].startswith("Johnnie Walker Black"))
    assert jw["price_per_unit"] == 167.00          # not 2.0 from "T2"
    assert jw["product_name"] == "Johnnie Walker Black"


def test_martini_variant_borrows_base_name():
    text = ("De: Paul Judd paul@psatrading.co.uk\n"
            "Martini 12 x 1 Ltr x 15% T2\n"
            "3 Loads available Rosso € 31.50\n"
            "2 loads available Bianco € 31.50\n"
            "PSA Trading Ltd\n")
    names = {o["product_name"] for o in extract_priced_text_offers(text)}
    assert "Martini Rosso" in names and "Martini Bianco" in names


def test_glenmorangie_inverted_block_recovered():
    # name + stock + €btl + €case sit ABOVE the pack/size/abv + T1 anchor
    text = ("Glenmorangie 12yo The\nAccord\n420\n€ 21,90\n€ 131,40\n\n"
            "6/100/43  GBX REF T1\nExworks Loendersloot\nLeadtime: On Stock\n")
    blocks = extract_priced_text_blocks(text)
    g = next(b for b in blocks if "Glenmorangie" in b["product_name"])
    assert g["price_per_unit"] == 21.90
    assert g["price_per_case"] == 131.40


def test_beer_stock_euro_case_label_names_the_product():
    text = ("De: ROHIN INSIGHT UP TRADING LLC rohin@insightuptrading.com\n"
            "Stella Artois 4x6x330ml Bottles 5%\n"
            "1764cases/load\nBelgium Origin\n"
            "Price- 11.75 euro/case\nBBD- 04/2026\nEx-Loendersloot (Ready stock)\n")
    offers = extract_priced_text_offers(text)
    sa = next(o for o in offers if o["product_name"] == "Stella Artois")
    assert sa["price_per_case"] == 11.75
    assert sa["currency"] == "EUR"
    # must NOT be named after an attribute line
    assert all(o["product_name"] not in ("Belgium Origin", "Price") for o in offers)


def test_supplier_from_signature_and_from_header():
    assert _supplier_from_text("De: X\nbody\nAkay Ireland Ltd\n") == "Akay Ireland Ltd"
    assert _supplier_from_text("De: JVH Global info@jvh-global.com\nbody\n") == "JVH Global"
    # a personal From with a company signature → the company wins
    assert _supplier_from_text("De: Paul Judd paul@psatrading.co.uk\nx\nPSA Trading Ltd\n") \
        == "PSA Trading Ltd"
    # a generic mailbox with no company anywhere → no invented supplier
    assert _supplier_from_text("De: someone random@gmail.com\njust text\n") is None


def test_supplier_attached_to_rows_and_flagged():
    offers = extract_priced_text_offers(AKAY)
    assert offers and all(o.get("supplier_name") == "Akay Ireland Ltd" for o in offers)
    assert any("header/signature" in f for o in offers for f in o.get("error_flags", []))
