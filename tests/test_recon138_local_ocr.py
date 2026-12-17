"""recon138 — local-OCR line parser (Samuel round-11 §1). Tests the deterministic
parsing of OCR'd image-table lines into structured offers: full reference
preserved, rightmost decimal = price, volume never read as price, every row
flagged for review. The parser needs no Tesseract, so these run in CI; the
end-to-end OCR is validated on the real files locally (Tesseract-only)."""
from core.local_ocr import _parse_line, tesseract_available


def test_alcodis_line_preserves_full_reference():
    o = _parse_line("2.8743 LICOR LICOR 43 CHOCOLATE 0,70 Litros 16° (R) € 7,50")
    assert o is not None
    assert o["product_reference"] == "2.8743"          # FULL ref, not "8743"
    assert o["price_per_unit"] == 7.50
    assert o["currency"] == "EUR"
    assert o["needs_manual_review"] is True
    assert "LICOR 43 CHOCOLATE" in o["product_name"]
    assert not o["product_name"].endswith("€")


def test_dpmoet_line_qty_and_price():
    o = _parse_line("Dom Pérignon Rosé 2008 12,5% 0,75L 48 216.30")
    assert o["price_per_unit"] == 216.30               # not the 0,75 volume
    assert o["quantity_bottles"] == 48
    assert "Dom Pérignon Rosé 2008" in o["product_name"]
    assert o["needs_manual_review"] is True


def test_ocr_gap_price_rejoined_and_flagged():
    o = _parse_line("Moet Chandon Rose Grand Vintage 2016 12,5% 0,75L GB 96 57. 08")
    assert o["price_per_unit"] == 57.08
    assert o["quantity_bottles"] == 96
    assert any("OCR gap" in f for f in o["error_flags"])


def test_volume_only_and_header_lines_rejected():
    assert _parse_line("Dom Pérignon Blanc 2010 12,5% 0,75L") is None   # no price, only volume
    assert _parse_line("Popis Bottles EURO") is None                    # header
    assert _parse_line("   ") is None


def test_tesseract_available_returns_bool():
    assert isinstance(tesseract_available(), bool)
