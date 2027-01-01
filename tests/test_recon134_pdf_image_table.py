"""recon134 regression guard — Samuel round-7 §3 (image-table PDFs).

Alcodis Special Offers.pdf (12 priced lines) and DP Moet old vintages.pdf (7
lines) carry their offers inside EMBEDDED IMAGE tables that a text/PDF reader
cannot see, so they extracted 0 rows and were wrongly classified as containing
no offers. A PDF that yields no text offers but holds embedded image(s) must be
flagged "completeness unverified — needs review", never reported as empty.

These tests build minimal PDFs in-memory (no large fixtures) and mock the
OpenAI client, so they run offline with no network and no cost.
"""
import io
import os
import sys
import json
import asyncio
import pathlib
from unittest.mock import AsyncMock, MagicMock

import pytest  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
os.environ.setdefault("OPENAI_API_KEY", "sk-test-not-used-in-unit-tests")
os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import pypdf  # noqa: E402
from pypdf.generic import (DictionaryObject, NameObject, NumberObject,  # noqa: E402
                           DecodedStreamObject)

import core.openai_client as oc  # noqa: E402


@pytest.fixture(autouse=True)
def _authorise_ai(monkeypatch):
    """These tests drive the LLM / completeness path with a MOCKED client, so the
    safe-default AI gate (recon158) must be authorised for the mocked call to be
    reached. No real spend — the client is mocked. The OCR-first tests still assert
    the LLM is never called, which authorisation does not change."""
    monkeypatch.setenv("AI_FALLBACK_AUTHORISED", "1")


def _make_pdf_bytes(with_image: bool, w_px: int = 400, h_px: int = 400) -> bytes:
    """A one-page PDF; optionally with an embedded image XObject (default
    400x400 = table-sized) and no text. Pass small dims (e.g. 48x48) to simulate
    a decorative logo that must NOT trigger a completeness alert."""
    w = pypdf.PdfWriter()
    w.add_blank_page(width=200, height=200)
    if with_image:
        img = DecodedStreamObject()
        img.set_data(b"\x00" * 16)
        img[NameObject("/Type")] = NameObject("/XObject")
        img[NameObject("/Subtype")] = NameObject("/Image")
        img[NameObject("/Width")] = NumberObject(w_px)
        img[NameObject("/Height")] = NumberObject(h_px)
        img[NameObject("/ColorSpace")] = NameObject("/DeviceRGB")
        img[NameObject("/BitsPerComponent")] = NumberObject(8)
        ref = w._add_object(img)
        res = w.pages[0].get("/Resources")
        xobj = DictionaryObject()
        xobj[NameObject("/Im0")] = ref
        res[NameObject("/XObject")] = xobj
    buf = io.BytesIO()
    w.write(buf)
    return buf.getvalue()


def _write_pdf(tmp_path, with_image: bool) -> str:
    p = tmp_path / ("image.pdf" if with_image else "text.pdf")
    p.write_bytes(_make_pdf_bytes(with_image))
    return str(p)


def _resp(content):
    r = MagicMock()
    r.choices = [MagicMock()]
    r.choices[0].message.content = content
    r.choices[0].finish_reason = "stop"
    return r


def test_embedded_image_count_detects_images(tmp_path):
    with_img = pypdf.PdfReader(_write_pdf(tmp_path, True))
    no_img = pypdf.PdfReader(_write_pdf(tmp_path, False))
    assert oc._pdf_embedded_image_count(with_img) >= 1
    assert oc._pdf_embedded_image_count(no_img) == 0


def test_small_logo_not_counted(tmp_path):
    """Samuel round-9 §3 — a decorative logo / signature (small image) must NOT
    count as a data table, so it raises no false completeness-review alert."""
    p = tmp_path / "logo.pdf"
    p.write_bytes(_make_pdf_bytes(True, w_px=48, h_px=48))   # 2,304 px — a logo
    assert oc._pdf_embedded_image_count(pypdf.PdfReader(str(p))) == 0
    p2 = tmp_path / "table.pdf"
    p2.write_bytes(_make_pdf_bytes(True, w_px=400, h_px=400))  # 160k px — a table
    assert oc._pdf_embedded_image_count(pypdf.PdfReader(str(p2))) == 1


def test_pdf_with_image_table_flags_completeness_unverified(tmp_path):
    # The LLM sees (near-)empty text and returns no products — exactly what
    # happens when the offers live only in an embedded image table.
    oc.client.chat.completions.create = AsyncMock(
        side_effect=lambda **k: _resp(json.dumps({"products": []})))
    out = asyncio.run(oc.extract_from_file(
        _write_pdf(tmp_path, with_image=True), "application/pdf"))
    assert out.get("products") == []
    assert out.get("completeness_unverified") is True, out
    assert out.get("embedded_image_count", 0) >= 1, out
    assert "image" in (out.get("review_reason") or "").lower(), out


def test_pdf_with_text_offers_and_image_flags_completeness(tmp_path):
    """Samuel r8 §2 — a PDF that DID yield text offers but also carries embedded
    image(s) is not certified complete: it returns a completeness_note so the job
    is checked (the image may be an additional table), while still keeping its
    offers."""
    oc.client.chat.completions.create = AsyncMock(side_effect=lambda **k: _resp(
        json.dumps({"products": [{"product_name": "Grey Goose", "brand": "Grey Goose",
                                  "unit_volume_ml": 700, "units_per_case": 6,
                                  "price_per_unit": 20.0, "currency": "EUR",
                                  "category_slug": "wines_spirits"}]})))
    out = asyncio.run(oc.extract_from_file(
        _write_pdf(tmp_path, with_image=True), "application/pdf"))
    assert out.get("products"), "text offers should still be returned"
    assert out.get("embedded_image_count", 0) >= 1, out
    assert out.get("completeness_note"), out
    assert "complete" in out["completeness_note"].lower()


def test_ocr_runs_first_and_skips_llm(tmp_path, monkeypatch):
    """Samuel round-10/11 — for an image-table PDF with no text offer lines,
    local OCR runs FIRST and the LLM is skipped entirely (so it works even when
    the OpenAI account is out of credits). The OCR function is mocked so this is
    CI-safe without Tesseract."""
    import core.local_ocr as lo
    monkeypatch.setattr(lo, "extract_offers_from_pdf_images", lambda p: [
        {"product_name": "Licor 43 Chocolate", "product_reference": "2.8743",
         "price_per_unit": 7.5, "currency": "EUR", "needs_manual_review": True,
         "error_flags": ["extracted by local OCR from an image table — verify"]}])
    # LLM must NOT be called on the OCR-first path.
    oc.client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("LLM must not be called when OCR runs first"))
    out = asyncio.run(oc.extract_from_file(
        _write_pdf(tmp_path, with_image=True), "application/pdf"))
    assert out.get("extraction_method") == "local_ocr_image_table", out
    assert len(out.get("products") or []) == 1
    assert out["products"][0]["needs_manual_review"] is True
    assert out["products"][0]["product_reference"] == "2.8743"


def test_mixed_pdf_text_line_parsed():
    """Samuel round-12 §1 — a readable priced offer line in a mixed image/text
    PDF (no @-anchor, no EAN) is parsed deterministically ($0) with its product,
    size, ABV, quantity, price, currency and incoterm, and flagged for review."""
    import core.local_ocr as lo
    line = ("Extra offer: ZEPHYR Gin 70cl 40% - 150 bottles - "
            "EUR 12.50 per bottle FCA Valencia.")
    offers = lo.extract_priced_text_offers(line)
    assert len(offers) == 1, offers
    o = offers[0]
    assert "zephyr" in (o["product_name"]).lower()
    assert o["unit_volume_ml"] == 700.0           # 70cl → 700 ml, not 70
    assert o["alcohol_percent"] == 40.0
    assert o["price_per_unit"] == 12.5
    assert o["currency"] == "EUR"
    assert o["quantity_bottles"] == 150
    assert o["incoterm"] == "FCA"
    assert o["needs_manual_review"] is True


def test_mixed_pdf_reconcile_dedup_and_completeness():
    """Samuel round-12 §1 — reconciling image-table OCR rows with text-layer
    offers drops duplicates (same product) and raises an explicit completeness
    warning when a priced line could not be parsed, so nothing is lost silently."""
    import core.local_ocr as lo
    text = ("ZEPHYR Gin 70cl 40% - 150 bottles - EUR 12.50 per bottle FCA Valencia\n"
            "Mystery line costs $ and is unreadable EUR here and there")
    # OCR already has ZEPHYR (from the image) → the text copy must NOT duplicate it.
    ocr = [{"product_name": "ZEPHYR Gin", "price_per_unit": 12.5, "currency": "EUR"}]
    merged, n_added, warning = lo.reconcile_mixed_pdf(ocr, text)
    assert n_added == 0, merged            # deduped against the OCR row
    assert len(merged) == 1
    # A second priced-but-unparsable line → completeness warning raised.
    text2 = ("ZEPHYR Gin 70cl 40% - 150 bottles - EUR 12.50 per bottle\n"
             "- - EUR 9.99 per bottle")   # no product name → cannot parse
    _m2, _n2, warn2 = lo.reconcile_mixed_pdf([], text2)
    assert warn2 and "could not be parsed" in warn2, warn2


def test_mixed_image_and_text_pdf_end_to_end(tmp_path, monkeypatch):
    """Samuel round-12 §1 — end to end: a PDF with an image table AND a readable
    priced text line yields BOTH the OCR image rows and the text offer, the text
    offer is review-gated, and the LLM is never called. OCR is mocked; the text
    page needs reportlab, so the test skips cleanly where it is absent."""
    reportlab = pytest.importorskip("reportlab")
    from reportlab.pdfgen import canvas  # noqa: F401
    import core.local_ocr as lo

    # Image page (triggers the image-table gate) + a reportlab text page.
    img_pdf = tmp_path / "img.pdf"
    img_pdf.write_bytes(_make_pdf_bytes(with_image=True))
    txt_pdf = tmp_path / "txt.pdf"
    from reportlab.pdfgen.canvas import Canvas
    c = Canvas(str(txt_pdf))
    c.drawString(60, 760, "Extra offer: ZEPHYR Gin 70cl 40% - 150 bottles - "
                          "EUR 12.50 per bottle FCA Valencia.")
    c.save()
    w = pypdf.PdfWriter()
    for src in (img_pdf, txt_pdf):
        for pg in pypdf.PdfReader(str(src)).pages:
            w.add_page(pg)
    mixed = tmp_path / "mixed.pdf"
    with open(mixed, "wb") as fh:
        w.write(fh)

    monkeypatch.setattr(lo, "extract_offers_from_pdf_images", lambda p: [
        {"product_name": "Licor 43 Chocolate", "product_reference": "2.8743",
         "price_per_unit": 7.5, "currency": "EUR", "needs_manual_review": True,
         "error_flags": ["image OCR — verify"]}])
    oc.client.chat.completions.create = AsyncMock(
        side_effect=AssertionError("LLM must not be called on the mixed OCR path"))

    out = asyncio.run(oc.extract_from_file(str(mixed), "application/pdf"))
    assert out.get("extraction_method") == "local_ocr_image_table", out
    names = " ".join(
        f"{p.get('brand') or ''} {p.get('product_name') or ''}" for p in out["products"]).lower()
    assert "zephyr" in names, out["products"]            # text offer captured
    assert "licor 43" in names                           # image offer captured
    z = next(p for p in out["products"]
             if "zephyr" in f"{p.get('brand') or ''} {p.get('product_name') or ''}".lower())
    assert z["needs_manual_review"] is True
    assert z["price_per_unit"] == 12.5


def test_ocr_dedup_and_reference_gate_cut_noise():
    """Samuel round-12 §4 — the host Tesseract over-extracts (duplicate rows
    across the two OCR passes + garbled ref-less fragments). _dedup_and_filter
    collapses the duplicates and, for a reference-structured table, drops the
    ref-less fragments — so ~12 genuine Alcodis rows do not balloon to ~40."""
    import core.local_ocr as lo
    genuine = [{"product_reference": f"2.{800+i}", "product_name": f"LICOR BRAND {i}",
                "price_per_unit": 7.5 + i, "quantity_bottles": None} for i in range(12)]
    # Simulate the second OCR pass re-reading the SAME 12 rows (duplicates) …
    dup_pass = [dict(g, product_name=g["product_name"] + " ") for g in genuine]
    # … plus garbled ref-less fragments the upscale pass invents.
    noise = [{"product_reference": None, "product_name": "Litros", "price_per_unit": 1.0},
             {"product_reference": None, "product_name": "R )", "price_per_unit": 2.0},
             {"product_reference": None, "product_name": "GB", "price_per_unit": 3.0}]
    out = lo._dedup_and_filter(genuine + dup_pass + noise)
    assert len(out) == 12, [o["product_reference"] for o in out]
    assert all(o["product_reference"] for o in out)


def test_ocr_reference_gate_off_for_refless_table():
    """A ref-less table (e.g. DP Moet) keeps all its rows — the gate only fires
    when the table is reference-structured."""
    import core.local_ocr as lo
    rows = [{"product_reference": None, "product_name": f"Dom Pérignon {y}",
             "price_per_unit": 200 + y} for y in range(7)]
    out = lo._dedup_and_filter(rows)
    assert len(out) == 7


def test_ocr_name_gate_rejects_digit_fragments():
    """A line that is a stray run of digits/punctuation with a decimal is not an
    offer and must be rejected by _parse_line (Samuel round-12 §4)."""
    import core.local_ocr as lo
    assert lo._parse_line("2.8743 LICOR 43 CHOCOLATE 0,70 Litros 16 7.50") is not None
    assert lo._parse_line("1 0 2 3 4 27.44") is None        # no real product word
    assert lo._parse_line("---- 12.50") is None             # punctuation only


def test_pdf_truly_empty_not_flagged(tmp_path):
    # No text offers AND no embedded images → genuinely empty, not a review item.
    oc.client.chat.completions.create = AsyncMock(
        side_effect=lambda **k: _resp(json.dumps({"products": []})))
    out = asyncio.run(oc.extract_from_file(
        _write_pdf(tmp_path, with_image=False), "application/pdf"))
    assert out.get("products") == []
    assert out.get("completeness_unverified") is False, out
    assert out.get("embedded_image_count", 0) == 0, out
