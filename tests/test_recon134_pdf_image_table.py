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

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
os.environ.setdefault("OPENAI_API_KEY", "sk-test-not-used-in-unit-tests")
os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import pypdf  # noqa: E402
from pypdf.generic import (DictionaryObject, NameObject, NumberObject,  # noqa: E402
                           DecodedStreamObject)

import core.openai_client as oc  # noqa: E402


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


def test_pdf_truly_empty_not_flagged(tmp_path):
    # No text offers AND no embedded images → genuinely empty, not a review item.
    oc.client.chat.completions.create = AsyncMock(
        side_effect=lambda **k: _resp(json.dumps({"products": []})))
    out = asyncio.run(oc.extract_from_file(
        _write_pdf(tmp_path, with_image=False), "application/pdf"))
    assert out.get("products") == []
    assert out.get("completeness_unverified") is False, out
    assert out.get("embedded_image_count", 0) == 0, out
