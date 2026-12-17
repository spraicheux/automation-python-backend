"""core/local_ocr.py — local, FREE OCR for image-table PDFs (Samuel round-10/11).

When a PDF carries its offers inside an embedded image table (so the text layer
is empty — e.g. Alcodis Special Offers, DP Moet old vintages), this module reads
them with local Tesseract — NO AI, NO per-document cost. It runs only when the
Tesseract binary and its Python helpers are actually installed; otherwise it is a
no-op and the caller keeps its existing "needs review" behaviour, so the app is
safe to deploy before the host has Tesseract.

Approach (validated on the two real files, Samuel round-10):
  • extract each embedded image at NATIVE resolution (not a page raster);
  • OCR table-sized images with Tesseract PSM 4; retry with a white border +
    180% upscale and keep whichever yields more priced lines;
  • parse each line into {product, reference, quantity, price} — the rightmost
    decimal number is the price, the integer just before it the quantity;
  • PRESERVE the full source reference verbatim (Alcodis "2.8743", not "8743");
  • flag EVERY OCR-derived row needs_manual_review — OCR is inherently uncertain,
    so nothing from here enters Best Prices/Alerts until a human confirms it.
"""
import io
import os
import re
import shutil
import logging

logger = logging.getLogger(__name__)

_MIN_TABLE_IMAGE_AREA = 100_000           # ignore logos / icons (round-9 §3)
# Safety bounds for the single-core prod worker (recon146 — the live test showed
# an unbounded Tesseract call can peg/stall the only worker). Cap the raster the
# OCR sees, and hard-stop any pass that runs too long. All overridable via env.
_MAX_OCR_DIM = int(os.getenv("LOCAL_OCR_MAX_DIM", "2600"))   # longest side, px
_OCR_TIMEOUT = int(os.getenv("LOCAL_OCR_TIMEOUT", "30"))     # per OCR pass, seconds


def _enabled() -> bool:
    """Kill-switch so OCR can be turned off on the host via App Service config
    (LOCAL_OCR_ENABLED=0) without a redeploy."""
    return os.getenv("LOCAL_OCR_ENABLED", "1") != "0"


def _fit(im):
    """Downscale so the longest side <= _MAX_OCR_DIM. Tesseract gains nothing from
    an oversized raster and it pegs CPU / risks OOM on a small host."""
    longest = max(im.width, im.height)
    if longest > _MAX_OCR_DIM:
        f = _MAX_OCR_DIM / float(longest)
        im = im.resize((max(1, int(im.width * f)), max(1, int(im.height * f))))
    return im
# A price with two decimals, tolerant of an OCR gap ("297. 44"); NOT followed by
# a volume unit so "0,75L" is never read as a price.
_PRICE = re.compile(r"(\d{1,4})[.,]\s?(\d{2})(?!\d)(?!\s?(?:l|cl|ml|litro|litros)\b)", re.IGNORECASE)
_LEAD_REF = re.compile(r"^\s*([0-9]+(?:[.\-/][0-9]+)+|[A-Z]{1,4}\d{2,})\b")
_CUR = re.compile(r"€|\beur\b|\beuro\b", re.IGNORECASE)
_HEADER_HINT = re.compile(r"\b(product|description|price|euro|bottles|popis|qty|quantity)\b\s*$", re.IGNORECASE)


def tesseract_available() -> bool:
    """True only when local OCR can actually run (enabled + binary + helpers)."""
    if not _enabled():
        return False
    if not shutil.which("tesseract"):
        return False
    try:
        import pytesseract  # noqa: F401
        import fitz  # noqa: F401  (PyMuPDF)
        from PIL import Image  # noqa: F401
        return True
    except Exception:
        return False


def _table_images(pdf_path):
    import fitz
    from PIL import Image
    doc = fitz.open(pdf_path)
    seen = set()
    out = []
    for pno in range(len(doc)):
        for img in doc[pno].get_images(full=True):
            xref = img[0]
            if xref in seen:
                continue
            seen.add(xref)
            try:
                d = doc.extract_image(xref)
                if (d.get("width") or 0) * (d.get("height") or 0) < _MIN_TABLE_IMAGE_AREA:
                    continue
                out.append(Image.open(io.BytesIO(d["image"])).convert("RGB"))
            except Exception:
                continue
    return out


def _ocr(image, border=0, scale=1.0):
    import pytesseract
    from PIL import ImageOps
    im = image
    if scale != 1.0:
        im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))))
    im = _fit(im)                     # hard size cap AFTER any upscale (CPU/RAM guard)
    if border:
        im = ImageOps.expand(im, border=border, fill="white")
    try:
        return pytesseract.image_to_string(im, lang="eng", config="--psm 4",
                                           timeout=_OCR_TIMEOUT)
    except Exception as e:            # timeout / tesseract error → this pass yields nothing
        logger.warning(f"[local_ocr] OCR pass timed out/failed ({_OCR_TIMEOUT}s cap): {e}")
        return ""


def _best_text(image):
    """OCR plain and with border+180% upscale; keep whichever finds more prices."""
    a = _ocr(image)
    b = _ocr(image, border=20, scale=1.8)
    return b if len(_PRICE.findall(b)) > len(_PRICE.findall(a)) else a


def _parse_line(line: str):
    s = line.strip()
    if len(s) < 6 or _HEADER_HINT.search(s):
        return None
    prices = list(_PRICE.finditer(s))
    if not prices:
        return None
    m = prices[-1]                                      # rightmost decimal = the price
    price = float(f"{m.group(1)}.{m.group(2)}")
    if price <= 0:
        return None
    ref_m = _LEAD_REF.match(s)
    ref = ref_m.group(1) if ref_m else None             # FULL ref, verbatim ("2.8743")
    head = s[ref_m.end():m.start()] if ref_m else s[:m.start()]
    qty_m = re.search(r"(\d{1,6})\s*$", head)
    qty = int(qty_m.group(1)) if qty_m else None
    product = (head[:qty_m.start()] if qty_m else head).strip(" .,:-|[]'`")
    product = re.sub(r"\s*€\s*$", "", product)           # drop trailing currency glyph
    product = re.sub(r"\s{2,}", " ", product).strip(" .,:-|[]'`")
    if len(product) < 3:
        return None
    spaced = " " in s[m.start():m.end()]                 # "297. 44" → OCR gap
    cur = "EUR" if _CUR.search(s) else None
    flags = ["extracted by local OCR from an image table — verify before trading"]
    if spaced:
        flags.append("price had an OCR gap (rejoined) — verify the decimals")
    if qty is None:
        flags.append("quantity not read from the image")
    if not cur:
        flags.append("currency not confirmed from the image")
    return {
        "product_name": product,
        "product_reference": ref,
        "quantity_bottles": qty,
        "price_per_unit": price,
        "currency": cur,
        "needs_manual_review": True,                     # OCR is always uncertain
        "error_flags": flags,
        "_structured_row": True,
        "source_type": "image_ocr",
    }


def extract_offers_from_pdf_images(pdf_path: str) -> list:
    """Structured offers parsed from a PDF's embedded image table(s), each flagged
    for review. Returns [] when Tesseract is unavailable or nothing parses."""
    if not tesseract_available():
        logger.info("[local_ocr] Tesseract not available — skipping local OCR")
        return []
    offers = []
    try:
        for image in _table_images(pdf_path):
            for line in _best_text(image).splitlines():
                o = _parse_line(line)
                if o:
                    offers.append(o)
    except Exception as e:
        logger.warning(f"[local_ocr] OCR failed: {e}")
        return []
    logger.info(f"[local_ocr] parsed {len(offers)} offer(s) from image table(s) in {pdf_path}")
    return offers
