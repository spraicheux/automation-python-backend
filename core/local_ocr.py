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
# Tokens that are NOT a quantity but carry digits and sit between the product and
# the price — the ABV ("12,5%"), the bottle size ("1,5L", "0,75L", "70cl") and a
# 4-digit vintage year ("2010"). Masking them first lets the bottle/case count be
# found wherever it lands and stops a year being read as a quantity (round-12.1 §3).
_ABV_TOK = re.compile(r"\d+(?:[.,]\d+)?\s*[%°]")
_SIZE_TOK = re.compile(r"\d+(?:[.,]\d+)?\s*(?:cl|ml|l|litro|litros)\b", re.IGNORECASE)
_YEAR_TOK = re.compile(r"\b(?:19|20)\d{2}\b")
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


def _image_offers(image):
    """Parse offers from BOTH OCR passes (plain, and border+180% upscale) and
    return the union. The passes read the same table slightly differently; the
    caller dedups by reference, so taking the union recovers every genuine row
    while _dedup_and_filter() drops the duplicates and the host's garbled
    fragments. (Replaces the old 'keep whichever finds more prices', which on the
    host let the noisier upscale pass win with ~40 fragment rows — Samuel §4.)"""
    offers = []
    for text in (_ocr(image), _ocr(image, border=20, scale=1.8)):
        for ln in text.splitlines():
            o = _parse_line(ln)
            if o:
                offers.append(o)
    return offers


def _dedup_and_filter(offers: list) -> list:
    """Collapse duplicate OCR rows and drop noise (Samuel round-12 §4).
      • dedup by reference (an Alcodis "2.8743" appears once), else by
        (normalised name, price) — this also collapses the two OCR passes;
      • adaptive reference gate: when the table is reference-structured (most
        rows carry a leading ref), a ref-LESS row is a wrapped/garbled fragment,
        so drop it. The gate stays OFF for a ref-less table (e.g. DP Moet), which
        keeps all its rows."""
    seen = set()
    out = []
    for o in offers:
        ref = (o.get("product_reference") or "").strip()
        if ref:
            key = ("ref", ref)
        else:
            key = ("np", re.sub(r"[^a-z0-9]", "", (o.get("product_name") or "").lower()),
                   o.get("price_per_unit"))
        if key in seen:
            continue
        seen.add(key)
        out.append(o)
    with_ref = [o for o in out if (o.get("product_reference") or "").strip()]
    if out and len(with_ref) >= 3 and len(with_ref) >= 0.5 * len(out):
        out = with_ref
    return out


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
    # Quantity = the bottle/case count immediately before the price. Mask the ABV
    # ("12,5%", "16°"), the bottle size ("1,5L", "0,70 Litros") and a vintage year
    # ("2010"), strip trailing OCR grid artifacts ("(R)", "| 1"), THEN take the
    # trailing integer. This recovers the count wherever a size/ABV sits between it
    # and the price (Samuel round-12.1 §3: Dom Pérignon Blanc 2010 → 127) while
    # staying None for a line that truly has no count (Alcodis "…16° (R)") — never
    # reading an ABV, an age ("12 YO") or a brand number ("Licor 43") as a qty.
    _qhead = _YEAR_TOK.sub(" ", _SIZE_TOK.sub(" ", _ABV_TOK.sub(" ", head)))
    _qhead = re.sub(r"\([^)]*\)\s*$", " ", _qhead)         # trailing "(R)" / "(GB)"
    _qhead = re.sub(r"[|/]\s*\d{1,3}\s*$", " ", _qhead)    # trailing grid artifact "| 1"
    _qm = re.search(r"(?<!\d)(\d{1,6})\s*$", _qhead.rstrip(" .,:-|[]'`€"))
    qty = int(_qm.group(1)) if _qm else None
    # Product name: keep the source wording (size/ABV retained, as validated) and
    # strip only the trailing count and a trailing currency glyph.
    _nm = re.search(r"(?<!\d)\d{1,6}\s*$", head.rstrip(" .,:-|[]'`€"))
    product = (head[:_nm.start()] if _nm else head).strip(" .,:-|[]'`")
    product = re.sub(r"\s*€\s*$", "", product)            # drop trailing currency glyph
    product = re.sub(r"\s{2,}", " ", product).strip(" .,:-|[]'`")
    if len(product) < 3:
        return None
    # Noise gate (Samuel round-12 §4): the host Tesseract over-extracts garbled
    # fragments that still carry a decimal. A genuine offer line has a real
    # product NAME — at least one alphabetic word (≥2 letters) and mostly
    # letters, not a stray run of digits/punctuation — so reject the rest before
    # they ever reach the review queue.
    _letters = sum(c.isalpha() for c in product)
    if _letters < 4 or not re.search(r"[A-Za-z]{2,}", product):
        return None
    if _letters / (sum(c.isalnum() for c in product) or 1) < 0.35:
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


# ── Mixed-document reconcile (Samuel round-12 §1) ──────────────────────────────
# A PDF whose offers live in an embedded image table can ALSO carry readable
# priced offer lines in its TEXT layer (a "mixed" document). Those lines are
# plain text — no "@" anchor, no EAN — so neither the image OCR (images only) nor
# the EAN-based "is there a text offer table?" gate sees them, and they were
# dropped. Parse them here deterministically ($0, no LLM) so they can be
# reconciled with the OCR rows and nothing priced is silently lost.
_TXT_CUR = {"€": "EUR", "eur": "EUR", "euro": "EUR", "euros": "EUR", "$": "USD",
            "usd": "USD", "us$": "USD", "£": "GBP", "gbp": "GBP", "hkd": "HKD",
            "hk$": "HKD", "chf": "CHF", "sgd": "SGD", "aed": "AED"}
# A currency token adjacent to an amount, in either order (group 1/2 = currency
# then amount; group 3/4 = amount then currency).
_TXT_PRICE_RE = re.compile(
    r"(€|£|\$|\beur\b|\beuro\b|\beuros\b|\busd\b|\bus\$|\bgbp\b|\bhkd\b|\bhk\$|\bchf\b|\bsgd\b|\baed\b)"
    r"\s*([0-9]+(?:[.,][0-9]{1,2})?)"
    r"|([0-9]+(?:[.,][0-9]{1,2})?)\s*"
    r"(€|£|\beur\b|\beuro\b|\beuros\b|\busd\b|\bgbp\b|\bhkd\b|\bchf\b|\bsgd\b|\baed\b)",
    re.IGNORECASE)
_TXT_BASIS_RE = re.compile(
    r"(?:per|/|a)\s*(bottle|btl|case|cs|carton|unit|piece|pc|can|keg|each|ea)\b",
    re.IGNORECASE)
_TXT_SIZE_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(cl|ml|l)\b", re.IGNORECASE)
_TXT_ABV_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*%")
_TXT_QTY_RE = re.compile(
    r"(\d[\d,]*)\s*(bottles?|btls?|cases?|cartons?|pcs?|pieces?|cans?)\b",
    re.IGNORECASE)
_TXT_INCO_RE = re.compile(
    r"\b(DAP|DDP|EXW|FCA|CIF|CFR|CNF|FOB|CPT|CIP|DPU)\b\s*([A-Z][A-Za-zÀ-ÿ]+)?")
# Lines that carry a currency amount but are NOT an offer (totals, terms, bank
# details, contact/footer) — never read as a product.
_TXT_SKIP_RE = re.compile(
    r"\b(payment|terms?|vat|incl|total|subtotal|sub-total|invoice|iban|bic|swift|"
    r"tel|phone|fax|e-?mail|www|https?|page|balance\s+due|amount\s+due)\b",
    re.IGNORECASE)
_TXT_CASE_BASIS = {"case", "cs", "carton"}


def _txt_name_key(o: dict) -> str:
    return re.sub(r"[^a-z0-9]", "", (o.get("product_name") or "").lower())


def extract_priced_text_offers(text: str) -> list:
    """Deterministically extract natural-language priced offer lines from a PDF's
    text layer (e.g. "ZEPHYR Gin 70cl 40% - 150 bottles - EUR 12.50 per bottle
    FCA Valencia"). No "@" anchor and no EAN required; no LLM. Every row is
    review-gated. Returns [] when the text carries no such line."""
    offers = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if len(line) < 8 or _TXT_SKIP_RE.search(line):
            continue
        pm = _TXT_PRICE_RE.search(line)
        if not pm:
            continue
        cur_tok = pm.group(1) or pm.group(4)
        amt_str = pm.group(2) or pm.group(3)
        if not amt_str:
            continue
        try:
            price = float(amt_str.replace(",", "."))
        except ValueError:
            continue
        if price <= 0:
            continue
        currency = _TXT_CUR.get((cur_tok or "").lower())
        bm = _TXT_BASIS_RE.search(line)
        basis = bm.group(1).lower() if bm else None
        ml = None
        sm = _TXT_SIZE_RE.search(line)
        if sm:
            _v = float(sm.group(1).replace(",", ".")); _u = sm.group(2).lower()
            ml = _v * 1000 if _u == "l" else _v * 10 if _u == "cl" else _v
        abv = None
        am = _TXT_ABV_RE.search(line)
        if am:
            abv = float(am.group(1).replace(",", "."))
        qty = qunit = None
        qm = _TXT_QTY_RE.search(line)
        if qm:
            try:
                qty = int(qm.group(1).replace(",", "")); qunit = qm.group(2).lower()
            except ValueError:
                qty = None
        inco = loc = None
        im = _TXT_INCO_RE.search(line)
        if im:
            inco = im.group(1).upper(); loc = im.group(2) or None
        # Product name = the text BEFORE the price, with a leading label, the
        # size/ABV/quantity tokens and separators stripped out.
        name = line[:pm.start()]
        name = re.sub(r"^\s*(?:extra\s+offer|offer|additional|also|plus|note|new)\s*[:\-–]\s*",
                      "", name, flags=re.IGNORECASE)
        name = re.sub(r"^\s*[\-\*\u2022\d).\s]+", "", name)
        name = _TXT_SIZE_RE.sub(" ", name)
        name = _TXT_ABV_RE.sub(" ", name)
        name = _TXT_QTY_RE.sub(" ", name)
        name = re.sub(r"[\-–—|]+", " ", name)
        name = re.sub(r"\s{2,}", " ", name).strip(" .,:;-|")
        if len(name) < 3 or not re.search(r"[A-Za-z]", name):
            continue
        flags = ["extracted deterministically from readable PDF text in a mixed "
                 "image/text document — verify before trading"]
        if not currency:
            flags.append("currency not confirmed from the text")
        o = {"product_name": name, "needs_manual_review": True,
             "error_flags": flags, "_structured_row": True, "source_type": "pdf_text"}
        if currency:
            o["currency"] = currency
        if ml:
            o["unit_volume_ml"] = ml
        if abv is not None:
            o["alcohol_percent"] = abv
        if basis in _TXT_CASE_BASIS:
            o["price_per_case"] = price
        else:
            o["price_per_unit"] = price
        if qty is not None:
            if qunit and qunit.startswith(("case", "carton")):
                o["quantity_case"] = qty
            else:
                o["quantity_bottles"] = qty
        if inco:
            o["incoterm"] = inco
        if loc:
            o["location"] = loc
        offers.append(o)
    return offers


def _same_commercial_offer(a: dict, b: dict) -> bool:
    """True ONLY when two offers are confidently the SAME commercial line — same
    product name AND a shared price with no conflicting price, and no conflicting
    quantity or volume. Anything less — a differing price/quantity/volume, or a
    price basis that cannot be compared (one per-bottle, one per-case) — is a
    DISTINCT offer and must be kept for review, never silently collapsed by name
    alone (Samuel round-12.1 §1: two 'Falcon Gin' lines, 120@12.50 vs 150@16.50)."""
    if _txt_name_key(a) != _txt_name_key(b):
        return False
    shared = conflict = False
    for k in ("price_per_unit", "price_per_case"):
        av, bv = a.get(k), b.get(k)
        if isinstance(av, (int, float)) and isinstance(bv, (int, float)):
            if abs(round(av, 2) - round(bv, 2)) < 0.01:
                shared = True
            else:
                conflict = True
    if conflict or not shared:        # prices disagree, or no comparable price → distinct
        return False
    for k in ("quantity_bottles", "quantity_case", "unit_volume_ml"):
        av, bv = a.get(k), b.get(k)
        if (isinstance(av, (int, float)) and isinstance(bv, (int, float))
                and abs(float(av) - float(bv)) > 0.01):
            return False
    return True


def reconcile_mixed_pdf(ocr_offers: list, text: str):
    """Reconcile image-table OCR offers with readable priced text-layer offers
    from the SAME PDF (Samuel round-12 §1, hardened round-12.1). Returns
    (merged_offers, n_text_added, completeness_warning_or_None):
      • a text offer is dropped ONLY when it is confidently the same commercial
        line as an OCR row (same name AND matching price/quantity/volume);
      • a text offer that shares a name but differs on price, quantity or volume
        is KEPT and flagged so the reviewer sees both — different commercial
        conditions are never silently discarded;
      • a completeness warning is raised when a priced text line was detected but
        could not be parsed into an offer, so nothing priced is silently lost."""
    text_offers = extract_priced_text_offers(text)
    ocr = list(ocr_offers or [])
    added = []
    for t in text_offers:
        if any(_same_commercial_offer(o, t) for o in ocr):
            continue  # a confirmed duplicate of an image-table row — drop
        if any(_txt_name_key(o) == _txt_name_key(t) for o in ocr):
            # same product name, different conditions → keep BOTH, flag for review
            t.setdefault("error_flags", []).append(
                "same product name as an image-table offer but different "
                "price/quantity/volume — both kept for review")
            t["needs_manual_review"] = True
        added.append(t)
    merged = ocr + added
    detected = sum(1 for ln in (text or "").splitlines()
                   if len(ln.strip()) >= 8 and not _TXT_SKIP_RE.search(ln)
                   and _TXT_PRICE_RE.search(ln))
    warning = None
    if detected > len(text_offers):
        warning = (f"{detected - len(text_offers)} priced text line(s) in the PDF "
                   f"could not be parsed into an offer — verify none were missed")
    return merged, len(added), warning


def extract_offers_from_pdf_images(pdf_path: str) -> list:
    """Structured offers parsed from a PDF's embedded image table(s), each flagged
    for review. Returns [] when Tesseract is unavailable or nothing parses."""
    if not tesseract_available():
        logger.info("[local_ocr] Tesseract not available — skipping local OCR")
        return []
    raw = []
    try:
        for image in _table_images(pdf_path):
            raw.extend(_image_offers(image))
    except Exception as e:
        logger.warning(f"[local_ocr] OCR failed: {e}")
        return []
    offers = _dedup_and_filter(raw)
    logger.info(f"[local_ocr] parsed {len(raw)} raw line(s) → {len(offers)} offer(s) "
                f"after dedup/noise-filter from image table(s) in {pdf_path}")
    return offers
