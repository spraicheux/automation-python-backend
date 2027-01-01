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


def pdf_text_layer(pdf_path: str) -> str:
    """The PDF's text layer via PyMuPDF, which preserves line structure far better
    than pypdf for the email/offer layouts the deterministic reader anchors on
    (Samuel review-3 §1: pypdf text mangled WHISKY into 'Leadtime: On Stock' rows
    with quantities read as prices; PyMuPDF text reads the 20 offers cleanly).
    Returns '' when PyMuPDF is unavailable or the file cannot be opened, so the
    caller can fall back to whatever text it already has."""
    try:
        import fitz
        doc = fitz.open(pdf_path)
        return "\n".join(page.get_text() for page in doc)
    except Exception as e:
        logger.warning(f"[local_ocr] PyMuPDF text layer unavailable for {pdf_path}: {e}")
        return ""


# A product_name that is really a field LABEL, not a product — e.g. when a looser
# text layer makes the line parser read "Leadtime: On Stock" as an offer and the
# adjacent quantity as its price (Samuel review-3 §1). Used to drop such rows so a
# degraded text layer can never emit a non-offer as a priced offer.
_NOISE_OFFER_NAME_RE = re.compile(
    r"^\s*(?:lead\s*time|leadtime|available|in\s+stock|on\s+stock|ex[\s-]*works?|"
    r"incoterm|delivery|validity|packing|moq|quantity|qty|stock|cases?|bottles?|"
    r"btls?|price|net\s*price|total|product|description|customs?|duty|t[12])\b",
    re.IGNORECASE)


def is_real_text_offer(o: dict) -> bool:
    """True when a PDF-text offer names a real product (not a field label) and
    carries a usable price. Defensive guard for the deterministic PDF path."""
    if not isinstance(o, dict):
        return False
    name = str(o.get("product_name") or "").strip()
    # At least two letters in total (so a short real brand like "J&B" survives),
    # but not a pure number/symbol fragment.
    if len(re.findall(r"[A-Za-z]", name)) < 2:
        return False
    if _NOISE_OFFER_NAME_RE.match(name):
        return False
    price = o.get("price_per_unit") or o.get("price_per_case") \
        or o.get("price_per_unit_eur") or o.get("price_per_case_eur")
    return isinstance(price, (int, float)) and price > 0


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
    # amount-then-currency: the amount must be a real price — a decimal, or >=2
    # integer digits — and NOT glued to a preceding letter/digit, so the "2" in a
    # customs tag "T2 € 167.00" is never read as the price (Samuel 2026-12-25 #2).
    r"|(?<![A-Za-z0-9.,])([0-9]{2,}(?:[.,][0-9]{1,2})?|[0-9]+[.,][0-9]{1,2})\s*"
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


# Email-exported offer PDFs state each offer as a MULTI-LINE block, not one line:
#   <product name, 1-2 lines>
#   12/70/40  REF T1        (pack / size-cl / abv%  [GBX] [N]RF  T1|T2)
#   Exworks Loendersloot
#   Leadtime: On Stock
#   85                      (stock, bottles)
#   € 20,15                 (price per bottle)
#   € 241,80                (price per case = pack x bottle)
# The line parser needs the name AND price on ONE line, so these were lost whole
# (Samuel 2026-12-24 RC-2: WHISKY SPECIALS, 0 saved). Anchor on the
# pack/size/abv + T1|T2 line; take the name from the lines just above and the
# €-price pair just below. Review-gated; a block that does not read cleanly is
# skipped, never guessed.
_BLOCK_ANCHOR = re.compile(
    r"^\s*(\d{1,3})\s*/\s*(\d{2,4})\s*/\s*(\d{1,2})(?:[.,]\d)?\s+[A-Za-z ]*?\b(T[12])\b")
_EUR_AMT = re.compile(r"€\s*(\d{1,4})[.,](\d{2})\b")
_BARE_INT = re.compile(r"^\s*(\d{1,6})\s*$")
_LEADTIME = re.compile(r"^\s*lead\s*time\b", re.IGNORECASE)
# The VALUE of a "Leadtime: …" line ("On Stock", "5-10 Days", "1 week") — kept as
# written so the stock-availability distinction is preserved (Samuel 2026-12-25 #4).
_LEADTIME_VAL = re.compile(r"lead\s*time\s*[:\-]?\s*(.+)$", re.IGNORECASE)
# "Exworks"/"Ex works"/"Ex-works" written out (not the EXW code) + optional place.
_EXWORKS_RE = re.compile(r"\bex[\s-]*works?\b\s*([A-ZÀ-Ý][A-Za-zÀ-ÿ]+)?", re.IGNORECASE)
# A standalone customs tier token T1/T2 (not glued to other letters/digits).
_TXT_CUSTOMS_RE = re.compile(r"(?<![A-Za-z0-9])T([12])(?![A-Za-z0-9])")
# A trailing attribute line under a Week-51-style one-line offer:
#   "1200 cases available ex Loendersloot"  /  "3 Loads available ex Loendersloot"
# -> quantity (cases/loads/bottles) and, when present, the ex-works location.
_TRAILING_AVAIL_RE = re.compile(
    r"^\s*([\d][\d,]*)\s*(cases?|loads?|bottles?|btls?)\s+available\b"
    r"(?:.*?\bex[\s-]*(?:works?)?\s+([A-ZÀ-Ý][A-Za-zÀ-ÿ]+))?\s*$", re.IGNORECASE)
# A standalone trailing delivery line: "Ex Loendersloot" / "Exworks Loendersloot".
_TRAILING_EX_RE = re.compile(
    r"^\s*ex[\s-]*(?:works?)?\s+([A-ZÀ-Ý][A-Za-zÀ-ÿ]{2,})\s*$", re.IGNORECASE)


def _lead_time_value(s: str):
    """The value written on a 'Leadtime: …' line, or None."""
    m = _LEADTIME_VAL.search(s or "")
    if not m:
        return None
    v = re.sub(r"\s{2,}", " ", m.group(1)).strip(" .:-")
    return v or None


def _delivery_from(s: str):
    """(incoterm, location) from a delivery line — a standard incoterm code
    ("DAP Loendersloot") or the written-out "Exworks Loendersloot". (None, None)
    when nothing is recognised. Deliberately does NOT treat a bare "ex <word>" as
    a delivery term, to avoid misreading prose; the trailing-line handlers do
    that only where the line is known to be an attribute line."""
    s = s or ""
    im = _TXT_INCO_RE.search(s)
    if im:
        return im.group(1).upper(), (im.group(2) or None)
    xm = _EXWORKS_RE.search(s)
    if xm:
        return "EXW", (xm.group(1) or None)
    return None, None
# A price-column HEADER row ("€/BTL  €/CASE", "EUR / case") — never part of a name.
_PRICE_HEADER_RE = re.compile(
    r"(?:€|\beur\b|\beuro\b)\s*/\s*(?:btl|bottle|case|cs)|/\s*(?:btl|case)\b", re.IGNORECASE)
# A bare column LABEL that is not a product name.
_LABEL_WORDS_RE = re.compile(
    r"(?:price|net\s*price|euro|eur|usd|packing|pack|quantity|qty|stock|"
    r"lead\s*time|leadtime|terms?|delivery|moq|availability|validity|incoterm|"
    r"btl|bottle|bottles|case|cases|carton|total|product|description)")
# A labelled-field offer block: "Price: $675/case" with Packing/Quantity/Terms
# siblings and the product name on the line just above (the Hibiki format).
_PRICE_LABEL_RE = re.compile(r"^\s*(?:net\s+)?price\s*[:\-]\s*(.+)", re.IGNORECASE)
_FIELD_LABEL_RE = re.compile(
    r"^\s*(?:price|packing|pack|quantity|qty|stock|lead\s*time|leadtime|terms?|"
    r"delivery|moq|availability|validity|incoterm|size|abv)\s*[:\-]", re.IGNORECASE)
_PACKING_RE = re.compile(r"(\d{1,3})\s*[x×]\s*(\d+(?:[.,]\d+)?)\s*(cl|ml|l)\b", re.IGNORECASE)
_BOILER_RE = re.compile(
    r"\b(dear|regards|thanks?|thank you|please|we are|we'?re pleased|offer the|"
    r"let us know|best|kind regards|sincerely|whatsapp|mobile|email|remove)\b",
    re.IGNORECASE)


def extract_priced_text_blocks(text: str) -> list:
    """Multi-line offer blocks from a PDF text layer, anchored on the
    pack/size/abv + T1|T2 line. Returns review-gated raw dicts; [] when the text
    has no such block."""
    lines = [ln.strip() for ln in (text or "").splitlines()]
    offers = []
    for i, ln in enumerate(lines):
        m = _BLOCK_ANCHOR.match(ln)
        if not m:
            continue
        pack = int(m.group(1))
        size_cl = float(m.group(2))
        abv = float(m.group(3))
        customs = m.group(4).upper()
        # Name: up to 3 name-ish lines immediately above (stop at a price / bare
        # count / leadtime / incoterm / the previous block's anchor / a blank).
        name_parts = []
        j = i - 1
        while j >= 0 and len(name_parts) < 3:
            p = lines[j]
            if (not p or _EUR_AMT.search(p) or _BARE_INT.match(p) or _LEADTIME.match(p)
                    or _BLOCK_ANCHOR.match(p) or _TXT_INCO_RE.match(p)
                    or _PRICE_HEADER_RE.search(p)
                    or not re.search(r"[A-Za-z]", p)):
                break
            name_parts.insert(0, p)
            j -= 1
        name = re.sub(r"\s{2,}", " ", " ".join(name_parts)).strip(" .,:;-|")
        # Below the anchor: a bare stock count, an incoterm/location, then the
        # €-price pair (first = per bottle, second = per case).
        qty = inco = loc = lead = None
        euros = []
        k = i + 1
        while k < len(lines) and k <= i + 8 and len(euros) < 2:
            p = lines[k]
            if not p:
                k += 1
                continue
            if _BLOCK_ANCHOR.match(p):
                break
            found = _EUR_AMT.findall(p)
            if found:
                for a, b in found:
                    euros.append(float(f"{a}.{b}"))
            elif _BARE_INT.match(p) and qty is None and not euros:
                qty = int(_BARE_INT.match(p).group(1))
            else:
                if lead is None:
                    _lv = _lead_time_value(p)
                    if _lv:
                        lead = _lv
                if not inco:
                    _inc, _loc = _delivery_from(p)
                    if _inc:
                        inco, loc = _inc, _loc
            k += 1
        # Inverted layout (Samuel 2026-12-25 — Glenmorangie): the name, stock and
        # €-price pair sit ABOVE the anchor, not below. Recover ONLY when the normal
        # read came up empty, walking up through blanks → the €btl/€case pair →
        # optional stock int → the name, stopping before the previous block.
        if len(name) < 3 or not euros:
            up_euros, up_qty, up_name = [], None, []
            g = i - 1
            while g >= 0 and i - g <= 7:
                p = lines[g]
                if _BLOCK_ANCHOR.match(p):
                    break
                if not p:
                    if up_name:
                        break
                    g -= 1
                    continue
                ea = _EUR_AMT.findall(p)
                if ea and not up_name:
                    for a, b in ea:
                        up_euros.insert(0, float(f"{a}.{b}"))
                elif _BARE_INT.match(p) and up_qty is None and not up_name and up_euros:
                    up_qty = int(_BARE_INT.match(p).group(1))
                elif re.search(r"[A-Za-z]", p) and up_euros:
                    up_name.insert(0, p)
                else:
                    break
                g -= 1
            if up_euros and up_name:
                euros = up_euros
                name = re.sub(r"\s{2,}", " ", " ".join(up_name)).strip(" .,:;-|")
                if up_qty is not None:
                    qty = up_qty
        if len(name) < 3 or not euros:
            continue
        unit = euros[0]
        case = euros[1] if len(euros) > 1 else None
        o = {"product_name": name, "units_per_case": float(pack),
             "unit_volume_ml": size_cl * 10, "alcohol_percent": abv,
             "custom_status": customs, "currency": "EUR", "price_per_unit": unit,
             "needs_manual_review": True, "_structured_row": True,
             "source_type": "pdf_text",
             "error_flags": ["extracted deterministically from a multi-line PDF "
                             "text offer block — verify before trading"]}
        # Keep the per-case price only when it corroborates pack x bottle; an
        # inconsistent second amount is left out for review, never stored wrong.
        if case is not None and abs(case - pack * unit) <= max(0.5, pack * unit * 0.05):
            o["price_per_case"] = case
        if qty is not None:
            o["quantity_bottles"] = qty
        if inco:
            o["incoterm"] = inco
        if loc:
            o["location"] = loc
        if lead:
            o["lead_time"] = lead
        offers.append(o)
    return offers


def extract_labeled_offer_blocks(text: str) -> list:
    """Labelled-field offer blocks: a product name followed by "Price: …" with
    optional "Packing: 12 x 70 cl", "Quantity: 300 cases", "Terms: EXW …" siblings
    (Samuel 2026-12-24 RC-2, Offers Hibiki — the line parser read these as a row
    named "Price"). Review-gated raw dicts; [] when the text has no such block."""
    lines = [ln.strip() for ln in (text or "").splitlines()]
    offers = []
    for i, ln in enumerate(lines):
        pm = _PRICE_LABEL_RE.match(ln)
        if not pm:
            continue
        price_str = pm.group(1)
        amtm = re.search(r"(€|£|\$|\beur\b|\beuro\b|\beuros\b|\busd\b|\bgbp\b)\s*([\d.,]+)"
                         r"|([\d.,]+)\s*(€|£|\$|\beur\b|\beuro\b|\beuros\b|\busd\b|\bgbp\b)",
                         price_str, re.IGNORECASE)
        if not amtm:
            continue
        cur_tok = (amtm.group(1) or amtm.group(4) or "").lower()
        amt_str = amtm.group(2) or amtm.group(3) or ""
        try:
            price = float(amt_str.replace(".", "").replace(",", ".")) if amt_str.count(",") == 1 and amt_str.count(".") > 0 \
                else float(amt_str.replace(",", "."))
        except ValueError:
            continue
        if price <= 0:
            continue
        currency = _TXT_CUR.get(cur_tok) or {"€": "EUR", "$": "USD", "£": "GBP"}.get(cur_tok)
        basis_m = re.search(r"/\s*(case|cs|carton|bottle|btl|unit|piece|pc|each)\b"
                            r"|per\s+(case|cs|carton|bottle|btl|unit|piece|pc)\b",
                            price_str, re.IGNORECASE)
        basis = (basis_m.group(1) or basis_m.group(2)).lower() if basis_m else None
        # Name: nearest preceding non-label, non-boilerplate line with letters.
        name = None
        j = i - 1
        while j >= 0 and i - j <= 6:
            p = lines[j]
            if not p:
                break
            if _FIELD_LABEL_RE.match(p) or _ATTR_LINE_RE.match(p):
                j -= 1
                continue
            if re.search(r"[A-Za-z]", p) and not _BOILER_RE.search(p) and len(p) >= 3:
                name = _clean_offer_name(p)
            break
        if not name or len(name) < 3:
            continue
        name = re.sub(r"\s{2,}", " ", name).strip(" .,:;-|")
        # Siblings within the block window (the next few lines): packing, qty, terms.
        pack = size_ml = qty = qunit = inco = loc = None
        for k in range(max(0, i - 3), min(len(lines), i + 5)):
            p = lines[k]
            packm = _PACKING_RE.search(p)
            if packm and pack is None:
                pack = int(packm.group(1))
                _v = float(packm.group(2).replace(",", ".")); _u = packm.group(3).lower()
                size_ml = _v * 1000 if _u == "l" else _v * 10 if _u == "cl" else _v
            qm = re.match(r"^\s*(?:quantity|qty)\s*[:\-]\s*([\d,\.]+)\s*(cases?|bottles?|btls?|pcs?|pieces?)?",
                          p, re.IGNORECASE)
            if qm and qty is None:
                try:
                    qty = int(qm.group(1).replace(",", "").replace(".", ""))
                    qunit = (qm.group(2) or "").lower()
                except ValueError:
                    qty = None
            tm = re.match(r"^\s*(?:terms?|delivery)\s*[:\-]\s*(.+)", p, re.IGNORECASE)
            if tm and inco is None:
                im = _TXT_INCO_RE.search(tm.group(1))
                if im:
                    inco, loc = im.group(1).upper(), im.group(2) or None
        flags = ["extracted deterministically from a labelled-field PDF text offer "
                 "block — verify before trading"]
        if not currency:
            flags.append("currency not confirmed from the text")
        o = {"product_name": name, "needs_manual_review": True, "error_flags": flags,
             "_structured_row": True, "source_type": "pdf_text"}
        if currency:
            o["currency"] = currency
        if basis in ("case", "cs", "carton"):
            o["price_per_case"] = price
        else:
            o["price_per_unit"] = price
        if pack:
            o["units_per_case"] = float(pack)
        if size_ml:
            o["unit_volume_ml"] = size_ml
        if qty is not None:
            if qunit.startswith(("case", "carton")):
                o["quantity_case"] = qty
            elif qunit.startswith(("bottle", "btl")):
                o["quantity_bottles"] = qty
        if inco:
            o["incoterm"] = inco
        if loc:
            o["location"] = loc
        offers.append(o)
    return offers


# ── Non-offer / promotional lines, name-spec boundary, supplier header ─────────
# Lines that carry a currency amount but are a PROMOTION or a term, never a product
# offer: a strikethrough "was" old price, a "Price down X%", an "Available:" stock
# line, a "Minimum order …" MOQ line, mailing-list footer (Samuel 2026-12-25 #1).
_TXT_PROMO_SKIP_RE = re.compile(
    r"^\s*(?:was\b|price\s+drop|price\s+down|new\s+in\b|below\s+market|available\s*:|"
    r"minimum\s+order|proforma|reply\s+with|search\s+more|set\s+it\s+up|free\s+connector|"
    r"check\s+akay|use\s+claude|trade\s+buyers|unsubscribe|you\s+are\s+receiving|"
    r"\d+%\s+below|prices?\s+excl)",
    re.IGNORECASE)
# Where the pack/size/abv/customs spec starts on a product line — the NAME ends here
# ("Johnnie Walker Black 12 x 1 Ltr x 40% T2" → name "Johnnie Walker Black").
_SPEC_START_RE = re.compile(
    r"\b\d{1,3}\s*[x×/]\s*\d|\b\d{1,4}\s*(?:cl|ml|ltr)\b|\b\d{1,2}\s*%|\bT[12]\b|"
    r"\bPBT\b|\bNRF\b|\bGBX?\b|\bREF\b",
    re.IGNORECASE)
# Supplier from the email header / signature of an offer PDF (Samuel 2026-12-25 #3).
_FROM_RE = re.compile(r"^\s*(?:de|from|von)\s*:\s*(.+)$", re.IGNORECASE)
_EMAIL_RE = re.compile(r"[\w.+-]+@([\w-]+)\.[\w.-]+")
_SIG_COMPANY_RE = re.compile(
    r"\b([A-Z][A-Za-z&.'-]+(?:\s+[A-Za-z&.'()-]+){0,4}\s+"
    r"(?:Ltd|Limited|Trading|Global|Group|Distribution|International|Imports?|Exports?|"
    r"Wholesale|Spirits|Wines?|Drinks|Beverages|B\.?V\.?|GmbH|LLC|Inc\.?|S\.?A\.?|S\.?L\.?|SARL))\b")
_COMPANY_HINT_RE = re.compile(
    r"\b(Ltd|Limited|Trading|Global|Group|Distribution|International|Imports?|Exports?|"
    r"Wholesale|Spirits|Wines?|Drinks|Beverages|Co)\b", re.IGNORECASE)
_GENERIC_MAIL = {"gmail", "outlook", "hotmail", "yahoo", "icloud", "me", "live",
                 "aol", "proton", "protonmail", "gmx", "mail"}


def _norm_cur(tok):
    t = (tok or "").lower().replace(" ", "")
    return _TXT_CUR.get(t) or {"us$": "USD", "€": "EUR", "$": "USD", "£": "GBP"}.get(t)


def _parse_pack_spec(s):
    """(pack, unit_volume_ml, abv) from '12/75cl/40' or '120x5cl 40%'; Nones if absent."""
    m = re.search(r"(\d{1,3})\s*/\s*(\d{2,4})\s*(cl|ml|l)?\s*/\s*(\d{1,2})", s, re.IGNORECASE)
    if m:
        v = float(m.group(2)); u = (m.group(3) or "cl").lower()
        ml = v * 1000 if u == "l" else v if u == "ml" else v * 10
        return int(m.group(1)), ml, float(m.group(4))
    m = re.search(r"(\d{1,3})\s*[x×]\s*(\d{1,4})\s*(cl|ml|l)\b\s*(\d{1,2})?\s*%?", s, re.IGNORECASE)
    if m:
        v = float(m.group(2)); u = m.group(3).lower()
        ml = v * 1000 if u == "l" else v if u == "ml" else v * 10
        return int(m.group(1)), ml, (float(m.group(4)) if m.group(4) else None)
    return None, None, None


def _clean_offer_name(name):
    name = re.sub(r"^\s*[\-\*\u2022\u25cf\u25aa\u2023\u00b7►▶]+\s*", "", name or "")
    name = re.sub(r"^\s*[\-\*\d).\s]+", "", name)
    sm = _SPEC_START_RE.search(name)
    if sm:
        name = name[:sm.start()]
    return re.sub(r"\s{2,}", " ", name).strip(" .,:;-|–—")


def _supplier_from_text(text):
    """The offer document's supplier, from its signature company line or the email
    'From:' sender. None when neither is present. Review-flagged by the caller."""
    if not text:
        return None
    for ln in text.splitlines():                 # per line, so a company never spans a newline
        m = _SIG_COMPANY_RE.search(ln)
        if m:
            return re.sub(r"\s{2,}", " ", m.group(1)).strip()
    for ln in text.splitlines()[:10]:
        fm = _FROM_RE.match(ln)
        if not fm:
            continue
        rest = fm.group(1).strip()
        em = _EMAIL_RE.search(rest)
        disp = (rest[:em.start()] if em else rest).strip(' "<>\t')
        if disp and (_COMPANY_HINT_RE.search(disp) or (disp.isupper() and len(disp) >= 3)):
            return disp
        if em and em.group(1).lower() not in _GENERIC_MAIL:
            return em.group(1).replace("-", " ").title()
        # a personal name on a generic mailbox is not a reliable supplier — leave it
        # unidentified (the row stays flagged) rather than invent one.
    return None


# An Akay/newsletter-style offer block: a product line carrying the pack/size/abv,
# then a standalone "T1, EXW <loc>" line, then "Available: N cases", then the REAL
# per-bottle and per-case prices "USD 4.55/btl" / "USD 54.60/case", then a "was …"
# old price to ignore (Samuel 2026-12-25 #1 — the line scanner read only the "was"
# lines and the MOQ line).
_AKAY_T_ANCHOR = re.compile(r"^\s*(T[12])\s*,\s*([A-Z]{2,4})?\s*(.*)$")
_PER_PRICE_RE = re.compile(
    r"(€|£|US\$|\$|\bUSD\b|\bEUR\b|\bGBP\b)\s*([0-9]+(?:[.,][0-9]{1,2})?)\s*/\s*(btl|bottle|case|cs)\b",
    re.IGNORECASE)
_AVAIL_RE = re.compile(r"available\s*:?\s*([\d,]+)\s*cases?", re.IGNORECASE)
_AKAY_TAG_RE = re.compile(r"^\s*(?:price\s+drop|new\s+in|below\s+market|price\s+down|"
                          r"\d+%\s+below|new\s+in\s+this\s+week|\d{1,3})\s*$", re.IGNORECASE)
# Attribute lines between a product name and its price in dash-block offer emails
# (stock/load, origin, BBD, incoterm, packing, "Price-" label) — skipped when
# searching upward for the real product name (Samuel 2026-12-25 — Beer Stock).
_ATTR_LINE_RE = re.compile(
    r"^\s*(?:\d[\d,]*\s*cases?\b|\d[\d,]*\s*cases?\s*/?\s*(?:per\s*)?load|"
    r".*\borigin\b|bbd\b|best\s*before|ex-?\s*loen|ready\s*stock|on\s*floor|"
    r"lead\s*time|leadtime|packing\b|validity\b|incoterm|delivery\b|available\b|"
    r"price\s*[-:])", re.IGNORECASE)


def extract_akay_offer_blocks(text: str) -> list:
    """Multi-line offer blocks anchored on a standalone 'T1,/T2, <incoterm> <loc>'
    line, taking the REAL per-bottle/per-case prices below and the product name
    above, ignoring the 'was' old price and the MOQ footer. Review-gated; [] when
    no such block is present."""
    lines = [ln.rstrip() for ln in (text or "").splitlines()]
    offers = []
    for i, ln in enumerate(lines):
        am = _AKAY_T_ANCHOR.match(ln.strip())
        if not am:
            continue
        customs = am.group(1).upper()
        inco = (am.group(2) or None)
        loc = (am.group(3) or "").strip(" .,") or None
        # Name: the 1-2 lines above, skipping tag/index/blank lines.
        name_parts, j = [], i - 1
        while j >= 0 and i - j <= 3 and len(name_parts) < 2:
            p = lines[j].strip()
            if not p or _AKAY_TAG_RE.match(p) or _EUR_AMT.search(p):
                break
            name_parts.insert(0, p)
            j -= 1
        raw_name = " ".join(name_parts)
        name = _clean_offer_name(raw_name)
        if len(name) < 3 or not re.search(r"[A-Za-z]{2,}", name):
            continue
        pack, size_ml, abv = _parse_pack_spec(raw_name)
        # Below the anchor: Available stock, then the per-bottle/per-case prices.
        unit = case = cur = qty_cases = None
        k = i + 1
        while k < len(lines) and k <= i + 9:
            p = lines[k].strip()
            if _AKAY_T_ANCHOR.match(p) or re.match(r"^\d{1,3}$", p):
                break                              # next block / next index
            av = _AVAIL_RE.search(p)
            if av and qty_cases is None:
                try:
                    qty_cases = int(av.group(1).replace(",", ""))
                except ValueError:
                    pass
            if re.match(r"^\s*was\b", p, re.IGNORECASE):
                k += 1
                continue                           # strikethrough old price — ignore
            for pm in _PER_PRICE_RE.finditer(p):
                amt = float(pm.group(2).replace(",", "."))
                per = pm.group(3).lower()
                cur = cur or _norm_cur(pm.group(1))
                if per in ("btl", "bottle") and unit is None:
                    unit = amt
                elif per in ("case", "cs") and case is None:
                    case = amt
            k += 1
        if unit is None and case is None:
            continue
        o = {"product_name": name, "custom_status": customs,
             "needs_manual_review": True, "_structured_row": True,
             "source_type": "pdf_text",
             "error_flags": ["extracted deterministically from a multi-line offer "
                             "block (name + T1/T2 + per-bottle/per-case price) — "
                             "verify before trading"]}
        if cur:
            o["currency"] = cur
        if unit is not None:
            o["price_per_unit"] = unit
        if case is not None:
            o["price_per_case"] = case      # Akay labels /btl and /case explicitly
        if pack:
            o["units_per_case"] = float(pack)
        if size_ml:
            o["unit_volume_ml"] = size_ml
        if abv is not None:
            o["alcohol_percent"] = abv
        if inco:
            o["incoterm"] = inco
        if loc:
            o["location"] = loc
        if qty_cases is not None:
            o["quantity_case"] = qty_cases
        offers.append(o)
    return offers


def extract_priced_text_offers(text: str) -> list:
    """Deterministically extract natural-language priced offer lines from a PDF's
    text layer (e.g. "ZEPHYR Gin 70cl 40% - 150 bottles - EUR 12.50 per bottle
    FCA Valencia"). No "@" anchor and no EAN required; no LLM. Every row is
    review-gated. Returns [] when the text carries no such line."""
    offers = []
    _all_lines = (text or "").splitlines()
    for _idx, raw in enumerate(_all_lines):
        line = raw.strip()
        if len(line) < 8 or _TXT_SKIP_RE.search(line) or _TXT_PROMO_SKIP_RE.match(line):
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
        # Customs tier (T1/T2) stated in the spec region before the price — kept so
        # the duty status is not lost (Samuel 2026-12-25 #4; Week 51 "… T2 € 167.00").
        custom = None
        _cm = _TXT_CUSTOMS_RE.search(line[:pm.start()])
        if _cm:
            custom = "T" + _cm.group(1)
        # Product name = the text BEFORE the price, with a leading label, the
        # size/ABV/quantity tokens and separators stripped out.
        name = line[:pm.start()]
        name = re.sub(r"^\s*(?:extra\s+offer|offer|additional|also|plus|note|new)\s*[:\-–]\s*",
                      "", name, flags=re.IGNORECASE)
        name = re.sub(r"^\s*[\-\*\u2022\u25cf\u25aa\u2023\u00b7►▶]+\s*", "", name)
        name = re.sub(r"^\s*[\-\*\d).\s]+", "", name)
        _spec = _SPEC_START_RE.search(name)          # cut the pack/size/abv/customs tail
        if _spec:
            name = name[:_spec.start()]
        name = _TXT_SIZE_RE.sub(" ", name)
        name = _TXT_ABV_RE.sub(" ", name)
        name = _TXT_QTY_RE.sub(" ", name)
        name = re.sub(r"[\-–—|]+", " ", name)
        name = re.sub(r"\s{2,}", " ", name).strip(" .,:;-|")
        # "3 Loads available Rosso €31.50" is a VARIANT line under a base product
        # line; borrow the base so the product reads "Martini Rosso", not "Loads
        # available Rosso" (Samuel 2026-12-25 — Week 51 Martini).
        _fill = re.match(r"^\s*(?:\d+\s+)?(?:loads?\s+available|available|stock|in\s+stock)\s+(.+)$",
                         line[:pm.start()], re.IGNORECASE)
        if _fill:
            _variant = _clean_offer_name(_fill.group(1))
            _base = None
            for _b in range(_idx - 1, max(-1, _idx - 5), -1):
                _p = _all_lines[_b].strip()
                if (_p and re.search(r"[A-Za-z]{2,}", _p) and _SPEC_START_RE.search(_p)
                        and not _TXT_PRICE_RE.search(_p)):
                    _base = _clean_offer_name(_p)
                    break
            name = f"{_base} {_variant}".strip() if _base else _variant
        if len(name) < 3 or not re.search(r"[A-Za-z]", name):
            # The product name may be on the PREVIOUS (wrapped) line, with the price
            # on this one ("●Chinese Corona Extra Cerveza\n…=8800cs@€13.15 …").
            _borrowed = None
            for _b in range(_idx - 1, max(-1, _idx - 3), -1):
                _p = _all_lines[_b].strip()
                if not _p:
                    continue
                if (_TXT_PRICE_RE.search(_p) or _TXT_SKIP_RE.search(_p)
                        or _TXT_PROMO_SKIP_RE.match(_p)):
                    break
                if re.search(r"[A-Za-z]{2,}", _p):
                    _borrowed = _clean_offer_name(_p)
                break
            if not (_borrowed and len(_borrowed) >= 3):
                continue
            name = _borrowed
        # The "name" is only a column LABEL, not a product — a labelled field line
        # like "Price: $675/case" leaves name="Price" (Samuel 2026-12-24 RC-2:
        # Offers Hibiki, 3 rows all named "Price"). Those blocks are read by
        # extract_labeled_offer_blocks instead; drop the label here.
        if _LABEL_WORDS_RE.fullmatch(name.strip().lower()):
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
        if custom:
            o["custom_status"] = custom
        # A trailing attribute line immediately below carries this offer's
        # availability / delivery (Week 51: "1200 cases available ex Loendersloot",
        # or a standalone "Ex Loendersloot"). Consume it ONLY when it has no price
        # of its own, so a following offer's line is never stolen.
        _nxt = None
        for _b in range(_idx + 1, min(len(_all_lines), _idx + 2)):
            _c = _all_lines[_b].strip()
            if _c:
                _nxt = _c
                break
        if _nxt and not _TXT_PRICE_RE.search(_nxt):
            _tm = _TRAILING_AVAIL_RE.match(_nxt)
            if _tm:
                try:
                    _q = int(_tm.group(1).replace(",", ""))
                    if _tm.group(2).lower().startswith(("case", "load")):
                        o.setdefault("quantity_case", _q)
                    else:
                        o.setdefault("quantity_bottles", _q)
                except (ValueError, AttributeError):
                    pass
                if _tm.group(3) and not o.get("location"):
                    o.setdefault("incoterm", "EXW")
                    o["location"] = _tm.group(3)
            else:
                _em = _TRAILING_EX_RE.match(_nxt)
                if _em and not o.get("location"):
                    o.setdefault("incoterm", "EXW")
                    o["location"] = _em.group(1)
        offers.append(o)
    # Merge the MULTI-LINE offer blocks the per-line scan above cannot see:
    # pack/size/abv-anchored blocks (WHISKY) and labelled-field blocks
    # (name / Packing: / Price: / … — Hibiki). Deduped by name + prices.
    _seen = {(_txt_name_key(o), o.get("price_per_unit"), o.get("price_per_case"))
             for o in offers}
    for b in (extract_priced_text_blocks(text) + extract_labeled_offer_blocks(text)
              + extract_akay_offer_blocks(text)):
        key = (_txt_name_key(b), b.get("price_per_unit"), b.get("price_per_case"))
        if key not in _seen:
            _seen.add(key)
            offers.append(b)
    # Attach the document's supplier (email signature / 'From:' sender) to any row
    # that has none, so a supplier visible in the header is not lost (Samuel #3).
    supplier = _supplier_from_text(text)
    if supplier:
        for o in offers:
            if not str(o.get("supplier_name") or "").strip():
                o["supplier_name"] = supplier
                o.setdefault("error_flags", []).append(
                    "supplier taken from the email header/signature — verify")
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
