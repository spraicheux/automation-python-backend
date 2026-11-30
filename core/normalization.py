"""
Product canonical identity (Milestone 5 — normalization).

Fuzzy resolver so "Bailey's", "Baileys", "Baileys Original Irish Cream" collapse
into one canonical key when compared for historical / best-price purposes.

Also handles Unicode / accents deterministically so "Peñasol" and "Rémy Martin"
produce a stable ASCII key ("penasol", "remy martin") that never depends on
which service processed the string. The backend is the single source of truth
for the peer identity — the API surfaces `peer_group_id` on every offer, and
the frontend uses that value directly instead of re-hashing.

MVP: normalize (Unicode fold → lowercase → drop non-ascii-alnum → drop noise
words) and use the result as the join key. Not an edit-distance engine.
"""
import re
import unicodedata

_NOISE_TOKENS = {
    "the", "and", "&", "original", "classic", "edition", "premium",
    "int", "intl", "international",
}


_APOSTROPHES = "'’‘ʼ`´"  # ASCII, ’ ‘ ʼ ` ´

# Latin-alphabet ligatures that NFKD leaves alone (they're "letters", not
# compatibility forms). Expand them by hand so "Æther" doesn't drop to
# "ther" and collide with anything starting with "ther".
_LIGATURES = {
    "æ": "ae", "Æ": "AE",
    "œ": "oe", "Œ": "OE",
    "ø": "o",  "Ø": "O",
    "ß": "ss",
    "ð": "d",  "Ð": "D",
    "þ": "th", "Þ": "TH",
}


def _fold(s: str) -> str:
    """
    Deterministic Unicode → ASCII-ish fold.
      - Apostrophes (ASCII + curly + prime + backtick + acute) are stripped
        first so "Daniel's" survives as "daniels" rather than splitting on
        the punctuation.
      - Hand-expanded Latin ligatures (Æ→AE, Œ→OE, ß→ss, Ø→O, Ð→D, Þ→TH)
        because NFKD leaves those atomic.
      - NFKD decomposes accented chars into base + combining marks
        (é → e + combining-acute; ñ → n + combining-tilde).
      - Combining marks (category "Mn") are dropped.
      - Compatibility decomposition also flattens things like ﬁ → fi, ² → 2.
      - casefold() lower-cases across scripts.
    Non-Latin scripts (Cyrillic, CJK) survive as-is at this stage; the
    subsequent [^a-z0-9] filter drops them. That collision risk is
    accepted for MVP — the alternative (transliteration) is a bigger
    dependency for the marginal benefit of matching cross-script spellings.
    """
    if not s:
        return ""
    raw = str(s)
    raw = raw.translate({ord(a): None for a in _APOSTROPHES})
    for lig, repl in _LIGATURES.items():
        if lig in raw:
            raw = raw.replace(lig, repl)
    decomposed = unicodedata.normalize("NFKD", raw)
    stripped = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
    return stripped.casefold()


def canonical_brand(s: str | None) -> str:
    if not s:
        return ""
    v = _fold(s)
    v = re.sub(r"[^a-z0-9]+", " ", v)
    v = re.sub(r"\s+", " ", v).strip()
    return v


def canonical_product(s: str | None) -> str:
    if not s:
        return ""
    v = _fold(s)
    v = re.sub(r"\b(gbx|gb|nrf|rf|coded|not\s+found)\b", " ", v)
    # Strength ("5.0%", "40 %") lives in alcohol_percent and NEVER in the product
    # identity. One reader leaves it in the name (Ashmere "Kestrel Strand Pils 330
    # ml 5.0%" → canonical "…pils 5 0"), another extracts it to a field (Northwick
    # "Strand Pils" → "…pils"), which split the SAME product into two canonical
    # identities / comparison groups across suppliers (Samuel 2026-11-29: A01≠W01,
    # A03≠W03). A number followed by "%" is unambiguously a percentage here, so
    # dropping it before the punctuation fold makes both readers key identically;
    # the real strength still separates 5% from 0% via the alcohol_percent SKU slot.
    v = re.sub(r"\d+(?:[.,]\d+)?\s*%", " ", v)
    # Vintage ("vintage 2024") lives in the vintage SKU slot, not the identity. One
    # reader leaves "vintage 2024" in the name (Ashmere B06 → canonical "…rose
    # vintage 2024"), another extracts it to the vintage field (Northwick W19 →
    # "…rose" | vintage 2024), which split the SAME wine across suppliers (Samuel
    # 2026-11-30: B06≠W19). Drop the "vintage <year>" token (and a stray "vintage")
    # so both readers key identically; the year still separates 2024 from 2025 via
    # the vintage slot.
    v = re.sub(r"\bvintage\s+\d{4}\b", " ", v)
    v = re.sub(r"\bvintage\b", " ", v)
    v = re.sub(r"[^a-z0-9]+", " ", v)
    tokens = [t for t in v.split() if t and t not in _NOISE_TOKENS]
    return " ".join(tokens)


# Liquor-category descriptors that some sources glue onto the brand or emit as
# the whole product name (e.g. Chinese "Baijiu" prepended to "Wu Liang Ye", or
# a row whose product_name is literally "Baijiu"). These are the category, not
# an identity, so they must not sit in the displayed brand / product name —
# otherwise the same product splits into inconsistent identities across files
# ("BaijiuWu Liang Ye" vs "Wu Liang Ye"). Raw values stay preserved in the
# *_raw columns; this only cleans the canonical display value.
_CATEGORY_DESCRIPTORS = ("baijiu",)


def _strip_category_prefix(text: str) -> str:
    """Remove a leading liquor-category descriptor from a brand/name, whether
    space-separated ("Baijiu Wu Liang Ye") or glued ("BaijiuWu Liang Ye")."""
    if not text:
        return text
    out = text
    for cat in _CATEGORY_DESCRIPTORS:
        # space/punctuation-separated prefix
        m = re.match(rf"(?i)\s*{cat}[\s\-_.]+", out)
        if m and m.end() < len(out):
            out = out[m.end():].strip()
            continue
        # glued to the real brand, next char starts a new word (upper/lower)
        m = re.match(rf"(?i){cat}(?=[A-Za-z])", out)
        if m and m.end() < len(out):
            out = out[m.end():].strip()
    return out


def clean_product_key(key: str | None) -> str:
    """Strip commercial/customs tokens from a product_key so the key identifies
    the product, not its trade terms. Customs status (T1/T2) lives in
    custom_status and refillable status (RF/NRF) in refillable_status, so those
    tokens must not sit in the displayed product_key (Samuel: "product_key still
    embeds _T2_"). Volume/pack tokens (700ML, 6X70CL) are product attributes and
    are kept."""
    if not key:
        return key or ""
    k = str(key)
    # drop T1/T2 and RF/NRF wherever they appear as their own token
    k = re.sub(r"(?i)(?<![A-Za-z0-9])(?:T[12]|N?RF)(?![A-Za-z0-9])", "_", k)
    # collapse the separators left behind and trim
    k = re.sub(r"_+", "_", k).strip("_")
    return k


def reconcile_error_flags(flags, *, price_per_case=None, units_per_case=None):
    """Drop stale / contradictory notes whose condition no longer holds after
    corrections (client §5 — "regenerate or remove stale notes").

    - "price_per_unit calculated from price_per_case / units_per_case" is FALSE
      when either the case price or the case pack is absent — the per-unit price
      could not have been derived from them (Edo: both null, note was a leftover
      from the earlier units_per_case=112 packaging bug).
    - "price ambiguous — assumed per case" is FALSE when there is no case price,
      or when a "Price on request" note is also present — a no-price offer
      cannot also carry a price "assumed per case" (Jack Daniel's & Coca-Cola).
    """
    if not isinstance(flags, list):
        return flags
    ppc_missing = price_per_case in (None, "", 0, 0.0)
    upc_missing = units_per_case in (None, "", 0, 0.0)
    por_present = any(isinstance(f, str) and "Price on request" in f for f in flags)

    def _keep(f):
        if not isinstance(f, str):
            return True
        if "calculated from price_per_case" in f and (ppc_missing or upc_missing):
            return False
        if "price ambiguous" in f and (ppc_missing or por_present):
            return False
        return True

    return [f for f in flags if _keep(f)]


def build_product_key(brand: str | None, product_name: str | None,
                      unit_volume_ml=None, units_per_case=None) -> str:
    """Deterministic product identity key: BRAND_NAME_<size>ML_<pack>.

    Built the SAME way for every ingest path (structured XLSX and free-text
    LLM) so the key never depends on what the model happened to emit. Rules
    the client flagged (§4):
      • Brand is ALWAYS included, so a bare "VSOP" from one brand can never
        group with another brand's VSOP (Martell vs Rémy vs Hennessy).
      • The pack token is units_per_case (bottles per case) ONLY — never
        cases_per_pallet. A logistics value like "112 cases/pallet" must not
        enter identity ("112CS" on the Edo Johnnie Walker key).
      • Size / pack are omitted when unknown rather than faked, so an unknown
        pack simply yields a shorter key, not a wrong one.
    Customs / refillable tokens (T1/T2, RF/NRF) are stripped by
    clean_product_key afterwards.
    """
    b = (brand or "").strip()
    p = (product_name or "").strip()
    parts: list[str] = []
    if b and b.lower() != "not found":
        parts.append(b)
    if p and p.lower() != "not found" and p.lower() != b.lower():
        parts.append(p)
    if not parts:
        parts.append(p or b or "UNKNOWN")
    try:
        vol = float(unit_volume_ml) if unit_volume_ml not in (None, "", "Not Found") else None
    except (TypeError, ValueError):
        vol = None
    if vol and vol > 0:
        parts.append(f"{int(vol)}ML" if vol == int(vol) else f"{vol}ML")
    try:
        upc = float(units_per_case) if units_per_case not in (None, "", "Not Found") else None
    except (TypeError, ValueError):
        upc = None
    if upc and upc > 1:  # a pack of 1 (loose) adds nothing to identity
        parts.append(f"{int(upc)}" if upc == int(upc) else f"{upc}")
    raw = "_".join(parts)
    key = re.sub(r"[ /&.]+", "_", raw)
    key = re.sub(r"_+", "_", key).strip("_").upper()
    return clean_product_key(key)


def depollute_identity(brand: str | None, product_name: str | None):
    """Strip category descriptors from brand/name and replace a name that is
    only a category word with the brand, so one product keeps one identity.
    A blank / "Not Found" product name falls back to the brand — many spirits
    and perfumes are single-product brands (Disaronno, Cointreau, Tia Maria,
    Licor 43, Paloma Picasso …) whose name IS the brand, and a blank name made
    the UI fall back to the product_key. Returns (brand, product_name)."""
    b_in, p_in = (brand or ""), (product_name or "")
    b = _strip_category_prefix(b_in).strip()
    # client §4 — trade tokens (customs T1/T2, refillable RF/NRF, gift-box
    # GBX/NGBX) belong in custom_status / refillable_status / gift_box, NOT in
    # the product description. Strip them from the name (and brand) so a
    # Jim Beam row never reads "White RF T1" and a Rémy VSOP never reads
    # "VSOP GBX". They are preserved in their own structured fields upstream.
    b = _strip_trade_tokens(b)
    p = _strip_trade_tokens(p_in)
    # A name that is blank, "Not Found", only a category descriptor, or only a
    # pack/size token (e.g. "12x", "6x70cl", "12x1L" — the case prefix captured
    # as the name) is not a usable product name → fall back to the brand.
    if (_fold(p).strip() in _CATEGORY_DESCRIPTORS
            or str(p).strip().lower() in ("", "not found")
            or _PACK_TOKEN_RE.match(str(p))):
        p = b or b_in
    p = _strip_category_prefix(p).strip()
    return (b or b_in or brand), (p or b or p_in or product_name)


# Trade tokens that leak into product_name/brand from free-text offers. Matched
# as whole tokens, case-insensitive: customs T1/T2, refillable RF/NRF, gift-box
# GBX/NGBX. Kept narrow so a real word is never clipped.
_TRADE_TOKEN_RE = re.compile(r'(?i)(?<![A-Za-z0-9])(?:T[12]|N?RF|N?GBX)(?![A-Za-z0-9])')


def _strip_trade_tokens(s: str | None) -> str:
    if not s:
        return s or ""
    out = _TRADE_TOKEN_RE.sub(' ', str(s))
    out = re.sub(r'\s{2,}', ' ', out).strip(" ,-")
    return out.strip()


# A product name that is nothing but a pack/size token: "12x", "6 x", "12x70cl",
# "24x20cl", "6x1L". These are the case configuration, not a product name.
_PACK_TOKEN_RE = re.compile(r"(?i)^\s*\d+\s*x\s*(\d+(\.\d+)?\s*(cl|ml|l|cls)?\s*)*$")


def _normalize_location(s: str | None) -> str:
    """
    Fold a location string the same way we fold brands, then take the first
    proper-noun token so "EXW Rotterdam" / "Rotterdam Port" / "rotterdam"
    collapse to "rotterdam" but "Rotterdam" and "Dubai" stay separate.
    """
    if not s:
        return ""
    v = _fold(s)
    if v.strip() in ("not found", "none", "unknown", "n a", "na", ""):
        return ""
    v = re.sub(r"[^a-z0-9]+", " ", v).strip()
    # Drop leading incoterm-like tokens someone shoved into the location field.
    tokens = v.split()
    while tokens and tokens[0] in {"exw", "fob", "cif", "dap", "ddp", "cfr", "cpt", "fca", "ex"}:
        tokens = tokens[1:]
    return tokens[0] if tokens else ""


def _norm_incoterm(s: str | None) -> str:
    """Normalise incoterm; unknown / 'Not Found' collapses to empty."""
    if not s:
        return ""
    v = str(s).upper().strip()
    if v in {"NOT FOUND", "NONE", "UNKNOWN", "N/A", "NA", ""}:
        return ""
    return v


def _norm_num(v, decimals: int = 0) -> str:
    """Numeric field to a canonical string. Empty for None so blanks collapse."""
    if v in (None, ""):
        return ""
    try:
        return f"{float(v):.{decimals}f}"
    except (TypeError, ValueError):
        return ""


def _norm_upc(v) -> str:
    """Units-per-case key component. A loose pack (None / 0) and a single-unit
    pack (1) are the same physical thing, so they must collapse to one key —
    otherwise the same-EAN offers (e.g. NARS 30ml, one supplier with upc=null
    and one with upc=1) split into two peer groups and a historical offer is
    dropped from Best Prices. Any pack of >1 keeps its real count.
    """
    try:
        n = float(v) if v not in (None, "") else None
    except (TypeError, ValueError):
        n = None
    if n is None or n <= 1:
        return "1"
    return f"{n:.0f}"


def _norm_text(s: str | None) -> str:
    """Short text field (vintage, age statement, edition) folded to bare letters."""
    if not s:
        return ""
    v = _fold(s)
    v = re.sub(r"[^a-z0-9]+", " ", v).strip()
    return v


# Perfume FORMAT acronyms (eau de toilette / parfum …). The family rolls up
# across formats ("Dior Sauvage EDT" and "EDP" are one family), and the format is
# preserved separately in perfume_format for the SKU / peer key — so a format
# token that leaked into the product NAME on one extraction run but sat only in
# perfume_format on another must not split the family (Samuel 2026-11-28: W04
# Linden Vault EDP changed canonical identity between import orders).
_FAMILY_FORMAT_TOKENS = {"edt", "edp", "edc", "edf", "parfum", "extrait", "cologne"}

# Descriptor tokens the pipeline already captures in dedicated attribute fields
# (size → unit_volume_ml, retail state → retail_state, format → perfume_format) and
# that therefore must NOT leak into the FAMILY identity when one extraction run packs
# them into the product NAME while another leaves them in their own field (Samuel
# 2026-11-28: W04 "Linden Vault EDP 50ml retail boxed" vs "Linden | Vault" gave two
# different canonical identities / comparison groups across import orders).
_FAMILY_DROP_TOKENS = _FAMILY_FORMAT_TOKENS | {
    "retail", "tester", "testers", "sample", "samples",   # retail_state
    "boxed", "box", "boxes", "unboxed", "giftbox",        # packaging, not identity
    "ml", "cl", "ltr", "litre", "liter",                  # bare volume units
}
# A volume/size token (number + unit, e.g. "50ml", "70cl", "1l") — the magnitude
# lives in unit_volume_ml, never in the family identity. Bare numbers are left alone
# so a brand that legitimately carries a number (e.g. "Pastis 51") is never merged,
# EXCEPT when the bare number is immediately followed by a volume unit ("50 ml"
# written with a space): then it is a size, and dropping it keeps the family identity
# identical whether the extractor wrote "50ml" or "50 ml" — so the same product reads
# the same across the text and the structured readers (W04 Linden Vault vs A05).
_FAMILY_SIZE_RE = re.compile(r"^\d+(?:[.,]\d+)?(?:ml|cl|l|ltr|litre|liter|g|kg|oz)$")
_FAMILY_SIZE_UNIT_WORDS = {"ml", "cl", "l", "ltr", "litre", "liter", "g", "kg", "oz"}
_BARE_NUMBER_RE = re.compile(r"^\d+(?:[.,]\d+)?$")


def product_family_id(brand: str | None, product_name: str | None) -> str:
    """
    LEVEL A — FAMILY identity. Answers: "is this the same product family,
    regardless of size / ABV / edition?"
      Hennessy VS 350ml and Hennessy VS 700ml → same family
      Dior Sauvage EDT and Dior Sauvage EDP  → same family
    Used for: search, cross-size roll-up, storytelling ("all Hennessy VS
    offers this week"). NEVER for dedup, Best Price, or benchmarking —
    those need the SKU-level identity below.

    The brand and product name are merged into ONE ordered, de-duplicated token
    stream so the family identity does NOT depend on where the extractor drew the
    brand vs product-name boundary — "Linden | Vault" and "Linden Vault | EDP"
    (and "Dunlin Wharf | Soda" vs "Dunlin | Wharf Soda") fold to the same family.
    This is what makes the key stable across extraction runs / import orders.
    """
    seen: list[str] = []
    toks = f"{canonical_brand(brand)} {canonical_product(product_name)}".split()
    i, n = 0, len(toks)
    while i < n:
        tok = toks[i]
        # "50 ml" written with a space → number + unit is a size pair: drop both.
        if (i + 1 < n and _BARE_NUMBER_RE.match(tok)
                and toks[i + 1] in _FAMILY_SIZE_UNIT_WORDS):
            i += 2
            continue
        if tok in _FAMILY_DROP_TOKENS or _FAMILY_SIZE_RE.match(tok):
            i += 1
            continue
        if tok not in seen:
            seen.append(tok)
        i += 1
    return " ".join(seen)


# Historical alias — was used everywhere pre-split. Keep pointing at the
# family identity so old call sites don't silently switch meaning.
canonical_product_id = product_family_id


def ean_key(ean_code: str | None) -> str:
    """
    Normalise an EAN / GTIN to bare digits. Suppliers write them in many
    forms — "3348901234567", "3348901.234567", "EAN 3348901234567". Keep
    only the digits so all forms fold to the same slug; return "" when
    nothing usable is present, so downstream can treat "no EAN provided"
    as a fallback path (see the resolver logic in the Best Prices API).
    """
    if not ean_code:
        return ""
    digits = re.sub(r"\D+", "", str(ean_code))
    # A real EAN is 8, 12, 13 or 14 digits (EAN-8 / UPC / EAN-13 / GTIN-14).
    # Anything else is data we don't trust — treat as unknown.
    if len(digits) not in (8, 12, 13, 14):
        return ""
    # Validate the GS1 check digit (last digit) for EAN-8, EAN-13, GTIN-14.
    # EAN/GTIN check digit: sum alternating weights 3 and 1 from right-to-left
    # on all but the last digit; check digit = (10 - (sum % 10)) % 10.
    total = 0
    for i, d in enumerate(reversed(digits[:-1])):
        total += int(d) * (3 if i % 2 == 0 else 1)
    expected = (10 - (total % 10)) % 10
    if int(digits[-1]) != expected:
        return ""
    return digits


def sku_identity(
    brand: str | None,
    product_name: str | None,
    unit_volume_ml: float | int | None = None,
    units_per_case: float | int | None = None,
    alcohol_percent: float | int | None = None,
    vintage: str | None = None,
    age_statement: str | None = None,
    edition: str | None = None,
    # Multi-category (Phase 3 M1) — category comes first so a perfume
    # can never accidentally share an SKU with a cosmetic that has the
    # same brand + product name.
    category_slug: str | None = None,
    # Perfume / cosmetics discriminators
    perfume_format: str | None = None,  # EDT | EDP | Parfum | Cologne
    retail_state: str | None = None,    # retail | tester | sample
    gender: str | None = None,
    shade: str | None = None,
    product_type: str | None = None,    # cosmetics: lipstick | foundation | …
    size_weight_g: float | int | None = None,  # cosmetics (solids)
    range_name: str | None = None,      # e.g. Dior "Sauvage"
) -> str:
    """
    LEVEL B — SKU / physical-product identity from ATTRIBUTES ONLY.
    Answers: "is this the same physical product on paper, regardless of
    who's selling it or under what terms?" Dedup and "same SKU across
    suppliers" comparisons use this key ANDed with the EAN resolver
    (see ean_key + best-prices API): two rows are the same SKU when
    this key matches AND their EANs are compatible (both blank, one
    blank, or the same digits). Rows with contradicting EANs stay
    separate and get a needs-review flag.

    EAN is DELIBERATELY NOT in the hash. A supplier who left EAN blank
    would otherwise never match against a supplier who filled it in.
    Keeping EAN out of the key and reconciling it separately is what
    lets us honour the client's "one EAN known → fall back to full
    attributes" rule.
    """
    return "|".join([
        (category_slug or "").lower().strip(),  # first: split categories cleanly
        product_family_id(brand, product_name),
        _norm_text(range_name),
        _norm_num(unit_volume_ml, 0),
        _norm_upc(units_per_case),
        _norm_num(alcohol_percent, 1),
        _norm_text(vintage),
        _norm_text(age_statement),
        _norm_text(edition),
        _norm_text(perfume_format),
        _norm_text(retail_state),
        _norm_text(gender),
        _norm_text(shade),
        _norm_text(product_type),
        _norm_num(size_weight_g, 1),
    ])


def is_peer_group_qualified(incoterm: str | None, location: str | None) -> bool:
    """
    A peer comparison is only "qualified" (i.e. safe to raise a NEW XM LOW
    or trusted Best Price signal from) when both the commercial term
    (incoterm) and the origin (location) are known. Two rows both missing
    incoterm technically hash to the same peer key, but they are NOT a
    trustworthy apples-to-apples comparison — they might come from any
    incoterm at any location. Callers must downgrade the signal for
    unqualified peers.
    """
    return bool(_norm_incoterm(incoterm)) and bool(_normalize_location(location))


def peer_group_id(
    brand: str | None,
    product_name: str | None,
    unit_volume_ml: float | int | None = None,
    units_per_case: float | int | None = None,
    incoterm: str | None = None,
    location: str | None = None,
    alcohol_percent: float | int | None = None,
    vintage: str | None = None,
    age_statement: str | None = None,
    edition: str | None = None,
    ean_code: str | None = None,
    category_slug: str | None = None,
    perfume_format: str | None = None,
    retail_state: str | None = None,
    gender: str | None = None,
    shade: str | None = None,
    product_type: str | None = None,
    size_weight_g: float | int | None = None,
    range_name: str | None = None,
    custom_status: str | None = None,   # T1 (in-bond) vs T2 (duty-paid)
) -> str:
    """
    LEVEL C — COMMERCIAL peer-group identity. Answers: "are these two
    offers genuinely comparable for Best Price / historical benchmarking?"
    Builds on the SKU key (level B) by adding the terms of delivery.

    Includes every discriminator that could make two offers not apples-to-
    apples on a trading desk:
      - unit_volume_ml, units_per_case   → pack format
      - incoterm                         → term of delivery
      - location                         → EXW Rotterdam ≠ EXW Dubai
      - alcohol_percent (0.1° bin)       → 40% ≠ 43% is a different SKU
      - vintage                          → 2018 ≠ 2019 for wines
      - age_statement                    → 12YO ≠ 18YO for whisky
      - edition                          → Special / Limited / Reserve

    Multi-category will add: EAN, format (EDT/EDP/Parfum), tester/retail,
    size, gender, shade. Perfume-safe fields fold via `_norm_text` on the
    same principle — never store the raw string in the key, always the fold.

    Blank fields collapse (empty string), so a row missing ABV still peers
    with another row missing ABV. But a peer group that contains any row
    missing incoterm or location is NOT considered qualified for trusted
    signals — see is_peer_group_qualified(). The dashboard downgrades
    NEW XM LOW and Best Price alerts on unqualified peers.
    """
    # EAN sits in the peer key so two rows with genuinely different EANs
    # (different SKUs that share every text attribute — reformulations,
    # regional variants) don't get benchmarked against each other. Rows
    # without EAN slot into the ""-EAN bucket and rely on the attribute
    # match; the Best Prices resolver then reconciles blank-vs-known EAN
    # per the client's fallback rule (one EAN known → attributes decide).
    return "|".join([
        sku_identity(
            brand, product_name,
            unit_volume_ml=unit_volume_ml,
            units_per_case=units_per_case,
            alcohol_percent=alcohol_percent,
            vintage=vintage,
            age_statement=age_statement,
            edition=edition,
            category_slug=category_slug,
            perfume_format=perfume_format,
            retail_state=retail_state,
            gender=gender,
            shade=shade,
            product_type=product_type,
            size_weight_g=size_weight_g,
            range_name=range_name,
        ),
        ean_key(ean_code),
        _norm_incoterm(incoterm),
        _normalize_location(location),
        # Customs status is a material commercial discriminator: a T1 (in-bond,
        # no duty) offer is not the same cost basis as a T2 (duty-paid) offer,
        # so they must NOT share a peer group even with an identical EAN. An
        # unspecified status folds to "" and still peers with another
        # unspecified row (the known-vs-known split is the one that matters).
        _norm_text(custom_status),
    ])


def peer_group_id_from_ean(
    ean_code: str | None,
    incoterm: str | None = None,
    location: str | None = None,
    custom_status: str | None = None,
    perfume_format: str | None = None,
    retail_state: str | None = None,
) -> str | None:
    """
    EAN-primary peer group key. When a valid EAN is present, two records
    with the same EAN, incoterm, delivery location AND customs status are the
    same peer regardless of how each supplier formatted the product name.
    Customs status is included so a T1 (in-bond) offer is never grouped with a
    T2 (duty-paid) offer of the same EAN — an unspecified status folds to ""
    and still peers with another unspecified row. perfume_format
    (EDP/EDT/EDC/Parfum/Cologne/EDF) and retail_state (retail/tester/
    sample/miniature) are also included so a shared EAN cannot silently
    merge commercially distinct variants (Samuel acceptance v1 R-11:
    "EDT and tester must be separated or explicitly held for identity
    review despite shared EAN"). Non-perfume rows pass None/empty for
    both fields and still peer with other non-perfume rows of the same
    EAN. Returns None when no valid EAN is provided — callers fall back
    to the attribute-based peer_group_id.
    """
    ean = ean_key(ean_code)
    if not ean:
        return None
    cs = _norm_text(custom_status)
    pf = _norm_text(perfume_format)
    rs = _norm_text(retail_state)
    return f"ean:{ean}|{_norm_incoterm(incoterm)}|{_normalize_location(location)}|{cs}|{pf}|{rs}"


# ── Backward-compat shim ────────────────────────────────────────────────────
# Older call sites still pass the pre-split (brand, name, vol, upc, incoterm)
# signature. Keep the function name resolving to peer_group_id so nothing
# silently disagrees on identity mid-migration.
def canonical_key(brand: str | None, product_name: str | None,
                  unit_volume_ml: float | int | None,
                  units_per_case: float | int | None,
                  incoterm: str | None = None,
                  location: str | None = None,
                  alcohol_percent: float | int | None = None,
                  vintage: str | None = None) -> str:
    """Alias for peer_group_id. Prefer peer_group_id directly in new code."""
    return peer_group_id(
        brand, product_name,
        unit_volume_ml=unit_volume_ml,
        units_per_case=units_per_case,
        incoterm=incoterm,
        location=location,
        alcohol_percent=alcohol_percent,
        vintage=vintage,
    )


if __name__ == "__main__":
    # Smoke test — different spellings of the same product should collapse
    cases = [
        ("Baileys", "Original Irish Cream", 700, 6, "EXW"),
        ("Bailey's", "Original Irish Cream", 700, 6, "EXW"),
        ("Baileys", "The Original Irish Cream", 700, 6, "EXW"),
        ("BAILEYS", "Original Irish Cream Classic", 700, 6, "EXW"),
    ]
    for c in cases:
        print(canonical_key(*c))
