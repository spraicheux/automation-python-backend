import os
import re
import asyncio
import json
import base64
import pandas as pd
from typing import Dict, Any, List, Optional
from openai import AsyncOpenAI
from dotenv import load_dotenv
import logging
import traceback
from core.openai_health import OpenAICreditsExhausted

# Root logging configured in entry points
logger = logging.getLogger(__name__)

load_dotenv()

# 90-second per-request timeout so a single slow OpenAI call can't hang the
# celery worker forever. On timeout the SDK raises `openai.APITimeoutError`
# which the surrounding try/except catches and moves on to the next batch.
client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"), timeout=90.0, max_retries=1)


# ─── Per-job token/cost metering ────────────────────────────────────────────────
# Read-only accounting: a thin pass-through on the completions endpoint records
# response.usage per job so we can report exact tokens + cost per file. It never
# alters the response and never raises. The worker runs one job at a time
# (--pool=solo), so a module-level "current job" is safe; the worker brackets a
# run with usage_begin()/usage_finish().
_USAGE_CURRENT_JOB: Optional[str] = None
_USAGE_ACC: Dict[str, Dict[str, Any]] = {}

# USD per 1M tokens (input, output). Token COUNTS are exact from the API; only this
# $ conversion is a rate — reconcile against the OpenAI invoice if rates change.
_PRICE_PER_M = {
    "gpt-4o":     (2.50, 10.00),
    "gpt-5-nano": (0.05,  0.40),
}

def usage_begin(job_id: str) -> None:
    """Start metering for a job (worker calls this before process_offer)."""
    global _USAGE_CURRENT_JOB
    if not job_id:
        return
    _USAGE_CURRENT_JOB = job_id
    _USAGE_ACC[job_id] = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "by_model": {}}

def _usage_record(model: Any, usage: Any) -> None:
    jid = _USAGE_CURRENT_JOB
    if not jid or jid not in _USAGE_ACC or usage is None:
        return
    acc = _USAGE_ACC[jid]
    pt = int(getattr(usage, "prompt_tokens", 0) or 0)
    ct = int(getattr(usage, "completion_tokens", 0) or 0)
    acc["calls"] += 1
    acc["prompt_tokens"] += pt
    acc["completion_tokens"] += ct
    bm = acc["by_model"].setdefault(str(model), {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
    bm["calls"] += 1; bm["prompt_tokens"] += pt; bm["completion_tokens"] += ct

def usage_finish(job_id: str) -> Dict[str, Any]:
    """Stop metering and return {calls, prompt_tokens, completion_tokens, by_model,
    cost_usd}. Empty dict if nothing was recorded."""
    global _USAGE_CURRENT_JOB
    acc = _USAGE_ACC.pop(job_id, None)
    if _USAGE_CURRENT_JOB == job_id:
        _USAGE_CURRENT_JOB = None
    if not acc:
        return {}
    cost = 0.0
    for m, b in acc["by_model"].items():
        pin, pout = _PRICE_PER_M.get(m, _PRICE_PER_M["gpt-4o"])
        c = b["prompt_tokens"] / 1_000_000 * pin + b["completion_tokens"] / 1_000_000 * pout
        b["cost_usd"] = round(c, 4)
        cost += c
    acc["cost_usd"] = round(cost, 4)
    acc["pricing_per_million_usd"] = _PRICE_PER_M
    return acc

def _current_job_cost_usd() -> float:
    """AI cost accumulated for the job currently being metered (0 when none)."""
    jid = _USAGE_CURRENT_JOB
    acc = _USAGE_ACC.get(jid) if jid else None
    if not acc:
        return 0.0
    c = 0.0
    for m, b in acc.get("by_model", {}).items():
        pin, pout = _PRICE_PER_M.get(m, _PRICE_PER_M["gpt-4o"])
        c += b["prompt_tokens"] / 1_000_000 * pin + b["completion_tokens"] / 1_000_000 * pout
    return c

def _call_cost_usd(model: Any, usage: Any) -> float:
    """USD cost of a SINGLE finished call, from its response usage + model price.
    Fed into the process-wide accumulator so simultaneous documents share the
    AI budget (Samuel review-2 §5)."""
    if usage is None:
        return 0.0
    pin, pout = _PRICE_PER_M.get(str(model), _PRICE_PER_M["gpt-4o"])
    pt = int(getattr(usage, "prompt_tokens", 0) or 0)
    ct = int(getattr(usage, "completion_tokens", 0) or 0)
    return pt / 1_000_000 * pin + ct / 1_000_000 * pout


# Install the metering wrapper once, so all ~9 call sites are covered with no edits.
# It also enforces the in-flight AI spend cap (Samuel workstream F): once a document's
# accumulated AI cost reaches AI_SPEND_CAP_USD, the next call is refused so spend can
# never run past the cap. The cap is OFF by default, so default behaviour is unchanged.
_orig_chat_create = client.chat.completions.create
async def _metered_chat_create(*args, **kwargs):
    # Universal safe-default gate (Samuel review-3 §4): NO paid AI call reaches the
    # external API unless an operator has explicitly authorised the fallback
    # (AI_FALLBACK_AUTHORISED=1). This is the single choke point every extraction
    # route funnels through (client.chat.completions.create is monkeypatched to it
    # below), so the guard applies to spreadsheets, PDFs, email and WhatsApp alike,
    # not just the Excel path. Off by default → unauthorised spend is impossible.
    try:
        from core.cost_guard import fallback_authorised, AIFallbackNotAuthorised
        if not fallback_authorised():
            logger.warning("[cost_guard] AI call refused — paid fallback not authorised "
                           "(set AI_FALLBACK_AUTHORISED=1 to allow); no request sent")
            raise AIFallbackNotAuthorised()
    except ImportError:
        pass
    try:
        from core.cost_guard import (cap_usd, global_cap_usd, global_spent_usd,
                                     AICostCapExceeded)
        _cap = cap_usd()
        _gcap = global_cap_usd()
    except Exception:
        _cap = 0.0
        _gcap = 0.0
    # Per-document hard cap (existing).
    if _cap > 0:
        _spent = _current_job_cost_usd()
        if _spent >= _cap:
            logger.warning(f"[cost_guard] AI spend cap ${_cap:.2f} reached "
                           f"(${_spent:.2f} this document) — refusing further AI calls")
            raise AICostCapExceeded(_spent, _cap)
    # Process-wide hard backstop — bounds the TOTAL across all documents being
    # processed simultaneously, so concurrent jobs cannot collectively overspend
    # even though each stays under its own per-document cap (Samuel review-2 §5).
    if _gcap > 0:
        _gs = global_spent_usd()
        if _gs >= _gcap:
            logger.warning(f"[cost_guard] process-wide AI budget ${_gcap:.2f} reached "
                           f"(${_gs:.2f} across all documents) — refusing further AI calls")
            raise AICostCapExceeded(_gs, _gcap)
    resp = await _orig_chat_create(*args, **kwargs)
    try:
        _usage_record(kwargs.get("model"), getattr(resp, "usage", None))
    except Exception:
        pass
    # Add this call's cost to the shared process-wide total.
    try:
        from core.cost_guard import note_spend
        note_spend(_call_cost_usd(kwargs.get("model"), getattr(resp, "usage", None)))
    except Exception:
        pass
    return resp
client.chat.completions.create = _metered_chat_create


# ──────────────────────────────────────────────────────────────────────────────
# SHARED EXTRACTION RULES — used in BOTH extract_offer and Excel batch prompts
# ──────────────────────────────────────────────────────────────────────────────
SHARED_EXTRACTION_RULES = """
══════════════════════════════════════════════════════════════════════
RULE 0.0 — COMMERCIAL LINE INTEGRITY (NEVER MIX DATA BETWEEN PRODUCTS)
══════════════════════════════════════════════════════════════════════
Each offer is SELF-CONTAINED. Many emails list one product block after
another, often delimited by a reference line (e.g. "REF · 2026-01971",
"ELIXEMARKET REF", "Item 3"). Extract every field ONLY from inside that
product's own block.

 • NEVER copy a price, quantity, incoterm, location, delivery term or date
   from a neighbouring product. If a block states a quantity but NO price,
   leave price null. If it states a price but NO quantity, leave quantity
   null. A missing field is null — it is NEVER the next product's value.
 • "3,200 cs" with no price → quantity_case=3200, price null.
   "€42.48/cs" with no quantity → price_per_case=42.48, quantity null.
 • Two delivery terms + two prices on ONE line (e.g.
   "4,76eur exw Germany, DAP Riga 4,80eur") = TWO rows: one EXW Germany
   @4.76 and one DAP Riga @4.80. NEVER merge locations into "Germany OR
   Riga" or keep only one. (See Rule 6 — one row per incoterm.)
 • Quantity "30 pallets per 112cs" / "30 pallets × 112 cases" means 30
   pallets, 112 CASES PER PALLET → quantity_pallets=30, cases_per_pallet=112
   (total 3360 cases). The "112cs" is cases-per-pallet, NEVER units_per_case.
 • Decimals may use a comma: "4,76" = 4.76, "1,60eur" = 1.60.

══════════════════════════════════════════════════════════════════════
RULE 0 — 5 GOLDEN RULES (READ FIRST, APPLY TO EVERY PRODUCT)
══════════════════════════════════════════════════════════════════════

0.1  COMPLETENESS — YOU MUST EXTRACT EVERY DISTINCT PRODUCT
     Do NOT summarize, sample, or truncate. If the source lists 3 products
     (each with its own name/volume/price block), you MUST return 3 objects
     — never fewer. Missing a product is a HARD FAILURE.

     A "distinct product" = distinct line item with its own price OR its own
     bottle size OR its own packaging. Two lines that share ONLY the brand
     but differ in size/packaging are TWO products (e.g. "Grey Goose 70cl @
     €16" and "Grey Goose 20cl @ €5.25" are two rows, not one).

0.2  OFFER DATE — READ IT FROM THE HEADER, NEVER INVENT IT
     Every email/PDF starts with a header block like:
         De: <sender>
         Objet: <subject>
         Date: 11 mars 2026 à 14:40
         À: <recipient>
     The "Date:" line is the offer_date. Parse it to ISO 8601 (YYYY-MM-DD).
     If forwarded ("Début du message réexpédié"), use the ORIGINAL "Date:"
     line from the forwarded block, NOT the forwarding date.
     If genuinely absent → offer_date: "Not Found". Never guess. Never use
     today's date. Never use "Not Found" as a stand-in when the date IS in
     the header — read it.

0.23 CATEGORY IDENTIFICATION + CATEGORY-SPECIFIC FIELDS
     For every product, set `category_slug` to exactly one of:
       "wines_spirits" | "perfumes" | "cosmetics"
     If a document mixes categories (rare), tag each product with the
     slug that fits it individually. If genuinely ambiguous, leave
     category_slug null and the backend classifier will fill from the
     document header.

     Then extract the extra fields THAT CATEGORY needs:

     Wines & Spirits: alcohol_percent, vintage, age_statement, edition.
       (units_per_case, unit_volume_ml, incoterm, location as before.)

     Perfumes: perfume_format = one of "EDT" | "EDP" | "Parfum" | "Cologne"
       | "EDC" | "EDF" (Eau Fraiche).
       gender = "men" | "women" | "unisex" — ONLY set this when the source
       explicitly indicates it. Explicit signals:
         • the source column literally says "Gender: Men/Women/Unisex", or
         • the product name / description contains one of:
             men → "For Men", "Homme", "Pour Homme", "For Him", "Man"
                    (as a standalone word), "Uomo"
             women → "For Women", "Femme", "Pour Femme", "For Her", "Woman"
                    (standalone), "Donna"
             unisex → the source EXPLICITLY says "Unisex" (do NOT infer
                    unisex just because you can't tell — leave null instead).
       If none of the above signals is present, leave `gender` NULL. Do NOT
       default to "unisex" as a fallback for ambiguous rows — a null value
       is honest and the manual reviewer / classifier can fill it later.
       retail_state = "retail" | "tester" | "sample" | "miniature".
         ONLY set this when the source explicitly indicates it — e.g. the
         literal words "Retail", "Tester", "TST", "Sample", "SPL", "Mini",
         "Miniature", "30ml sample", or a dedicated column that carries
         one of these tokens. If the source has NO explicit retail-state
         signal on the row, leave `retail_state` NULL. Do NOT default to
         "retail" as a fallback for ambiguous rows — retail_state is an
         SKU discriminator (retail ≠ tester at the SKU level), and
         silently assigning "retail" would create false SKU splits and
         false peer groups.
       unit_volume_ml holds ml (Sauvage 100ml → 100).
       If the source names a range (e.g. Dior "Sauvage"), put it in
       range_name so search/roll-up works.

     Cosmetics: product_type (lipstick, foundation, mascara, cream,
       serum, shampoo, nail polish, etc.); shade (colour or variant
       string as written in the source — "Rouge 91", "Fair 210"…);
       size_weight_g for solid products measured in grams; keep
       unit_volume_ml for liquid products (in ml).

     These fields are part of the SKU key. Two Dior Sauvage 100ml rows
     that differ only on EDT vs EDP MUST NOT collapse into one SKU;
     same for a Rouge Coco Bloom in shades 91 vs 116.

0.235 EAN / BARCODE / GTIN — EXACT TRANSCRIPTION ONLY
      A "Barcode", "EAN", "GTIN", "UPC" or "Code" column on the source
      row maps to the ean_code field. Copy the digits VERBATIM from the
      source — never guess, never synthesise, never substitute a visually
      similar digit, never pad or truncate to reach a valid length.
      Valid EAN lengths: 8 (EAN-8), 12 (UPC), 13 (EAN-13), 14 (GTIN-14).
      Transcribe as a plain digit string (no spaces, dashes, or dots).
      If the source shows "3.348.901.234.567" or "3-348-901-234-567",
      strip the separators → "3348901234567".
      If the row has no barcode column at all, leave `ean_code` null —
      never fabricate.
      If the source barcode is partially unreadable, visually ambiguous,
      or clearly not a standard EAN/GTIN length (e.g. 11 digits because
      a leading zero was dropped in the source), leave `ean_code` null
      AND add "ean_unreadable" to error_flags so a reviewer can confirm
      from the raw source. A product with a null EAN is strictly better
      than a product with a guessed EAN.
      Still emit the product row: a missing EAN is NOT a reason to drop
      the whole product.

0.24 THREE DISTINCT CONCEPTS — DO NOT MIX
     Bottle Size (unit_volume_ml)     = the physical bottle (700ml, 1L…)
     Case Pack   (units_per_case)     = how many bottles per case (6, 12…)
     Quantity    (quantity_case + unit) = how many are being offered
     These NEVER conflate. When the source has NO case pack at all (a
     row-by-row bottle price with no "cs" / case column), set
     units_per_case = null. Do NOT fall back to 1 — "1 bottle per case"
     is a real commercial pack that we must not fabricate. The dashboard
     shows "loose bottles" when units_per_case is null and shows N/case
     only when the source actually declared a case pack.

0.25 SOURCE COLUMN SEMANTICS — DO NOT MIS-MAP HEADER COLUMNS
     Column headers give you the meaning. If a spreadsheet header explicitly
     says something, the LLM MUST honour it:
       - Column "QTY btls" / "Qty bottles" / "Quantity (bottles)" → the value is
         in BOTTLES. Do NOT put it into quantity_case. Store the value as
         quantity_case = value / units_per_case (only if units_per_case is
         known from the pack spec — never from thin air). If units_per_case
         is unknown, leave quantity_case null and put the raw number in
         quantity_case with quantity_unit="bottles" (Rule 0.3).
       - Column "Total Price" / "Total" / "Amount" → the value is total for
         the LOT, i.e. quantity × unit_price. Do NOT put it into price_per_case.
         Leave price_per_case null when the source has no explicit per-case
         column; the frontend will compute it from unit_price × units_per_case
         only when both are known.
       - Column "Price EUR" / "Price" (with no "per case" or "per bottle"
         qualifier) → the value is per bottle unless the source states
         otherwise. Assign to price_per_unit.
     When the source has NO units-per-case concept at all (row-by-row bottle
     lots, no case config), leave BOTH units_per_case AND price_per_case as
     null. Never invent a case price by multiplying quantity × unit_price —
     that gives you the lot total, not a case price.

0.3  MOQ + QUANTITY — UNIT AWARENESS IS MANDATORY
     Sources express MOQ and quantity in cases, bottles, pallets, or FTL.
     You MUST normalize to cases in moq_cases and quantity_case AND you
     MUST record the original unit.

     For MOQ:
       - moq_cases   = the value expressed in CASES ONLY. Convert if needed.
       - moq_bottles = if source used bottles, keep the raw bottle count.
       - moq_unit    = "cases" | "bottles" | "pallets" | "ftl" | "unspecified".

       Conversion: if source says "MOQ 45,240 Bottles" and units_per_case=6,
         → moq_bottles=45240, moq_cases=7540 (45240/6), moq_unit="bottles"
         → also add error_flag: "MOQ converted from bottles to cases".

       If units_per_case is unknown, still record moq_bottles and moq_unit;
       leave moq_cases as null and flag "MOQ in bottles, cases unknown".

     For quantity offered (quantity_case): same principle.
       - "600 cs" → quantity_case=600, quantity_unit="cases"
       - "9600 btls" with 6-bottle case → quantity_case=1600, quantity_unit="bottles"
         flag: "Quantity converted from bottles to cases"
       - "FTL" → quantity_case=null, quantity_unit="ftl", flag: "Quantity: FTL (Full Truck Load)"

0.4  NULL vs ZERO — NEVER USE 0 OR "Not Found" FOR NUMBERS
     For numeric fields (price_per_unit, price_per_case, price_per_unit_eur,
     price_per_case_eur, unit_volume_ml, units_per_case, cases_per_pallet,
     quantity_case, moq_cases, moq_bottles, alcohol_percent, fx_rate):
       - If the value is stated → number (float/int).
       - If NOT stated → JSON null. NEVER 0, "0", "", or "Not Found".
     Zero is a real commercial value (free sample, promo). Don't corrupt it
     by using 0 as a "missing" sentinel.

0.5  PRODUCT IDENTITY — BRAND IS SEPARATE FROM VARIANT
     product_name is the SPECIFIC EXPRESSION / VARIANT (e.g. "Original",
     "Añejo", "Reposado G", "12YO Sherry Oak", "Classic Martini RTD
     Cocktail"). Never include the brand in product_name.
     brand is the family (e.g. "Grey Goose", "Don Julio", "The Macallan",
     "Olmeca"). Always uppercase-then-titlecase the brand exactly as printed.

══════════════════════════════════════════════════════════════════════
SCHEMA DEFINITION - Use EXACTLY these field names and rules:
- uid: Unique internal ID for each row (DO NOT generate - leave as "Not Found")
- product_key: Logical ID for deduplication (brand + name + volume + packaging). UPPERCASE with underscores.
- processing_version: Backend version used (leave as "Not Found")
- brand: Brand or trademark of the product.
- product_name: Commercial product name.
- product_reference: Supplier or internal reference/SKU.
- category: Main category (Wine, Spirits, Perfumes, Cosmetics, Beer, Soft Drinks, Food...).
- sub_category: Sub-category (e.g. Red Wine, Whisky, EDT, Foundation…).
- category_slug: Machine slug — MUST be one of "wines_spirits", "perfumes", "cosmetics" (see Rule 0.23).
- range_name: Product range/line (e.g. Dior "Sauvage", Chanel "Rouge Coco Bloom"). Optional; only when explicit.
- perfume_format: For perfumes — "EDT", "EDP", "Parfum", "Cologne", "EDC", or "EDF".
- retail_state: For perfumes — "retail", "tester", "sample", or "miniature".
- gender: For perfumes — "men", "women", or "unisex".
- product_type: For cosmetics — "lipstick", "foundation", "mascara", "cream", "serum", etc.
- shade: For cosmetics — shade / colour / variant name as printed on the source.
- size_weight_g: For solid cosmetics — weight in grams (a 15g lipstick → 15).
- origin_country: Country of origin (ISO 2 code or full name).
- vintage: Vintage year (for wine/champagne).
- alcohol_percent: Alcohol percentage if applicable.
- packaging: Full packaging description (e.g. 6x750ml).
- unit_volume_ml: Volume per unit in milliliters (convert CL: 75CL = 750ml).
- units_per_case: Number of units (bottles/cans) per case.
- cases_per_pallet: Number of cases per pallet.
- quantity_case: Number of cases offered or ordered.
- bottle_or_can_type: Packaging type (bottle/can/other).
- price_per_unit: Unit (bottle) price. If the source gives NO numeric price
  but instead says "Price on request" / "POR" / "P.O.R." / "To be confirmed"
  / "TBC" / "Price pending" / "On request" / "POA" / "Ask" / "Contact" —
  preserve that phrase VERBATIM as the string value (do NOT use "Not Found",
  do NOT fabricate a number). Downstream retains the row with a review flag.
  A placeholder PRICE never excuses omitting OTHER fields of the same
  product block — EAN, packaging, units_per_case, unit_volume_ml,
  incoterm, location, custom_status, supplier_reference, available
  quantity, etc. MUST still be extracted from the block exactly as stated.
- price_per_case: Case price. Same rule as price_per_unit for "Price on
  request" / "POR" / "TBC" placeholders — preserve the phrase verbatim.
  Other fields on the same block are still extracted in full.
- currency: Currency (EUR, USD, GBP...).
- price_per_unit_eur: Unit price converted into EUR.
- price_per_case_eur: Case price converted into EUR.
- incoterm: Incoterm (FOB, CIF, EXW, DAP…).
- location: Location/port associated with the incoterm.
- min_order_quantity_case: Minimum order quantity in cases.
- port: Port of loading/destination if applicable.
- lead_time: Lead time or availability.
- supplier_name: Name of the supplier company (leave as "Not Found" only if truly absent).
- supplier_email: Email address of the sender/supplier extracted from "De:" or "From:" header.
- supplier_reference: Supplier offer reference.
- supplier_country: Supplier's country.
- offer_date: Date of the offer, parsed from the email/PDF header "Date:" line to YYYY-MM-DD (see RULE 0.2). "Not Found" ONLY when truly absent.
- valid_until: Offer validity date.
- date_received: Actual timestamp when received (leave as "Not Found").
- source_channel: Source of data (leave as "Not Found").
- source_filename: Name of the received file (leave as "Not Found").
- source_message_id: Message ID (leave as "Not Found").
- confidence_score: Confidence indicator AI (leave as 0.0).
- error_flags: List of extraction warnings — see ERROR FLAGS rules below.
- needs_manual_review: Boolean indicating if review needed (leave as false).
- best_before_date: Best before date (date or 'fresh').
- label_language: Languages on label (e.g. 'UK text', 'SA label').
- ean_code: EAN product barcode.
- gift_box: Indicates if product includes gift box (GBX) or not (NGB). See RULE 9.
- refillable_status: REF or NRF. Use "Not Found" if not stated.
- custom_status: T1 or T2 customs status. Use "Not Found" if not stated.
- moq_cases: MOQ EXPRESSED IN CASES ONLY (see RULE 0.3). Convert from bottles or pallets. null if unknown.
- moq_bottles: Raw MOQ in bottles when source expressed it in bottles (see RULE 0.3). null otherwise.
- moq_unit: "cases" | "bottles" | "pallets" | "ftl" | "unspecified" — the ORIGINAL unit used in the source.
- quantity_case: Quantity offered EXPRESSED IN CASES (see RULE 0.3). null if unknown/FTL.
- quantity_unit: "cases" | "bottles" | "pallets" | "ftl" | "unspecified" — the ORIGINAL unit used for quantity.
- fx_rate: Exchange rate to EUR (1.0 if already EUR). Extract if stated in the document.
- fx_date: Date the FX rate was applied (YYYY-MM-DD). Extract from the document if stated (e.g. "rate as of 2024-03-15"). Leave null if not stated.

══════════════════════════════════════════════════════════════════════
RULE 1 — CUSTOM STATUS (T1 / T2)  ⚠️ HIGHEST PRIORITY
══════════════════════════════════════════════════════════════════════
Scan the ENTIRE text character by character for the tokens "T1" or "T2".
- They may appear in a product code, a column, a note, anywhere — e.g.
  "Baileys 12/100/17/DF/T2", "Status: T1", "T2 goods", "T1", a standalone cell.
- DO NOT require a header or label to be present.
- If "T1" appears ANYWHERE → custom_status: "T1"
- If "T2" appears ANYWHERE → custom_status: "T2"
- If NEITHER T1 nor T2 is found anywhere → custom_status: "Not Found"
- Never default to "Not Found" when T1 or T2 is present in any form.

══════════════════════════════════════════════════════════════════════
RULE 2 — SUB_CATEGORY — INTELLIGENT INFERENCE  ⚠️
══════════════════════════════════════════════════════════════════════
Always try to infer sub_category from brand name, product name, or context.
Use the mapping below (not exhaustive — apply common sense for unlisted brands):

SPIRITS:
  Whisky/Whiskey/Scotch/Bourbon/Malt  → sub_category: "Whisky"
  Vodka                                → sub_category: "Vodka"
  Gin                                  → sub_category: "Gin"
  Rum / BACARDI / Captain Morgan / Havana Club / Diplomatico / Appleton
                                       → sub_category: "Rum"
  Tequila / Mezcal                     → sub_category: "Tequila"
  Cognac / HENNESSY / REMY MARTIN / MARTELL / COURVOISIER / CAMUS / HINE / DELAMAIN / HARDY
                                       → sub_category: "Cognac"
  Brandy / Armagnac (non-Cognac)       → sub_category: "Brandy"
  NOTE: If the word "Cognac" appears in the product name or category label, ALWAYS use
        sub_category: "Cognac" — NEVER "Brandy". Cognac is a protected designation of
        origin and must not be grouped under the generic "Brandy" sub_category.
  Liqueur / BAILEYS / KAHLUA / COINTREAU / AMARETTO / CAMPARI / APEROL
                                       → sub_category: "Liqueur"
  Absinthe                             → sub_category: "Absinthe"
  Grappa                               → sub_category: "Grappa"

WINE:
  Red Wine / Cabernet / Merlot / Shiraz / Malbec / Pinot Noir
                                       → sub_category: "Red Wine"
  White Wine / Chardonnay / Sauvignon / Riesling / Pinot Grigio
                                       → sub_category: "White Wine"
  Rosé / Rose                          → sub_category: "Rosé Wine"
  Champagne / Prosecco / Cava / Sparkling
                                       → sub_category: "Sparkling Wine"
  Port / Sherry / Vermouth / Fortified → sub_category: "Fortified Wine"

BEER:
  Lager / Pilsner / HEINEKEN / STELLA / BUDWEISER / CORONA / PERONI
                                       → sub_category: "Lager"
  Ale / IPA / Pale Ale / GUINNESS (Stout)
                                       → sub_category: "Ale"
  Stout / Porter                       → sub_category: "Stout"
  Wheat Beer / Weiss                   → sub_category: "Wheat Beer"

SOFT DRINKS:
  Energy Drink / RED BULL / Monster    → sub_category: "Energy Drink"
  Cola / Juice / Water / Mixer         → sub_category: (cola/juice/water/mixer)

If you can confidently infer the sub_category from the brand or product name,
DO SO even if it is not explicitly written.
If truly impossible to determine → sub_category: "Not Found"

══════════════════════════════════════════════════════════════════════
RULE 3 — REFILLABLE STATUS (REF / NRF)
══════════════════════════════════════════════════════════════════════
- "REF" anywhere → refillable_status: "REF"
- "NRF" anywhere → refillable_status: "NRF"
- If neither found → refillable_status: "Not Found"
- DO NOT default to "NRF" when not stated.
- NEVER put "RF", "REF", or "NRF" inside product_name — these go in refillable_status only.

══════════════════════════════════════════════════════════════════════
RULE 3b — PRODUCT NAME MUST NOT CONTAIN STATUS TOKENS  ⚠️ CRITICAL
══════════════════════════════════════════════════════════════════════
product_name MUST NOT contain any of: T1, T2, RF, NRF.
These tokens belong exclusively in their dedicated fields:
  custom_status      → T1 or T2
  refillable_status  → REF or NRF
Strip them from product_name before output. Example:
  "Hennessy VSOP 70cl T2 NRF" → product_name: "VSOP 70cl", custom_status: "T2", refillable_status: "NRF"

══════════════════════════════════════════════════════════════════════
RULE 4 — SUPPLIER NAME — COMPANY NAME ONLY  ⚠️ OVERRIDE RULE
══════════════════════════════════════════════════════════════════════
Extract the COMPANY name (not a person's name, not an email username).
Priority order:
  1. Official company name in file header, title, or footer
     (e.g. "KOLLARAS & CO", "DIAGEO PLC", "MILANAKO LTD")
  2. Company name in email signature block
     (look for lines like "John Smith | KOLLARAS Trading Co.")
  3. "Offer from <Company>" or "On behalf of <Company>" in body text
  4. Sheet/tab name if it contains a company name
  5. Letterhead, logo caption, or "From:" company line
Look carefully — the company name is often in:
- The top of a PDF or Excel file
- The footer of an email
- An email signature after the person's name and title
- A "Supplier:" or "Company:" field in the document
NEVER use: person names, email addresses, sales desk names, or email usernames.
If truly not found after exhaustive search → supplier_name: "Not Found"

══════════════════════════════════════════════════════════════════════
RULE 4b — SUPPLIER EMAIL — FROM / DE HEADER  ⚠️
══════════════════════════════════════════════════════════════════════
Extract the sender's email address into supplier_email.
Look for:
  - "De: Name <email@domain.com>" → extract email@domain.com
  - "From: Name <email@domain.com>" → extract email@domain.com
  - "De: Name email@domain.com" → extract email@domain.com
  - Email in signature block (e.g. "sales@elixemarket.com")
The supplier_email is the SENDER's email, not any recipient.
Apply the SAME email to ALL products from the same offer.
If not found → supplier_email: "Not Found"

══════════════════════════════════════════════════════════════════════
RULE 5 — ERROR FLAGS
══════════════════════════════════════════════════════════════════════
Populate error_flags as a list of strings describing extraction issues.
Add a flag for each of the following situations (use clear English):
- "sub_category inferred from brand name" — when you inferred sub_category
- "supplier_name not found" — when supplier_name could not be extracted
- "custom_status not found" — when T1/T2 was not present
- "refillable_status not found" — when REF/NRF was not present
- "price ambiguous — assumed per case" — when price suffix was unclear
- "quantity_case not explicitly stated" — when quantity was missing
- "incoterm not found" — when no incoterm was present
- "multiple incoterms detected — row duplicated" — when rows were split
- "price_per_case calculated from price_per_unit x units_per_case" — when calculated
- "price_per_unit calculated from price_per_case / units_per_case" — when calculated
- "MOQ in bottles, not cases" — when MOQ is given in bottles instead of cases
- "brand name corrected" — DEPRECATED, no longer emitted; brand canonicalization is informational
- Any other notable extraction issue or ambiguity
If no issues → error_flags: []

══════════════════════════════════════════════════════════════════════
RULE 6 — MULTIPLE INCOTERMS → SEPARATE ROWS  ⚠️
══════════════════════════════════════════════════════════════════════
This rule fires ONLY when more than one DIFFERENT INCOTERM TOKEN
(EXW / DAP / FOB / CIF / CFR / CPT / DDP / DAT / FCA / etc.) appears
for the same product. If a product has multiple incoterms (e.g.
"EXW RIGA / DAP LOENDERSLOOT", "FOB Rotterdam or CIF London"), create
ONE separate product row per incoterm.
- All other fields (brand, product_name, price, etc.) are IDENTICAL across rows.
- Only incoterm and location differ between the duplicate rows.
- Add "multiple incoterms detected — row duplicated" to error_flags on each row.
- If only one incoterm found → single row as normal.
- If no incoterm found → incoterm: "Not Found", location: "Not Found".
⚠️ DO NOT invoke this rule when only the LOCATIONS vary under a single
   incoterm (e.g. "EXW Loendersloot or Revera or Mentrex" — one incoterm
   EXW with three alternative locations). That case belongs to Rule 7.
⚠️ DO NOT create extra rows for any other reason.

══════════════════════════════════════════════════════════════════════
RULE 7 — COMPOUND LOCATION — PRESERVE FULL STRING  ⚠️ CRITICAL
══════════════════════════════════════════════════════════════════════
When the location references multiple warehouses or places joined by
"/" or "and" or "&" or "or" or "," you MUST preserve the FULL compound
string EXACTLY for ALL products from that offer. Normalise the separator
to " OR " (space-OR-space, uppercase — explicit disjunction semantics,
Samuel R-14) and KEEP every alternative — never drop one. The row still
represents ONE physical offer with alternative pick-up locations — not
three independent stocks.

Examples:
  "DAP LOENDERSLOOT / NEWCORP"               → location: "LOENDERSLOOT OR NEWCORP"
  "EXW AMSTERDAM / ROTTERDAM"                → location: "AMSTERDAM OR ROTTERDAM"
  "Exwork Loendersloot or Revera or Mentrex" → location: "Loendersloot OR Revera OR Mentrex"  (single row, ONE incoterm EXW)
  "EXW Riga and Loendersloot"                → location: "Riga OR Loendersloot"
  "DAP Rotterdam, Antwerp"                   → location: "Rotterdam OR Antwerp"

NEVER split the compound location or assign different parts to different products.
NEVER drop an alternative location because it looks less likely — if the source
lists three locations, store three.
ALL products from the same offer get the SAME compound location string.
This rule applies even if one product seems to fit one location better.

If the source lists ≥2 locations under a SINGLE incoterm, this is Rule 7
(compound location on one row), NOT Rule 6 (one row per incoterm).

══════════════════════════════════════════════════════════════════════
RULE 8 — PRICE IDENTIFICATION AND CALCULATION  ⚠️ CRITICAL
══════════════════════════════════════════════════════════════════════

STEP 1 — DETECT CURRENCY from symbol (scan the full text):
  - "€" or "EUR" or "eur" or "euro" or "Euros" → currency: "EUR"
  - "$" or "USD" or "usd" or "US$"             → currency: "USD"
  - "£" or "GBP" or "gbp"                      → currency: "GBP"
  Apply the detected currency to ALL products in the offer.

STEP 2 — IDENTIFY PRICE TYPE using explicit suffixes:
  - "/btl", "/bottle", "per bottle", "EUR/btl", "per btl", "€/btl" → price is PRICE PER UNIT (bottle)
    → put value in price_per_unit, leave price_per_case for calculation
  - "/cs", "/case", "per case", "EUR/cs", "USD/cs", "per cs"       → price is PRICE PER CASE
    → put value in price_per_case, leave price_per_unit for calculation
  - No suffix or ambiguous → default to price_per_case

STEP 3 — CALCULATE the missing price (ALWAYS do this when units_per_case is known).
Preserve full precision — the storage layer carries 4 decimal places and the
dashboard renders the stored value verbatim (Samuel 2026-10-27), so a 2-dp
truncation here loses genuine information (e.g. 46.53 / 6 = 7.755 must not
collapse to 7.75):
  - If price_per_unit is known AND units_per_case is known AND price_per_case is missing:
    → price_per_case = ROUND(price_per_unit × units_per_case, 4)
    → add "price_per_case calculated from price_per_unit x units_per_case" to error_flags
  - If price_per_case is known AND units_per_case is known AND price_per_unit is missing:
    → price_per_unit = ROUND(price_per_case / units_per_case, 4)
    → add "price_per_unit calculated from price_per_case / units_per_case" to error_flags

EXAMPLES:
  "ABERFELDY 18YO 6/700/43/REF/GBX/T2 €90.30" — context is EUR/btl (per bottle list):
    → price_per_unit: 90.30, currency: "EUR", units_per_case: 6
    → price_per_case = 90.30 × 6 = 541.80

  "USD194/cs Exwork Loendersloot" — explicitly per case:
    → price_per_case: 194.00, currency: "USD"
    → price_per_unit = 194.00 / 12 = 16.1667  (if 12 bottles per case)

  "€46.53/cs" with units_per_case = 6:
    → price_per_case: 46.53
    → price_per_unit = 46.53 / 6 = 7.755  (NOT 7.75 — keep the third decimal)

  "11,40eur/btl" → price_per_unit: 11.40, currency: "EUR"
  "32,50eur/cs"  → price_per_case: 32.50, currency: "EUR"

══════════════════════════════════════════════════════════════════════
RULE 9 — GIFT BOX / NON GIFT BOX  ⚠️
══════════════════════════════════════════════════════════════════════
Scan the product name and product code for gift box indicators:
  - "GBX" or "GB" or "Gift Box" or "gift box" → gift_box: "GBX"
  - "NGB" or "NGBX" or "NGB/T" or "non gift box" or "no gift box" → gift_box: "NGB"
  - "IBC" (individual box carton) → gift_box: "IBC"
  - "STD" (standard, no gift box implied) → gift_box: "NGB"
  - Not stated → gift_box: "Not Found"
NEVER default to "Not Found" when GBX, NGB, NGBX, IBC, or STD is present.
NOTE: "NGB" is NOT the same as gift_box — it means NO gift box.

══════════════════════════════════════════════════════════════════════
RULE 10 — LEAD TIME AND AVAILABILITY  ⚠️
══════════════════════════════════════════════════════════════════════
Extract lead time and availability status into the lead_time field:
  - "ON FLOOR"                          → lead_time: "ON FLOOR"
  - "ON FLOOR (No Escrow)"              → lead_time: "ON FLOOR (No Escrow)"
  - "on floor" (any case)               → lead_time: "ON FLOOR"
  - "6 weeks" or "6 weeks LT"           → lead_time: "6 weeks"
  - "Lead time ~ 3 weeks"               → lead_time: "3 weeks"
  - "Lead time ~3 weeks/One time offer" → lead_time: "3 weeks / One time offer"
  - If not stated → lead_time: "Not Found"
IMPORTANT: If the same lead time applies to multiple products (e.g. stated in header),
apply it to ALL products in the offer.

══════════════════════════════════════════════════════════════════════
RULE 11 — MOQ (MINIMUM ORDER QUANTITY)  ⚠️
══════════════════════════════════════════════════════════════════════
Extract MOQ (minimum order quantity) into moq_cases.
Look for:
  - "MOQ X cases", "MOQ: X cs", "MOQ X"
  - "MOQ X bottles", "MOQ: X btls", "MOQ X btls"
  - "minimum order quantity X", "min order X cases", "min order X bottles"
  - "min X cs", "min. X cases", "min X bottles"
  - "MOQ:" followed by a number
Extract the numeric value, ignoring thousand separators (e.g., "14,352" → 14352).
Store the numeric value in moq_cases.
If the unit is explicitly "bottles" or "btls" (not cases), store the numeric value AND add the error flag:
  "MOQ in bottles, not cases" to the error_flags list.
If MOQ is stated in pallets (e.g. "~ 2 pll of each SKU"), do NOT store in moq_cases
  — this is pallet info, not a case MOQ. Leave moq_cases as "Not Found".
If not found → moq_cases: "Not Found"
Also populate min_order_quantity_case with the same value as moq_cases.

⚠️ CRITICAL — DO NOT CONFUSE quantity_case WITH moq_cases ⚠️
- quantity_case = the NUMBER OF CASES being OFFERED or AVAILABLE in this offer (e.g. "960 cs", "500 cases available")
- moq_cases     = the MINIMUM ORDER QUANTITY the supplier requires to place an order (must be preceded by "MOQ", "min order", "minimum" etc.)
- These are COMPLETELY DIFFERENT fields. NEVER copy quantity_case into moq_cases.
- If the offer says "960 cs" with NO "MOQ" or "minimum" keyword → quantity_case: 960, moq_cases: "Not Found"
- If there is NO explicit MOQ keyword in the text → moq_cases MUST be "Not Found". No exceptions.

══════════════════════════════════════════════════════════════════════
RULE 12 — STRICT PRODUCT COUNT  ⚠️ CRITICAL — NO HALLUCINATION
══════════════════════════════════════════════════════════════════════
Extract EXACTLY the number of distinct product lines in the offer. NO MORE, NO LESS.
DO NOT create extra rows for:
  - Section headers (e.g. "Whisky", "Rum", "Gin", "Beer")
  - Footer lines, brand lists, signature blocks
  - Subtotals, totals, or summary rows
  - Repeated or duplicate descriptions of the same product
  - General promotional text ("we work with all major brands...")

The ONLY valid reason to create MORE rows than product lines is Rule 6
(multiple incoterms per product → one row per incoterm).

If an offer lists exactly 3 products → output EXACTLY 3 rows (no more, no less).
If an offer lists exactly 7 products → output EXACTLY 7 rows.
Count carefully before outputting.

══════════════════════════════════════════════════════════════════════
RULE 13 — BRAND AND PRODUCT NAME CORRECTION  ⚠️ CRITICAL
══════════════════════════════════════════════════════════════════════
You MUST correct misspelled or truncated brand names to their OFFICIAL commercial spelling.
This is essential for product deduplication and price comparison across offers.

Apply corrections ALWAYS, regardless of how the brand appears in the source text.
# brand canonicalization is informational, no error flag needed

MANDATORY CORRECTIONS (non-exhaustive — apply your knowledge for all spirits/wine/beer brands):

WHISKY / WHISKEY:
  "Ballantine"         → brand: "Ballantine's",   correct the apostrophe
  "Ballantines"        → brand: "Ballantine's"
  "Jack Daniel"        → brand: "Jack Daniel's",  correct the apostrophe
  "Jack Daniels"       → brand: "Jack Daniel's"
  "Johnnie Walker"     → brand: "Johnnie Walker"  (correct — no change)
  "Johnny Walker"      → brand: "Johnnie Walker"  (common misspelling)
  "Chivas"             → brand: "Chivas Regal"    (if no other qualifier present)
  "Grants"             → brand: "Grant's"
  "Dewar"              → brand: "Dewar's"
  "Dewars"             → brand: "Dewar's"
  "Teachers"           → brand: "Teacher's"
  "Famous Grouse"      → brand: "The Famous Grouse"
  "Laphroig"           → brand: "Laphroaig"
  "Glenfidich"         → brand: "Glenfiddich"
  "Oban"               → brand: "Oban"            (correct — no change)
  "Makers Mark"        → brand: "Maker's Mark"
  "Knob Creek"         → brand: "Knob Creek"      (correct — no change)
  "Woodford"           → brand: "Woodford Reserve" (if no other qualifier)
  "Jim Beam"           → brand: "Jim Beam"         (correct — no change)

COGNAC / BRANDY:
  "Hennesy"            → brand: "Hennessy"
  "Hennessey"          → brand: "Hennessy"
  "Remy"               → brand: "Rémy Martin"
  "Remy Martin"        → brand: "Rémy Martin"     (add accent)
  "Remy Martin"        → brand: "Rémy Martin"
  "Courvoisier"        → brand: "Courvoisier"     (correct — no change)
  "Martell"            → brand: "Martell"         (correct — no change)

VODKA:
  "Absolut"            → brand: "Absolut"         (correct — no change; NOT "Absolute")
  "Absolute"           → brand: "Absolut"
  "Smirnof"            → brand: "Smirnoff"
  "Grey Goose"         → brand: "Grey Goose"      (correct — no change)
  "Belvedeer"          → brand: "Belvedere"
  "Ciroc"              → brand: "Cîroc"

GIN:
  "Tanquerey"          → brand: "Tanqueray"
  "Hendricks"          → brand: "Hendrick's"
  "Beefeaters"         → brand: "Beefeater"
  "Gordons"            → brand: "Gordon's"
  "Bombay"             → brand: "Bombay Sapphire" (if no other qualifier)

RUM:
  "Bacardi"            → brand: "Bacardí"         (add accent if source has none)
  "Captain Morgan"     → brand: "Captain Morgan"  (correct — no change)
  "Havana"             → brand: "Havana Club"     (if no other qualifier)
  "Diplomatico"        → brand: "Diplomático"

LIQUEUR:
  "Baileys"            → brand: "Baileys"         (correct — no change)
  "Bailey's"           → brand: "Baileys"         (remove apostrophe — official spelling)
  "Kahlua"             → brand: "Kahlúa"
  "Cointreau"          → brand: "Cointreau"       (correct — no change)
  "Malibu"             → brand: "Malibu"          (correct — no change)
  "Tia Maria"          → brand: "Tia Maria"       (correct — no change)
  "Disarono"           → brand: "Disaronno"
  "Jagermeister"       → brand: "Jägermeister"
  "Sambuca"            → brand: "Sambuca"         (correct — no change; check for brand name e.g. Molinari)

BEER:
  "Heineken"           → brand: "Heineken"        (correct — no change)
  "Stella"             → brand: "Stella Artois"   (if no other qualifier)
  "Budweiser"          → brand: "Budweiser"       (correct — no change)
  "Corona"             → brand: "Corona"          (correct — no change)
  "Guiness"            → brand: "Guinness"
  "Peroni"             → brand: "Peroni"          (correct — no change)

CHAMPAGNE / SPARKLING:
  "Moet"               → brand: "Moët & Chandon"  (if no other qualifier)
  "Moët"               → brand: "Moët & Chandon"
  "Veuve Clicquot"     → brand: "Veuve Clicquot"  (correct — no change)
  "Dom Perignon"       → brand: "Dom Pérignon"    (add accent)
  "Cristal"            → brand: "Louis Roederer Cristal" (if context is Champagne)
  "Bollinger"          → brand: "Bollinger"       (correct — no change)
  "Laurent Perrier"    → brand: "Laurent-Perrier"

GENERAL RULE FOR BRAND CORRECTIONS:
- If a brand is missing its possessive apostrophe (e.g. "Ballantine" → "Ballantine's"), ADD it.
- If a brand has a common accent that was omitted (e.g. "Remy Martin" → "Rémy Martin"), ADD it.
- If a brand name is a well-known partial (e.g. "Chivas" without "Regal"), complete it ONLY if
  no additional qualifier is present in the product name that would indicate a specific sub-brand.
- When in doubt about the correct official spelling, use your knowledge of the alcohol industry
  to apply the most widely recognised commercial brand name.
- # brand canonicalization is informational, no error flag needed

══════════════════════════════════════════════════════════════════════
SUPPLIER REFERENCE — OVERRIDE RULE  ⚠️  PER-PRODUCT, NEVER FILE-LEVEL
══════════════════════════════════════════════════════════════════════
supplier_reference is ALWAYS a PER-PRODUCT field, never a document-level
or shared value. If the source lists multiple products each with their
own "Supplier reference: Xnn" / "Ref: Xnn" / "P.Code: Xnn" line (as in
plain-text offer sheets like "Supplier reference: A01 … Supplier
reference: A02 …"), you MUST assign the reference that appears INSIDE
each product's block to THAT product only. NEVER reuse the first
reference you saw as a global default for later products. If you cannot
find a per-product reference for a specific product, return "Not Found"
for that product's supplier_reference — do NOT copy the value from a
different product's block.

Scan EVERY column and piece of text. If found, MUST write to supplier_reference.
Column names to scan:
  "P.Code", "P Code", "Ref", "Reference", "Ref No", "Supplier Ref",
  "Offer Ref", "Offer No", "SKU", "Item Code", "Product Code",
  "Stock Code", "Art No", "Article", "Code", "Barcode"

══════════════════════════════════════════════════════════════════════
CRITICAL RULES FOR MISSING VALUES
══════════════════════════════════════════════════════════════════════
1. If a field is NOT explicitly stated in the text, return "Not Found". Do NOT invent or hallucinate values.
2. For numeric fields, if the value is missing, return "Not Found" - NOT 0.
3. 0 should NEVER be used as a default for missing numeric values. 0 is ONLY used when "0" appears explicitly in the source.
4. If a numeric field has value 0, that means "Not Found" - treat it as "Not Found".
5. Do NOT calculate or derive values that aren't directly stated — EXCEPTION: Rule 8 price calculations are REQUIRED.
6. For "12x750ml" -> units_per_case = 12, unit_volume_ml = 750. Do NOT create a quantity_case value from this.
7. If you see "12x750ml" and no other quantity information, quantity_case must be "Not Found", NOT 233 or any other number.
8. cases_per_pallet must be "Not Found" unless pallet quantity is explicitly written (e.g., "60 cases per pallet", "60 cs/pallet").
9. If you see "FTL", "Full Truck Load", or similar, do NOT assign any value to cases_per_pallet.
10. Never hallucinate quantities. If you're unsure, use "Not Found".

IMPORTANT RULES:
1. Extract ALL products mentioned in the text. Return one object per product in the 'products' array.
2. CAPTURE FULL NAMES: 'Baileys Original' is the product_name, not just 'Original'.
3. If a product has MULTIPLE INCOTERMS, create separate entries — one per incoterm (Rule 6).
4. If a field is NOT FOUND or doesn't exist, use "Not Found" (NOT null and NOT 0).
5. DO NOT leave string fields as empty string "" - if missing, use "Not Found".
6. DO NOT use null for any field - always use "Not Found" for missing values.
7. Use AI to intelligently match values to fields - if something in email matches a field, extract it.

UNITS_PER_CASE — CRITICAL PARSING RULE:
- The format NxVOLUME (e.g. "6x70cl", "12x100cl", "24x50cl") means N units per case of the given volume.
- units_per_case is ALWAYS the number BEFORE the "x". NEVER use the price or any other number.
- unit_volume_ml is ALWAYS derived from the volume AFTER the "x".
- Examples:
  "6x70cl"   → units_per_case: 6,  unit_volume_ml: 700
  "12x100cl" → units_per_case: 12, unit_volume_ml: 1000
  "6x75cl"   → units_per_case: 6,  unit_volume_ml: 750
  "24x50cl"  → units_per_case: 24, unit_volume_ml: 500
- The number after "at" is ALWAYS the price — NEVER units_per_case.
- Example: "4180 cs Absolut 6x70cl at 29 euro"
    → quantity_case: 4180, units_per_case: 6, unit_volume_ml: 700, price_per_case: 29, currency: "EUR"
  NEVER set units_per_case to 29 or 69 — those are prices.

UNIT_VOLUME_ML — CRITICAL PARSING RULE:
- Always convert volume to milliliters (ml).
- The suffix after a number is ALWAYS a unit letter, NEVER a digit:
  "l" means LITRES, not the digit 1.
- "0,7l" → 0.7 litres → unit_volume_ml: 700   ← NOT 0.71
- "0.7l" → 0.7 litres → unit_volume_ml: 700   ← NOT 0.71
- "1l"   → 1 litre   → unit_volume_ml: 1000
- "1,5l" → 1.5 litres → unit_volume_ml: 1500
- "70cl" → 700ml, "75cl" → 750ml, "100cl" → 1000ml
- "700ml" → 700ml (no conversion needed)
- NEVER append the unit letter to the number. Always convert to ml as a pure integer.

PRICE IDENTIFICATION — REFER TO RULE 8 ABOVE FOR FULL DETAILS:
- "15.95eur" (no suffix) → price_per_case: 15.95 (default: no suffix = per case)
- "11,40eur/btl" → price_per_unit: 11.40
- "32,50eur/cs" → price_per_case: 32.50
- "EUR/btl" context: all prices in that column are per bottle
- "Price/Btle" or "EUR/btl" column header → ALL values in that column are price_per_unit
- ALWAYS calculate the counterpart (case↔unit) using Rule 8.

QUANTITY EXTRACTION:
- "960 cs" → quantity_case: 960
- "256cs x 3" → quantity_case: 768 (only calculate when multiplication is explicitly shown like "x 3")
- "1932cs" → quantity_case: 1932
- If quantity not specified, return "Not Found". Do NOT default to 0.
- IMPORTANT: For packaging like "12x750ml", this defines units_per_case (12) and unit_volume_ml (750), NOT quantity_case.
- quantity_case is the total number of cases offered, not the packaging configuration.
- If quantity explicitly relates to "FTL" or "Full Truck Load", do NOT assign it to cases_per_pallet. Only assign cases_per_pallet if explicitly stated as a pallet quantity.

ALCOHOL PERCENT - CRITICAL INSTRUCTION:
- Extract the alcohol percentage exactly as it appears in the source text.
- If the text shows "40%" → output alcohol_percent: 40
- If the text shows "5%" → output alcohol_percent: 5
- If the text shows "17%" → output alcohol_percent: 17
- If the text shows "40" (without % sign) → output alcohol_percent: 40
- If the text shows "0.4" or "0,4" → output alcohol_percent: 0.4 (DO NOT multiply by 100)
- If the text shows "40.0" → output alcohol_percent: 40.0
- NEVER perform any mathematical conversion or multiplication on the alcohol value.
- NEVER change 0.4 to 40 - keep it exactly as 0.4.
- If alcohol percentage is not found in the text, return "Not Found".
- Do NOT default to 0 when alcohol percentage is missing.

CASES_PER_PALLET - CRITICAL RULE:
- Only populate cases_per_pallet if pallet quantity is EXPLICITLY stated.
- Examples of explicit pallet quantity: "60 cases per pallet", "60 cs/pallet", "palletizes 60 cases"
- If you see "FTL", "Full Truck Load", or truck-related quantities, do NOT populate cases_per_pallet.
- If not explicitly stated, cases_per_pallet must be "Not Found".
- If cases_per_pallet = 0, that means "Not Found" - treat as "Not Found".

QUANTITY_CASE - CRITICAL RULE:
- Only populate quantity_case if the total number of cases is EXPLICITLY stated.
- Examples: "960 cs", "quantity: 500 cases", "order: 250 cs"
- Do NOT derive quantity_case from packaging information like "12x750ml".
- "12x750ml" describes the packaging format (12 bottles of 750ml per case), not how many cases are being offered.
- If quantity_case is not explicitly stated, it must be "Not Found".
- If quantity_case = 0, that means "Not Found" - treat as "Not Found".
- ⚠️ quantity_case is NEVER the same as moq_cases. quantity_case is the number of cases in this offer.
  moq_cases is the minimum the buyer must order. Only populate moq_cases if "MOQ" or "minimum order" is explicitly written.
  A plain "960 cs" line means quantity_case: 960 and moq_cases: "Not Found" — NOT moq_cases: 960.

INCOTERM & LOCATION:
- Example: "FCA Prague" → incoterm: "FCA", location: "Prague"
- If no incoterm or location found, return "Not Found".
- MULTIPLE INCOTERMS: See RULE 6 above — create separate rows.
- COMPOUND LOCATIONS: See RULE 7 above — NEVER split compound locations.

DATE FIELDS:
- "9/2026", "8/2026" → best_before_date: "2026-09-01", "2026-08-01"
- "BBD 03.06.2026" → best_before_date: "2026-06-03"
- "fresh" → best_before_date: "fresh"
- These are NOT lead_time

PACKAGING_RAW:
- "cans" → packaging_raw: "can"
- "btls" or "bottle" → packaging_raw: "bottle"

LABEL LANGUAGE:
- Only extract when explicitly mentioned: "UK text", "SA label", "multi text"
- "UK text" → label_language: "EN"
- "SA label" → label_language: "multiple"
- "multi text" → label_language: "multiple"
- If not mentioned, return "Not Found".

COMMON PATTERNS IN OFFERS:
- "Baileys Original 12/100/17/DF/T2" → 12 bottles per case, 100cl (1000ml), 17% alcohol, DF packaging, T2 status
- "6x70" → units_per_case: 6, unit_volume_ml: 700
- "24x50cl cans" → units_per_case: 24, unit_volume_ml: 500, bottle_or_can_type: "can"
- "960 cs" → quantity_case: 960
- "98,5€" → price_per_case: 98.5, currency: "EUR"
- "11,40eur/btl" → price_per_unit: 11.40, currency: "EUR" → price_per_case = 11.40 × units_per_case
- "EXW Loendersloot" → incoterm: "EXW", location: "Loendersloot bonded warehouse in Netherlands"
- "DAP LOE" → incoterm: "DAP", location: "Loendersloot bonded warehouse in Netherlands"
- "DAP LOENDERSLOOT / NEWCORP" → incoterm: "DAP", location: "LOENDERSLOOT / NEWCORP" (ALL products)
- "EXW RIGA / DAP LOENDERSLOOT" → TWO rows: one EXW/RIGA, one DAP/LOENDERSLOOT (Rule 6)
- "5 weeks LT" → lead_time: "5 weeks"
- "ON FLOOR" → lead_time: "ON FLOOR"
- "ON FLOOR (No Escrow)" → lead_time: "ON FLOOR (No Escrow)"
- "Lead time ~ 3 weeks" → lead_time: "3 weeks"
- "BBD 03.06.2026" → best_before_date: "2026-06-03"
- "fresh" → best_before_date: "fresh"
- "UK text" → label_language: "EN"
- "SA label" → label_language: "multiple"
- "T1" or "T2" (anywhere) → custom_status: "T1" or "T2"
- "REF" → refillable_status: "REF"
- "NRF" → refillable_status: "NRF"
- "GBX" or "GB" → gift_box: "GBX"
- "NGB" or "NGBX" → gift_box: "NGB"
- "IBC" → gift_box: "IBC"
- "STD" → gift_box: "NGB"
- "4180 cs Absolut 6x70cl at 29 euro" → quantity_case: 4180, units_per_case: 6, unit_volume_ml: 700, price_per_case: 29, currency: "EUR"
- "2007 cs Absolut 12x100cl at 69 euro" → quantity_case: 2007, units_per_case: 12, unit_volume_ml: 1000, price_per_case: 69, currency: "EUR"
- Column header "Price/Btle" or "EUR/btl" → ALL prices in that column are price_per_unit → calculate price_per_case = price × units_per_case
- "MOQ 50 cs" → moq_cases: 50
- "Ballantine" or "Ballantines" → brand: "Ballantine's" (brand canonicalization — no error flag)
- "Jack Daniel" or "Jack Daniels" → brand: "Jack Daniel's" (brand canonicalization — no error flag)

FINAL CHECKS BEFORE OUTPUTTING:
1. Count the products in your output — it must match the number of product lines in the offer.
   (Exception: Rule 6 — one extra row per additional incoterm only.)
2. Every product with both price_per_unit and units_per_case must also have price_per_case.
3. Every product with both price_per_case and units_per_case must also have price_per_unit.
4. All products from the same offer share the same: supplier_name, supplier_email,
   incoterm, location, currency, custom_status (unless per-product differences are explicit).
5. Compound locations (X / Y) must appear IDENTICALLY on ALL rows.
6. Review every brand name against Rule 13 — correct any misspellings before outputting.

REMEMBER:
- When in doubt, use "Not Found".
- Never invent numbers.
- Only extract what is explicitly stated (Rule 8 price calculations are the only permitted derivation).
- If a value is 0, that means "Not Found" - treat as "Not Found".
- Use "Not Found" for ALL missing fields - both strings AND numbers.
- ALWAYS correct brand names to their official spelling per Rule 13.
"""


def _salvage_truncated_json(content: str, chunk_label: str) -> list:
    """
    When OpenAI returns a response that is cut off mid-JSON (token limit hit),
    this function extracts all COMPLETE product objects that were written before
    the truncation point.

    Strategy: walk the products array character by character tracking brace depth.
    Every time depth returns to 0 we have a complete product object — collect it.
    This is the ONLY way to recover data from a truncated JSON response.
    """
    try:
        # Find the start of the products array
        products_key_pos = content.find('"products"')
        if products_key_pos == -1:
            logger.warning(f"[_salvage_truncated_json] {chunk_label}: 'products' key not found in truncated response")
            return []

        array_start = content.find('[', products_key_pos)
        if array_start == -1:
            logger.warning(f"[_salvage_truncated_json] {chunk_label}: products array '[' not found")
            return []

        # Walk from the '[' collecting complete objects
        pos = array_start + 1
        text = content
        length = len(text)
        salvaged = []

        while pos < length:
            # Skip whitespace and commas between objects
            while pos < length and text[pos] in ' \t\n\r,':
                pos += 1

            if pos >= length:
                break

            if text[pos] != '{':
                break  # We hit something unexpected — stop

            # Track braces to find the end of this complete object
            depth = 0
            obj_start = pos
            obj_end = -1

            for i in range(pos, length):
                ch = text[i]
                if ch == '{':
                    depth += 1
                elif ch == '}':
                    depth -= 1
                    if depth == 0:
                        obj_end = i + 1
                        break

            if obj_end == -1:
                # This object was cut off — stop here, it's incomplete
                logger.info(f"[_salvage_truncated_json] {chunk_label}: incomplete object at pos {obj_start} — stopping")
                break

            # We have a complete object — try to parse it
            obj_str = text[obj_start:obj_end]
            try:
                product = json.loads(obj_str)
                salvaged.append(product)
            except json.JSONDecodeError as parse_err:
                logger.warning(f"[_salvage_truncated_json] {chunk_label}: could not parse individual object: {parse_err}")

            pos = obj_end  # advance past this object

        logger.warning(
            f"[_salvage_truncated_json] {chunk_label}: salvaged {len(salvaged)} complete product(s) "
            f"from truncated response ({len(content)} chars)"
        )
        return salvaged

    except Exception as e:
        logger.error(f"[_salvage_truncated_json] {chunk_label}: salvage exception: {e}")
        return []


# A standalone "Ex <Warehouse>" line (e.g. "Ex Loen", "Ex Newcorp") is a SECTION
# HEADING: it sets the incoterm/location for the product lines BELOW it until the
# next such heading. These can land in a different 20-line chunk than the products
# they govern, so the LLM would mis-attach them (Samuel ATV: Southern Comfort shown
# under Newcorp instead of Loen). Annotating each governed line with its heading —
# before chunking — makes the association survive chunk boundaries.
_SECTION_HEADING_RE = re.compile(
    r'^[>\s•·●*\-]*\s*((?:ex|exw)\s+[A-Za-z][A-Za-z]+)\s*$', re.IGNORECASE)
_INLINE_INCOTERM_RE = re.compile(
    r'\b(?:ex\s*works?|exw|ex\s+[A-Za-z]{2,}|dap|ddp|cif|cfr|cnf|fob|fca|cpt|cip|fas|dpu|bond|loco)\b',
    re.IGNORECASE)
_SECTION_PRICE_LINE_RE = re.compile(
    r'@|/\s*cs\b|/\s*btl\b|/\s*case\b|/\s*bottle\b', re.IGNORECASE)


def _annotate_section_headings(text: str) -> str:
    """Carry a standalone 'Ex <Warehouse>' section heading down onto the product
    lines it governs (those below it, up to the next heading) when they lack their
    own inline incoterm. No-op for text with no such heading, so ordinary emails
    are untouched."""
    if not text:
        return text
    lines = text.splitlines()
    if not any(_SECTION_HEADING_RE.match(ln) for ln in lines):
        return text
    out, current = [], None
    for ln in lines:
        m = _SECTION_HEADING_RE.match(ln)
        if m:
            current = m.group(1).strip()
            out.append(ln)
            continue
        if (current and _SECTION_PRICE_LINE_RE.search(ln)
                and not _INLINE_INCOTERM_RE.search(ln)):
            out.append(ln.rstrip() + f" , {current}")
        else:
            out.append(ln)
    return "\n".join(out)


# Suppliers glue the quantity, unit and price together ("15450btls@€18.99/btl",
# "3456cs@€23.40/cs", "840 bottles@€262.25/btl"). Expanding them to explicit
# words before the LLM makes the quantity, its unit and the price BASIS
# unambiguous, so a bottle count isn't dropped and a "/cs" price isn't mapped to
# the unit price (Samuel ATV). Deterministic; only touches '@' price fragments.
_GLUED_QTY_BTL_RE = re.compile(r'(\d[\d,]*)\s*(?:btls?|bottles?)\s*@', re.IGNORECASE)
_GLUED_QTY_CS_RE = re.compile(r'(\d[\d,]*)\s*(?:cs|cases?|cartons?|ctns?)\s*@', re.IGNORECASE)
_GLUED_PRICE_BTL_RE = re.compile(
    r'@\s*(€|eur|usd|\$|£|gbp|chf)?\s*([\d][\d.,]*)\s*/\s*(?:btls?|bottles?)\b', re.IGNORECASE)
_GLUED_PRICE_CS_RE = re.compile(
    r'@\s*(€|eur|usd|\$|£|gbp|chf)?\s*([\d][\d.,]*)\s*/\s*(?:cs|cases?|cartons?)\b', re.IGNORECASE)


def _normalize_glued_units(text: str) -> str:
    """Expand glued quantity/unit/price fragments into explicit words. No-op for
    text with no '@' price fragments, so ordinary offers are untouched."""
    if not text or '@' not in text:
        return text
    t = _GLUED_QTY_BTL_RE.sub(lambda m: f"{m.group(1)} bottles @", text)
    t = _GLUED_QTY_CS_RE.sub(lambda m: f"{m.group(1)} cases @", t)
    t = _GLUED_PRICE_BTL_RE.sub(lambda m: f"@ {(m.group(1) or '')}{m.group(2)} per bottle", t)
    t = _GLUED_PRICE_CS_RE.sub(lambda m: f"@ {(m.group(1) or '')}{m.group(2)} per case", t)
    return t


# ════════════════════════════════════════════════════════════════════════════
#  DETERMINISTIC SOURCE-AUTHORITATIVE RECONCILIATION  (Samuel ATV "SPIRITS 611")
# ════════════════════════════════════════════════════════════════════════════
# Dense, glued, bulleted spirits lists (ATV) defeat the LLM's field mapping even
# after normalization: it loses a case price (Cody Vody), drops a wrapped quantity
# (Dom Perignon 840 btl), invents a customs status borrowed from a neighbour
# (Cody/Beefeater T1), guesses an ambiguous "@€75" price, and silently drops a
# no-price line (Capri Sun). Prompt nudging proved unreliable AND regressed correct
# rows (2026-11-09). This pass instead reads each product's OWN source line as the
# authority and overrides only price basis/value, quantity and customs on the LLM's
# output, re-injecting product lines the LLM dropped. It is gated to the glued-"@"
# list format (≥3 products each with an @-price) so ordinary and well-formatted
# emails (Cedar "EUR 4.76 per bottle", "100 cs at EUR 20") are a strict no-op, and
# it is wrapped so any failure returns the LLM output unchanged.
_RECON_BULLET = '•·●▪◦‣*'
_RECON_QUOTE_BULLET = re.compile(r'^[>\s]*[' + re.escape(_RECON_BULLET) + r']?\s*')
_RECON_SEP_RE = re.compile(
    r'^(#|SPIRITS\b|--|Best wishes|ATV\b|CELL\b|SKYPE\b|We Trade|De:|Objet:|Date:|À:|Début)', re.I)
_RECON_SECTION_RE = re.compile(r'^(?:ex|exw)\s+[a-z]+\s*$', re.I)
_RECON_PACK_RE = re.compile(r'\b(\d+)\s*[xX]\s*\d+(?:\s*[xX]\s*[\d.]+)?')
_RECON_PRICE_RE = re.compile(r'@\s*(€|eur|usd|us\$|\$|£|gbp|chf)?\s*(\d[\d.,]*\d|\d)', re.I)
_RECON_PER_CASE_RE = re.compile(r'per\s*case|/\s*cs\b|/\s*case\b|per\s*cs\b', re.I)
_RECON_PER_BTL_RE = re.compile(r'per\s*bottle|/\s*btl\b|/\s*bottle\b|per\s*btl\b', re.I)
_RECON_QTY_CS_RE = re.compile(r'\b(\d+)\s*(?:cases?|cs)\b', re.I)
_RECON_QTY_BTL_RE = re.compile(r'\b(\d+)\s*(?:bottles?|btls?)\b', re.I)
_RECON_FTL_RE = re.compile(r'\bFTL\b|\bfull\s+truck', re.I)
_RECON_T_RE = re.compile(r'\bT([12])\b')
_RECON_CUR = {'€': 'EUR', 'eur': 'EUR', 'usd': 'USD', 'us$': 'USD', '$': 'USD',
              '£': 'GBP', 'gbp': 'GBP', 'chf': 'CHF'}

# The LLM sometimes relabels a distinct maison as its PARENT house — Dom Pérignon
# ⇒ "Moët & Chandon" (both LVMH) — which collapses two separate offers into one
# brand and breaks search / price comparison (Samuel 2026-11-10: the "Dom Perignon
# Rose 2009 GBX … 840 bottles@€262.25/btl" line was stored as Moët & Chandon). The
# source line names the real brand, so force the canonical brand source-
# authoritatively whenever the block itself names one of these maisons. Keyed on
# the SOURCE text, so it never fires on an ordinary expansion like
# "Bombay" → "Bombay Sapphire".
_RECON_BRAND_FIXUPS = [
    (re.compile(r'dom\s*p[eé]rignon', re.I), 'Dom Pérignon'),
    (re.compile(r'veuve\s*clicquot', re.I), 'Veuve Clicquot'),
    (re.compile(r'\bkrug\b', re.I), 'Krug'),
    (re.compile(r'\bruinart\b', re.I), 'Ruinart'),
]


def _recon_fix_brand(P, raw):
    """Force the canonical brand when the SOURCE line names a maison the LLM tends
    to relabel as its parent house (Dom Pérignon vs Moët & Chandon). Silent — brand
    canonicalisation is informational and must not flag the row for review."""
    if not raw:
        return
    for pat, canon in _RECON_BRAND_FIXUPS:
        if pat.search(raw):
            if (P.get('brand') or '').strip().lower() != canon.lower():
                P['brand'] = canon
                P['brand_raw'] = canon
            return


def _recon_num(s):
    """European-aware number parse: '771,50'->771.5, '1.690,00'->1690.0, '43.50,'->43.5."""
    if s is None:
        return None
    s = s.strip().rstrip(',.')          # drop any trailing separator
    if ',' in s and '.' in s:
        s = s.replace('.', '').replace(',', '.') if s.rfind(',') > s.rfind('.') else s.replace(',', '')
    elif ',' in s:
        frac = s.split(',')[-1]
        s = s.replace(',', '.') if len(frac) == 2 else s.replace(',', '')
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def _recon_segment(text):
    """Split normalized text into product blocks (list of joined strings)."""
    blocks, cur = [], None
    for ln in text.splitlines():
        raw_noquote = re.sub(r'^[>\s]*', '', ln)
        s = _RECON_QUOTE_BULLET.sub('', ln).strip()
        if raw_noquote.strip().startswith('--'):
            break                                   # email footer
        if not s:
            if cur:
                blocks.append(cur); cur = None
            continue
        if _RECON_SEP_RE.match(raw_noquote.strip()) or _RECON_SECTION_RE.match(s):
            if cur:
                blocks.append(cur); cur = None
            continue
        if re.match(r'^[' + re.escape(_RECON_BULLET) + r']', raw_noquote):
            if cur:
                blocks.append(cur); cur = None
            cur = [s]
        elif cur is not None:
            cur.append(s)
        elif s[:1].isalpha():                        # non-bullet product-name start
            cur = [s]
        # else: stray digit/note with no open block -> ignore
    if cur:
        blocks.append(cur)
    return [' '.join(b).strip() for b in blocks]


def _recon_parse_block(block):
    """Parse one source block into an authoritative offer record."""
    rec = {'raw': block, 'name': None, 'upc': None, 'vol': None, 'price': None, 'currency': None,
           'basis': None, 'qty_val': None, 'qty_unit': None, 'custom': None}
    pm = _RECON_PACK_RE.search(block)
    if pm:
        rec['upc'] = float(pm.group(1))
    # An explicit "NxMml"/"NxMcl" pack carries BOTH the pack count and the unit
    # size ("40x200ml" = 40 units × 200 ml). Capture the size so a re-injected
    # row keeps its pack (Samuel Capri Sun — else the 200 ml is lost).
    sm = re.search(r'\b(\d+)\s*[xX]\s*(\d+(?:\.\d+)?)\s*(ml|cl|l)\b', block, re.I)
    if sm:
        rec['upc'] = float(sm.group(1))
        _v = float(sm.group(2)); _u = sm.group(3).lower()
        rec['vol'] = _v * 1000 if _u == 'l' else (_v * 10 if _u == 'cl' else _v)
    tm = _RECON_T_RE.search(block)
    rec['custom'] = 'T' + tm.group(1) if tm else None
    prm = _RECON_PRICE_RE.search(block)
    if prm:
        rec['currency'] = _RECON_CUR.get((prm.group(1) or '').lower().replace(' ', '')) if prm.group(1) else 'EUR'
        rec['price'] = _recon_num(prm.group(2))
        tail = block[prm.end():prm.end() + 14]
        head = block[max(0, prm.start() - 16):prm.start()]
        if _RECON_PER_CASE_RE.search(tail):
            rec['basis'] = 'case'
        elif _RECON_PER_BTL_RE.search(tail):
            rec['basis'] = 'bottle'
        elif _RECON_QTY_CS_RE.search(head) or re.search(r'cases?\s*$', head, re.I):
            rec['basis'] = 'case'
        elif _RECON_QTY_BTL_RE.search(head) or re.search(r'bottles?\s*$', head, re.I):
            rec['basis'] = 'bottle'
        elif _RECON_FTL_RE.search(head):
            rec['basis'] = 'case'                    # FTL price treated as per-case
        else:
            rec['basis'] = 'ambiguous'
    if _RECON_FTL_RE.search(block):
        rec['qty_unit'] = 'ftl'
    else:
        qc = _RECON_QTY_CS_RE.search(block)
        qb = _RECON_QTY_BTL_RE.search(block)
        if qc:
            rec['qty_val'] = _recon_num(qc.group(1)); rec['qty_unit'] = 'cases'
        elif qb:
            rec['qty_val'] = _recon_num(qb.group(1)); rec['qty_unit'] = 'bottles'
    cuts = [m.start() for m in (pm, prm) if m]
    qm = _RECON_QTY_CS_RE.search(block) or _RECON_QTY_BTL_RE.search(block)
    if qm:
        cuts.append(qm.start())
    name = block[:min(cuts)] if cuts else block
    name = re.sub(r'[,\s]+$', '', name).strip()
    name = re.sub(r'\b(nrf|ngb|ngbx|ref|gbx|std|ibc|coded|promo)\b', '', name, flags=re.I)
    name = re.sub(r'\b(ex|exw)\s+[a-z]+\b', '', name, flags=re.I)
    name = re.sub(r'\bT[12]\b', '', name)
    name = re.sub(r'\s{2,}', ' ', name).strip(' ,')
    rec['name'] = name or None
    return rec


def _recon_is_product(rec):
    return bool(rec['name']) and (rec['price'] is not None or rec['qty_val'] is not None
                                  or rec['qty_unit'] == 'ftl' or rec['upc'] is not None)


def _recon_tokens(s):
    return set(re.findall(r'[a-z0-9]+', (s or '').lower())) - {'the', 'and', 'di', 'de', 'label'}


def _recon_close(a, b):
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) <= max(0.02, abs(float(a)) * 0.001)
    except (TypeError, ValueError):
        return False


def _recon_match(source_recs, products):
    """Map source_idx -> product_idx. Quantity/price fingerprints dominate; a mangled
    LLM name that is a subset of the source name ("70cl" ⊂ "Beefeater 70cl") still matches."""
    pairs = []
    for si, S in enumerate(source_recs):
        for pi, P in enumerate(products):
            sc = 0.0
            pu, pc = P.get('price_per_unit'), P.get('price_per_case')
            qc, qb, qf = P.get('quantity_case'), P.get('quantity_bottles'), P.get('quantity_ftl')
            if S['qty_val'] is not None and (_recon_close(S['qty_val'], qc) or _recon_close(S['qty_val'], qb)):
                sc += 60
            if S['qty_unit'] == 'ftl' and qf:
                sc += 50
            if S['price'] is not None and (_recon_close(S['price'], pu) or _recon_close(S['price'], pc)):
                sc += 40
            if S['price'] is not None and S['upc'] and _recon_close(S['price'], (pu or 0) * S['upc']):
                sc += 25
            st, pt = _recon_tokens(S['name']), _recon_tokens(P.get('product_name'))
            jac = len(st & pt) / max(1, len(st | pt))
            sc += 30 * jac
            if pt and (pt <= st or st <= pt):
                sc += 30
            sc -= abs(si - pi) * 0.3
            if sc > 0:
                pairs.append((sc, si, pi))
    pairs.sort(reverse=True)
    match, p_used = {}, set()
    for sc, si, pi in pairs:
        if si in match or pi in p_used or sc < 20:
            continue
        match[si] = pi; p_used.add(pi)
    return match


def _recon_flag(P, msg):
    fl = P.get('error_flags')
    fl = list(fl) if isinstance(fl, list) else []
    if msg not in fl:
        fl.append(msg)
    P['error_flags'] = fl
    P['needs_manual_review'] = True


def _recon_line_has_delivery(raw):
    """True when a source line names its OWN incoterm or delivery location, so a
    present incoterm/location on its product is genuine and not bled in from a
    neighbouring line (this module imports `re` only locally — see 2026-11-08)."""
    if not raw:
        return False
    import re
    return bool(re.search(
        r'\b(EXW|FCA|FAS|FOB|CFR|CIF|CPT|CIP|DAP|DAT|DPU|DDP)\b|bond|\bex\s+\w|warehouse|loco',
        str(raw), re.I))


def _recon_apply_price(P, rec):
    V, upc, cur = rec['price'], rec['upc'], rec['currency']
    if rec['basis'] == 'ambiguous':
        # Samuel 2026-11-10 (Beefeater 70cl nrf@€75): a standalone '@'-price with
        # no per-bottle/per-case qualifier has an UNKNOWN basis. Round 3: leave
        # BOTH the unit and case price BLANK — the figure is not a comparable unit
        # price — and surface the quoted amount only as an annotation
        # ("EUR 75 quoted — basis unspecified"). The row is peer-unqualified and
        # already excluded from 12M-low / best-price comparisons.
        if cur:
            P['currency'] = cur
        P['price_per_unit'] = None
        P['price_per_case'] = None
        P['price_per_unit_eur'] = None; P['price_per_case_eur'] = None
        if V is not None:
            _recon_flag(P, f"{cur or 'EUR'} {V:g} quoted — basis unspecified; excluded from price comparison")
        _recon_flag(P, "price basis ambiguous — '@' price has no per-bottle/per-case qualifier")
        # The bare '@'-price line carries no delivery terms of its own; drop any
        # incoterm/location the LLM bled in from a neighbour (Beefeater took "NL"
        # from the preceding "Cody Vody … ex NL bond" line) unless THIS line names
        # one. Samuel 2026-11-10 round 3.
        if not _recon_line_has_delivery(rec.get('raw')):
            P['incoterm'] = 'Not Found'
            P['location'] = 'Not Found'
        return
    if cur:
        P['currency'] = cur
    if rec['basis'] == 'case':
        P['price_per_case'] = V
        P['price_per_unit'] = round(V / upc, 4) if upc else None
    elif rec['basis'] == 'bottle':
        P['price_per_unit'] = V
        P['price_per_case'] = round(V * upc, 4) if upc else None
    P['price_per_unit_eur'] = None; P['price_per_case_eur'] = None   # recomputed downstream


def _recon_apply_qty(P, rec):
    if rec['qty_unit'] == 'ftl':
        P['quantity_ftl'] = 1.0; P['quantity_unit'] = 'ftl'
        P['quantity_case'] = None; P['quantity_bottles'] = None
    elif rec['qty_unit'] == 'cases' and rec['qty_val'] is not None:
        P['quantity_case'] = rec['qty_val']; P['quantity_unit'] = 'cases'; P['quantity_bottles'] = None
    elif rec['qty_unit'] == 'bottles' and rec['qty_val'] is not None:
        P['quantity_bottles'] = rec['qty_val']; P['quantity_unit'] = 'bottles'
        P['quantity_case'] = round(rec['qty_val'] / rec['upc'], 4) if rec['upc'] else None


def _recon_looks_fragment(name):
    return bool(re.match(r'^\s*\d+\s*(ml|cl|l|cls?)\s*$', str(name or ''), re.I))


def _reconcile_source_authoritative(text, products):
    """Override the LLM's price basis/value, quantity and customs from each product's
    own source line, and re-inject dropped product lines. Gated to the glued-"@" list
    format; a strict no-op otherwise. Never raises — returns the LLM output on any error."""
    try:
        if not text or not isinstance(products, list) or '@' not in text:
            return products
        recs = [r for r in (_recon_parse_block(b) for b in _recon_segment(text)) if _recon_is_product(r)]
        priced = sum(1 for r in recs if r['price'] is not None)
        if priced < 3:                      # not the glued-"@" list format
            return products
        per_line_T = any(r['custom'] for r in recs)
        out = [dict(p) for p in products]   # shallow copy; fields reassigned, flags copied in _recon_flag
        match = _recon_match(recs, out)
        injected = 0
        logger.info(f"[reconcile] DIAG priced={priced} recs={len(recs)} per_line_T={per_line_T} "
                    f"matched={len(match)} text_head={text[:120]!r}")
        logger.info(f"[reconcile] DIAG recs=" + " || ".join(
            f"{r['name']!r} p={r['price']} b={r['basis']} q={r['qty_val']}{r['qty_unit'] or ''} T={r['custom']}"
            for r in recs))
        logger.info(f"[reconcile] DIAG unmatched_src=" + ", ".join(
            repr(recs[i]['name']) for i in range(len(recs)) if i not in match))
        for si, rec in enumerate(recs):
            if si in match:
                P = out[match[si]]
                if rec['price'] is not None or rec['basis'] == 'ambiguous':
                    _recon_apply_price(P, rec)
                if rec['qty_val'] is not None or rec['qty_unit'] == 'ftl':
                    _recon_apply_qty(P, rec)
                # Set the product's OWN source line as _raw_row_text so the processor's
                # customs/price backfill reads THIS product's line, not the whole chunk
                # (which bleeds a neighbour's T1 onto a product that has none — Samuel
                # Cody/Beefeater). Harmless for a header-T email: there the LLM already
                # set a truthy custom_status so the backfill is skipped anyway.
                P['_raw_row_text'] = rec['raw']
                _recon_fix_brand(P, rec['raw'])
                if per_line_T:
                    P['custom_status'] = rec['custom'] if rec['custom'] else 'Not Found'
                if _recon_looks_fragment(P.get('product_name')) and rec['name']:
                    P['product_name'] = rec['name']
            else:
                # Re-injected product the LLM dropped. Run it through clean_product_data
                # so it gets a product_key + schema like a real extracted row — WITHOUT
                # a product_key the processor drops it at its "product_key not found"
                # guard (Samuel Capri Sun). Fall back to a slug key if cleaning fails.
                base = {'product_name': rec['name'], 'brand': rec['name'],
                        'currency': rec['currency'] or 'EUR'}
                try:
                    P = clean_product_data(base)
                except Exception:
                    P = dict(base)
                    P['product_key'] = (re.sub(r'[^A-Z0-9]+', '_', (rec['name'] or 'RECON').upper()).strip('_')
                                        or 'RECON_INJECTED')
                P['_raw_row_text'] = rec['raw']
                P['price_per_unit'] = None; P['price_per_case'] = None
                P['price_per_unit_eur'] = None; P['price_per_case_eur'] = None
                P['quantity_case'] = None; P['quantity_bottles'] = None
                P['quantity_ftl'] = None; P['quantity_unit'] = None
                # Keep the source pack on a re-injected row (Samuel Capri Sun —
                # "40x200ml" must survive as 40/case · 200 ml, not a blank pack).
                if rec.get('upc'):
                    P['units_per_case'] = rec['upc']
                if rec.get('vol') is not None:
                    P['unit_volume_ml'] = rec['vol']
                P['custom_status'] = rec['custom'] or 'Not Found'
                P['incoterm'] = 'Not Found'; P['location'] = 'Not Found'
                if rec['price'] is not None or rec['basis'] == 'ambiguous':
                    _recon_apply_price(P, rec)
                if rec['qty_val'] is not None or rec['qty_unit'] == 'ftl':
                    _recon_apply_qty(P, rec)
                if rec['price'] is None and rec['qty_val'] is None and rec['qty_unit'] != 'ftl':
                    # 'Price on request retained' is the magic flag processor._passes_quality
                    # honours to KEEP a no-price row (Samuel Capri Sun — else it is dropped).
                    _recon_flag(P, 'Price on request retained')
                    _recon_flag(P, 'no price stated in source')
                _recon_flag(P, 'row re-injected from source — LLM had dropped this product line')
                out.append(P); injected += 1
        logger.info(f"[reconcile] source-authoritative pass ran: {len(recs)} source offers, "
                    f"{len(match)} matched+corrected, {injected} re-injected "
                    f"(products {len(products)} -> {len(out)})")
        return out
    except Exception as e:
        logger.error(f"[reconcile] skipped (non-fatal): {e}")
        return products


import re as _re_items
# A numbered / bulleted offer list: "1) …", "2. …", "- …", "• …". Each item is
# one product's own source text. Used to give every product its OWN
# `_raw_row_text` when the chunk has no per-product Reference markers — without
# it each product inherits the WHOLE chunk and the processor's row-level parsers
# (pallet math, MOQ, currency) read a NEIGHBOUR's figures and broadcast them
# across the chunk (Samuel Harbor & Vale, 2026-11-14).
_LIST_ITEM_RE = _re_items.compile(r'(?m)^\s*(?:\d{1,3}[\).]|[-*•])\s+')


def _split_numbered_items(text: str) -> list:
    """Split a numbered/bulleted list into per-item blocks. Returns [] when the
    text is not such a list (fewer than 2 item markers), so callers can safely
    fall back to the whole-chunk text."""
    hits = list(_LIST_ITEM_RE.finditer(text or ''))
    if len(hits) < 2:
        return []
    bounds = [h.start() for h in hits] + [len(text)]
    return [text[bounds[i]:bounds[i + 1]].strip() for i in range(len(hits))]


# A prose offer with one PRODUCT PER PARAGRAPH (blank-line-separated), e.g. a
# WhatsApp/email note where each product is its own paragraph rather than a
# numbered list. Each paragraph carries its own quantity/price, so giving each
# its own chunk stops a neighbour's quantity (a pallet×cases total) from fanning
# out across the others (Samuel Amber Dock, 2026-11-20: Drambuie's "13 pallets,
# 28 cases each" = 364 overwrote Woodford's explicit 54 because the whole prose
# message was extracted in one pass).
_PRODUCT_SIGNAL_RE = _re_items.compile(
    r'\b\d[\d,]*\s*(?:cl|ml|l|cs|cases?|bottles?|btls?|pallets?|pcs?|pieces?|candles?)\b'
    r'|(?:EUR|USD|GBP|CHF|US\$|\$|€|£)\s*\d'
    r'|/\s*(?:case|bottle|piece|candle)\b|per\s+(?:case|bottle|piece|candle)\b',
    _re_items.IGNORECASE)


def _split_product_paragraphs(text: str):
    """Split a prose offer into (lead, products): `lead` is the leading
    non-product text (greeting / supplier line) to prepend to each product chunk
    for context; `products` is the list of product paragraphs. Returns ("", [])
    unless there are >=2 paragraphs that each look like a product line (carry a
    volume, a price or a quantity) — so a numbered list, a table, or a single
    block falls through to the normal chunking and a greeting / footer paragraph
    is never mistaken for a product."""
    paras = [p.strip() for p in _re_items.split(r'\n\s*\n', text or '') if p.strip()]
    if len(paras) < 3:
        return "", []
    prods = [p for p in paras if _PRODUCT_SIGNAL_RE.search(p)]
    if len(prods) < 2:
        return "", []
    lead = []
    for p in paras:
        if _PRODUCT_SIGNAL_RE.search(p):
            break
        lead.append(p)
    return ("\n".join(lead), prods)


async def extract_offer(text: str) -> dict:
    logger.info(f"[extract_offer] ===== START =====")
    logger.info(f"[extract_offer] Input text length: {len(text)} chars")
    logger.info(f"[extract_offer] Text preview (first 300 chars): {text[:300]!r}")

    # Deterministic recovery for the three regular supplier formats that the LLM
    # mis-handles — a flattened HTML price table (EPIC: columns drift, SKUs lost),
    # a pipe-delimited numbered list (AQT WhatsApp: a two-delivery-option line gets
    # split and double-counted) and a one-product-per-line "@ price" list (FBC:
    # phantom duplicate rows). Each parser is strictly guarded and returns None for
    # anything that is not unmistakably its format, so every other email still uses
    # the LLM path below (Samuel 2026-11-17).
    _det = None
    _det_method = None
    try:
        from core.email_table import (parse_flattened_price_table,
                                       parse_pipe_list_offer,
                                       parse_line_list_offer,
                                       parse_delimited_table_offer)
        for _fn, _nm in ((parse_flattened_price_table, "flattened_table"),
                         (parse_pipe_list_offer, "pipe_list"),
                         (parse_line_list_offer, "line_list"),
                         (parse_delimited_table_offer, "delimited_table")):
            _r = _fn(text)
            if _r:
                _det, _det_method = _r, _nm
                break
    except Exception as _te:  # a parser hiccup must never block extraction
        logger.warning(f"[extract_offer] deterministic parse skipped: {_te}")
        _det = None
    if _det:
        logger.info(f"[extract_offer] deterministic parser '{_det_method}' → "
                    f"{len(_det)} product(s); skipping LLM")
        # Run them through the SAME normaliser the LLM path uses, so they get a
        # product_key (the persistence loop drops any row without one), brand
        # correction, EUR price derivation, etc. Without this every
        # deterministically-parsed row was silently skipped at persistence.
        _cleaned = []
        for _p in _det:
            try:
                _cleaned.append(clean_product_data(_p))
            except Exception as _ce:
                logger.warning(f"[extract_offer] clean_product_data failed on a "
                               f"deterministic row: {_ce}")
                _cleaned.append(_p)
        return {"products": _cleaned, "_extract_method": _det_method}

    # Carry standalone section-heading locations (Ex Loen / Ex Newcorp) down onto
    # the lines they govern before chunking (Samuel ATV delivery-terms fix).
    text = _annotate_section_headings(text)
    # Expand glued quantity/unit/price fragments (Samuel ATV: 15450btls@€18.99/btl).
    text = _normalize_glued_units(text)

    # ── BLOCK-AWARE CHUNKING ───────────────────────────────────────────────────
    # When the input contains explicit per-product markers (e.g.
    # "Supplier reference: A01", "Supplier reference: A02" …), split
    # the text at those boundaries so each chunk carries ONLY complete
    # product blocks. This stops the LLM from (a) collapsing adjacent
    # products into one row, (b) reusing the first "Supplier reference"
    # it saw as a shared default for later products, or (c) losing a
    # block whose boundary happened to fall mid-chunk under the old
    # line-based scheme. Samuel acceptance v1 (R-13 / R-14).
    #
    # Fallback (no markers detected): line-based chunking as before.
    # The first HEADER_LINES of the text (supplier name, offer-date,
    # subject) are prepended to EVERY chunk so the AI always has
    # supplier context, even for chunks 2+.
    # ─────────────────────────────────────────────────────────────────────────
    LINES_PER_CHUNK = 20
    HEADER_LINES    = 5    # tightened: a "Supplier reference: A01" on line 7+
                           # must NOT be captured as "file-level" header

    all_lines    = text.splitlines(keepends=True)
    header_block = ''.join(all_lines[:HEADER_LINES])
    body_lines   = all_lines[HEADER_LINES:]
    body_text    = ''.join(body_lines)

    # Detect explicit per-product markers in the body (not header)
    import re as _re_block
    # Matches "Supplier reference: A01", "SKU-123", and vendor reference lines
    # like "ELIXEMARKET REF · 2026-01971" / "REF # 2026-02006" — an optional
    # leading word (the vendor), the REF/Reference/SKU token, a separator
    # (: - · # .), then a code. The · separator and leading word are what the
    # old pattern missed, so ElixeMarket's 8 blocks were never isolated.
    _BLOCK_MARKER_RE = _re_block.compile(
        r'(?mi)^[>\s]*(?:[A-Za-z][\w&]*\s+){0,2}'
        r'(?:Supplier\s+reference|Reference|Ref\s*No|Ref|SKU|P\.?Code|Item)'
        r'\s*[:\-·#.]\s*[A-Za-z0-9]\S*'
    )
    marker_positions = [m.start() for m in _BLOCK_MARKER_RE.finditer(body_text)]

    text_chunks: list[str] = []
    chunk_block_counts: list[int] = []  # how many product blocks each chunk contains
    chunk_is_list_item: list[bool] = []  # True when a chunk is ONE numbered-list item

    if len(marker_positions) >= 2:
        # Each product block runs from one marker to the next (last block to EOT).
        boundaries = marker_positions + [len(body_text)]
        blocks = [body_text[boundaries[i]:boundaries[i + 1]]
                  for i in range(len(boundaries) - 1)]
        # ONE product block per chunk. Packing several blocks into a chunk let
        # the LLM borrow a price/quantity/incoterm from a neighbour when a block
        # omitted one (Samuel ElixeMarket: Havana had only a quantity, Aperol
        # only a price → everything shifted). One block per call makes each
        # product self-contained, so a missing field stays null. Calls run in
        # parallel (asyncio.gather below), so this is not slower in wall-clock.
        for blk in blocks:
            text_chunks.append(header_block + blk)
            chunk_block_counts.append(1)
        chunk_is_list_item = [False] * len(text_chunks)
        logger.info(
            f"[extract_offer] BLOCK-AWARE chunking: {len(marker_positions)} "
            f"product markers → {len(text_chunks)} chunk(s), "
            f"block_counts={chunk_block_counts}"
        )
    else:
        # No per-product reference markers. If the body is a numbered / bulleted
        # list ("1) … 2) …"), give each item its OWN chunk — exactly like the
        # block-aware path above. Each product is then extracted from ONLY its
        # own line, so the processor's row-level parsers (pallet math, MOQ,
        # currency) can never read and broadcast a NEIGHBOUR's figures across the
        # chunk (Samuel Harbor & Vale, 2026-11-14). This is more robust than
        # post-hoc matching because it does not depend on the LLM returning
        # exactly one product per item.
        _list_items = _split_numbered_items(body_text)
        # Prose offers are split on the FULL text (not body_text), because the
        # fixed 5-line header split would otherwise land mid-way through the first
        # products of a paragraph offer.
        _pp_lead, _pp_prods = ("", []) if _list_items else _split_product_paragraphs(text)
        if 2 <= len(_list_items) <= 60:
            text_chunks = [header_block + it for it in _list_items]
            chunk_block_counts = [1] * len(text_chunks)
            chunk_is_list_item = [True] * len(text_chunks)
            logger.info(
                f"[extract_offer] LIST-ITEM chunking: {len(_list_items)} numbered "
                f"items → one item per chunk (marker-less list)"
            )
        elif 2 <= len(_pp_prods) <= 60:
            _hdr = (_pp_lead + "\n\n") if _pp_lead else ""
            text_chunks = [_hdr + p for p in _pp_prods]
            chunk_block_counts = [1] * len(text_chunks)
            chunk_is_list_item = [True] * len(text_chunks)
            logger.info(
                f"[extract_offer] PARAGRAPH chunking: {len(_pp_prods)} product "
                f"paragraphs → one product per chunk (prose offer)"
            )
        elif len(body_lines) <= LINES_PER_CHUNK:
            text_chunks = [text]
            chunk_block_counts = [0]
            chunk_is_list_item = [False]
            logger.info(
                f"[extract_offer] Line-based chunking: 1 chunk — "
                f"total_lines={len(all_lines)}, body_lines={len(body_lines)}"
            )
        else:
            text_chunks = [
                header_block + ''.join(body_lines[i:i + LINES_PER_CHUNK])
                for i in range(0, len(body_lines), LINES_PER_CHUNK)
            ]
            chunk_block_counts = [0] * len(text_chunks)
            chunk_is_list_item = [False] * len(text_chunks)
            logger.info(
                f"[extract_offer] Line-based chunking: {len(text_chunks)} chunk(s) — "
                f"LINES_PER_CHUNK={LINES_PER_CHUNK}, total_lines={len(all_lines)}, "
                f"header_lines={HEADER_LINES}, body_lines={len(body_lines)}"
            )

    all_products = []

    # ── Concurrency: fire every chunk's OpenAI call in parallel (bounded by a
    # semaphore), THEN run the existing per-chunk parsing / salvage / cleaning
    # sequentially below. ONLY the network wait is parallelized — none of the
    # extraction logic changes, and asyncio.gather preserves input order, so the
    # aggregated products are exactly what the old one-at-a-time loop produced.
    # It just removes the dead time spent waiting on each call before the next.
    _chunk_concurrency = max(1, int(os.getenv("EXTRACT_CHUNK_CONCURRENCY", "6")))
    _chunk_sem = asyncio.Semaphore(_chunk_concurrency)

    def _build_chunk_prompt(idx, chunk):
        _block_hint = ""
        _expected_in_chunk = chunk_block_counts[idx] if idx < len(chunk_block_counts) else 0
        _is_list_item = chunk_is_list_item[idx] if idx < len(chunk_is_list_item) else False
        if _is_list_item:
            _block_hint = (
                "\n\n⚠️ This chunk is ONE offer line taken from a numbered list. "
                "Return EXACTLY 1 product for it — plus duplicates ONLY for multiple "
                "incoterms per Rule 6, and NEVER for alternative locations per Rule 7 "
                "(a single lot offered at two collection points is ONE row). Every "
                "field MUST come from THIS line only; there are no other products here."
            )
        elif _expected_in_chunk >= 1:
            _block_hint = (
                f"\n\n⚠️ BLOCK COUNT (hard rule for this chunk): the chunk contains "
                f"EXACTLY {_expected_in_chunk} product block(s), each starting with a "
                f"'Supplier reference:' / 'Reference:' / 'Ref:' / 'SKU:' / 'P.Code:' line. "
                f"Your 'products' array for this chunk MUST have EXACTLY {_expected_in_chunk} "
                f"item(s) (plus duplicates ONLY for multiple incoterms per Rule 6, "
                f"never for alternative locations per Rule 7). Each product's "
                f"supplier_reference MUST be the reference token that appears INSIDE "
                f"THAT product's own block — NEVER copy a reference from a different "
                f"block (Samuel R-13/R-14). Do NOT drop or merge blocks."
            )
        return f"""
        You are extracting commercial product offers from text (Wines &
        Spirits, Perfumes, or Cosmetics — identify category per Rule 0.23).
        Return COMPACT JSON ONLY (no indentation, no extra whitespace, no newlines inside the JSON), no explanation.

        Extract ALL products from the text. Return a JSON object with a 'products' array containing ALL products found.
        If a product has MULTIPLE INCOTERMS, create one row per incoterm (all other fields identical).{_block_hint}

        CRITICAL: Extract ONLY the actual product lines. Do NOT create rows for section headers
        (like "Whisky", "Rum", "Gin"), brand lists, footers, or promotional text.
        Count the product lines carefully — your output must contain exactly that many rows
        (plus duplicates only for multiple incoterms per Rule 6).

        CRITICAL: Apply Rule 13 to correct all brand names to their official commercial spelling
        before outputting. E.g. "Ballantine" → "Ballantine's", "Jack Daniel" → "Jack Daniel's".

        {SHARED_EXTRACTION_RULES}

        Text Chunk ({idx + 1}/{len(text_chunks)}):
        {chunk}
        """

    async def _fetch_chunk(idx, chunk):
        prompt = _build_chunk_prompt(idx, chunk)
        async with _chunk_sem:
            logger.info(f"[extract_offer] Chunk {idx + 1}: Calling OpenAI API — model=gpt-4o, max_tokens=16000, temperature=0.0")
            try:
                response = await client.chat.completions.create(
                    model="gpt-4o",
                    messages=[{"role": "user", "content": prompt}],
                    response_format={"type": "json_object"},
                    temperature=0.0,
                    max_tokens=16000
                )
                from core.openai_health import mark_openai_ok
                mark_openai_ok()
                return (response.choices[0].message.content,
                        response.choices[0].finish_reason, None)
            except Exception as _call_exc:
                from core.openai_health import (is_credit_error, mark_openai_exhausted,
                                                OpenAICreditsExhausted)
                if is_credit_error(_call_exc):
                    mark_openai_exhausted(_call_exc)
                    raise OpenAICreditsExhausted(str(_call_exc))
                return (None, None, _call_exc)

    _chunk_responses = await asyncio.gather(
        *[_fetch_chunk(i, ch) for i, ch in enumerate(text_chunks)]
    )

    for idx, chunk in enumerate(text_chunks):
        logger.info(f"[extract_offer] ----- Chunk {idx + 1}/{len(text_chunks)} START — length: {len(chunk)} chars -----")
        logger.info(f"[extract_offer] Chunk {idx + 1} content preview (first 200 chars): {chunk[:200]!r}")

        content, finish_reason, _fetch_exc = _chunk_responses[idx]

        try:
            if _fetch_exc is not None:
                raise _fetch_exc
            logger.info(f"[extract_offer] Chunk {idx + 1}: OpenAI response received — response length: {len(content)} chars, finish_reason: {finish_reason!r}")
            logger.info(f"[extract_offer] Chunk {idx + 1}: Raw AI response preview (first 500 chars): {content[:500]!r}")

            result = json.loads(content)
            products = result.get('products', [])
            logger.info(f"[extract_offer] Chunk {idx + 1}: AI returned {len(products)} product(s) in JSON")

            # Fallback raw source text for the downstream deterministic parsers
            # (pallet/price, customs, supersession). When a chunk has no
            # per-product markers — e.g. a one-line WhatsApp offer like Edo's
            # "30 pallets per 112cs" — each product's raw source IS the chunk.
            # Marker-based code below overrides this with the exact block.
            for _p in products:
                if isinstance(_p, dict):
                    _p.setdefault('_raw_row_text', chunk)

            # ─── EAN / supplier_reference salvage from this chunk's blocks ──────
            # When the LLM is confused by a POR / zero price it occasionally
            # drops the EAN or supplier_reference even though the source
            # printed them on their own line. We can repair deterministically:
            # split the chunk text by the per-product markers, find the
            # block for each LLM-emitted product (match by supplier_reference
            # when present, else by block index), and backfill EAN /
            # supplier_reference from the block's own text.
            try:
                _marker_re = _re_block.compile(
                    r'(?mi)^\s*(?:Supplier\s+reference|Reference|Ref|Ref\s*No|SKU|P\.?Code)\s*[:\-]\s*(\S+)'
                )
                _marker_hits = list(_marker_re.finditer(chunk))
                if _marker_hits:
                    _boundaries = [m.start() for m in _marker_hits] + [len(chunk)]
                    _blocks = [chunk[_boundaries[i]:_boundaries[i + 1]]
                               for i in range(len(_boundaries) - 1)]
                    _ref_to_block = {}
                    for _blk in _blocks:
                        _mref = _marker_re.search(_blk)
                        if _mref:
                            _ref_to_block[_mref.group(1).strip()] = _blk
                    _ean_in_block = _re_block.compile(r'(?mi)^\s*EAN\s*[:\-]\s*(\d[\d\s]{7,19}\d)')
                    for _p_idx, _product in enumerate(products):
                        # Pick the matching block: by supplier_reference first, else by positional index
                        _ref_val = (_product.get('supplier_reference') or '').strip()
                        _blk = _ref_to_block.get(_ref_val)
                        if _blk is None and _p_idx < len(_blocks):
                            _blk = _blocks[_p_idx]
                        if not _blk:
                            continue
                        # R-07 supersession feed — stash the block text so the
                        # processor's `_parse_supersedes_ref` can see any
                        # "replaces our earlier Xnn price" sentence that lives
                        # beneath the product's structured fields.
                        _product['_raw_row_text'] = _blk
                        # EAN salvage — fill only when LLM left it as a sentinel
                        _llm_ean = str(_product.get('ean_code') or '').strip()
                        if _llm_ean in ("", "Not Found", "null", "None"):
                            _m_ean = _ean_in_block.search(_blk)
                            if _m_ean:
                                _ean_digits = _re_block.sub(r"\D+", "", _m_ean.group(1))
                                if _ean_digits:
                                    _product['ean_code'] = _ean_digits
                                    logger.info(
                                        f"[extract_offer] Chunk {idx + 1}, "
                                        f"Product {_p_idx + 1}: EAN salvage from block → {_ean_digits}"
                                    )
                        # supplier_reference salvage — same idea
                        if not _ref_val or _ref_val in ("Not Found", "null", "None"):
                            _m_ref = _marker_re.search(_blk)
                            if _m_ref:
                                _product['supplier_reference'] = _m_ref.group(1).strip()
                                logger.info(
                                    f"[extract_offer] Chunk {idx + 1}, "
                                    f"Product {_p_idx + 1}: supplier_reference salvage → {_m_ref.group(1).strip()}"
                                )
            except Exception as _salvage_err:
                logger.warning(f"[extract_offer] Chunk {idx + 1}: block-level salvage skipped: {_salvage_err}")
            # ──────────────────────────────────────────────────────────────────

            # ─── Per-row _raw_row_text for a marker-less numbered/bulleted list ──
            # The Ref-marker salvage above only assigns per-row source text when
            # each product has its own "Reference:/SKU:" line. A plain numbered
            # list ("1) … 2) …") with a single file-level ref leaves every
            # product on the whole-chunk fallback, so the processor's row-level
            # parsers broadcast one row's pallet math / MOQ / currency across the
            # chunk. Split the list and give each product its OWN item block,
            # by position, only when the item count matches the product count.
            try:
                _dict_products = [p for p in products if isinstance(p, dict)]
                if any(p.get('_raw_row_text') == chunk for p in _dict_products):
                    _items = _split_numbered_items(chunk)
                    if len(_items) >= 2 and len(_items) == len(_dict_products):
                        _ii = 0
                        for _p in products:
                            if isinstance(_p, dict):
                                if _p.get('_raw_row_text') == chunk:
                                    _p['_raw_row_text'] = _items[_ii]
                                _ii += 1
                        logger.info(
                            f"[extract_offer] Chunk {idx + 1}: assigned per-item "
                            f"_raw_row_text to {len(_items)} list items")
            except Exception as _list_err:
                logger.warning(f"[extract_offer] Chunk {idx + 1}: numbered-list split skipped: {_list_err}")

            cleaned_products = []
            for p_idx, product in enumerate(products):
                logger.info(f"[extract_offer] Chunk {idx + 1}, Product {p_idx + 1}/{len(products)}: === AI RAW VALUES ===")
                logger.info(f"[extract_offer]   product_name    = {product.get('product_name')!r}")
                logger.info(f"[extract_offer]   brand           = {product.get('brand')!r}")
                logger.info(f"[extract_offer]   packaging       = {product.get('packaging')!r}")
                logger.info(f"[extract_offer]   units_per_case  = {product.get('units_per_case')!r}  <-- watch this")
                logger.info(f"[extract_offer]   unit_volume_ml  = {product.get('unit_volume_ml')!r}")
                logger.info(f"[extract_offer]   quantity_case   = {product.get('quantity_case')!r}")
                logger.info(f"[extract_offer]   price_per_case  = {product.get('price_per_case')!r}")
                logger.info(f"[extract_offer]   price_per_unit  = {product.get('price_per_unit')!r}")
                logger.info(f"[extract_offer]   currency        = {product.get('currency')!r}")
                logger.info(f"[extract_offer]   incoterm        = {product.get('incoterm')!r}")
                logger.info(f"[extract_offer]   location        = {product.get('location')!r}")
                logger.info(f"[extract_offer]   custom_status   = {product.get('custom_status')!r}")
                logger.info(f"[extract_offer]   supplier_name   = {product.get('supplier_name')!r}")
                logger.info(f"[extract_offer]   supplier_email  = {product.get('supplier_email')!r}")
                logger.info(f"[extract_offer]   alcohol_percent = {product.get('alcohol_percent')!r}")
                logger.info(f"[extract_offer]   origin_country  = {product.get('origin_country')!r}")
                logger.info(f"[extract_offer]   gift_box        = {product.get('gift_box')!r}")
                logger.info(f"[extract_offer]   moq_cases       = {product.get('moq_cases')!r}")
                logger.info(f"[extract_offer]   error_flags     = {product.get('error_flags')!r}")

                # Clean product nulls
                for key in product:
                    if product[key] is None:
                        logger.info(f"[extract_offer] Chunk {idx + 1}, Product {p_idx + 1}: field '{key}' is None — replacing with 'Not Found'")
                        numeric_fields = [
                            'unit_volume_ml', 'units_per_case', 'cases_per_pallet',
                            'quantity_case', 'price_per_unit', 'price_per_unit_eur',
                            'price_per_case', 'price_per_case_eur', 'fx_rate',
                            'alcohol_percent', 'moq_cases'
                        ]
                        if key in numeric_fields:
                            product[key] = "Not Found"
                        else:
                            product[key] = "Not Found"

                logger.info(f"[extract_offer] Chunk {idx + 1}, Product {p_idx + 1}: passing to clean_product_data()")
                # Preserve the per-block raw text across the cleaning step
                # (clean_product_data drops any key not in the schema). The
                # processor's R-07 supersession parser reads this field.
                _rrt = product.get('_raw_row_text')
                cleaned_product = clean_product_data(product)
                if _rrt:
                    cleaned_product['_raw_row_text'] = _rrt

                logger.info(f"[extract_offer] Chunk {idx + 1}, Product {p_idx + 1}: === AFTER clean_product_data ===")
                logger.info(f"[extract_offer]   product_name    = {cleaned_product.get('product_name')!r}")
                logger.info(f"[extract_offer]   packaging       = {cleaned_product.get('packaging')!r}")
                logger.info(f"[extract_offer]   units_per_case  = {cleaned_product.get('units_per_case')}  <-- should match packaging N")
                logger.info(f"[extract_offer]   unit_volume_ml  = {cleaned_product.get('unit_volume_ml')}")
                logger.info(f"[extract_offer]   quantity_case   = {cleaned_product.get('quantity_case')}")
                logger.info(f"[extract_offer]   price_per_case  = {cleaned_product.get('price_per_case')}")
                logger.info(f"[extract_offer]   price_per_unit  = {cleaned_product.get('price_per_unit')}")
                logger.info(f"[extract_offer]   incoterm        = {cleaned_product.get('incoterm')!r}")
                logger.info(f"[extract_offer]   custom_status   = {cleaned_product.get('custom_status')!r}")
                logger.info(f"[extract_offer]   supplier_name   = {cleaned_product.get('supplier_name')!r}")
                logger.info(f"[extract_offer]   supplier_email  = {cleaned_product.get('supplier_email')!r}")
                logger.info(f"[extract_offer]   gift_box        = {cleaned_product.get('gift_box')!r}")
                logger.info(f"[extract_offer]   moq_cases       = {cleaned_product.get('moq_cases')}")

                cleaned_products.append(cleaned_product)

            all_products.extend(cleaned_products)
            logger.info(f"[extract_offer] Chunk {idx + 1}: done — yielded {len(cleaned_products)} product(s). Running total: {len(all_products)}")

        except json.JSONDecodeError as e:
            # ── TRUNCATION SALVAGE ────────────────────────────────────────────
            # Root cause: the JSON output exceeded the max_tokens limit (16,384 for gpt-4o)
            # and was cut off mid-response. The original code discarded everything.
            # Fix: extract all COMPLETE product objects that were written before the cutoff.
            logger.error(f"[extract_offer] Chunk {idx + 1}: JSON decode error (likely token-limit truncation): {e}")
            logger.info(f"[extract_offer] Chunk {idx + 1}: attempting truncation salvage on {len(content)} chars...")

            salvaged_products = _salvage_truncated_json(content, f"Chunk {idx + 1}")

            if salvaged_products:
                logger.warning(
                    f"[extract_offer] Chunk {idx + 1}: salvage SUCCESS — recovered {len(salvaged_products)} product(s). "
                    f"Some products at the end of the offer may be missing due to truncation."
                )
                cleaned_salvaged = []
                for p_idx, product in enumerate(salvaged_products):
                    # Same null-cleanup as the normal path
                    for key in list(product.keys()):
                        if product[key] is None:
                            product[key] = "Not Found"
                    logger.info(f"[extract_offer] Chunk {idx + 1}, Salvaged product {p_idx + 1}: product_name={product.get('product_name')!r}")
                    cleaned_product = clean_product_data(product)
                    cleaned_salvaged.append(cleaned_product)

                all_products.extend(cleaned_salvaged)
                logger.info(f"[extract_offer] Chunk {idx + 1}: salvage complete — running total now: {len(all_products)}")
            else:
                logger.error(f"[extract_offer] Chunk {idx + 1}: salvage found 0 complete products — chunk yields nothing")
            # ─────────────────────────────────────────────────────────────────
            continue

        except Exception as e:
            logger.error(f"[extract_offer] Chunk {idx + 1}: Unexpected error: {e}")
            logger.error(f"[extract_offer] Traceback: {traceback.format_exc()}")
            continue

    logger.info(f"[extract_offer] ===== END — total products aggregated: {len(all_products)} =====")
    # Deterministic source-authoritative reconciliation for glued bulleted lists
    # (Samuel ATV): overrides price basis/value, quantity and customs from each
    # product's own source line and re-injects dropped lines. Strict no-op for any
    # other format; never raises.
    all_products = _reconcile_source_authoritative(text, all_products)
    return {"products": all_products, "_extract_method": "llm"}


_EXCEL_CTS = {
    'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
    'application/vnd.ms-excel',
    'application/vnd.ms-excel.sheet.macroenabled.12',
    'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.macroenabled.12',
    'application/vnd.oasis.opendocument.spreadsheet',
}
_IMG_EXTS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tif', 'tiff', 'webp', 'heic', 'heif', 'jfif'}
_EXCEL_EXTS = {'xlsx', 'xls', 'xlsm', 'xlsb', 'ods'}
_WORD_EXTS = {'docx', 'doc', 'odt', 'rtf'}


def _detect_file_kind(file_path: str, content_type: str) -> str:
    """Route a file to pdf / image / excel / csv / word / text / unknown using
    its magic bytes FIRST, then extension, then the declared content_type.
    A client can send any type with a generic content_type (WhatsApp and many
    email clients use application/octet-stream), so the bytes are authoritative."""
    ct = (content_type or '').split(';')[0].strip().lower()
    ext = os.path.splitext(file_path)[1].lower().lstrip('.')
    head = b''
    try:
        with open(file_path, 'rb') as f:
            head = f.read(512)
    except Exception:
        pass

    # 1. MAGIC BYTES — authoritative. A client's content_type is often generic
    #    (application/octet-stream) or simply wrong, so the file's own signature
    #    wins over both the declared type and the extension.
    if head[:5] == b'%PDF-':
        return 'pdf'
    if (head[:8] == b'\x89PNG\r\n\x1a\n' or head[:3] == b'\xff\xd8\xff'
            or head[:6] in (b'GIF87a', b'GIF89a') or head[:2] == b'BM'
            or head[:4] in (b'II*\x00', b'MM\x00*')
            or (head[:4] == b'RIFF' and head[8:12] == b'WEBP')
            or head[4:12] in (b'ftypheic', b'ftypheif', b'ftypmif1')):
        return 'image'
    if head[:4] == b'PK\x03\x04':  # OOXML/ODF zip — peek to tell xlsx from docx
        try:
            import zipfile
            with zipfile.ZipFile(file_path) as z:
                names = z.namelist()
            if any(n.startswith('xl/') for n in names):
                return 'excel'
            if any(n.startswith('word/') for n in names):
                return 'word'
            if any('spreadsheet' in n for n in names):
                return 'excel'
            if any(n.startswith('ppt/') for n in names):
                return 'unknown'  # slideshow — not an offer carrier
        except Exception:
            pass
        return 'excel'
    if head[:8] == b'\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1':  # legacy OLE2 (.xls/.doc)
        return 'word' if ext in _WORD_EXTS or 'word' in ct or 'msword' in ct else 'excel'

    # 2. EXTENSION
    if ext == 'pdf':
        return 'pdf'
    if ext in _IMG_EXTS:
        return 'image'
    if ext in ('csv', 'tsv', 'tab'):
        return 'csv'
    if ext in _EXCEL_EXTS:
        return 'excel'
    if ext in _WORD_EXTS:
        return 'word'
    if ext in ('txt', 'text', 'eml', 'msg', 'html', 'htm', 'md', 'markdown', 'json', 'log'):
        return 'text'

    # 3. DECLARED CONTENT-TYPE (least trusted)
    if ct == 'application/pdf':
        return 'pdf'
    if ct.startswith('image/'):
        return 'image'
    if ct in ('text/csv', 'text/tab-separated-values', 'application/csv'):
        return 'csv'
    if ct in _EXCEL_CTS:
        return 'excel'
    if 'wordprocessingml' in ct or ct == 'application/msword' or ct == 'application/vnd.oasis.opendocument.text':
        return 'word'
    if ct.startswith('text/'):
        return 'text'

    # 4. LAST RESORT — do the bytes look like text?
    if head:
        sample = head[:256]
        nontext = sum(1 for b in sample if b < 9 or (13 < b < 32))
        return 'text' if nontext / max(1, len(sample)) < 0.10 else 'unknown'
    return 'text'


def _extract_docx_text(file_path: str) -> str:
    """Plain text from a .docx (OOXML), no extra dependency — read
    word/document.xml and turn paragraph/tab/row tags into newlines/tabs."""
    try:
        import zipfile
        import html as _html
        with zipfile.ZipFile(file_path) as z:
            xml = z.read('word/document.xml').decode('utf-8', 'replace')
        xml = re.sub(r'(?i)</w:p>', '\n', xml)
        xml = re.sub(r'(?i)<w:tab[ /]', '\t', xml)
        xml = re.sub(r'(?i)</w:tr>', '\n', xml)
        xml = re.sub(r'<[^>]+>', '', xml)
        return _html.unescape(xml).strip()
    except Exception as e:
        logger.warning(f"[extract_from_file] docx text extraction failed: {e}")
        return ""


# ── Universal structured image extraction (Samuel 2026-11-11) ─────────────────
# One vision call that reads an offer IMAGE in ANY language / layout / category
# and returns explicit per-row fields (barcode, name incl. non-Latin, EVERY price
# WITH its own currency, quantity, size, tester). Replaces the fragile
# transcribe→extract_offer→reconcile chain for images: unambiguous AND cheaper
# (one compact call, no 12k-token rule block). Output feeds the SAME product
# pipeline (clean_product_data + the deterministic post-processors).
_STRUCT_IMG_PROMPT = (
    "You are reading a B2B product OFFER / price-sheet / stock-list IMAGE. It may be "
    "in ANY language (English, Chinese, French, Arabic, ...), ANY layout (table, "
    "list, or a photo of a sheet) and ANY category (wines, spirits, perfumes, "
    "cosmetics, food, ...). Read EVERY product row.\n"
    "Return JSON ONLY: {\"is_offer\": true|false, \"products\": [ ... ]}. For EACH "
    "product row emit ONE object with these keys:\n"
    "  barcode: the EAN/UPC/barcode digits, or null;\n"
    "  brand: the brand;\n"
    "  product_name: the full product name EXACTLY as shown (keep the original "
    "script, e.g. Chinese characters);\n"
    "  name_latin: an English/Latin transliteration or translation of the name if it "
    "is non-Latin, else null;\n"
    "  prices: an array of EVERY quoted price, each {\"currency\": code or symbol "
    "(USD, HKD, EUR, GBP, CNY, ...), \"value\": number, \"basis\": "
    "\"unit\"|\"bottle\"|\"case\"|\"piece\" or null} — keep ALL currencies shown "
    "(e.g. BOTH HKD and USD);\n"
    "  quantity: the available stock quantity number, or null; "
    "quantity_unit: bottles|cases|pieces|pallets|units or null;\n"
    "  size: e.g. \"100ml\", \"70cl\", \"1L\", or null; pack: units per case (number) or null;\n"
    "  category: wines_spirits|perfumes|cosmetics|other; "
    "retail_state: retail|tester|sample|miniature or null; "
    "gender: men|women|unisex or null; format: EDT|EDP|Parfum|Cologne or null.\n"
    "RULES: emit exactly one object per product row; do NOT summarise, skip, merge "
    "or invent rows; copy values verbatim; use null for anything not present; never "
    "guess a price or barcode. If the image shows NO commercial product offer (a "
    "logo, a signature, a landscape/photo, a screenshot with no products or prices), "
    "return {\"is_offer\": false, \"products\": []}."
)
# Primary/trade currency preference when a row quotes several. EUR (LOXO's own
# currency) first, then the international hard currencies; a purely-local list
# currency like HKD is last — it is kept, but as a secondary list price.
_TRADE_CCY_PRIORITY = ["EUR", "USD", "GBP", "CHF", "SGD", "AUD", "CAD", "JPY", "CNY", "HKD"]
_CCY_SYMBOL = {"$": "USD", "US$": "USD", "€": "EUR", "£": "GBP", "¥": "CNY",
               "HK$": "HKD", "HKD$": "HKD", "RMB": "CNY", "₣": "CHF"}


def _map_structured_image_row(r: dict) -> Optional[dict]:
    """Map one structured-vision row to a pipeline product dict. Picks the trade
    currency, keeps every other quoted price (incl. HKD) as a visible list price,
    preserves a non-Latin name, and fills barcode / quantity / size / tester."""
    if not isinstance(r, dict):
        return None
    norm = []
    for p in (r.get("prices") or []):
        if not isinstance(p, dict):
            continue
        _craw = str(p.get("currency") or "").strip()
        cur = _CCY_SYMBOL.get(_craw, re.sub(r'[^A-Za-z$€£¥]', '', _craw).upper())
        cur = _CCY_SYMBOL.get(cur, cur)
        try:
            val = float(str(p.get("value")).replace(",", ""))
        except (TypeError, ValueError):
            val = None
        if cur and val and val > 0:
            norm.append({"currency": cur, "value": val,
                         "basis": str(p.get("basis") or "").lower()})
    trade = None
    for c in _TRADE_CCY_PRIORITY:
        trade = next((p for p in norm if p["currency"] == c), None)
        if trade:
            break
    if trade is None and norm:
        trade = norm[0]

    name = str(r.get("product_name") or "").strip()
    name_latin = str(r.get("name_latin") or "").strip()
    display = name_latin or name
    brand = str(r.get("brand") or "").strip() or (display.split()[0] if display else "")

    prod = {
        "brand": brand or "Not Found",
        "product_name": display or "Not Found",
        "ean_code": re.sub(r'\s', '', str(r.get("barcode") or "")) or "Not Found",
    }
    if trade:
        prod["currency"] = trade["currency"]
        if trade["basis"] in ("case", "cs", "carton"):
            prod["price_per_case"] = trade["value"]
        else:
            prod["price_per_unit"] = trade["value"]

    _size = str(r.get("size") or "")
    _sm = re.search(r'(\d+(?:\.\d+)?)\s*(ml|cl|l)\b', _size, re.IGNORECASE)
    if _sm:
        _v = float(_sm.group(1)); _u = _sm.group(2).lower()
        prod["unit_volume_ml"] = _v * 10 if _u == "cl" else _v * 1000 if _u == "l" else _v
    if r.get("pack"):
        try:
            prod["units_per_case"] = float(str(r["pack"]).replace(",", ""))
        except (TypeError, ValueError):
            pass

    _q = r.get("quantity")
    try:
        _qv = float(str(_q).replace(",", "")) if _q not in (None, "") else None
    except (TypeError, ValueError):
        _qv = None
    _qu = str(r.get("quantity_unit") or "").lower()
    if _qv is not None:
        if "case" in _qu:
            prod["quantity_case"] = _qv; prod["quantity_unit"] = "cases"
        elif "pallet" in _qu:
            prod["quantity_pallets"] = _qv; prod["quantity_unit"] = "pallets"
        else:
            prod["quantity_bottles"] = _qv; prod["quantity_unit"] = _qu or "units"

    if r.get("retail_state"):
        prod["retail_state"] = r["retail_state"]
    if r.get("gender"):
        prod["gender"] = r["gender"]
    if r.get("format"):
        prod["perfume_format"] = r["format"]
    _cat = str(r.get("category") or "").lower()
    if "perfume" in _cat:
        prod["category_slug"] = "perfumes"
    elif "cosmetic" in _cat:
        prod["category_slug"] = "cosmetics"
    elif "wine" in _cat or "spirit" in _cat:
        prod["category_slug"] = "wines_spirits"

    _notes = []
    if len(norm) > 1:
        _notes.append("List price: " + "; ".join(f'{p["currency"]} {p["value"]:g}' for p in norm))
    if name and name_latin and name != name_latin:
        _notes.append(f"Source name: {name}")
    if _notes:
        prod["commercial_conditions"] = " | ".join(_notes)

    prod["_raw_row_text"] = ("barcode=" + str(prod.get("ean_code")) + " | "
                             + " | ".join(f'{p["currency"]} {p["value"]:g}' for p in norm)
                             + (f' | Qty {_qv:g}' if _qv is not None else "")
                             + (f' | {r.get("retail_state")}' if r.get("retail_state") else ""))
    return prod


# Primary (cheap) structured-image model. gpt-4o reads single/few-row offer
# images correctly; it only mis-associates the Qty column on DENSE multi-row
# tables where some rows wrap to two lines (e.g. the CHELSEA Etat Libre 10 ml
# sheet: it read 180->40 and 90->40). gpt-4.1 was no better (180->18).
_STRUCT_IMG_MODEL = "gpt-4o"

# Targeted escalation: only on dense tables (>= this many rows) do we spend a
# second, cheap gpt-5-nano call to re-read JUST the Qty column and correct any
# quantity gpt-4o mis-aligned. gpt-5-nano read the Etat Libre sheet 6/6 runs
# fully correct in testing; it is the cheapest tier that does. Few-row images
# never trigger it, so the common case stays on gpt-4o alone.
_QTY_VERIFY_MODEL = "gpt-5-nano"
_QTY_VERIFY_MIN_ROWS = 4
_QTY_VERIFY_PROMPT = (
    "This image is a wholesale offer table. The rightmost numeric column is the "
    "order Quantity (Qty / 數量 / Menge / quantité). Read it carefully ROW BY ROW "
    "— some rows have a two-line product name, so align each Qty with the correct "
    "row. For every row that has a barcode/EAN in the leftmost column, output one "
    "line exactly as '<barcode>=<qty>'. Output only those lines, nothing else."
)


async def _verify_quantities_gpt5(base64_image: str, content_type: str,
                                  products: list) -> int:
    """Re-read the Qty column of a dense offer image with gpt-5-nano and correct
    any quantity that disagrees with the gpt-4o pass (matched by barcode). Only
    called for dense tables; never raises — on any error it leaves rows as-is."""
    try:
        resp = await client.chat.completions.create(
            model=_QTY_VERIFY_MODEL,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": _QTY_VERIFY_PROMPT},
                {"type": "image_url",
                 "image_url": {"url": f"data:{content_type};base64,{base64_image}",
                               "detail": "high"}},
            ]}],
            # gpt-5-nano is a reasoning model: no temperature override, and it
            # needs headroom for reasoning tokens before the short answer.
            max_completion_tokens=8000,
        )
        txt = resp.choices[0].message.content or ""
    except Exception as e:
        logger.error(f"[qty_verify] gpt-5 re-read failed, keeping gpt-4o qtys: {e}")
        return 0
    clean = txt.replace(",", "")
    qmap = {m.group(1): float(m.group(2))
            for m in re.finditer(r"(\d{6,14})\s*=\s*(\d{1,7})", clean)}
    if not qmap:
        logger.info("[qty_verify] gpt-5 re-read returned no barcode=qty pairs")
        return 0
    fixed = 0
    for p in products:
        ean = str(p.get("ean_code") or "")
        if ean not in qmap:
            continue
        newq = qmap[ean]
        field = next((f for f in ("quantity_case", "quantity_bottles",
                                  "quantity_pallets") if p.get(f) not in (None, "")),
                     "quantity_bottles")
        try:
            oldv = float(p.get(field)) if p.get(field) not in (None, "") else None
        except (TypeError, ValueError):
            oldv = None
        if oldv == newq:
            continue
        p[field] = newq
        if not p.get("quantity_unit"):
            p["quantity_unit"] = "units"
        note = (f"Qty corrected by gpt-5 re-read: "
                f"{('%g' % oldv) if oldv is not None else 'none'} -> {newq:g}")
        p["commercial_conditions"] = (
            (p.get("commercial_conditions") + " | " + note)
            if p.get("commercial_conditions") else note)
        rrt = p.get("_raw_row_text") or ""
        if "Qty " in rrt:
            p["_raw_row_text"] = re.sub(r"Qty\s+[\d.]+", f"Qty {newq:g}", rrt)
        fixed += 1
    logger.info(f"[qty_verify] gpt-5 re-read: {len(qmap)} rows read, "
                f"{fixed} quantity(ies) corrected")
    return fixed


async def extract_structured_image(base64_image: str, content_type: str) -> Dict[str, Any]:
    """One structured vision call for an offer image → pipeline products."""
    resp = await client.chat.completions.create(
        model=_STRUCT_IMG_MODEL,
        messages=[{"role": "user", "content": [
            {"type": "text", "text": _STRUCT_IMG_PROMPT},
            {"type": "image_url",
             # high detail = higher-resolution tiling so dense sheets with small
             # text (tiny 10 ml bottles, crowded Qty columns) read reliably.
             "image_url": {"url": f"data:{content_type};base64,{base64_image}",
                           "detail": "high"}},
        ]}],
        response_format={"type": "json_object"},
        temperature=0.0, max_tokens=8000,
    )
    content = resp.choices[0].message.content or "{}"
    logger.info(f"[extract_structured_image] response length: {len(content)} chars")
    try:
        data = json.loads(content)
    except Exception as e:
        logger.error(f"[extract_structured_image] JSON parse failed: {e}")
        data = {}
    rows = data.get("products") if isinstance(data, dict) else None
    rows = rows or []
    out = []
    for r in rows:
        try:
            mapped = _map_structured_image_row(r)
            if mapped:
                out.append(clean_product_data(mapped))
        except Exception as e:
            logger.error(f"[extract_structured_image] row map failed: {e}")
    # Dense tables (>= N rows) are the only case gpt-4o mis-aligns the Qty
    # column (wrapped two-line rows). Spend one cheap gpt-5-nano call there to
    # re-read and correct quantities; few-row images skip it and stay on gpt-4o.
    if len(out) >= _QTY_VERIFY_MIN_ROWS:
        try:
            await _verify_quantities_gpt5(base64_image, content_type, out)
        except Exception as e:
            logger.error(f"[extract_structured_image] qty verify skipped: {e}")
    # Signal a genuine no-offer image so the caller does not waste a retry.
    _src = "NO_OFFER_CONTENT" if (not out and isinstance(data, dict)
                                  and data.get("is_offer") is False) else content[:50000]
    logger.info(f"[extract_structured_image] mapped {len(out)} product(s) from {len(rows)} row(s)")
    return {"products": out, "source_text": _src, "source_row_estimate": len(rows)}


def _flatten_workbook_text(file_path: str) -> str:
    """Every sheet's rows joined to one text block — the source the reconcile /
    review passes read, so EVERY row (structured or fallback) is validated against
    the whole workbook, not just the sheet one reader saw (Samuel 2026-11-25)."""
    try:
        import openpyxl
        wb = openpyxl.load_workbook(file_path, data_only=True, read_only=True)
    except Exception:
        return ""
    lines = []
    for ws in wb.worksheets:
        for row in ws.iter_rows(values_only=True):
            cells = [str(c) for c in row if c is not None and str(c).strip()]
            if cells:
                lines.append(" ".join(cells))
    return "\n".join(lines)


# Minimum pixel area for an embedded image to count as a potential data TABLE
# rather than a logo / signature / decorative icon. Calibrated on real files
# (Samuel round-9 §3): the Alcodis / DP Moet table images are 1387x582, 1346x861,
# 1010x266 (269k–1.16M px) while their logos are 48x48 and 300x96 (≤29k px). A
# 100k-px floor (~316x316) cleanly separates the two, so an ordinary logo no
# longer raises a completeness-review alert.
_MIN_TABLE_IMAGE_AREA = 100_000


def _pdf_embedded_image_count(pdf_reader) -> int:
    """Count SIGNIFICANT embedded raster images (image XObjects at least
    _MIN_TABLE_IMAGE_AREA pixels) across all pages WITHOUT decoding them — fast,
    deterministic, no OpenAI. Small logos / signatures / decorative icons are
    ignored so they never raise a false 'needs review' (Samuel round-9 §3). Used
    to tell a genuinely empty PDF from one whose offers live in an embedded image
    / scanned table the text layer cannot see — the latter must be flagged
    'completeness unverified', never reported as containing no offers (Samuel
    round-7 §3: Alcodis and DP Moet carry 12 and 7 priced lines inside image
    tables). An image with no readable /Width·/Height is counted (fail-safe:
    better a spurious review than a silently dropped table)."""
    n = 0
    try:
        for page in pdf_reader.pages:
            try:
                res = page.get("/Resources")
                xobj = res.get("/XObject") if res else None
                if not xobj:
                    continue
                xobj = xobj.get_object()
                for key in xobj:
                    try:
                        obj = xobj[key].get_object()
                        if obj.get("/Subtype") != "/Image":
                            continue
                        w = obj.get("/Width")
                        h = obj.get("/Height")
                        try:
                            area = int(w) * int(h)
                        except (TypeError, ValueError):
                            area = None   # unknown size → count it (fail-safe)
                        if area is None or area >= _MIN_TABLE_IMAGE_AREA:
                            n += 1
                    except Exception:
                        continue
            except Exception:
                continue
    except Exception:
        return n
    return n


async def extract_from_file(file_path: str, content_type: str) -> Dict[str, Any]:
    logger.info(f"[extract_from_file] ===== START =====")
    logger.info(f"[extract_from_file] file_path: {file_path!r}")
    logger.info(f"[extract_from_file] content_type: {content_type!r}")

    # ── Category routing (Phase 3 M1) ────────────────────────────────
    # Pick the extraction rule block from filename + a small text
    # sample. Perfumes and cosmetics get slim, focused prompts; W&S
    # keeps the omnibus block. Detection here is cheap and does not
    # itself call OpenAI — it's a keyword heuristic.
    from core.extraction_prompts import (
        detect_document_category, rules_for_category
    )
    _doc_category = "wines_spirits"  # default; overridden in category-aware branches
    _EXTRACTION_RULES = SHARED_EXTRACTION_RULES  # default; overridden below

    try:
        text_content = ""

        kind = _detect_file_kind(file_path, content_type)
        logger.info(f"[extract_from_file] Detected file kind: {kind!r} "
                    f"(content_type={content_type!r}, name={os.path.basename(file_path)!r})")

        # A CSV / TSV is tabular — convert to a temp .xlsx and run the exact same
        # spreadsheet path (deterministic column mapping + LLM fallback).
        if kind == 'csv':
            try:
                import tempfile as _tmp
                _sep = '\t' if (file_path.lower().endswith(('.tsv', '.tab'))
                                or (content_type or '').lower().startswith('text/tab')) else None
                _df_csv = pd.read_csv(file_path, sep=_sep, engine='python', dtype=object)
                _xlsx_tmp = _tmp.NamedTemporaryFile(delete=False, suffix='.xlsx').name
                _df_csv.to_excel(_xlsx_tmp, index=False)
                logger.info(f"[extract_from_file] CSV → temp xlsx ({len(_df_csv)} rows) for tabular extraction")
                file_path = _xlsx_tmp
                kind = 'excel'
            except Exception as _csv_e:
                logger.warning(f"[extract_from_file] CSV→xlsx failed ({_csv_e}); treating as text")
                kind = 'text'

        if kind == 'excel':
            logger.info(f"[extract_from_file] Detected file type: EXCEL")
            try:
                if os.path.exists(file_path):
                    file_size = os.path.getsize(file_path)
                    file_ext = os.path.splitext(file_path)[1].lower()
                    logger.info(f"[extract_from_file] File exists — size: {file_size} bytes, extension: {file_ext!r}")

                    if file_ext == '.xlsm':
                        logger.info(f"[extract_from_file] Subtype: XLSM (Macro-Enabled Excel)")
                    if file_ext == '.xls':
                        # openpyxl cannot open the legacy .xls format. Convert to a
                        # temp .xlsx (raw grid preserved — no header inference) via
                        # pandas + xlrd so the deterministic reader can read it like
                        # any other spreadsheet (Samuel round-11; e.g. the Hyveco
                        # price list). Falls through to the LLM path if conversion
                        # fails, so a .xls is never silently dropped.
                        try:
                            import tempfile as _tmpx
                            _xls_df = pd.read_excel(file_path, engine='xlrd', header=None, dtype=object)
                            _xls_tmp = _tmpx.NamedTemporaryFile(delete=False, suffix='.xlsx').name
                            _xls_df.to_excel(_xls_tmp, index=False, header=False)
                            logger.info(f"[extract_from_file] .xls → temp .xlsx "
                                        f"({len(_xls_df)} rows) for structured read")
                            file_path = _xls_tmp
                            file_ext = '.xlsx'
                        except Exception as _xe:
                            logger.warning(f"[extract_from_file] .xls → xlsx conversion failed: {_xe}")
                else:
                    logger.error(f"[extract_from_file] File does NOT exist at path: {file_path!r}")
                    return {"error": f"File not found: {file_path}"}

                # ── Deterministic path for cleanly-labelled spreadsheets ──────
                # The LLM mis-maps labelled columns (unit price → case price,
                # % ABV → fraction, per-row date columns ignored, 2nd sheet
                # dropped — Samuel's QA file 2026-11-05). When a sheet has a
                # recognisable header we map columns → fields ourselves, correctly
                # typed, across ALL sheets, and hand them to the same
                # clean_product_data. Messy / unlabelled sheets return None here
                # and fall through to the LLM path unchanged.
                try:
                    from core.xlsx_structured import extract_structured_products
                    _structured = extract_structured_products(file_path)
                except Exception as _se:
                    logger.warning(f"[extract_from_file] structured extractor error: {_se}")
                    _structured = None
                if _structured:
                    logger.info(
                        f"[extract_from_file] STRUCTURED path — {len(_structured)} "
                        f"product(s) from labelled columns (bypassing LLM column "
                        f"interpretation)")
                    _structured_clean = []
                    for _p in _structured:
                        _p.pop('_structured_source', None)
                        try:
                            _c = clean_product_data(_p)
                        except Exception as _ce:
                            logger.warning(f"[extract_from_file] clean failed for a structured row: {_ce}")
                            _c = _p
                        _c['_structured_row'] = True   # basis is columnar — survive the clean
                        _structured_clean.append(_c)
                    # A workbook can mix a sheet we CAN read with one we cannot. Keep
                    # the clean deterministic extraction for the recognised sheets and
                    # route ONLY the unreadable product sheets to the LLM fallback, then
                    # merge — so a recognised sheet is never degraded by the fallback
                    # (Samuel 2026-11-25: N01 Copper Fen EUR 78 was lost when the whole
                    # workbook was escalated), and an unfamiliar sheet is still captured.
                    try:
                        from core.xlsx_structured import (unreadable_product_sheet_names,
                                                          write_sheets_subset)
                        _unread = unreadable_product_sheet_names(file_path)
                    except Exception as _ue:
                        logger.warning(f"[extract_from_file] unreadable-sheet scan failed: {_ue}")
                        _unread = []
                    if not _unread:
                        logger.info(f"[extract_from_file] ===== END EXCEL (structured) — {len(_structured_clean)} products =====")
                        return {
                            'products': _structured_clean,
                            'total_products': len(_structured_clean),
                            'source_type': 'excel_structured',
                            'source_text': _flatten_workbook_text(file_path),
                        }
                    logger.warning(
                        f"[extract_from_file] HYBRID — {len(_structured_clean)} structured row(s) "
                        f"+ LLM fallback on unreadable sheet(s) {_unread}")
                    _extra = []
                    _tmp = write_sheets_subset(file_path, _unread)
                    if _tmp:
                        try:
                            _sub = await extract_from_file(_tmp, content_type)
                            if isinstance(_sub, dict):
                                _extra = _sub.get('products') or []
                        except Exception as _he:
                            logger.warning(f"[extract_from_file] hybrid fallback failed: {_he}")
                        finally:
                            try:
                                os.remove(_tmp)
                            except Exception:
                                pass
                    # COMPLETENESS BACKSTOP (Samuel 2026-11-26): the LLM parses the
                    # free-text prices well but non-deterministically drops a whole
                    # line (Dune/Plover vanished between identical runs). Read the
                    # same unreadable sheets deterministically and ADD only the
                    # tickets the LLM missed — a good LLM row is never replaced, and
                    # no source line is ever silently lost.
                    try:
                        from core.xlsx_structured import extract_freetext_sheets
                        _bk_raw = extract_freetext_sheets(file_path, _unread)
                    except Exception as _be:
                        logger.warning(f"[extract_from_file] backstop read failed: {_be}")
                        _bk_raw = []
                    # The backstop must NEVER reduce the result: wrap it whole, so a
                    # bug here can't discard a good LLM/structured extraction (it did
                    # — _extra items are not always plain dicts, and _sig(...).get()
                    # threw, zeroing EL925 to 0 rows, Samuel 2026-11-26).
                    if _bk_raw:
                        try:
                            def _g(p, k):
                                return p.get(k) if isinstance(p, dict) else getattr(p, k, None)
                            def _sig(p):
                                ref = re.sub(r"[^a-z0-9]", "", str(_g(p, "product_reference") or "").lower())
                                nm = re.sub(r"[^a-z0-9]", "", ((str(_g(p, "brand") or "") + str(_g(p, "product_name") or "")).lower()))
                                return ref, nm
                            # Refs from LLM rows that HAVE a ref; names only from LLM
                            # rows that LACK one — so a duplicate-named lot (three
                            # Bracken Pils) is matched by its ticket ref, not by name.
                            _have_refs = {_sig(_e)[0] for _e in _extra if _sig(_e)[0]}
                            _have_names_noref = {_sig(_e)[1] for _e in _extra
                                                 if not _sig(_e)[0] and _sig(_e)[1]}
                            _recovered = 0
                            for _b in _bk_raw:
                                _r, _n = _sig(_b)
                                if (_r and _r in _have_refs) or (_n and _n in _have_names_noref):
                                    continue  # LLM already has this line — keep its parse
                                _b.pop('_structured_source', None)
                                try:
                                    _bc = clean_product_data(_b)
                                except Exception:
                                    _bc = _b
                                # NOT tagged _structured_row: the price basis is
                                # free-text, so reconcile must still refine/flag it.
                                _bc['error_flags'] = (_bc.get('error_flags') or []) + [
                                    "row recovered deterministically — the LLM pass "
                                    "dropped this source line; re-read from the sheet"]
                                _extra.append(_bc)
                                _recovered += 1
                            if _recovered:
                                logger.warning(f"[extract_from_file] backstop recovered "
                                               f"{_recovered} LLM-dropped line(s)")
                        except Exception as _bme:
                            logger.warning(f"[extract_from_file] backstop merge skipped: {_bme}")
                    _merged = _structured_clean + _extra
                    logger.info(f"[extract_from_file] ===== END EXCEL (hybrid) — {len(_merged)} products "
                                f"({len(_structured_clean)} structured + {len(_extra)} fallback) =====")
                    return {
                        'products': _merged,
                        'total_products': len(_merged),
                        'source_type': 'excel_hybrid',   # not 'excel_structured' → reconcile runs on the merged set
                        'source_text': _flatten_workbook_text(file_path),
                    }

                logger.info(f"[extract_from_file] Reading Excel with pandas...")

                _engine = ('xlrd' if file_path.lower().endswith('.xls')
                           else 'openpyxl')
                try:
                    # Read EVERY sheet, not just the first — a multi-sheet workbook
                    # must never lose a sheet silently (Samuel 2026-11-25: Estuary
                    # 'Desk parcels', 24 rows, was dropped because pd.read_excel
                    # defaults to sheet 0). For a multi-sheet book we stack all
                    # sheets with positional columns (header=None) so sheets with
                    # different layouts concatenate; the LLM extraction reads each
                    # row's text regardless of column names.
                    _xl = pd.ExcelFile(file_path, engine=_engine)
                    _snames = list(_xl.sheet_names)
                    if len(_snames) > 1:
                        _frames = []
                        for _sn in _snames:
                            try:
                                _sdf = pd.read_excel(_xl, sheet_name=_sn, header=None)
                            except Exception as _she:
                                logger.warning(f"[extract_from_file] sheet {_sn!r} read failed: {_she}")
                                continue
                            if _sdf is None or _sdf.empty:
                                continue
                            _frames.append(_sdf)
                        if _frames:
                            df = pd.concat(_frames, ignore_index=True, sort=False)
                            df.columns = [str(c) for c in df.columns]
                            logger.info(
                                f"[extract_from_file] multi-sheet workbook — read "
                                f"{len(_snames)} sheet(s) {_snames}, {len(df)} total rows")
                        else:
                            df = pd.read_excel(file_path, engine=_engine)
                    else:
                        # A single sheet whose first row is a TITLE (not the column
                        # header) — the hybrid temp for an unreadable sheet, or a
                        # titled circular — loses rows when row 0 is taken as the
                        # header. Read it positionally (header=None), the same way
                        # the multi-sheet path does, so EVERY row reaches the LLM
                        # (Samuel 2026-11-26: Estuary D09 Plover dropped intermittently).
                        _h0 = pd.read_excel(file_path, engine=_engine, header=None)
                        _use_none = False
                        try:
                            if len(_h0) >= 2:
                                _r0 = int(_h0.iloc[0].notna().sum())
                                _rmax = int(_h0.notna().sum(axis=1).max())
                                _use_none = _r0 < max(2, _rmax * 0.6)
                        except Exception:
                            _use_none = False
                        if _use_none:
                            df = _h0
                            df.columns = [str(c) for c in df.columns]
                            logger.info(f"[extract_from_file] single sheet with a title row → "
                                        f"header=None ({len(df)} rows)")
                        else:
                            logger.info(f"[extract_from_file] Using engine: {_engine}")
                            df = pd.read_excel(file_path, engine=_engine)
                except Exception as read_error:
                    logger.warning(f"[extract_from_file] Primary read failed: {read_error}")
                    logger.info(f"[extract_from_file] Trying fallback pd.read_excel() without engine...")
                    df = pd.read_excel(file_path)

                logger.info(f"[extract_from_file] Excel loaded — shape: {df.shape}, columns: {list(df.columns)}")

                if len(df) > 0:
                    logger.debug(f"[extract_from_file] First 3 rows:\n{df.head(3).to_string()}")
                else:
                    logger.warning(f"[extract_from_file] DataFrame is empty after loading")

                if df.empty:
                    logger.warning(f"[extract_from_file] Excel file is empty — returning error")
                    return {"error": "Excel file is empty"}

                total_rows = len(df)
                logger.info(f"[extract_from_file] Total rows to process: {total_rows}")

                logger.debug(f"[extract_from_file] DataFrame dtypes:\n{df.dtypes}")

                for col in df.columns:
                    sample_data = df[col].head(3).tolist()
                    logger.debug(f"[extract_from_file] Column '{col}' sample: {sample_data}")

                batch_size = 6
                all_extracted_products = []
                processed_row_count = 0
                total_batches = (total_rows + batch_size - 1) // batch_size
                logger.info(f"[extract_from_file] Will process {total_rows} rows in {total_batches} batch(es) of up to {batch_size} rows each")

                # Pre-scan: extract document-level metadata rows that some
                # suppliers embed before the column-header + product rows
                # (e.g. "Offer Date | 2026-04-15", "Incoterm | EXW").
                # Also tracks _first_product_row so _xlsx_sample is built
                # from actual product rows instead of metadata rows.
                _XLSX_META_KW = {
                    "offer date": "offer_date",
                    "supplier": "supplier_name",
                    "incoterm": "incoterm",
                    "location": "location",
                    "currency": "currency",
                }
                _doc_metadata: dict = {}
                _first_product_row = 0
                for _ri in range(min(20, total_rows)):
                    _cell0 = df.iloc[_ri, 0] if len(df.columns) > 0 else None
                    if _cell0 is None or (hasattr(_cell0, '__float__') and pd.isna(_cell0)):
                        continue
                    _k = str(_cell0).strip().lower()
                    if not _k:
                        continue
                    _kw_match = None
                    for _kw, _field in _XLSX_META_KW.items():
                        if _kw in _k:
                            _kw_match = _field
                            break
                    if _kw_match:
                        _cell1 = df.iloc[_ri, 1] if len(df.columns) > 1 else None
                        if _cell1 is not None and not (hasattr(_cell1, '__float__') and pd.isna(_cell1)):
                            _v = str(_cell1).strip()
                            if _v and _v.lower() not in ("nan", "none", ""):
                                _doc_metadata[_kw_match] = _v
                        _first_product_row = _ri + 1
                    else:
                        # First non-keyword non-blank row ends the metadata block
                        if _doc_metadata:
                            break
                # A circular often states its date only in a FREE title row
                # ("Harbor & Vale Traders — stock note — 25 November 2026"), which
                # the label pre-scan above cannot catch. Read it deterministically
                # from the sheet header so the LLM-fallback path carries the offer
                # date too — parity with the structured reader (Samuel 2026-11-25).
                if not _doc_metadata.get("offer_date"):
                    try:
                        from core.xlsx_structured import scan_workbook_offer_date
                        _hd = scan_workbook_offer_date(file_path)
                        if _hd:
                            _doc_metadata["offer_date"] = _hd
                    except Exception as _hde:
                        logger.warning(f"[extract_from_file] header-date scan failed: {_hde}")
                # A document offer date read deterministically from the header (by
                # either pre-scan) is a real read, not an LLM guess — mark it so the
                # worker keeps it instead of dropping it via the per-row corroboration.
                if _doc_metadata.get("offer_date"):
                    _doc_metadata["_offer_date_trusted"] = True
                if _doc_metadata:
                    logger.info(f"[extract_from_file] XLSX metadata pre-scan: {_doc_metadata}, first_product_row={_first_product_row}")

                # Category detection: build sample from actual product rows
                # (after the metadata header block) so "EDP/EDT/lipstick"
                # signals are visible — not metadata rows like Incoterm/EXW.
                _sample_df = df.iloc[_first_product_row:_first_product_row + 15]
                _xlsx_sample = " ".join(str(c) for c in df.columns) + " " + " ".join(
                    " ".join(str(v) for v in row) for _, row in _sample_df.iterrows()
                )
                _doc_category = detect_document_category(file_path, _xlsx_sample)
                _EXTRACTION_RULES = rules_for_category(_doc_category, SHARED_EXTRACTION_RULES)
                logger.info(f"[extract_from_file] XLSX category detected: {_doc_category!r}; using {'slim' if _doc_category in ('perfumes','cosmetics') else 'omnibus'} rules ({len(_EXTRACTION_RULES)} chars)")

                # Build a column-context hint so every batch prompt knows what
                # the real column names are, even when pandas used the title row
                # as headers and produced "Unnamed: N" columns. We scan up to 15
                # rows for the actual column-header row (the one with the most
                # non-empty, non-numeric, non-metadata cells).
                _col_context = ""
                _best_header_row = -1
                _best_header_score = 0
                for _hri in range(min(15, total_rows)):
                    _row_vals = [str(df.iloc[_hri, _ci]) for _ci in range(len(df.columns))
                                 if df.iloc[_hri, _ci] is not None and not (hasattr(df.iloc[_hri, _ci], '__float__') and pd.isna(df.iloc[_hri, _ci]))]
                    _score = sum(1 for v in _row_vals if v and not v.replace('.','').replace('-','').isdigit() and v.lower() not in ('nan','none',''))
                    if _score > _best_header_score:
                        _best_header_score = _score
                        _best_header_row = _hri
                # _data_col_names: the key names to use when building data_rows.
                # When pandas gave all columns "Unnamed: N" (spreadsheet title in
                # row 1 → no real header), we substitute the real column-header
                # values found at _best_header_row so every batch dict uses keys
                # like "EAN / UPC", "Brand", "Description" instead of "Unnamed: 2".
                # We do NOT mutate df.columns (async/Celery safe).
                _data_col_names = list(df.columns)  # default: pandas names
                if _best_header_row >= 0 and _best_header_score >= 3:
                    _header_vals = [str(df.iloc[_best_header_row, _ci]) for _ci in range(len(df.columns))]
                    _col_context = f"COLUMN HEADERS (in order): {', '.join(v for v in _header_vals if v and v.lower() not in ('nan','none',''))}\n"
                    logger.info(f"[extract_from_file] Detected column header row {_best_header_row}: {_col_context.strip()}")
                    _seen_cnames: dict = {}
                    _remapped: list = []
                    for _ci, _cname in enumerate(_header_vals):
                        _cname = (_cname.strip()
                                  if _cname and _cname.lower() not in ('nan', 'none', '')
                                  else str(df.columns[_ci]))
                        _seen_cnames[_cname] = _seen_cnames.get(_cname, 0) + 1
                        _remapped.append(f"{_cname}_{_seen_cnames[_cname]}" if _seen_cnames[_cname] > 1 else _cname)
                    _data_col_names = _remapped
                    logger.info(f"[extract_from_file] data_row key names remapped to real headers: {_data_col_names}")

                # _ean_header_row: row index of the detected column-header row
                # (same as _best_header_row for XLSX — reused by the batch-skip
                # logic and the log message below).
                _ean_header_row = _best_header_row

                # _product_batch_start: first batch_start whose rows can contain
                # actual products. All rows before _ean_header_row+1 are metadata
                # (supplier, offer date, the header row itself). Sending purely-
                # metadata batches to the LLM causes it to hallucinate products.
                # We skip them; the recovery pass catches any real rows the header
                # detection got wrong.
                _product_batch_start = (
                    (_ean_header_row // batch_size) * batch_size
                    if _ean_header_row >= 0 else 0
                )

                # ── Parallelize the per-batch OpenAI calls (bounded). Build every
                # batch's prompt first (skipping pure-metadata batches exactly as
                # before), fire the main calls concurrently, then run the EXISTING
                # per-batch processing below completely unchanged. asyncio.gather
                # preserves input order, so products aggregate exactly as the old
                # one-batch-at-a-time loop — only the dead wait time is removed.
                # ── AI cost guardrail (Samuel workstream F) ──────────────────
                # Estimate this document's AI cost from its batch count and surface
                # it. If the estimate exceeds the per-document cap, skip the AI
                # fallback and flag the file for a manual decision — so a single
                # unrecognised spreadsheet can never consume the budget silently
                # (PRICELISTOFFERS cost $8.53 before the test's manual cap stopped
                # it; it is now read deterministically for $0).
                from core import cost_guard as _cost_guard
                _n_ai_batches = max(0, (total_rows - _product_batch_start + batch_size - 1) // batch_size)
                # Safe-by-default gate: refuse the paid AI fallback unless an
                # operator has authorised it, and keep the per-document estimate
                # within BOTH the per-document cap and the remaining process-wide
                # budget before any call is made. This is the exact path that
                # spent $8.53 on PRICELISTOFFERS in the acceptance test; it now
                # reads deterministically for $0, and if it ever fell back to AI
                # it would be blocked here without authorisation (Samuel §5).
                _cg_ok, _cg_est, _cg_why = _cost_guard.authorise_fallback(_n_ai_batches)
                _cg_cap = _cost_guard.cap_usd()
                logger.info(f"[extract_from_file] AI cost gate: {_n_ai_batches} "
                            f"batch(es), estimate ${_cg_est:.2f} — {_cg_why}")
                if not _cg_ok:
                    logger.warning(f"[extract_from_file] AI fallback SKIPPED — {_cg_why}")
                    return {
                        'products': [{
                            'product_name': '⚠ AI fallback not run — document not auto-processed',
                            'needs_manual_review': True,
                            'error_flags': [f"AI fallback skipped: {_cg_why}. Review the "
                                            f"document manually, or authorise AI "
                                            f"(AI_FALLBACK_AUTHORISED=1) and/or raise the cap; "
                                            f"no AI spend was incurred."],
                            '_structured_row': True,
                            'source_type': 'cost_cap',
                        }],
                        'total_products': 1,
                        '_ai_cost_estimate_usd': _cg_est,
                        '_ai_cost_cap_usd': _cg_cap,
                    }

                _xlsx_concurrency = max(1, int(os.getenv("EXTRACT_XLSX_CONCURRENCY", "6")))
                _xlsx_sem = asyncio.Semaphore(_xlsx_concurrency)

                _xlsx_jobs = []
                for batch_start in range(0, total_rows, batch_size):
                    batch_end = min(batch_start + batch_size, total_rows)
                    batch_df = df.iloc[batch_start:batch_end]
                    batch_num = batch_start // batch_size + 1

                    # Skip batches that are entirely before the product rows.
                    if batch_start < _product_batch_start:
                        logger.info(
                            f"[extract_from_file] Batch {batch_num}: skipping — "
                            f"entirely pre-product metadata (rows {batch_start}–{batch_end-1}, "
                            f"product area starts at row {_ean_header_row+1})"
                        )
                        processed_row_count += len(batch_df)
                        continue

                    logger.info(f"[extract_from_file] ----- Batch {batch_num}/{total_batches}: rows {batch_start}–{batch_end - 1} ({len(batch_df)} rows) -----")

                    data_rows = []
                    for idx, row in batch_df.iterrows():
                        row_dict = {}
                        for _ci, col in enumerate(batch_df.columns):
                            value = row[col]
                            # Use the real header name as key if available,
                            # otherwise fall back to the pandas column name.
                            _key = _data_col_names[_ci] if _ci < len(_data_col_names) else str(col)
                            try:
                                row_dict[_key] = "" if pd.isna(value) else str(value)
                            except (TypeError, ValueError):
                                row_dict[_key] = str(value)
                        data_rows.append(row_dict)

                    logger.info(f"[extract_from_file] Batch {batch_num}: built {len(data_rows)} row dict(s) for AI")
                    logger.info(f"[extract_from_file] Batch {batch_num}: raw rows sent to AI: {json.dumps(data_rows)[:600]!r}")

                    # Category directive — force the document-level
                    # category onto every row. The detector already chose
                    # it from the filename + first-N-rows signal; letting
                    # the LLM re-pick per row produced mixed cosmetics
                    # files that landed 158/238 as wines_spirits.
                    if _doc_category == 'wines_spirits':
                        _cat_directive = (
                            "The rows describe Wines & Spirits products. "
                            "Set category_slug='wines_spirits' on every row."
                        )
                    elif _doc_category == 'perfumes':
                        _cat_directive = (
                            "The rows describe Perfume products. Set "
                            "category_slug='perfumes' on every row and use "
                            "perfume-specific fields (perfume_format, "
                            "retail_state, gender). NEVER emit "
                            "category_slug='wines_spirits' for any row in "
                            "this file."
                        )
                    else:  # cosmetics
                        _cat_directive = (
                            "The rows describe Cosmetics / Beauty products. "
                            "Each row is either a cosmetic (lipstick, "
                            "foundation, mascara, cream, serum, etc.) or a "
                            "perfume. Set category_slug='cosmetics' for "
                            "cosmetic rows and category_slug='perfumes' for "
                            "perfume rows (identifiable by EDT/EDP/Parfum/"
                            "Cologne/EDC in the name). NEVER emit "
                            "category_slug='wines_spirits' for any row in "
                            "this file."
                        )
                    batch_text = f"""
                    You are extracting commercial product data from Excel rows.
                    {_cat_directive}
                    Return JSON ONLY, no explanation.

                    {_col_context}
                    EXCEL DATA BATCH ({batch_start + 1}-{batch_end} of {total_rows}):
                    Extract EXACTLY {len(batch_df)} products from this data.
                    If a product has MULTIPLE INCOTERMS, create one row per incoterm (duplicate all other fields).

                    CRITICAL: Apply Rule 13 to correct all brand names to their official commercial
                    spelling before outputting. E.g. "Ballantine" → "Ballantine's",
                    "Jack Daniel" → "Jack Daniel's", "Hennesy" → "Hennessy", etc.

                    {json.dumps(data_rows, indent=2)}

                    {_EXTRACTION_RULES}

                    MAPPING FROM EXCEL DATA:
                    - Ensure you capture the full product name and brand.
                    - If a row is clearly a product offer, extract it.
                    - If a row is just a subtotal or header, skip it.
                    - If a field is NOT FOUND or doesn't exist, use "Not Found" (NOT null and NOT 0).
                    - NEVER return empty string "" for missing values, always use "Not Found".
                    - DO NOT use null for any field - always use "Not Found" for missing values.

                    RETURN FORMAT:
                    {{
                      "products": [
                        {{"product_name": "...", "product_key": "...", ...}}
                      ]
                    }}
                    """

                    logger.info(f"[extract_from_file] Batch {batch_num}: prompt length: {len(batch_text)} chars")
                    _xlsx_jobs.append({
                        "batch_num": batch_num, "batch_df": batch_df,
                        "data_rows": data_rows, "batch_text": batch_text,
                    })

                async def _fetch_xlsx_main(job):
                    batch_df = job["batch_df"]
                    batch_text = job["batch_text"]
                    async with _xlsx_sem:
                        logger.info(f"[extract_from_file] Batch {job['batch_num']}: Calling OpenAI API — model=gpt-4o, max_tokens=16000")
                        try:
                            response = await client.chat.completions.create(
                                model="gpt-4o",
                                messages=[
                                    {
                                        "role": "system",
                                        "content": (
                                            f"You are a specialised {_doc_category.replace('_', ' & ')} data-extraction expert. "
                                            f"This Excel file is already classified as {_doc_category!r}; every row you emit MUST carry category_slug={_doc_category!r} and use only the fields relevant to that category. "
                                            f"Return COMPLETE JSON with 'products' array containing EXACTLY {len(batch_df)} products. NEVER skip rows. Create a product for every row even if data is missing, using logical defaults. "
                                            f"ALWAYS correct brand names to their official spelling (e.g. Ballantine → Ballantine's, Jack Daniel → Jack Daniel's)."
                                        )
                                    },
                                    {"role": "user", "content": batch_text}
                                ],
                                response_format={"type": "json_object"},
                                temperature=0.0,
                                max_tokens=16000,
                                top_p=1.0,
                                frequency_penalty=0.0,
                                presence_penalty=0.0
                            )
                            from core.openai_health import mark_openai_ok
                            mark_openai_ok()
                            return (response.choices[0].message.content, None)
                        except Exception as _xlsx_call_exc:
                            from core.openai_health import (is_credit_error, mark_openai_exhausted,
                                                            OpenAICreditsExhausted)
                            if is_credit_error(_xlsx_call_exc):
                                mark_openai_exhausted(_xlsx_call_exc)
                                raise OpenAICreditsExhausted(str(_xlsx_call_exc))
                            return (None, _xlsx_call_exc)

                _xlsx_main = await asyncio.gather(*[_fetch_xlsx_main(j) for j in _xlsx_jobs])

                for _jidx, _job in enumerate(_xlsx_jobs):
                    batch_num = _job["batch_num"]
                    batch_df = _job["batch_df"]
                    data_rows = _job["data_rows"]
                    content, _xlsx_main_exc = _xlsx_main[_jidx]

                    try:
                        if _xlsx_main_exc is not None:
                            raise _xlsx_main_exc
                        logger.info(f"[extract_from_file] Batch {batch_num}: OpenAI response received — length: {len(content)} chars")
                        logger.info(f"[extract_from_file] Batch {batch_num}: Raw AI response preview (first 500 chars): {content[:500]!r}")

                        if not content.strip().endswith('}'):
                            logger.warning(f"[extract_from_file] Batch {batch_num}: JSON looks incomplete — attempting bracket repair")
                            json_start = content.find('{')
                            if json_start != -1:
                                open_braces = 0
                                close_braces = 0
                                for i, char in enumerate(content[json_start:]):
                                    if char == '{':
                                        open_braces += 1
                                    elif char == '}':
                                        close_braces += 1
                                        if close_braces == open_braces:
                                            content = content[json_start:json_start + i + 1]
                                            logger.info(f"[extract_from_file] Batch {batch_num}: JSON repaired — new length: {len(content)} chars")
                                            break

                        try:
                            result = json.loads(content)
                            logger.info(f"[extract_from_file] Batch {batch_num}: JSON parsed successfully")

                            if isinstance(result, dict) and 'products' in result:
                                batch_products = result['products']
                                logger.info(f"[extract_from_file] Batch {batch_num}: AI returned {len(batch_products)} product(s) (expected {len(batch_df)})")

                                if len(batch_products) != len(batch_df):
                                    logger.warning(
                                        f"[extract_from_file] Batch {batch_num}: COUNT MISMATCH — expected {len(batch_df)}, "
                                        f"got {len(batch_products)} (accepting only real products, no synthetic padding)"
                                    )

                                cleaned_batch_products = []
                                for p_idx, product in enumerate(batch_products):
                                    logger.info(f"[extract_from_file] Batch {batch_num}, Product {p_idx + 1}/{len(batch_products)}: === AI RAW VALUES ===")
                                    logger.info(f"[extract_from_file]   product_name    = {product.get('product_name')!r}")
                                    logger.info(f"[extract_from_file]   brand           = {product.get('brand')!r}")
                                    logger.info(f"[extract_from_file]   packaging       = {product.get('packaging')!r}")
                                    logger.info(f"[extract_from_file]   units_per_case  = {product.get('units_per_case')!r}  <-- watch this")
                                    logger.info(f"[extract_from_file]   unit_volume_ml  = {product.get('unit_volume_ml')!r}")
                                    logger.info(f"[extract_from_file]   quantity_case   = {product.get('quantity_case')!r}")
                                    logger.info(f"[extract_from_file]   price_per_case  = {product.get('price_per_case')!r}")
                                    logger.info(f"[extract_from_file]   price_per_unit  = {product.get('price_per_unit')!r}")
                                    logger.info(f"[extract_from_file]   currency        = {product.get('currency')!r}")
                                    logger.info(f"[extract_from_file]   incoterm        = {product.get('incoterm')!r}")
                                    logger.info(f"[extract_from_file]   custom_status   = {product.get('custom_status')!r}")
                                    logger.info(f"[extract_from_file]   supplier_name   = {product.get('supplier_name')!r}")
                                    logger.info(f"[extract_from_file]   supplier_email  = {product.get('supplier_email')!r}")
                                    logger.info(f"[extract_from_file]   alcohol_percent = {product.get('alcohol_percent')!r}")
                                    logger.info(f"[extract_from_file]   gift_box        = {product.get('gift_box')!r}")
                                    logger.info(f"[extract_from_file] Batch {batch_num}, Product {p_idx + 1}: passing to clean_product_data()")
                                    cleaned_product = clean_product_data(product)
                                    logger.info(f"[extract_from_file] Batch {batch_num}, Product {p_idx + 1}: === AFTER clean_product_data ===")
                                    logger.info(f"[extract_from_file]   product_name    = {cleaned_product.get('product_name')!r}")
                                    logger.info(f"[extract_from_file]   packaging       = {cleaned_product.get('packaging')!r}")
                                    logger.info(f"[extract_from_file]   units_per_case  = {cleaned_product.get('units_per_case')}  <-- should match packaging N")
                                    logger.info(f"[extract_from_file]   unit_volume_ml  = {cleaned_product.get('unit_volume_ml')}")
                                    logger.info(f"[extract_from_file]   quantity_case   = {cleaned_product.get('quantity_case')}")
                                    logger.info(f"[extract_from_file]   price_per_case  = {cleaned_product.get('price_per_case')}")
                                    logger.info(f"[extract_from_file]   price_per_unit  = {cleaned_product.get('price_per_unit')}")
                                    logger.info(f"[extract_from_file]   gift_box        = {cleaned_product.get('gift_box')!r}")
                                    cleaned_batch_products.append(cleaned_product)

                                # Phase 3 M2 — thread the raw source-row text onto each
                                # returned product. Positional pairing only works when
                                # GPT-4o returns exactly N products in order, which
                                # it does NOT reliably do on long batches (it drops
                                # rows under "no synthetic padding"), so we also try
                                # content-based pairing on supplier_reference /
                                # product_reference / EAN first and fall back to
                                # position only when nothing else matches. The
                                # downstream customs backfill (_backfill_customs_from_text
                                # in workers/processor.py) reads _raw_row_text when
                                # brand/product_name no longer carries the T-token
                                # after GPT-4o cleaned the name.
                                def _row_text(_r):
                                    return " | ".join(f"{k}={v}" for k, v in _r.items() if v)
                                def _norm(_v):
                                    return str(_v or "").strip().lower()
                                _taken = set()
                                for _bi, _bp in enumerate(cleaned_batch_products):
                                    _match_idx = None
                                    # 1) by supplier / product reference
                                    for _k in ("supplier_reference", "product_reference"):
                                        _bv = _norm(_bp.get(_k))
                                        if not _bv or _bv == "not found":
                                            continue
                                        for _ri, _r in enumerate(data_rows):
                                            if _ri in _taken: continue
                                            for _c in ("Supplier Reference", "Product Reference",
                                                       "SKU", "Reference"):
                                                if _norm(_r.get(_c)) == _bv:
                                                    _match_idx = _ri
                                                    break
                                            if _match_idx is not None:
                                                break
                                        if _match_idx is not None:
                                            break
                                    # 2) by EAN
                                    if _match_idx is None:
                                        _bv = _norm(_bp.get("ean_code"))
                                        if _bv and _bv != "not found":
                                            for _ri, _r in enumerate(data_rows):
                                                if _ri in _taken: continue
                                                for _c in ("EAN", "EAN Code", "Barcode", "UPC"):
                                                    if _norm(_r.get(_c)) == _bv:
                                                        _match_idx = _ri
                                                        break
                                                if _match_idx is not None:
                                                    break
                                    # 3) position
                                    if _match_idx is None and _bi < len(data_rows) and _bi not in _taken:
                                        _match_idx = _bi
                                    if _match_idx is not None:
                                        _taken.add(_match_idx)
                                        _bp["_raw_row_text"] = _row_text(data_rows[_match_idx])

                                # Phase 3 M2 — per-row recovery for rows GPT-4o
                                # dropped during batch extraction (case-school B17,
                                # B28, B29 all missed the batch). Use the pairing
                                # above to find which rows GPT-4o did NOT return a
                                # product for, then re-ask one at a time with a
                                # focused prompt. We send one row, explicitly tell
                                # the model to never drop it, and merge the result
                                # back into the batch.
                                _unmatched = [(_ri, _r) for _ri, _r in enumerate(data_rows) if _ri not in _taken]
                                if _unmatched:
                                    logger.warning(
                                        f"[extract_from_file] Batch {batch_num}: recovering {len(_unmatched)} "
                                        f"unmatched row(s) via solo GPT-4o calls"
                                    )
                                    for _mi, _row in _unmatched:
                                        try:
                                            _solo_prompt = (
                                                "Extract ONE commercial product offer from this single Excel row. "
                                                f"{_cat_directive} "
                                                "Return JSON {\"product\": {...}} with every field you can see on the row. "
                                                "Do NOT drop this row. If a field is absent, use \"Not Found\" (not null, not \"\"). "
                                                "Apply Rule 13 brand correction: e.g. Ballantine → Ballantine's, Jack Daniel → Jack Daniel's, Hennesy → Hennessy, Bacardí → Bacardi.\n\n"
                                                f"ROW:\n{json.dumps(_row, indent=2)}\n\n"
                                                f"{_EXTRACTION_RULES}"
                                            )
                                            _solo_resp = await client.chat.completions.create(
                                                model="gpt-4o",
                                                messages=[
                                                    {"role": "system",
                                                     "content": "You are a careful extractor. Never drop the row; always return one product."},
                                                    {"role": "user", "content": _solo_prompt}
                                                ],
                                                response_format={"type": "json_object"},
                                                temperature=0.0,
                                                max_tokens=4000,
                                            )
                                            _solo_c = _solo_resp.choices[0].message.content
                                            _solo_j = json.loads(_solo_c)
                                            _solo_prod = (
                                                _solo_j.get("product")
                                                if isinstance(_solo_j, dict) and isinstance(_solo_j.get("product"), dict)
                                                else (_solo_j if isinstance(_solo_j, dict) else None)
                                            )
                                            if not _solo_prod:
                                                logger.warning(
                                                    f"[extract_from_file] Batch {batch_num}: solo recovery "
                                                    f"row +{_mi} returned no product; dropped"
                                                )
                                                continue
                                            _solo_cleaned = clean_product_data(_solo_prod)
                                            _solo_cleaned["_raw_row_text"] = " | ".join(
                                                f"{k}={v}" for k, v in _row.items() if v
                                            )
                                            cleaned_batch_products.append(_solo_cleaned)
                                            logger.info(
                                                f"[extract_from_file] Batch {batch_num}: solo recovery row +{_mi} "
                                                f"recovered name={_solo_cleaned.get('product_name')!r}"
                                            )
                                        except Exception as _solo_err:
                                            logger.error(
                                                f"[extract_from_file] Batch {batch_num}: solo recovery row +{_mi} "
                                                f"FAILED: {_solo_err}"
                                            )

                                all_extracted_products.extend(cleaned_batch_products)
                                processed_row_count += len(batch_df)
                                logger.info(f"[extract_from_file] Batch {batch_num}: complete — added {len(cleaned_batch_products)} product(s). Running total: {len(all_extracted_products)}")

                                if cleaned_batch_products:
                                    logger.debug(f"[extract_from_file] Batch {batch_num}: first product sample: {json.dumps(cleaned_batch_products[0], indent=2)[:300]}...")

                            elif isinstance(result, list):
                                logger.info(f"[extract_from_file] Batch {batch_num}: AI returned a direct LIST with {len(result)} item(s) (expected {len(batch_df)})")
                                if len(result) != len(batch_df):
                                    logger.warning(
                                        f"[extract_from_file] Batch {batch_num}: List count mismatch — expected {len(batch_df)}, "
                                        f"got {len(result)} (accepting only real products, no synthetic padding)"
                                    )

                                cleaned_batch_products = []
                                for p_idx, product in enumerate(result):
                                    logger.info(f"[extract_from_file] Batch {batch_num} (list), Product {p_idx + 1}: product_name={product.get('product_name')!r}, packaging={product.get('packaging')!r}, units_per_case={product.get('units_per_case')!r}, price_per_case={product.get('price_per_case')!r}")
                                    cleaned_product = clean_product_data(product)
                                    logger.info(f"[extract_from_file] Batch {batch_num} (list), Product {p_idx + 1} CLEANED: units_per_case={cleaned_product.get('units_per_case')}, price_per_case={cleaned_product.get('price_per_case')}")
                                    cleaned_batch_products.append(cleaned_product)
                                all_extracted_products.extend(cleaned_batch_products)
                                processed_row_count += len(batch_df)
                                logger.info(f"[extract_from_file] Batch {batch_num} (list): complete — running total: {len(all_extracted_products)}")
                            else:
                                logger.warning(
                                    f"[extract_from_file] Batch {batch_num}: Unexpected JSON format "
                                    f"(type={type(result)}) — dropping this batch ({len(batch_df)} rows lost)"
                                )
                                processed_row_count += len(batch_df)

                        except json.JSONDecodeError as e:
                            logger.error(f"[extract_from_file] Batch {batch_num}: JSON parse error: {e}")
                            logger.error(f"[extract_from_file] Batch {batch_num}: raw response first 500 chars: {content[:500]!r}")
                            logger.error(f"[extract_from_file] Batch {batch_num}: raw response last 500 chars: {content[-500:]!r}")

                            try:
                                import re
                                json_pattern = r'\{.*\}'
                                matches = re.findall(json_pattern, content, re.DOTALL)
                                logger.info(f"[extract_from_file] Batch {batch_num}: regex salvage found {len(matches)} match(es)")
                                if matches:
                                    for match in matches:
                                        try:
                                            result = json.loads(match)
                                            if isinstance(result, dict) and 'products' in result:
                                                batch_products = result['products']
                                                if isinstance(batch_products, list):
                                                    if len(batch_products) < len(batch_df):
                                                        logger.warning(
                                                            f"[extract_from_file] Batch {batch_num}: salvage returned "
                                                            f"{len(batch_products)}/{len(batch_df)} products — no synthetic padding"
                                                        )

                                                    cleaned_batch_products = []
                                                    for product in batch_products:
                                                        cleaned_product = clean_product_data(product)
                                                        cleaned_batch_products.append(cleaned_product)
                                                    all_extracted_products.extend(cleaned_batch_products)
                                                    processed_row_count += len(batch_df)
                                                    logger.warning(f"[extract_from_file] Batch {batch_num}: Salvaged {len(cleaned_batch_products)} product(s) via regex")
                                                    break
                                        except:
                                            continue
                            except Exception as salvage_error:
                                logger.error(
                                    f"[extract_from_file] Batch {batch_num}: Salvage FAILED: {salvage_error} — "
                                    f"dropping this batch ({len(batch_df)} rows lost, no synthetic padding)"
                                )
                                processed_row_count += len(batch_df)

                    except OpenAICreditsExhausted:
                        raise
                    except Exception as e:
                        logger.error(f"[extract_from_file] Batch {batch_num}: OpenAI call FAILED: {e}")
                        logger.error(f"[extract_from_file] Batch {batch_num}: {traceback.format_exc()}")
                        logger.error(
                            f"[extract_from_file] Batch {batch_num}: dropping this batch "
                            f"({len(batch_df)} rows lost, no synthetic padding)"
                        )
                        processed_row_count += len(batch_df)

                logger.info(f"[extract_from_file] All batches complete — total products: {len(all_extracted_products)}, rows processed: {processed_row_count}/{total_rows}")

                if len(all_extracted_products) != total_rows:
                    logger.warning(
                        f"[extract_from_file] PRODUCT/ROW MISMATCH — Excel rows: {total_rows}, "
                        f"products extracted: {len(all_extracted_products)} (no synthetic padding)"
                    )

                if all_extracted_products:
                    logger.debug(f"[extract_from_file] Sample extracted products (first 2): {json.dumps(all_extracted_products[:2], indent=2)}")
                    logger.info(f"[extract_from_file] Total extracted products after all fixes: {len(all_extracted_products)}")
                else:
                    logger.warning(f"[extract_from_file] No products extracted from any batch — trying fallback text extraction")
                    simplified_rows = []
                    for i in range(min(10, len(df))):
                        row = df.iloc[i]
                        row_dict = {}
                        for col in df.columns:
                            value = row[col]
                            row_dict[col] = str(value) if not pd.isna(value) else ""
                        simplified_rows.append(row_dict)

                    text_content = f"Excel with {total_rows} rows. Sample data:\n{json.dumps(simplified_rows, indent=2)}"
                    logger.info(f"[extract_from_file] Fallback text length: {len(text_content)} chars — calling extract_offer()")
                    fallback_result = await extract_offer(text_content)
                    logger.info(f"[extract_from_file] Fallback extraction result type: {type(fallback_result)}")
                    return fallback_result

                # Phase 3 M2 — post-extraction category correction.
                # If the file-level detector says cosmetics or perfumes,
                # any row the LLM mislabeled wines_spirits is reset to
                # the file-level default. Filename + first-page signal
                # is a source signal, not inference — a cosmetics file
                # genuinely contains no W&S products.
                if _doc_category in ('cosmetics', 'perfumes') and all_extracted_products:
                    _overrides = 0
                    for _p in all_extracted_products:
                        _cs = (_p.get('category_slug') or '').strip().lower()
                        if _cs == 'wines_spirits':
                            _p['category_slug'] = _doc_category
                            _overrides += 1
                    if _overrides:
                        logger.info(
                            f"[extract_from_file] Category override: reset "
                            f"{_overrides} wines_spirits row(s) → {_doc_category!r} "
                            f"(file-level detection)"
                        )

                # Phase 3 M2 — silence LLM-side informational flags that
                # the pipeline treats as auto-corrections, not REVIEW cases.
                # Matches strip-info-flags backfill patterns so flags
                # stripped there never land in the first place.
                _INFO_PREFIXES = (
                    "brand name corrected",
                    "ean_code repaired",
                    "price_per_case calculated from",
                    "price_per_unit calculated from",
                    "MOQ converted from bottles to cases",
                    "Quantity converted from",
                    "sub_category inferred from brand name",
                    "Quantity in bottles",
                    "quantity_case not explicitly stated",
                )
                for _p in all_extracted_products:
                    _flags = _p.get('error_flags') or []
                    if not isinstance(_flags, list):
                        continue
                    _kept = [f for f in _flags
                             if not any(str(f).startswith(p) or p in str(f)
                                        for p in _INFO_PREFIXES)]
                    if len(_kept) != len(_flags):
                        _p['error_flags'] = _kept

                if all_extracted_products:
                    # Same reason as PDF path: pass back the raw document
                    # text so apply_deterministic_defaults can parse the
                    # XLSX header for currency/incoterm/location signals
                    # (e.g. the "EXW NL" / currency column) instead of
                    # relying on the email body alone.
                    _xlsx_text = (" ".join(str(c) for c in df.columns) + "\n" +
                                  "\n".join(" ".join(str(v) for v in row) for _, row in df.iterrows()))
                    # Deterministic structured-sheet row count: this is
                    # the AUTHORITATIVE source_row_estimate for XLSX per
                    # the M2 completeness rule. The LLM is never the
                    # authority on how many rows the sheet contains.
                    try:
                        from core.completeness import estimate_xlsx_source_rows
                        _xlsx_estimate = estimate_xlsx_source_rows(df)
                        _xlsx_source_row_estimate = _xlsx_estimate.get("count") or 0
                        logger.info(
                            f"[extract_from_file] XLSX deterministic row count: "
                            f"{_xlsx_source_row_estimate} "
                            f"(method={_xlsx_estimate.get('method')}, "
                            f"confidence={_xlsx_estimate.get('confidence')}, "
                            f"signals={_xlsx_estimate.get('signals')})"
                        )
                    except Exception as _ce:
                        logger.warning(f"[extract_from_file] XLSX row-count estimator failed: {_ce}")
                        _xlsx_source_row_estimate = len(all_extracted_products)

                    # Phase 3 M2 — XLSX integrity recovery pass. Mirrors
                    # the PDF path: if extracted < expected, find source
                    # rows whose BarCode did not land in the extracted
                    # set, and ask the LLM for ONLY those rows in one
                    # recovery call. Caps at 50 missing to keep cost
                    # bounded.
                    try:
                        _extracted_eans = {
                            str(_p.get('ean_code') or '').lstrip('0')
                            for _p in all_extracted_products
                            if _p.get('ean_code')
                        }
                        # Build a map of {source_barcode: source_row_dict}
                        # by scanning df. Only rows whose BarCode cell
                        # looks like a GS1-length digit string count.
                        import re as _re_rec
                        _ean_col = None
                        _ean_header_row = 0  # row where the EAN column header was found
                        for _ci, _cv in enumerate(df.columns):
                            if 'bar' in str(_cv).lower() or 'ean' in str(_cv).lower() or 'gtin' in str(_cv).lower():
                                _ean_col = _ci
                                break
                        if _ean_col is None:
                            # Fall back: scan the first 15 rows for a header cell
                            # containing "ean"/"bar"/"gtin"/"upc". Files with metadata
                            # blocks before the column-header row (like File B's 7
                            # preamble rows) push the real header past row 5.
                            for _ri in range(min(15, len(df))):
                                for _ci in range(len(df.columns)):
                                    _cv = str(df.iloc[_ri, _ci]) if df.iloc[_ri, _ci] is not None else ''
                                    if 'bar' in _cv.lower() or 'ean' in _cv.lower() or 'gtin' in _cv.lower() or 'upc' in _cv.lower():
                                        _ean_col = _ci
                                        _ean_header_row = _ri
                                        break
                                if _ean_col is not None:
                                    break
                        # Start scan AFTER the header row so metadata rows with
                        # numeric-looking values (e.g. Offer Date "2026-10-09" →
                        # "20261009") don't pollute _missing_rows.
                        _product_scan_start = max(_first_product_row, _ean_header_row + 1)
                        _missing_rows = []
                        if _ean_col is not None:
                            for _ri in range(_product_scan_start, len(df)):
                                _bc = str(df.iloc[_ri, _ean_col]) if df.iloc[_ri, _ean_col] is not None else ''
                                _bc_digits = _re_rec.sub(r'\D+', '', _bc).lstrip('0')
                                if 7 <= len(_bc_digits) <= 14 and _bc_digits not in _extracted_eans:
                                    # Build a row dict for recovery prompt — use
                                    # real header names as keys (same as batch rows).
                                    _row_dict = {}
                                    import pandas as _pd_rec
                                    for _ci, _cv in enumerate(df.columns):
                                        _rkey = (_data_col_names[_ci]
                                                 if _ci < len(_data_col_names)
                                                 else str(_cv))
                                        _val = df.iloc[_ri, _ci]
                                        try:
                                            _row_dict[_rkey] = '' if _pd_rec.isna(_val) else str(_val)
                                        except Exception:
                                            _row_dict[_rkey] = str(_val)
                                    _missing_rows.append(_row_dict)
                                    if len(_missing_rows) >= 50:
                                        break
                        # Fire recovery whenever _missing_rows is non-empty.
                        # The _gap > 0 gate was dropped because estimate_xlsx_source_rows
                        # can return 0 for files with non-standard column layouts (e.g.
                        # name_col mis-assigned to "Line Ref" instead of "Description"),
                        # which silently disabled the recovery pass even when rows were
                        # genuinely missing. _missing_rows is already safely filtered to
                        # rows with valid 7-14 digit EAN values not yet in _extracted_eans.
                        if _missing_rows:
                            logger.warning(
                                f"[extract_from_file] XLSX integrity gap: extracted "
                                f"{len(all_extracted_products)} but expected "
                                f"{_xlsx_source_row_estimate} — attempting recovery "
                                f"of {len(_missing_rows)} row(s) with missing EAN(s)"
                            )
                            _rec_prompt = (
                                f"The following {len(_missing_rows)} Excel rows were "
                                f"NOT extracted on the first pass. Each row is a "
                                f"legitimate product. Emit EXACTLY one product per "
                                f"row below (so return {len(_missing_rows)} products "
                                f"total). Apply the same category rules as before: "
                                f"category_slug={_doc_category!r} on every row; for "
                                f"a cosmetics file a row with EDT/EDP/Parfum in the "
                                f"name is category_slug='perfumes', otherwise "
                                f"category_slug='cosmetics'. NEVER wines_spirits.\n\n"
                                f"ROWS:\n{json.dumps(_missing_rows, indent=2)}\n\n"
                                f"Return JSON: {{\"products\":[{{...}}, ...]}}"
                            )
                            try:
                                _rec_resp = await client.chat.completions.create(
                                    model="gpt-4o",
                                    messages=[
                                        {"role": "system",
                                         "content": (
                                             f"You extract {_doc_category.replace('_',' & ')} products from Excel rows. "
                                             f"Emit EXACTLY one product per row supplied."
                                         )},
                                        {"role": "user", "content": _rec_prompt},
                                    ],
                                    response_format={"type": "json_object"},
                                    temperature=0.0, max_tokens=16000,
                                )
                                _rec_content = _rec_resp.choices[0].message.content
                                _rec_result = json.loads(_rec_content)
                                _rec_products = _rec_result.get('products', []) if isinstance(_rec_result, dict) else []
                                logger.info(f"[extract_from_file] XLSX integrity recovery returned {len(_rec_products)} product(s)")
                                for _p in _rec_products:
                                    for _k in list(_p.keys()):
                                        if _p[_k] is None:
                                            _p[_k] = "Not Found"
                                    _cleaned = clean_product_data(_p)
                                    # Apply the category override + flag silencer to recovered rows too
                                    if _doc_category in ('cosmetics', 'perfumes'):
                                        _cs = (_cleaned.get('category_slug') or '').strip().lower()
                                        if _cs == 'wines_spirits':
                                            _cleaned['category_slug'] = _doc_category
                                    _rf = _cleaned.get('error_flags') or []
                                    if isinstance(_rf, list):
                                        _cleaned['error_flags'] = [
                                            f for f in _rf
                                            if not any(str(f).startswith(p) or p in str(f) for p in _INFO_PREFIXES)
                                        ]
                                    all_extracted_products.append(_cleaned)
                                logger.info(f"[extract_from_file] After XLSX integrity recovery: {len(all_extracted_products)} total products")
                            except Exception as _rec_err:
                                logger.error(f"[extract_from_file] XLSX integrity recovery failed: {_rec_err}")
                    except Exception as _ri_err:
                        logger.warning(f"[extract_from_file] XLSX integrity recovery scan failed: {_ri_err}")
                    result = {
                        'products': all_extracted_products,
                        'total_products': len(all_extracted_products),
                        'file_type': 'excel',
                        'processed_in_batches': True,
                        'batches_processed': (total_rows + batch_size - 1) // batch_size,
                        'original_rows': total_rows,
                        'source_text': _xlsx_text,
                        'source_row_estimate': _xlsx_source_row_estimate,
                        # Document-level metadata extracted from header rows
                        # (offer_date, incoterm, location, currency, supplier_name).
                        # processor.py copies these into extracted_data as fallbacks.
                        **_doc_metadata,
                    }
                    logger.info(f"[extract_from_file] ===== END EXCEL — returning {len(all_extracted_products)} products (expected {_xlsx_source_row_estimate}) =====")
                    return result
                else:
                    logger.error(f"[extract_from_file] No products could be extracted from the Excel file")
                    return {"error": "No products could be extracted from the Excel file"}

            except OpenAICreditsExhausted:
                raise
            except Exception as e:
                logger.error(f"[extract_from_file] Excel processing FAILED: {e}")
                logger.error(f"[extract_from_file] Traceback: {traceback.format_exc()}")
                text_content = f"Excel file - error reading: {str(e)}"
                return {"error": f"Excel read error: {str(e)}"}

        elif kind == 'pdf':
            # ── PDF: process in page batches for accuracy ──────────────────
            logger.info(f"[extract_from_file] Detected file type: PDF — will process in page batches")
            PAGES_PER_BATCH = 1  # one page per AI call — dense supplier
            # lists (perfumes, cosmetics) can pack 30-40 SKUs per page and
            # the LLM was dropping rows at 5 pages/batch. Small batches
            # keep every row in the model's active attention window.
            try:
                # Use modern pypdf (not PyPDF2 3.x) — PyPDF2 3.0.1
                # concatenates all tokens on a line (e.g. "60ML62911001317
                # 1627" with no space between size, barcode and price),
                # which breaks the barcode-regex ground-truth counter
                # downstream. pypdf 4+ preserves whitespace so the regex
                # cleanly separates "60ML 6291100131716 27".
                import pypdf
                with open(file_path, 'rb') as file:
                    pdf_reader = pypdf.PdfReader(file)
                    num_pages = len(pdf_reader.pages)
                    logger.info(f"[extract_from_file] PDF has {num_pages} page(s)")

                    # Collect (page_num, text) pairs
                    pages_text = []
                    for page_num, page in enumerate(pdf_reader.pages):
                        page_text = page.extract_text() or ""
                        logger.info(f"[extract_from_file] PDF page {page_num + 1}/{num_pages}: extracted {len(page_text)} chars")
                        pages_text.append((page_num + 1, page_text))

                    # Deterministic embedded-image count (no decode, no OpenAI):
                    # distinguishes a truly empty PDF from one whose offers are an
                    # embedded image/table the text layer can't read (Samuel §3).
                    _embedded_image_count = _pdf_embedded_image_count(pdf_reader)
                    logger.info(f"[extract_from_file] PDF embedded image XObjects: {_embedded_image_count}")

                total_pages = len(pages_text)
                total_pdf_batches = (total_pages + PAGES_PER_BATCH - 1) // PAGES_PER_BATCH
                logger.info(f"[extract_from_file] PDF: {total_pages} page(s) → {total_pdf_batches} batch(es) of up to {PAGES_PER_BATCH} pages")

                # Category detection: pick slim/omnibus rule block once per doc.
                _first_page_text = pages_text[0][1] if pages_text else ""
                _doc_category = detect_document_category(file_path, _first_page_text)
                _EXTRACTION_RULES = rules_for_category(_doc_category, SHARED_EXTRACTION_RULES)
                logger.info(f"[extract_from_file] PDF category detected: {_doc_category!r}; using {'slim' if _doc_category in ('perfumes','cosmetics') else 'omnibus'} rules ({len(_EXTRACTION_RULES)} chars)")

                all_pdf_products = []

                # ── Local OCR FIRST for an image-table PDF (Samuel round-10 §2:
                # "local OCR first, AI vision only as fallback"). When the text
                # layer carries NO priced/barcoded offer lines yet a table-sized
                # image is present, the offers live inside the image — read them
                # locally ($0) and SKIP the LLM entirely. This also fixes what the
                # live test exposed: with the OpenAI account out of credits the LLM
                # batch raised and parked the job as 'no_credits' BEFORE the old
                # post-LLM OCR fallback could run. Falls through to the LLM only
                # when local OCR yields nothing.
                import re as _re_ocr
                _pre_text = "\n".join(pt for _, pt in pages_text)
                _text_offer_lines = len(_re_ocr.findall(r"\d{8,14}\s+[\d.]+", _pre_text))

                # ── Deterministic PDF-text offers FIRST, on GOOD text (Samuel
                # review-3 §1). The corrected readers must be the PRIMARY path, not
                # a fallback reached only for image tables. Read the text with
                # PyMuPDF (pypdf's layer mangles these email/offer layouts — WHISKY
                # became 'Leadtime: On Stock' rows with quantities as prices) and
                # run the deterministic reader; when it returns real offers, use
                # them and skip BOTH local OCR and the LLM entirely ($0, no AI).
                # Left to the paths below: a true image table (no text offers) and
                # a barcoded list that also carries an image table.
                try:
                    from core.local_ocr import (pdf_text_layer as _pdf_text_layer,
                                                extract_priced_text_offers as _epto,
                                                is_real_text_offer as _is_real_offer)
                    _good_text = _pdf_text_layer(file_path) or _pre_text
                    _det_offers = [o for o in (_epto(_good_text) or []) if _is_real_offer(o)]
                except Exception as _det_e:
                    logger.warning(f"[extract_from_file] deterministic PDF-text reader failed: {_det_e}")
                    _det_offers, _good_text = [], _pre_text
                # Use the deterministic text offers as the AUTHORITATIVE result for
                # an offer-style PDF (no EAN barcodes — those keep the routing
                # below). The text names stay clean (not run through the
                # brand-splitting clean step). When a table-sized image ALSO exists,
                # OCR it and APPEND only genuinely-new, real offers (a 3+ letter
                # word in the name, no token shared with a text offer) so a mixed
                # image/text PDF keeps its image-only offers without OCR fragments
                # overwriting the clean text rows; if nothing new is found, flag the
                # image for review rather than dropping it silently.
                if _det_offers and _text_offer_lines == 0:
                    def _name_tokens(_o):
                        return {t for t in _re_ocr.findall(r"[A-Za-z]{3,}",
                                str(_o.get("product_name") or "").lower())}
                    for _o in _det_offers:
                        _o['needs_manual_review'] = True
                        _o['_structured_row'] = True
                        _o.setdefault('source_type', 'pdf_text')
                    _result = list(_det_offers)
                    _method = 'deterministic_pdf_text'
                    _completeness_note = None
                    if _embedded_image_count > 0:
                        try:
                            from core.local_ocr import extract_offers_from_pdf_images as _eofi
                            _ocr_img = _eofi(file_path) or []
                        except Exception:
                            _ocr_img = []
                        _have = set()
                        for _o in _result:
                            _have |= _name_tokens(_o)
                        _added = 0
                        for _p in _ocr_img:
                            try:
                                _pc = clean_product_data(_p)
                            except Exception:
                                _pc = _p
                            _pc['needs_manual_review'] = True
                            _pc['_structured_row'] = True
                            if not _is_real_offer(_pc):
                                continue
                            if not _re_ocr.search(r"[A-Za-z]{3,}", str(_pc.get("product_name") or "")):
                                continue                      # drop OCR fragments like "12yo"
                            if _name_tokens(_pc) & _have:
                                continue                      # already covered by a text offer
                            _have |= _name_tokens(_pc)
                            _result.append(_pc)
                            _added += 1
                        if _added:
                            _method = 'local_ocr_image_table'
                        else:
                            _completeness_note = (
                                f"{_embedded_image_count} embedded image(s) present; "
                                f"{len(_result)} offer(s) read from the text layer — "
                                f"verify no additional offers live only in the image")
                            _result.append({
                                'product_name': '⚠ Completeness check — image present alongside text offers',
                                'needs_manual_review': True,
                                'error_flags': [_completeness_note],
                                '_structured_row': True,
                                'source_type': 'completeness_warning',
                            })
                    logger.info(f"[extract_from_file] DETERMINISTIC PDF-text reader → "
                                f"{len(_det_offers)} text offer(s); method={_method} — LLM skipped ($0)")
                    return {
                        'products': _result,
                        'total_products': len(_result),
                        'file_type': 'pdf',
                        'source_text': _good_text,
                        'source_row_estimate': len(_result),
                        'extraction_method': _method,
                    }
                if _embedded_image_count > 0 and _text_offer_lines == 0:
                    try:
                        from core.local_ocr import (extract_offers_from_pdf_images,
                                                    reconcile_mixed_pdf)
                        _ocr_first = extract_offers_from_pdf_images(file_path)
                    except Exception as _oe:
                        logger.warning(f"[extract_from_file] OCR-first attempt failed: {_oe}")
                        _ocr_first = []
                    _cleaned = []
                    for _p in (_ocr_first or []):
                        try:
                            _c = clean_product_data(_p)
                        except Exception:
                            _c = _p
                        _c['_structured_row'] = True
                        _c['needs_manual_review'] = True   # OCR-derived → always review
                        _cleaned.append(_c)
                    # Reconcile with readable priced offer lines in the TEXT layer
                    # (a MIXED image/text PDF) — dedup against the OCR rows and
                    # warn on any priced line we could not parse, so nothing priced
                    # is silently dropped (Samuel round-12 §1).
                    try:
                        # Feed the GOOD (PyMuPDF) text, not the pypdf layer, so a
                        # mixed image/text PDF's readable offers parse cleanly
                        # rather than as "Leadtime:" noise (Samuel review-3 §1).
                        _merged, _n_txt, _completeness = reconcile_mixed_pdf(_cleaned, _good_text)
                    except Exception as _re2:
                        logger.warning(f"[extract_from_file] mixed-PDF reconcile failed: {_re2}")
                        _merged, _n_txt, _completeness = _cleaned, 0, None
                    for _t in _merged[len(_cleaned):]:
                        try:
                            _ti = clean_product_data(_t)
                        except Exception:
                            _ti = _t
                        _ti['needs_manual_review'] = True
                        _merged[_merged.index(_t)] = _ti
                    if _n_txt:
                        logger.info(f"[extract_from_file] mixed-PDF: recovered {_n_txt} "
                                    f"readable priced text offer(s) alongside the OCR rows")
                    if _completeness:
                        logger.warning(f"[extract_from_file] mixed-PDF completeness: {_completeness}")
                        _merged.append({
                            'product_name': '⚠ Completeness check — unmatched priced line(s)',
                            'needs_manual_review': True,
                            'error_flags': [_completeness],
                            '_structured_row': True,
                            'source_type': 'completeness_warning',
                        })
                    if _merged:
                        logger.info(f"[extract_from_file] LOCAL OCR (first) + text reconcile → "
                                    f"{len(_merged)} offer(s) — LLM skipped")
                        return {
                            'products': _merged,
                            'total_products': len(_merged),
                            'file_type': 'pdf',
                            'source_text': _pre_text,
                            'source_row_estimate': len(_merged),
                            'extraction_method': 'local_ocr_image_table',
                        }

                # ── Safe-by-default AI gate on the PDF route (Samuel review-3 §4),
                # mirroring the spreadsheet gate: refuse the paid LLM fallback
                # unless authorised, and keep the per-document estimate within the
                # caps. Returns a review-gated placeholder with NO AI spend rather
                # than letting the choke-point block raise mid-batch. Reached only
                # when the deterministic reader above found nothing.
                from core import cost_guard as _cost_guard_pdf
                _cg_ok_pdf, _cg_est_pdf, _cg_why_pdf = _cost_guard_pdf.authorise_fallback(total_pdf_batches)
                logger.info(f"[extract_from_file] PDF AI cost gate: {total_pdf_batches} "
                            f"batch(es), estimate ${_cg_est_pdf:.2f} — {_cg_why_pdf}")
                if not _cg_ok_pdf:
                    logger.warning(f"[extract_from_file] PDF AI fallback SKIPPED — {_cg_why_pdf}")
                    return {
                        'products': [{
                            'product_name': '⚠ AI fallback not run — document not auto-processed',
                            'needs_manual_review': True,
                            'error_flags': [f"AI fallback skipped: {_cg_why_pdf}. Review the "
                                            f"document manually, or authorise AI "
                                            f"(AI_FALLBACK_AUTHORISED=1) and/or raise the cap; "
                                            f"no AI spend was incurred."],
                            '_structured_row': True,
                            'source_type': 'cost_cap',
                        }],
                        'total_products': 1,
                        'file_type': 'pdf',
                        'source_text': _pre_text,
                        '_ai_cost_estimate_usd': _cg_est_pdf,
                        '_ai_cost_cap_usd': _cost_guard_pdf.cap_usd(),
                    }

                # ── Parallelize the per-page OpenAI calls (bounded). Build every
                # page's prompt first, fire the main calls concurrently, then run
                # the EXISTING per-page processing below completely unchanged.
                # asyncio.gather preserves input order, so products aggregate
                # exactly as the old one-page-at-a-time loop did — only the dead
                # time waiting on each call is removed.
                _pdf_concurrency = max(1, int(os.getenv("EXTRACT_PDF_CONCURRENCY", "6")))
                _pdf_sem = asyncio.Semaphore(_pdf_concurrency)
                import re as _re_pdf

                _pdf_jobs = []
                for batch_idx in range(total_pdf_batches):
                    start_page = batch_idx * PAGES_PER_BATCH
                    end_page = min(start_page + PAGES_PER_BATCH, total_pages)
                    batch_pages = pages_text[start_page:end_page]
                    batch_num = batch_idx + 1

                    combined_text = "\n\n".join(
                        f"--- PAGE {pn} ---\n{pt}" for pn, pt in batch_pages
                    )
                    logger.info(f"[extract_from_file] PDF Batch {batch_num}/{total_pdf_batches}: pages {start_page + 1}–{end_page}, text length {len(combined_text)} chars")
                    logger.info(f"[extract_from_file] PDF Batch {batch_num} preview (first 300 chars): {combined_text[:300]!r}")

                    # Count barcode-like tokens in the page text as a
                    # heuristic target so the LLM has a concrete number to
                    # hit and doesn't silently drop half a dense page.
                    _bar_hits = _re_pdf.findall(r"\d{8,14}\s+[\d.]+", combined_text)
                    _expected_hint = len(_bar_hits)

                    prompt = f"""
Extract every product offer in the PDF text below (pages {start_page + 1}–{end_page} of {total_pages}).
This document has been classified as {_doc_category!r} — apply the {_doc_category!r} rules and set category_slug={_doc_category!r} on each product.

Return JSON only: {{"products":[{{...}}, ...]}}

For every line that contains a product name AND (a barcode OR a price), emit exactly one product entry. A page-preamble, email header, or footer sits alongside the products; it does not replace them. The text below appears to contain around {_expected_hint} product rows — return an entry for each one.

Skip only:
- The single column-header line (e.g. "Description Size Barcode Price")
- Standalone footer text without a product

If a product row lists multiple incoterms, emit one entry per incoterm.

Normalize brand names to their commercial spelling (e.g. Ballantine → Ballantine's, Jack Daniel → Jack Daniel's, Dolce Gabbana → Dolce & Gabbana, Viktor Rolf → Viktor & Rolf).

{_EXTRACTION_RULES}

PDF TEXT (pages {start_page + 1}–{end_page} of {total_pages}):
{combined_text}
"""
                    _pdf_jobs.append({
                        "batch_num": batch_num, "start_page": start_page,
                        "end_page": end_page, "combined_text": combined_text,
                        "_expected_hint": _expected_hint, "prompt": prompt,
                    })

                async def _fetch_pdf_main(job):
                    async with _pdf_sem:
                        logger.info(f"[extract_from_file] PDF Batch {job['batch_num']}: calling OpenAI — model=gpt-4o, max_tokens=16000")
                        try:
                            response = await client.chat.completions.create(
                                model="gpt-4o",
                                messages=[
                                    {
                                        "role": "system",
                                        "content": (
                                            f"You are a specialised {_doc_category.replace('_', ' & ')} data-extraction expert. "
                                            f"This PDF is already classified as {_doc_category!r}; every product you emit MUST carry category_slug={_doc_category!r} and use only the fields relevant to that category. "
                                            "Return ONLY valid JSON with a 'products' array. "
                                            "Skip standalone column-header lines and standalone footer text, but never drop a real product just because the page also contains headers or footers. "
                                            "ALWAYS correct brand names to their official commercial spelling."
                                        )
                                    },
                                    {"role": "user", "content": job["prompt"]}
                                ],
                                response_format={"type": "json_object"},
                                temperature=0.0,
                                max_tokens=16000,
                                top_p=1.0,
                                frequency_penalty=0.0,
                                presence_penalty=0.0
                            )
                            from core.openai_health import mark_openai_ok
                            mark_openai_ok()
                            return (response.choices[0].message.content, None)
                        except Exception as _pdf_call_exc:
                            from core.openai_health import (is_credit_error, mark_openai_exhausted,
                                                            OpenAICreditsExhausted)
                            if is_credit_error(_pdf_call_exc):
                                mark_openai_exhausted(_pdf_call_exc)
                                raise OpenAICreditsExhausted(str(_pdf_call_exc))
                            return (None, _pdf_call_exc)

                _pdf_main = await asyncio.gather(*[_fetch_pdf_main(j) for j in _pdf_jobs])

                for batch_idx, _job in enumerate(_pdf_jobs):
                    batch_num = _job["batch_num"]
                    start_page = _job["start_page"]
                    end_page = _job["end_page"]
                    combined_text = _job["combined_text"]
                    _expected_hint = _job["_expected_hint"]
                    content, _pdf_main_exc = _pdf_main[batch_idx]

                    try:
                        if _pdf_main_exc is not None:
                            raise _pdf_main_exc
                        logger.info(f"[extract_from_file] PDF Batch {batch_num}: response received — {len(content)} chars")
                        logger.info(f"[extract_from_file] PDF Batch {batch_num}: preview: {content[:400]!r}")

                        # JSON bracket repair — mirrors the XLSX batch path.
                        # When a page carries 35-50 dense product rows the
                        # response can be truncated at max_tokens with an
                        # unclosed object, and a bare json.loads() then
                        # throws and the batch produces 0 products silently.
                        # Trim to the last balanced close-brace, which
                        # recovers a complete-enough object with the
                        # products array intact in most truncation cases.
                        if not content.strip().endswith('}'):
                            logger.warning(f"[extract_from_file] PDF Batch {batch_num}: JSON looks incomplete — attempting bracket repair")
                            json_start = content.find('{')
                            if json_start != -1:
                                open_braces = 0
                                close_braces = 0
                                repaired_end = None
                                for i, char in enumerate(content[json_start:]):
                                    if char == '{':
                                        open_braces += 1
                                    elif char == '}':
                                        close_braces += 1
                                        if close_braces == open_braces:
                                            repaired_end = json_start + i + 1
                                            break
                                if repaired_end:
                                    content = content[json_start:repaired_end]
                                    logger.info(f"[extract_from_file] PDF Batch {batch_num}: JSON repaired at balanced close — new length: {len(content)} chars")
                                else:
                                    # Trailing "products" array wasn't closed
                                    # cleanly. Trim to the last complete
                                    # product object (last "},") and close
                                    # the array + outer object manually so
                                    # we salvage every fully-formed product
                                    # in the response.
                                    last_complete = content.rfind('},')
                                    if last_complete > json_start:
                                        content = content[json_start:last_complete + 1] + "]}"
                                        logger.info(f"[extract_from_file] PDF Batch {batch_num}: JSON salvaged to last complete product — new length: {len(content)} chars")

                        result = json.loads(content)
                        batch_products = result.get('products', []) if isinstance(result, dict) else (result if isinstance(result, list) else [])
                        logger.info(f"[extract_from_file] PDF Batch {batch_num}: AI returned {len(batch_products)} product(s)")

                        # ── Zero-product retry (Phase 3 M1 — 95/95 fix) ──
                        # Observed on the FBC PDF: the extractor on dense
                        # last-page batches would occasionally return a
                        # valid-JSON `{"products": []}` and silently drop
                        # 15+ real product rows. Measured against a cheap
                        # barcode-count on the page text we can detect this
                        # and give the LLM one more attempt with a tighter
                        # prompt that names the expected count — this costs
                        # one extra batch call ONLY when we got zero on a
                        # page that visibly carries products.
                        if len(batch_products) == 0 and _expected_hint >= 3:
                            logger.warning(
                                f"[extract_from_file] PDF Batch {batch_num}: 0 products but page has "
                                f"{_expected_hint} barcode-like lines — retrying once with explicit count"
                            )
                            retry_prompt = (
                                f"The PDF page below contains approximately {_expected_hint} product rows. "
                                f"Return exactly one JSON product entry for every row that has a barcode and a price. "
                                f"Document is classified as {_doc_category!r}; set category_slug={_doc_category!r} on each product. "
                                f"Return ONLY {{\"products\":[{{...}}, ...]}}.\n\n"
                                f"PDF TEXT:\n{combined_text}"
                            )
                            try:
                                retry_resp = await client.chat.completions.create(
                                    model="gpt-4o",
                                    messages=[
                                        {"role": "system", "content": f"You extract {_doc_category.replace('_',' & ')} products. Emit one entry per source row."},
                                        {"role": "user", "content": retry_prompt},
                                    ],
                                    response_format={"type": "json_object"},
                                    temperature=0.0, max_tokens=16000,
                                )
                                retry_content = retry_resp.choices[0].message.content
                                retry_result = json.loads(retry_content)
                                batch_products = retry_result.get('products', []) if isinstance(retry_result, dict) else []
                                logger.info(f"[extract_from_file] PDF Batch {batch_num} RETRY: AI returned {len(batch_products)} product(s)")
                            except Exception as retry_err:
                                logger.error(f"[extract_from_file] PDF Batch {batch_num} RETRY failed: {retry_err}")

                        cleaned_batch = []
                        for p_idx, product in enumerate(batch_products):
                            logger.info(f"[extract_from_file] PDF Batch {batch_num}, Product {p_idx + 1}: product_name={product.get('product_name')!r}, price_per_unit={product.get('price_per_unit')!r}, price_per_case={product.get('price_per_case')!r}, units_per_case={product.get('units_per_case')!r}, gift_box={product.get('gift_box')!r}")

                            # Null cleanup
                            for key in list(product.keys()):
                                if product[key] is None:
                                    product[key] = "Not Found"

                            cleaned_product = clean_product_data(product)
                            logger.info(f"[extract_from_file] PDF Batch {batch_num}, Product {p_idx + 1} CLEANED: price_per_unit={cleaned_product.get('price_per_unit')}, price_per_case={cleaned_product.get('price_per_case')}, gift_box={cleaned_product.get('gift_box')!r}")
                            cleaned_batch.append(cleaned_product)

                        all_pdf_products.extend(cleaned_batch)
                        logger.info(f"[extract_from_file] PDF Batch {batch_num}: done — added {len(cleaned_batch)}. Running total: {len(all_pdf_products)}")

                    except json.JSONDecodeError as e:
                        logger.error(f"[extract_from_file] PDF Batch {batch_num}: JSON decode error: {e}")
                        # Fallback: send the batch text through extract_offer
                        logger.info(f"[extract_from_file] PDF Batch {batch_num}: falling back to extract_offer()")
                        fallback = await extract_offer(combined_text)
                        all_pdf_products.extend(fallback.get('products', []))
                    except OpenAICreditsExhausted:
                        raise
                    except Exception as e:
                        logger.error(f"[extract_from_file] PDF Batch {batch_num}: error: {e}")
                        logger.error(f"[extract_from_file] Traceback: {traceback.format_exc()}")

                logger.info(f"[extract_from_file] PDF processing complete — total products: {len(all_pdf_products)}")

                _joined_pdf_text = "\n".join(pt for _, pt in pages_text)

                # ── Integrity recovery pass (Phase 3 M1) ─────────────────
                # Compute the ground-truth barcode count from the raw PDF
                # text — a standard EAN/GTIN is 8, 12, 13 or 14 digits
                # followed by a price. If the batches collectively produced
                # fewer products than there are source barcodes, run ONE
                # recovery call that re-asks the LLM for just the missed
                # EANs with the full document text. This is a generic
                # retry — same path for any file whose first pass under-
                # counts — not a per-row dataset repair.
                import re as _re_src
                _src_barcodes = set()
                # Accept 8-14 digit sequences; many sources ship truncated
                # UPC-A values (11 digits, leading zero dropped), which
                # are still legitimate product rows — the EAN repair step
                # pads them back on save.
                for _m in _re_src.finditer(r"(?<!\d)(\d{8,14})(?!\d)\s+[\d.]+", _joined_pdf_text):
                    _b = _m.group(1)
                    if 8 <= len(_b) <= 14:
                        _src_barcodes.add(_b.lstrip("0"))
                _extracted_eans = {str(p.get('ean_code', '')).lstrip('0')
                                   for p in all_pdf_products if p.get('ean_code')}
                _missing = _src_barcodes - _extracted_eans
                # Multi-signal source_row_estimate (M2 completeness rule):
                # the barcode count is one signal of several — product-
                # line count (name + price) is used in parallel. Picking
                # the stronger signal avoids under-counting PDFs that
                # mix barcode-carrying and barcode-less product rows.
                try:
                    from core.completeness import estimate_pdf_source_rows
                    _pdf_estimate = estimate_pdf_source_rows([t for _, t in pages_text])
                    _source_row_estimate = _pdf_estimate.get("count") or len(_src_barcodes)
                    logger.info(
                        f"[extract_from_file] PDF multi-signal row count: "
                        f"{_source_row_estimate} "
                        f"(method={_pdf_estimate.get('method')}, "
                        f"confidence={_pdf_estimate.get('confidence')}, "
                        f"signals={_pdf_estimate.get('signals')})"
                    )
                except Exception as _pe:
                    logger.warning(f"[extract_from_file] PDF row-count estimator failed, falling back to barcode set: {_pe}")
                    _source_row_estimate = len(_src_barcodes)
                if _missing and len(all_pdf_products) < _source_row_estimate:
                    logger.warning(
                        f"[extract_from_file] PDF integrity gap: extracted "
                        f"{len(all_pdf_products)} products but source carries "
                        f"{_source_row_estimate} barcodes — attempting recovery "
                        f"of {len(_missing)} missed EAN(s)"
                    )
                    _missing_list = sorted(_missing)[:50]
                    recovery_prompt = (
                        f"The following EAN / UPC / GTIN codes are present in the document text below but were not emitted on the first extraction pass. Each code corresponds to exactly one product line in the text.\n\n"
                        f"EANs TO RECOVER:\n"
                        + "\n".join(f"  - {e}" for e in _missing_list)
                        + f"\n\nTASK: For each EAN above, FIND the product row that contains it in the document text, then emit ONE product object with the usual fields (brand, product_name, perfume_format if applicable, unit_volume_ml, ean_code, price_per_unit, currency, incoterm, location). Set category_slug={_doc_category!r} on every product. Copy ean_code digit-for-digit from the source text.\n\n"
                        f"IMPORTANT: You MUST return exactly {len(_missing_list)} products. Do not merge, skip, or de-duplicate — every listed EAN is a distinct product.\n\n"
                        f"Return JSON: {{\"products\":[{{...}}, ...]}}.\n\n"
                        f"DOCUMENT TEXT:\n{_joined_pdf_text}"
                    )
                    try:
                        logger.info(f"[extract_from_file] PDF integrity recovery: asking LLM for {len(_missing_list)} missing EAN(s): {_missing_list}")
                        _rec_resp = await client.chat.completions.create(
                            model="gpt-4o",
                            messages=[
                                {"role": "system",
                                 "content": f"You extract {_doc_category.replace('_',' & ')} products from a supplier PDF. You emit EXACTLY one product per EAN the user requests, drawn from the document text they supply. Never return fewer products than EANs listed."},
                                {"role": "user", "content": recovery_prompt},
                            ],
                            response_format={"type": "json_object"},
                            temperature=0.0, max_tokens=16000,
                        )
                        _rec_content = _rec_resp.choices[0].message.content
                        logger.info(f"[extract_from_file] PDF integrity recovery raw response ({len(_rec_content)} chars): {_rec_content[:600]!r}")
                        _rec_result = json.loads(_rec_content)
                        _rec_products = _rec_result.get('products', []) if isinstance(_rec_result, dict) else []
                        logger.info(f"[extract_from_file] PDF integrity recovery returned {len(_rec_products)} product(s)")
                        for _p in _rec_products:
                            for _k in list(_p.keys()):
                                if _p[_k] is None:
                                    _p[_k] = "Not Found"
                            all_pdf_products.append(clean_product_data(_p))
                        logger.info(f"[extract_from_file] After integrity recovery: {len(all_pdf_products)} total products")
                    except Exception as _rec_err:
                        logger.error(f"[extract_from_file] PDF integrity recovery failed: {_rec_err}")

                if all_pdf_products:
                    # Mixed document: text offers WERE extracted, but the PDF also
                    # carries embedded image(s). Those images may be additional
                    # image-based tables holding offers the text layer cannot see,
                    # so the extraction cannot be certified COMPLETE — surface it
                    # for a completeness check rather than treating the job as
                    # fully done (Samuel round-8 §2: "documents containing both
                    # readable text offers and additional embedded image tables").
                    _img_note = None
                    if _embedded_image_count > 0:
                        _img_note = (
                            f"{_embedded_image_count} embedded image(s) present alongside the "
                            f"{len(all_pdf_products)} text offer(s) — any image-based table is NOT "
                            f"read by text extraction; verify completeness (image/OCR extraction "
                            f"may be needed for the image content)")
                    return {
                        'products': all_pdf_products,
                        'total_products': len(all_pdf_products),
                        'file_type': 'pdf',
                        'processed_in_batches': True,
                        'batches_processed': total_pdf_batches,
                        'original_pages': total_pages,
                        'source_text': _joined_pdf_text,
                        # Ground-truth source row count from barcode regex,
                        # NOT the LLM's self-count. The caller writes this
                        # to source_files.expected_row_count so the
                        # incomplete flag reflects source vs imported.
                        'source_row_estimate': _source_row_estimate,
                        'embedded_image_count': _embedded_image_count,
                        'completeness_note': _img_note,
                    }
                else:
                    # A PDF that yields NO text offers but carries an embedded
                    # image table: read it with LOCAL OCR ($0, no AI) when
                    # Tesseract is installed (Samuel round-11 §1). Every OCR-derived
                    # row is flagged needs_manual_review, so it is visible for
                    # confirmation but never auto-trusted. If Tesseract is absent or
                    # nothing parses, fall through to the completeness-unverified
                    # flag below (unchanged).
                    if _embedded_image_count > 0:
                        try:
                            from core.local_ocr import extract_offers_from_pdf_images
                            _ocr_offers = extract_offers_from_pdf_images(file_path)
                        except Exception as _oe:
                            logger.warning(f"[extract_from_file] local OCR error: {_oe}")
                            _ocr_offers = []
                        if _ocr_offers:
                            _cleaned = []
                            for _p in _ocr_offers:
                                try:
                                    _c = clean_product_data(_p)
                                except Exception:
                                    _c = _p
                                _c['_structured_row'] = True
                                _c['needs_manual_review'] = True   # OCR-derived → always review
                                _cleaned.append(_c)
                            logger.info(f"[extract_from_file] LOCAL OCR recovered {len(_cleaned)} "
                                        f"offer(s) from image table(s) — flagged for review")
                            return {
                                'products': _cleaned,
                                'total_products': len(_cleaned),
                                'file_type': 'pdf',
                                'source_text': _joined_pdf_text,
                                'source_row_estimate': max(_source_row_estimate, len(_cleaned)),
                                'extraction_method': 'local_ocr_image_table',
                            }
                    # No text offers and no local OCR result: its offers are almost
                    # certainly an image table the text layer can't read. Signal
                    # 'completeness unverified' so the caller flags it for review
                    # instead of recording it as containing no offers (round-7 §3).
                    _unverified = _embedded_image_count > 0
                    _review_reason = (
                        f"contains {_embedded_image_count} embedded image(s) — likely an "
                        f"image-based table the text layer cannot read; completeness "
                        f"cannot be established, needs review / image extraction"
                        if _unverified else None)
                    logger.warning(
                        f"[extract_from_file] No text products from PDF — "
                        f"{'IMAGE-BASED TABLE, completeness unverified' if _unverified else 'genuinely empty'} "
                        f"({_embedded_image_count} embedded image(s))")
                    return {"products": [], "error": "No products extracted from PDF",
                            "source_text": _joined_pdf_text,
                            "source_row_estimate": _source_row_estimate,
                            "completeness_unverified": _unverified,
                            "embedded_image_count": _embedded_image_count,
                            "review_reason": _review_reason}

            except ImportError:
                logger.error(f"[extract_from_file] PyPDF2 is NOT installed — cannot process PDF")
                return {"error": "PyPDF2 not installed"}
            except OpenAICreditsExhausted:
                raise
            except Exception as e:
                logger.error(f"[extract_from_file] PDF read FAILED: {e}")
                logger.error(f"[extract_from_file] Traceback: {traceback.format_exc()}")
                return {"error": f"PDF read error: {str(e)}"}

        elif kind == 'image':
            logger.info(f"[extract_from_file] Detected file type: IMAGE (content_type={content_type!r})")
            try:
                with open(file_path, "rb") as image_file:
                    _img_bytes = image_file.read()
                    base64_image = base64.b64encode(_img_bytes).decode('utf-8')
                # Vision needs a real image mime; the declared content_type may be
                # application/octet-stream (WhatsApp) even for a real PNG/JPG.
                _img_mime = content_type if (content_type or '').startswith('image/') else None
                if not _img_mime:
                    if _img_bytes[:8] == b'\x89PNG\r\n\x1a\n':
                        _img_mime = 'image/png'
                    elif _img_bytes[:6] in (b'GIF87a', b'GIF89a'):
                        _img_mime = 'image/gif'
                    elif _img_bytes[:2] == b'BM':
                        _img_mime = 'image/bmp'
                    elif _img_bytes[:4] == b'RIFF' and _img_bytes[8:12] == b'WEBP':
                        _img_mime = 'image/webp'
                    else:
                        _img_mime = 'image/jpeg'
                content_type = _img_mime
                logger.info(f"[extract_from_file] Image base64 encoded — length: {len(base64_image)} chars, mime={_img_mime}")
                logger.info(f"[extract_from_file] Calling OpenAI vision API for image extraction...")

                # Universal structured image extraction (Samuel 2026-11-11): ONE
                # vision call returns explicit per-row fields (barcode, name in any
                # language, every price WITH its currency, quantity, tester), which
                # feed the normal product pipeline. Replaces the fragile
                # transcribe→extract_offer→reconcile chain — unambiguous AND cheaper.
                result = await extract_structured_image(base64_image, content_type)
                _prods = result.get('products') if isinstance(result, dict) else None

                # Retry ONCE on a READABLE image (not an explicit no-offer) that
                # returned 0 — a dense sheet occasionally comes back empty. Never
                # retries a genuine no-offer image, so no wasted credits.
                if (not _prods) and 'NO_OFFER_CONTENT' not in str(
                        result.get('source_text') or '').upper():
                    logger.warning("[extract_from_file] IMAGE: 0 products — "
                                   "retrying structured vision once")
                    try:
                        _retry = await extract_structured_image(base64_image, content_type)
                        if isinstance(_retry, dict) and _retry.get('products'):
                            logger.info(f"[extract_from_file] IMAGE RETRY recovered "
                                        f"{len(_retry['products'])} product(s)")
                            return _retry
                    except OpenAICreditsExhausted:
                        raise
                    except Exception as _re_err:
                        logger.error(f"[extract_from_file] IMAGE retry failed: {_re_err}")
                return result

            except Exception as e:
                logger.error(f"[extract_from_file] Image processing FAILED: {e}")
                logger.error(f"[extract_from_file] Traceback: {traceback.format_exc()}")
                return {"error": f"Image processing error: {str(e)}"}

        elif kind == 'word':
            logger.info(f"[extract_from_file] Detected file type: WORD/document")
            text_content = _extract_docx_text(file_path)
            if not text_content:
                return {"error": "Could not read text from this document — needs manual review",
                        "unsupported_filetype": True, "products": []}
            # sets text_content → falls through to the shared extract_offer call below

        elif kind == 'unknown':
            logger.warning(f"[extract_from_file] UNSUPPORTED file type "
                           f"(content_type={content_type!r}, name={os.path.basename(file_path)!r})")
            return {"error": "Unsupported file type — needs manual review",
                    "unsupported_filetype": True, "products": []}

        else:
            logger.info(f"[extract_from_file] Detected file type: TEXT (content_type={content_type!r})")
            try:
                with open(file_path, 'r', encoding='utf-8') as file:
                    text_content = file.read()
                logger.info(f"[extract_from_file] Text file read with utf-8 — length: {len(text_content)} chars")
            except:
                try:
                    with open(file_path, 'r', encoding='latin-1') as file:
                        text_content = file.read()
                    logger.info(f"[extract_from_file] Text file read with latin-1 fallback — length: {len(text_content)} chars")
                except Exception as e:
                    logger.error(f"[extract_from_file] Text file read FAILED: {e}")
                    logger.error(f"[extract_from_file] Traceback: {traceback.format_exc()}")
                    return {"error": f"Text file read error: {str(e)}"}

        if text_content:
            logger.info(f"[extract_from_file] Passing text to extract_offer() — length: {len(text_content)} chars")
            logger.info(f"[extract_from_file] Text preview (first 300 chars): {text_content[:300]!r}")
            result = await extract_offer(text_content)
            logger.info(f"[extract_from_file] extract_offer() returned — result type: {type(result)}")
            return result
        else:
            logger.warning(f"[extract_from_file] No text content was extracted from file — aborting")
            return {"error": "No content extracted from file"}

    except OpenAICreditsExhausted:
        # Must reach the worker so the job is parked for auto-resume, not
        # turned into a 0-product 'done'.
        raise
    except Exception as e:
        logger.error(f"[extract_from_file] CRITICAL error: {e}")
        logger.error(f"[extract_from_file] Traceback: {traceback.format_exc()}")
        return {"error": f"General extraction error: {str(e)}"}


_RTD_MARKERS = ("ready to drink", "ready-to-drink", "rtd", "premix", "pre-mix",
                "pre mix", "hard seltzer", "seltzer")
_RTD_MIXERS = ("coca-cola", "coca cola", "& cola", "and cola", " cola", "coke",
               "tonic", "soda", "lemonade", "ginger ale", "ginger beer",
               "spritz", "mojito", "margarita", "pina colada", "cuba libre")


def _is_rtd(product_name, alcohol_percent) -> bool:
    """A ready-to-drink premix: an explicit RTD marker in the name, or a mixer
    in the name together with a low ABV (≤15%). The ABV gate stops a
    full-strength spirit from being misread as an RTD."""
    name = (product_name or "").lower()
    if not name:
        return False
    if any(m in name for m in _RTD_MARKERS):
        return True
    try:
        abv = float(alcohol_percent) if alcohol_percent not in (None, "", "Not Found") else None
    except (TypeError, ValueError):
        abv = None
    if abv is not None and abv <= 15 and any(m in name for m in _RTD_MIXERS):
        return True
    return False


def clean_product_data(product: dict) -> dict:
    """Clean up product data to ensure it matches schema exactly"""
    # Zero-price retention tag (Samuel case-school B31). The schema-field loop
    # below coerces 0 → None, so a genuinely-stated €0.00 would be
    # indistinguishable from "price not stated". Detect it BEFORE the loop
    # and leave a marker on the input so the ingest keeps the row with
    # needs_manual_review = true (benchmarks and Best Prices already exclude
    # zero/null prices downstream).
    _raw_ppu = product.get('price_per_unit')
    _raw_ppc = product.get('price_per_case')
    _ZERO_SENTINELS = (0, 0.0, "0", "0.0", "0.00")
    _raw_zero_price = (
        _raw_ppu in _ZERO_SENTINELS or _raw_ppc in _ZERO_SENTINELS
    )
    # Samuel R-13 / B11: a supplier may quote "Price on request" / "POR" / "TBC"
    # with no numeric price. Current loop coerces that to None and the row
    # would be silently dropped by is_valid_offer. Detect the textual
    # placeholder BEFORE the loop and tag the row so the pipeline retains
    # it (needs_manual_review, excluded from benchmarks). Never fabricate
    # a price.
    def _looks_like_price_placeholder(v):
        if not isinstance(v, str):
            return False
        s = v.strip().lower()
        if not s or s in ("not found", "null", "none", "n/a", "na"):
            return False
        return any(tok in s for tok in (
            "price on request", "on request", "p.o.r", "por",
            "to be confirmed", "tbc", "price pending", "pending",
            "ask", "contact", "poa",
        ))
    _raw_price_on_request = (
        _looks_like_price_placeholder(_raw_ppu)
        or _looks_like_price_placeholder(_raw_ppc)
    )
    logger.info(f"[clean_product_data] ===== START =====")
    logger.info(f"[clean_product_data] Input product keys: {list(product.keys())}")
    logger.info(f"[clean_product_data] Input: product_name={product.get('product_name')!r}, packaging={product.get('packaging')!r}, units_per_case={product.get('units_per_case')!r}, price_per_case={product.get('price_per_case')!r}, price_per_unit={product.get('price_per_unit')!r}")

    schema_fields = {
        'uid': "Not Found",
        'product_key': "Not Found",
        'processing_version': "Not Found",
        'brand': "Not Found",
        'product_name': "Not Found",
        'product_reference': "Not Found",
        'category': "Not Found",
        'sub_category': "Not Found",
        'origin_country': "Not Found",
        'vintage': "Not Found",
        'alcohol_percent': None,
        'packaging': "Not Found",
        'packaging_raw': "bottle",
        'unit_volume_ml': None,
        'units_per_case': None,
        'cases_per_pallet': None,
        'quantity_case': None,
        'bottle_or_can_type': "Not Found",
        'price_per_unit': None,
        'price_per_case': None,
        'currency': "EUR",
        'price_per_unit_eur': None,
        'price_per_case_eur': None,
        'incoterm': "Not Found",
        'location': "Not Found",
        'min_order_quantity_case': None,
        'port': "Not Found",
        'lead_time': "Not Found",
        'supplier_name': "Not Found",
        'supplier_email': "Not Found",
        'supplier_reference': "Not Found",
        'supplier_country': "Not Found",
        'offer_date': "Not Found",
        'valid_until': "Not Found",
        'date_received': "Not Found",
        'source_channel': "Not Found",
        'source_filename': "Not Found",
        'source_message_id': "Not Found",
        'confidence_score': 0.0,
        'error_flags': [],
        'needs_manual_review': False,
        'best_before_date': "Not Found",
        'label_language': "Not Found",
        'ean_code': "Not Found",
        'gift_box': "Not Found",
        'refillable_status': "Not Found",
        'custom_status': "Not Found",
        'moq_cases': None,
        # Preserve the MOQ unit the source stated verbatim ("ftl",
        # "pallets", …) — Samuel acceptance R-14 wants "MOQ 1 FTL" to
        # show "FTL", not blank.
        'moq_unit': None,
        'moq_bottles': None,
        # Samuel 2026-11-10 (E07): MOQ stated in pallets / FTL kept in its
        # native unit so "MOQ 1 pallet" / "MOQ 1 FTL" survives to the drawer.
        'moq_pallets': None,
        'moq_ftl': None,
        # Verbatim MOQ wording ("6 cases", "2 inner boxes", "1 pallet"). Without
        # this key the field loop dropped a deterministically-parsed moq_text, so
        # every WhatsApp/pipe MOQ was lost on persistence (Samuel 2026-11-19).
        'moq_text': None,
        # Phase 3 M1 — Multi-category fields. The LLM emits these on
        # perfume / cosmetics rows (per Rule 0.23) and the DB / SKU key
        # both consume them, but they were absent from this whitelist so
        # clean_product_data was silently stripping them out.
        'quantity_unit': None,
        # Preserve the quantity in its ORIGINAL unit without conversion
        # (client §2 — "3 pallets", "9600 bottles", "24 pieces" must survive).
        # These were absent from the whitelist, so the loop below silently
        # stripped the value the structured extractor put here, leaving only
        # quantity_unit and a blank quantity in the table / offer details.
        'quantity_bottles': None,
        'quantity_pallets': None,
        'quantity_ftl': None,
        'range_name': "Not Found",
        'category_slug': None,   # normalised slug: wines_spirits|perfumes|cosmetics
        'perfume_format': None,  # EDT | EDP | Parfum | Cologne | EDC | EDF
        'retail_state': None,    # retail | tester | sample | miniature
        'gender': None,          # men | women | unisex
        'product_type': None,    # cosmetics: lipstick | foundation | …
        'shade': None,           # cosmetics: colour / variant string
        'size_weight_g': None,   # cosmetics (solids)
        # A quoted amount whose basis was withheld ("USD 75 — basis not
        # stated") is retained here by the extractor and must survive cleaning
        # (Samuel 2026-11-18, Beefeater) — it was being dropped because the
        # scaffold didn't carry it.
        'commercial_conditions': None,
        # Transient marker (not a DB column): the offer_date was read
        # deterministically from a labelled column or the circular's dated header
        # by the structured parser, so the worker trusts it instead of dropping it
        # as an uncorroborated per-row date (Samuel 2026-11-24, Grey Inlet header).
        '_offer_date_trusted': False,
    }

    cleaned_product = {}

    for field, default_value in schema_fields.items():
        if field in product:
            value = product[field]

            # Convert None, empty strings, null, and 0 to appropriate default
            if value in [None, "Not Found", "", "null", 0, "0"]:
                # An explicit 0 for alcohol_percent is a CONFIRMED value — an
                # alcohol-free line ("0.0%", Ashmere A04) — NOT a missing field. Every
                # other numeric 0 here (price, volume, qty) is meaningless and defaults,
                # but 0.0 == 0 in Python so a real 0% ABV was being swept into the
                # default (None) and dropped from the SKU/peer key, letting the 0.0%
                # line share identity with the 5% recipe (Samuel 2026-11-30: A04). Keep
                # the zero so the identity carries it and filtering/matching see it.
                if field == 'alcohol_percent' and str(value).strip() not in ('', 'None', 'Not Found', 'null'):
                    try:
                        if float(value) == 0.0:
                            cleaned_product[field] = 0.0
                            continue
                    except (TypeError, ValueError):
                        pass
                # A priced row the parser flagged "currency unconfirmed" (the file
                # names no currency anywhere) must NOT be defaulted to EUR here —
                # keep it None so the amount stays as quoted and out of comparison,
                # exactly as a currency-less $ list is (Samuel 2026-11-21 HAZ;
                # 2026-11-22 Spirits Online per-bottle list). This is the earliest
                # EUR injection; the process_offer gates are defence-in-depth.
                if field == 'currency':
                    _cc_u = str(product.get('commercial_conditions') or '').lower()
                    _ef_u = product.get('error_flags') or []
                    if ('currency unconfirmed' in _cc_u
                            or (isinstance(_ef_u, list)
                                and any('currency unconfirmed' in str(f).lower() for f in _ef_u))):
                        cleaned_product[field] = None
                        continue
                logger.info(f"[clean_product_data] Field '{field}': value={value!r} is empty/zero — using default: {default_value!r}")
                cleaned_product[field] = default_value
            else:
                numeric_keys = [
                    'unit_volume_ml', 'units_per_case', 'cases_per_pallet',
                    'quantity_case', 'price_per_unit', 'price_per_unit_eur',
                    'price_per_case', 'price_per_case_eur', 'alcohol_percent', 'moq_cases',
                    'moq_bottles', 'moq_pallets', 'moq_ftl',  # native-unit MOQ counts
                    'size_weight_g',  # Phase 3 M1 — cosmetics (solid weight in grams)
                    # client §2 — original-unit quantities (no conversion)
                    'quantity_bottles', 'quantity_pallets', 'quantity_ftl',
                ]

                if field in numeric_keys:
                    try:
                        # For alcohol_percent, preserve the exact value without any conversion
                        if field == 'alcohol_percent':
                            cleaned_product[field] = float(value)
                        else:
                            cleaned_product[field] = float(value)
                        logger.info(f"[clean_product_data] Field '{field}': {value!r} → {cleaned_product[field]} (converted to float)")
                    except (ValueError, TypeError) as conv_err:
                        logger.warning(f"[clean_product_data] Field '{field}': could NOT convert {value!r} to float ({conv_err}) — setting to None")
                        cleaned_product[field] = None  # Use None for failed conversions
                elif isinstance(default_value, list):
                    cleaned_product[field] = value if isinstance(value, list) else []
                elif isinstance(default_value, bool):
                    cleaned_product[field] = bool(value)
                else:
                    cleaned_product[field] = str(value) if value is not None else default_value
        else:
            # Same currency-unconfirmed guard as the in-product branch: when the
            # row carries no currency KEY at all but the parser flagged it
            # "currency unconfirmed" (file names no currency), keep it None rather
            # than filling the EUR default (Samuel HAZ rule; Spirits Online list).
            if field == 'currency':
                _cc_u = str(product.get('commercial_conditions') or '').lower()
                _ef_u = product.get('error_flags') or []
                if ('currency unconfirmed' in _cc_u
                        or (isinstance(_ef_u, list)
                            and any('currency unconfirmed' in str(f).lower() for f in _ef_u))):
                    cleaned_product[field] = None
                    continue
            logger.info(f"[clean_product_data] Field '{field}': NOT in product — using default: {default_value!r}")
            cleaned_product[field] = default_value

    # client §4 — build the product_key DETERMINISTICALLY from brand + name +
    # size + real pack (units_per_case), identically for every ingest path.
    # This replaces (a) the name-only auto-gen that produced a bare "VSOP"
    # (no brand → different brands' VSOP could collide) and (b) blindly
    # trusting the LLM's key, which embedded "112CS" (cases/pallet, a
    # logistics value) on the Edo Johnnie Walker row. clean_product_key
    # (inside build_product_key) strips any T1/T2 / RF/NRF tokens.
    # A PACKAGING-ONLY product name — a bare container word ("Cans") or a pure
    # pack format ("24 x 50cl cans") with no real product word — is a packaging
    # descriptor, not a product identity (Samuel 2026-11-23: the 24×50cl Carlsberg
    # keyed "carlsberg|cans" / "carlsberg|24 x 50cl cans" depending on the run, so
    # it never matched another supplier's "carlsberg|carlsberg" for the same can).
    # Strip volumes / counts / x / container words; if nothing alphabetic remains,
    # the name is pure packaging → move the container to bottle_or_can_type and
    # fall the product name back to the brand, keying the SKU to the SAME identity
    # as the same product from any supplier, regardless of how the row was worded.
    _pn = (cleaned_product.get('product_name') or '').strip()
    if _pn:
        _resid = _pn.lower()
        _resid = re.sub(r'\d+(?:[.,]\d+)?\s*(?:cl|ml|cc|lt|l|litres?|liters?)\b', ' ', _resid)
        _resid = re.sub(r'\b(?:cans?|bottles?|btls?|kegs?|casks?|drums?|tins?|pcs?|'
                        r'pieces?|units?|cases?|packs?|ctns?)\b', ' ', _resid)
        _resid = re.sub(r'[0-9x×*]+', ' ', _resid)
        _resid = re.sub(r'[^a-z]+', ' ', _resid).strip()
        if not _resid:
            _brand = (cleaned_product.get('brand') or '').strip()
            if _brand and _brand.lower() not in ("", "not found"):
                _cont = re.search(r'\b(can|bottle|keg|cask|drum|tin)s?\b', _pn, re.IGNORECASE)
                if _cont and not (cleaned_product.get('bottle_or_can_type') or '').strip():
                    cleaned_product['bottle_or_can_type'] = _cont.group(1).lower()
                logger.info(
                    f"[clean_product_data] packaging-only product_name {_pn!r} → "
                    f"brand {_brand!r} (container moved to bottle_or_can_type)")
                cleaned_product['product_name'] = _brand

    if cleaned_product['product_name'] not in [None, "", "Not Found"]:
        from core.normalization import build_product_key
        cleaned_product['product_key'] = build_product_key(
            cleaned_product.get('brand'),
            cleaned_product.get('product_name'),
            cleaned_product.get('unit_volume_ml'),
            cleaned_product.get('units_per_case'),
        )
    elif cleaned_product.get('product_key') not in (None, "", "Not Found"):
        from core.normalization import clean_product_key
        cleaned_product['product_key'] = clean_product_key(cleaned_product['product_key'])

    # client §4 — an RTD (ready-to-drink premix) must NOT be classified as a
    # spirit sub-type (e.g. "Jack Daniel's & Coca-Cola 330ml 5%" was filed as
    # Whisky and entered whisky comparisons). Detect a mixer in the name plus a
    # low ABV, or an explicit RTD marker, and set sub_category = "RTD". The low
    # ABV already keeps it out of the full-strength whisky peer group.
    if _is_rtd(cleaned_product.get('product_name'), cleaned_product.get('alcohol_percent')):
        cleaned_product['sub_category'] = "RTD"

    # Convert any 0 values to None for numeric fields that shouldn't have 0 as a valid value.
    # alcohol_percent is DELIBERATELY excluded: an explicit 0.0% (alcohol-free beer,
    # Ashmere A04 "0.0%") is a CONFIRMED value, not a missing field, and must survive
    # into the SKU/peer key so a 0% line never shares identity with the 5% recipe
    # (Samuel 2026-11-30). 0 remains invalid for a pallet/qty/MOQ/volume/pack count.
    numeric_fields_never_zero = [
        'cases_per_pallet', 'quantity_case', 'moq_cases',
        'unit_volume_ml', 'units_per_case'
    ]

    for field in numeric_fields_never_zero:
        if field in cleaned_product and cleaned_product[field] == 0:
            logger.warning(f"[clean_product_data] Field '{field}' is 0 — treating as Not Found (None)")
            cleaned_product[field] = None


    import re as _re
    packaging_str = cleaned_product.get('packaging') or ''
    logger.info(f"[clean_product_data] Packaging correction check: packaging='{packaging_str}', current units_per_case={cleaned_product.get('units_per_case')}")
    pkg_match = _re.search(r'(\d+)\s*[xX]\s*\d+', packaging_str)
    if pkg_match:
        correct_units = float(pkg_match.group(1))
        current_units = cleaned_product.get('units_per_case')
        if current_units != correct_units:
            logger.warning(f"[clean_product_data] PACKAGING CORRECTION TRIGGERED!")
            logger.warning(f"[clean_product_data]   packaging='{packaging_str}'")
            logger.warning(f"[clean_product_data]   AI gave units_per_case={current_units} (WRONG — likely the price)")
            logger.warning(f"[clean_product_data]   Correct units_per_case from packaging N = {correct_units}")
            logger.warning(f"[clean_product_data]   Overriding units_per_case: {current_units} → {correct_units}")
            cleaned_product['units_per_case'] = correct_units
        else:
            logger.info(f"[clean_product_data] Packaging check OK: units_per_case={current_units} already matches packaging N={correct_units}")
    else:
        if packaging_str and packaging_str not in ("Not Found", "Bottle", "bottle"):
            logger.info(f"[clean_product_data] No NxVOL pattern found in packaging='{packaging_str}' — no correction applied")
    # ─────────────────────────────────────────────────────────────────────────

    units = cleaned_product.get('units_per_case')
    ppu = cleaned_product.get('price_per_unit')
    ppc = cleaned_product.get('price_per_case')

    # PRICE CALC is strictly units_per_case × price_per_unit — NEVER from
    # quantity_case. `quantity_case` is a stock/availability quantity, not a
    # pack size, and mixing the two silently produced fake per-case prices
    # in the past (see MIX SPIRITS HNS fix). Also skip the calc when
    # units_per_case = 1 — no real case pack in the source, so a "per case"
    # price would just duplicate the per-bottle price and pollute the DB.
    #
    # Individual-piece items (testers, samples, miniatures, "individual
    # pieces") are sold PER PIECE, not per case, so a fabricated case price
    # (unit × pack) misrepresents the quote — Samuel 2026-11-18: Montblanc's
    # 48 testers at USD 23.08/piece were shown as a USD 1107.84 "case" price.
    # Only derive a case price for genuine case-packed goods.
    _nm_l = (cleaned_product.get('product_name') or '').lower()
    _pk_l = (str(cleaned_product.get('packaging') or '') + ' '
             + str(cleaned_product.get('packaging_raw') or '')).lower()
    _per_piece_item = (
        (cleaned_product.get('retail_state') or '') in ('tester', 'sample', 'miniature')
        or 'tester' in _nm_l
        or any(k in _pk_l for k in ('individual', 'single piece', 'single candle',
                                    'not case', 'per piece', 'pieces =',
                                    'inner box', 'per inner box'))
    )
    if _per_piece_item and units and isinstance(units, (int, float)) and units > 1:
        logger.info(f"[clean_product_data] per-piece item — not fabricating a case "
                    f"price from {ppu}×{units} (name={_nm_l!r})")
    if (units and isinstance(units, (int, float)) and units > 1
            and not _per_piece_item):

        if ppu and isinstance(ppu, (int, float)) and ppu > 0:
            if not ppc or not isinstance(ppc, (int, float)) or ppc <= 0:
                # 4-dp preserves genuine precision — Samuel 2026-10-29: the
                # LLM was rounding 46.53/6 to 7.75 (losing the third decimal)
                # and the dashboard-verbatim fix (9e79cef) could only show
                # whatever the DB held. 4 dp matches the EUR-conversion
                # precision in _normalize_currency_and_prices.
                calculated_ppc = round(ppu * units, 4)
                logger.info(
                    f"[clean_product_data] PRICE CALC (unit→case): "
                    f"{ppu} × {units} = {calculated_ppc}"
                )
                cleaned_product['price_per_case'] = calculated_ppc

        if ppc and isinstance(ppc, (int, float)) and ppc > 0:
            # Recalculate ppu from ppc when units>1 ONLY when the LLM's ppu
            # is missing or within a rounding tolerance of ppc/units
            # (i.e. the LLM just rounded the division and dropped the
            # third decimal: 46.53/6 → 7.75 instead of 7.755). When the
            # LLM's ppu differs from ppc/units by more than the rounding
            # tolerance (commercially meaningful — a supplier may give a
            # case discount, so a quoted bottle price differs from
            # case/units), KEEP THE EXPLICIT ppu and raise a review flag
            # describing the discrepancy. Samuel 2026-10-29: a silent
            # overwrite would lose explicitly quoted bottle prices.
            calculated_ppu = round(ppc / units, 4)
            PPU_ROUNDING_TOLERANCE = 0.01  # ≤ 1 cent = rounding artefact; > 1 cent = real pricing choice
            if ppu is None or (not isinstance(ppu, (int, float))) or ppu <= 0:
                # No per-unit price at all: derive it.
                cleaned_product['price_per_unit'] = calculated_ppu
                logger.info(
                    f"[clean_product_data] PRICE CALC (case→unit, 4dp, no ppu): "
                    f"{ppc} / {units} = {calculated_ppu}"
                )
                _flags = cleaned_product.get('error_flags') or []
                _msg = "price_per_unit calculated from price_per_case / units_per_case"
                if _msg not in _flags:
                    _flags.append(_msg)
                    cleaned_product['error_flags'] = _flags
            else:
                _diff = abs(calculated_ppu - float(ppu))
                if _diff <= PPU_ROUNDING_TOLERANCE:
                    # LLM dropped a decimal (rounding artefact). Repair to 4 dp.
                    if _diff > 1e-6:
                        logger.info(
                            f"[clean_product_data] PRICE CALC (case→unit, 4dp, rounding repair): "
                            f"{ppc} / {units} = {calculated_ppu}  "
                            f"(LLM returned {ppu}; diff {_diff:.4f} ≤ {PPU_ROUNDING_TOLERANCE})"
                        )
                        cleaned_product['price_per_unit'] = calculated_ppu
                else:
                    # A per-unit price that is a clean power of ten (×10/×100/
                    # ×1000) ABOVE the case-implied unit price is a dropped-decimal
                    # typo, not a case discount: the case price and the pack size
                    # corroborate the true magnitude. Repair it deterministically
                    # from the case price (Samuel 2026-12-24 RC-3: Bulldog Gin stored
                    # EUR 1095/bottle for EUR 10.95 — case EUR 65.70 ÷ 6 = 10.95 — and
                    # the row was flagged but kept the wrong figure). A genuine case
                    # discount gives a ratio near 1, never a power of ten, so it still
                    # falls through to the preserve-both-and-flag path below.
                    _scale = float(ppu) / calculated_ppu if calculated_ppu else 0.0
                    _pow10 = next((_p for _p in (10.0, 100.0, 1000.0)
                                   if abs(_scale - _p) <= _p * 0.005), None)
                    if _pow10 is not None:
                        logger.warning(
                            f"[clean_product_data] PRICE CALC (decimal-scale repair): "
                            f"price_per_unit {ppu} is ×{_pow10:g} the case-implied "
                            f"{calculated_ppu} ({ppc}/{units}) — correcting to "
                            f"{calculated_ppu}")
                        cleaned_product['price_per_unit'] = calculated_ppu
                        _flags = cleaned_product.get('error_flags') or []
                        _msg = (
                            f"price_per_unit corrected from {ppu} to {calculated_ppu}: "
                            f"a ×{_pow10:g} decimal-scale error — the quoted per-bottle "
                            f"price was that many times the case price ({ppc}) divided "
                            f"by the pack ({units}); corrected from the corroborating "
                            f"case price")
                        if _msg not in _flags:
                            _flags.append(_msg)
                            cleaned_product['error_flags'] = _flags
                        cleaned_product['needs_manual_review'] = True
                    else:
                        # Meaningful discrepancy — explicitly quoted bottle price
                        # differs from case/units. Preserve BOTH; flag for review.
                        logger.warning(
                            f"[clean_product_data] PRICE CALC: ppu ({ppu}) ≠ ppc/units "
                            f"({calculated_ppu}); diff {_diff:.4f} > {PPU_ROUNDING_TOLERANCE} "
                            f"— preserving explicit ppu; flagged for review"
                        )
                        _flags = cleaned_product.get('error_flags') or []
                        _msg = (
                            f"price_per_unit ({ppu}) ≠ price_per_case/units_per_case "
                            f"({calculated_ppu}); source may give a case discount or a "
                            f"different quoted bottle price — both preserved for review"
                        )
                        if _msg not in _flags:
                            _flags.append(_msg)
                            cleaned_product['error_flags'] = _flags
                        cleaned_product['needs_manual_review'] = True

    ppu = cleaned_product.get('price_per_unit')
    ppc = cleaned_product.get('price_per_case')
    logger.info(f"[clean_product_data] After price calc: price_per_unit={ppu}, price_per_case={ppc}")
    # ─────────────────────────────────────────────────────────────────────────

    # MOQ SYNC: only populate min_order_quantity_case from moq_cases.
    # We intentionally do NOT sync moq_cases from min_order_quantity_case,
    # because min_order_quantity_case can be incorrectly populated with
    # quantity_case by the AI, and propagating it back would cause
    # quantity_case values to appear in moq_cases.
    moq = cleaned_product.get('moq_cases')
    moq_min = cleaned_product.get('min_order_quantity_case')
    if moq and isinstance(moq, (int, float)) and moq > 0:
        if not moq_min or not isinstance(moq_min, (int, float)) or moq_min <= 0:
            cleaned_product['min_order_quantity_case'] = moq
            logger.info(f"[clean_product_data] Synced min_order_quantity_case from moq_cases: {moq}")
    # ─────────────────────────────────────────────────────────────────────────

    # ─── BRAND-FROM-NAME FALLBACK (M2) ───────────────────────────────
    # When the source sheet has no brand column (common on cosmetics
    # files like Cosmetics_Offer_18.06.xlsx), the LLM leaves `brand`
    # null and packs the brand into the start of `product_name`:
    #   product_name: "Beauty of Joseon Calming Serum"
    # Promote the longest known brand prefix out of product_name into
    # brand. Multi-word brands and aliases supported (gazetteer in
    # core/brand_gazetteer.py). Only runs when brand is missing — never
    # overrides an LLM-populated brand. The repair is informational
    # (logged), not surfaced as a REVIEW flag.
    _row_brand = cleaned_product.get('brand')
    if (not _row_brand) or _row_brand in ("Not Found", "", None):
        _row_name = cleaned_product.get('product_name')
        if _row_name and _row_name not in ("Not Found", "", None):
            try:
                from core.brand_gazetteer import extract_brand_prefix
                _hit = extract_brand_prefix(_row_name)
                if _hit:
                    _resolved_brand, _stripped_name = _hit
                    cleaned_product['brand'] = _resolved_brand
                    if _stripped_name:
                        cleaned_product['product_name'] = _stripped_name
                    logger.info(
                        f"[clean_product_data] brand-from-name: "
                        f"'{_row_name}' → brand='{_resolved_brand}' "
                        f"product_name='{_stripped_name}'"
                    )
                else:
                    # The gazetteer doesn't know every house (Plymouth,
                    # Bunnahabhain, Cinzano, Bacardi…). Fall back to the leading
                    # capitalised token(s) of the name — two for a known compound
                    # lead ("Don Julio"), else one — so the brand is populated
                    # instead of "Not Found" (Samuel 2026-11-20).
                    _parts = str(_row_name).split()
                    _lead_set = {"don", "grey", "jack", "johnnie", "jim", "maker",
                                 "wild", "four", "glen", "royal", "famous", "old"}
                    _n = 1
                    if (len(_parts) >= 2 and _parts[0].lower() in _lead_set
                            and not re.search(r"\d", _parts[1])):
                        _n = 2
                    _lead = " ".join(_parts[:_n])
                    if _lead and len(_lead) >= 2 and not re.search(r"\d", _lead):
                        cleaned_product['brand'] = _lead
                        _rest = " ".join(_parts[_n:]).strip(" ,-")
                        if _rest:
                            cleaned_product['product_name'] = _rest
                        logger.info(
                            f"[clean_product_data] brand-from-lead-token: "
                            f"'{_row_name}' → brand='{_lead}'")
            except Exception as _be:
                logger.warning(f"[clean_product_data] brand-from-name fallback failed: {_be}")
    # ──────────────────────────────────────────────────────────────────

    # ─── Strip an "ABV° volume L." suffix baked into the product name ──────
    # The Spirits Online / LAST_CHANCE dialect appends "40.00° 1.000 L." to every
    # name ("Blood Orange Gin 43.00° 1.000 L."). Both numbers are already captured
    # in alcohol_percent / unit_volume_ml, so the suffix only pollutes the
    # canonical id and blocks cross-supplier grouping (Samuel 2026-11-24: the
    # Whitley Neill / Whyte & Mackay rows did not match their peers). Strip it only
    # when the volume is already stored, so no measurement is ever lost.
    _pn = cleaned_product.get('product_name')
    if (_pn and _pn not in ("Not Found", "", None)
            and cleaned_product.get('unit_volume_ml')):
        _clean_pn = re.sub(
            r"\s*\d+(?:[.,]\d+)?\s*°\s*\d+(?:[.,]\d+)?\s*[Ll]\.?(?:\s+N?GBX)?\s*$",
            "", _pn).strip(" ,.-")
        if _clean_pn != _pn:
            if not _clean_pn:
                _clean_pn = cleaned_product.get('brand') or _pn
            cleaned_product['product_name'] = _clean_pn

    # ─── EAN CHECK-DIGIT VALIDATION + AUTO-REPAIR ─────────────────────
    # The LLM occasionally concatenates the first digit of the next
    # column (price) onto the EAN when the source PDF has narrow
    # whitespace between the barcode and the price. E.g. a source line
    #   "Police To Be Hyperverse EDP 125ml 125ML 679602001601 16"
    # was arriving as ean_code="6796020016011" (13 digits, but the true
    # UPC-A is "679602001601", 12 digits, and the trailing "1" was
    # actually the first digit of "16" — the price). It also sometimes
    # drops a trailing digit. We can catch both cases deterministically
    # using the EAN check-digit algorithm and repair, then flag if
    # unfixable so the row isn't silently trusted.
    # ── ABV sanity guard ────────────────────────────────────────────────
    # Alcohol by volume cannot exceed 100% (pure ethanol), and no bottled
    # spirit on a trading desk is above ~96% (Spirytus). Values like 423%
    # (Absolut Elyx) or 90% (Sazerac Rye — a 90-PROOF, i.e. 45% ABV, mis-read)
    # are extraction errors that poison peer matching and filters (Samuel P1).
    #   > 100  → physically impossible → null it out + REVIEW.
    #   80–100 → implausible for the product → keep the value but flag REVIEW
    #            so it never sets a trusted best price (benchmark excludes it).
    _abv = cleaned_product.get('alcohol_percent')
    if isinstance(_abv, (int, float)) and _abv > 80:
        flags = cleaned_product.get('error_flags') or []
        if _abv > 100:
            flag_text = (f"ABV {_abv}% is physically impossible (>100%) — "
                         f"quarantined pending source reconciliation")
            cleaned_product['alcohol_percent'] = None
        else:
            flag_text = (f"ABV {_abv}% is implausibly high — verify vs source "
                         f"(possible proof/° mis-read); not a trusted value")
        if flag_text not in flags:
            flags.append(flag_text)
        cleaned_product['error_flags'] = flags
        cleaned_product['needs_manual_review'] = True
        logger.warning(f"[clean_product_data] ABV {_abv!r} flagged implausible")
    # ──────────────────────────────────────────────────────────────────

    # Zero-price retention: see guard at the top of clean_product_data.
    # Covers "EUR 0/case" (B10) as well as "EUR 0/btl" — either sentinel
    # keeps the row with needs_manual_review + a visible flag.
    if _raw_zero_price:
        flags = cleaned_product.get('error_flags') or []
        _msg = "Zero price retained — unusable for trading until confirmed; excluded from Best Prices/benchmarks"
        if _msg not in flags:
            flags.append(_msg)
        cleaned_product['error_flags'] = flags
        cleaned_product['needs_manual_review'] = True
        # Keep the explicit 0 on whichever price field it was stated so
        # downstream can see "stated zero" vs "unknown". Prefer the field
        # the source actually used; if neither survived the loop, plant
        # the sentinel on price_per_unit so is_valid_offer keeps the row.
        if cleaned_product.get('price_per_case') is None and _raw_ppc in _ZERO_SENTINELS:
            cleaned_product['price_per_case'] = 0
        if cleaned_product.get('price_per_unit') is None and _raw_ppu in _ZERO_SENTINELS:
            cleaned_product['price_per_unit'] = 0
        if (cleaned_product.get('price_per_unit') is None
                and cleaned_product.get('price_per_case') is None):
            cleaned_product['price_per_unit'] = 0

    # Price-on-request retention (Samuel R-13 / B11): keep the row with a
    # review flag + sentinel zero so is_valid_offer doesn't drop it. Never
    # fabricate a price. Benchmarks and Best Prices already exclude zero.
    if _raw_price_on_request and not _raw_zero_price:
        flags = cleaned_product.get('error_flags') or []
        _msg = "Price on request retained — supplier gave no numeric price; unusable for trading until confirmed; excluded from Best Prices/benchmarks"
        if _msg not in flags:
            flags.append(_msg)
        cleaned_product['error_flags'] = flags
        cleaned_product['needs_manual_review'] = True
        # Sentinel zero only to keep is_valid_offer's existing "Zero price
        # retained" / price-present gate happy; the flag text above makes
        # the real meaning clear in exports and the dashboard tooltip.
        if cleaned_product.get('price_per_unit') is None and cleaned_product.get('price_per_case') is None:
            cleaned_product['price_per_unit'] = 0

    raw_ean = cleaned_product.get('ean_code')
    if raw_ean and raw_ean != "Not Found":
        import re as _re_ean
        digits = _re_ean.sub(r"\D+", "", str(raw_ean))
        repaired, repair_reason = _repair_ean(digits)
        if repaired is None:
            # Unfixable: null out ean_code so a bad barcode is never
            # used in SKU identity or peer-group comparisons.  Preserve
            # the original value in the flag string for audit so a
            # reviewer can cross-check the source sheet.
            flags = cleaned_product.get('error_flags') or []
            flag_text = (f"ean_code invalid (original: {digits}; "
                         f"reason: {repair_reason})")
            if flag_text not in flags:
                flags.append(flag_text)
                cleaned_product['error_flags'] = flags
            # Blank the EAN so a bad barcode never drives SKU identity or peer
            # matching, but keep the row calm: the raw code is preserved in the
            # flag (and shown as a read-only identifier on the dashboard), and
            # this handled exclusion is informational, NOT a review item — so it
            # no longer forces needs_manual_review (Samuel 2026-11-13). Mirrors
            # api.admin sync-review-flags INFO_PATTERNS + dashboard
            # INFO_FLAG_PREFIXES.
            cleaned_product['ean_code'] = None
            logger.warning(f"[clean_product_data] EAN {raw_ean!r} unfixable — nulled: {repair_reason}")
        else:
            if repaired != digits:
                logger.info(f"[clean_product_data] EAN repaired: {raw_ean!r} → {repaired!r} ({repair_reason})")
                # Informational — a deterministic repair was applied and
                # the result validates. The row does NOT need human
                # review. Kept out of error_flags so the dashboard's
                # REVIEW badge only fires for genuine warnings (e.g.
                # un-repairable EANs). The repair is still in the
                # pipeline logs for audit.
            cleaned_product['ean_code'] = repaired
    # ──────────────────────────────────────────────────────────────────

    # ─── COMPOUND LOCATION: " OR " SEMANTICS ────────────────────────────
    # Samuel R-14: compound locations must display with explicit OR
    # semantics so a reader knows the alternatives are a disjunction
    # (one physical offer, pick-up at any of the listed warehouses),
    # not three independent stocks. The LLM is instructed to emit " OR "
    # (Rule 7), but historical rows and occasional LLM slips still land
    # as " / "-joined. Normalise unconditionally so the stored and
    # displayed form is identical and explicit.
    _loc = cleaned_product.get('location')
    if isinstance(_loc, str) and ' / ' in _loc:
        # Only treat as compound if every segment looks like a location
        # name (letters / spaces / dashes, no digits, short-to-medium).
        _parts = [p.strip() for p in _loc.split(' / ') if p.strip()]
        if len(_parts) >= 2 and all(
            p and not any(c.isdigit() for c in p) and 1 < len(p) <= 60
            for p in _parts
        ):
            _new_loc = ' OR '.join(_parts)
            if _new_loc != _loc:
                cleaned_product['location'] = _new_loc
                logger.info(f"[clean_product_data] compound-location: {_loc!r} → {_new_loc!r} (explicit OR semantics)")
    # ──────────────────────────────────────────────────────────────────

    # ─── STALE *_not_found FLAG CLEANUP ─────────────────────────────────
    # The LLM is instructed to add "custom_status not found" (and similar)
    # whenever it can't see a field in the raw text. But downstream passes
    # — gazetteer repairs, supplier-default fallbacks, deterministic rules
    # — later populate those fields. The stale flag then reads as a defect
    # in the dashboard REVIEW tooltip (Samuel 2026-10-29). Drop any
    # "<field> not found" flag whose target field is now populated with a
    # real value. Mirrors api/admin.py:retest_cleanup_stale_flags so the
    # same contradiction rules apply at ingest instead of only in a
    # post-hoc admin pass.
    _stale_contradictions = [
        ("custom_status not found",      'custom_status'),
        ("incoterm not found",           'incoterm'),
        ("refillable_status not found",  'refillable_status'),
        ("supplier_name not found",      'supplier_name'),
        ("supplier_email not found",     'supplier_email'),
        ("location not found",           'location'),
        ("origin_country not found",     'origin_country'),
        ("label_language not found",     'label_language'),
        ("moq_cases not found",          'moq_cases'),
        ("moq_unit not found",           'moq_unit'),
        ("units_per_case not found",     'units_per_case'),
        ("ean_code not found",           'ean_code'),
    ]
    _flags = cleaned_product.get('error_flags') or []
    if isinstance(_flags, list) and _flags:
        _kept = []
        for _f in _flags:
            _drop = False
            if isinstance(_f, str):
                for _needle, _field in _stale_contradictions:
                    if _needle in _f:
                        _v = cleaned_product.get(_field)
                        if _v and (not isinstance(_v, str) or (_v.strip() and _v.strip().lower() != "not found")):
                            _drop = True
                            logger.info(f"[clean_product_data] stale-flag drop: {_f!r} (field '{_field}' now = {_v!r})")
                            break
                # "MOQ in bottles, not cases" / "MOQ in bottles, cases unknown"
                # — the LLM sometimes flags a non-bottle MOQ as bottles out
                # of habit (A10 is pallets, A11 is FTL). If moq_unit disagrees
                # with "bottles" the flag is stale and misleading.
                if not _drop and "MOQ in bottles" in _f:
                    _mu = (cleaned_product.get("moq_unit") or "").lower()
                    if _mu and _mu not in ("bottles", "bottle"):
                        _drop = True
                        logger.info(
                            f"[clean_product_data] stale-flag drop: {_f!r} "
                            f"(moq_unit = {_mu!r}, not bottles)"
                        )
                # "moq_cases not found" is misleading when the MOQ is fully stated
                # in a non-case unit — A11 "MOQ 1 FTL" has no case equivalent by
                # nature; pallets/bottles/pieces likewise carry the MOQ. The
                # absent CASE count is then expected, not a review item (Samuel
                # 2026-11-01: Martell VSOP showed "NEEDS REVIEW — moq_cases not
                # found" next to "MOQ 1 FTL").
                if not _drop and "moq_cases not found" in _f:
                    _mu2 = (cleaned_product.get("moq_unit") or "").lower().strip()
                    if _mu2 in ("ftl", "pallets", "pallet", "plt",
                                "bottles", "bottle", "pieces", "piece", "pcs"):
                        _drop = True
                        logger.info(
                            f"[clean_product_data] stale-flag drop: {_f!r} "
                            f"(moq fully stated as {_mu2!r}, case count N/A)"
                        )
            if not _drop:
                _kept.append(_f)
        if len(_kept) != len(_flags):
            cleaned_product['error_flags'] = _kept
    # ──────────────────────────────────────────────────────────────────

    logger.info(f"[clean_product_data] ===== END =====")
    logger.info(f"[clean_product_data] Final: product_name={cleaned_product.get('product_name')!r}, packaging={cleaned_product.get('packaging')!r}, units_per_case={cleaned_product.get('units_per_case')}, unit_volume_ml={cleaned_product.get('unit_volume_ml')}, price_per_case={cleaned_product.get('price_per_case')}, price_per_unit={cleaned_product.get('price_per_unit')}, quantity_case={cleaned_product.get('quantity_case')}, incoterm={cleaned_product.get('incoterm')!r}, custom_status={cleaned_product.get('custom_status')!r}, supplier_name={cleaned_product.get('supplier_name')!r}, supplier_email={cleaned_product.get('supplier_email')!r}, gift_box={cleaned_product.get('gift_box')!r}, moq_cases={cleaned_product.get('moq_cases')}, ean_code={cleaned_product.get('ean_code')!r}")

    # ── Never invent a currency ────────────────────────────────────────
    # A currency is only meaningful next to a monetary amount. The cleaned
    # scaffold defaults currency to "EUR", which stamped call-for-quotation /
    # price-on-request rows (no amount AND no currency in the source) as EUR
    # (Samuel 2026-11-18: Cody Vody, Jack Daniel's & Cola). When the SOURCE
    # gave no currency and the row has no numeric price, null it rather than
    # defaulting. A row that kept an amount elsewhere (e.g. an ambiguous-basis
    # price retained in commercial_conditions, like Beefeater "USD 75") still
    # carries its source currency, so this leaves that untouched.
    _src_cur = str(product.get('currency') or '').strip()
    _cp_ppu = cleaned_product.get('price_per_unit')
    _cp_ppc = cleaned_product.get('price_per_case')
    _cp_has_price = ((isinstance(_cp_ppu, (int, float)) and _cp_ppu > 0)
                     or (isinstance(_cp_ppc, (int, float)) and _cp_ppc > 0))
    if not _src_cur and not _cp_has_price:
        if cleaned_product.get('currency'):
            logger.info(f"[clean_product_data] no source currency + no price — "
                        f"clearing invented currency for {cleaned_product.get('product_name')!r}")
        cleaned_product['currency'] = None
        cleaned_product['price_per_unit_eur'] = None
        cleaned_product['price_per_case_eur'] = None

    return cleaned_product


def _ean_check_digit_ok(digits: str) -> bool:
    """
    Validate the standard mod-10 (GS1) check digit for EAN-8 / UPC-A (12) /
    EAN-13 / GTIN-14. Returns True when the trailing digit matches the
    computed check.
    """
    if not digits or not digits.isdigit() or len(digits) not in (8, 12, 13, 14):
        return False
    body, check = digits[:-1], int(digits[-1])
    # GS1: weight is 3 for positions counted from the right (excl. check
    # digit) when their 1-indexed position is odd, else 1. Equivalently,
    # reverse the body and weight 3,1,3,1,…
    total = 0
    for i, c in enumerate(reversed(body)):
        total += int(c) * (3 if i % 2 == 0 else 1)
    return (10 - total % 10) % 10 == check


def _repair_ean(digits: str) -> tuple[str | None, str]:
    """
    Attempt to make `digits` a valid EAN/UPC/GTIN. Returns
    (repaired_digits, reason) — repaired_digits is None when nothing
    fits. Steps, in order:
      1. As-is if length ∈ {8,12,13,14} AND check-digit passes.
      2. Length 13 or 9 → strip trailing digit (LLM concatenated first
         digit of next column). Re-check.
      3. Length 11 → try prepending "0" (LLM dropped a leading zero).
         Re-check as UPC-A.
      4. Length 12 with bad check → try prepending "0" for EAN-13.
      5. Give up.
    """
    if not digits:
        return None, "empty"
    if len(digits) in (8, 12, 13, 14) and _ean_check_digit_ok(digits):
        return digits, "valid as-is"
    # Case: trailing digit was appended (13→12 or 9→8).
    # Samuel case-school B15: an invalid-check-digit 13-digit code
    # (2901234500153) happened to produce a check-valid UPC-A when trimmed to
    # 12 digits (290123450015). That is NOT a safe repair — the source
    # presented a 13-digit code, not a UPC-A, so trimming invents data.
    # Only trim when the 9→8 path (clearly concatenated from a 9-digit source
    # that is already outside GS1 lengths — the LLM mis-concat case). For
    # 13→12 we leave the repair-trim OFF; the code is nulled below.
    if len(digits) == 9:
        trimmed = digits[:-1]
        if len(trimmed) == 8 and _ean_check_digit_ok(trimmed):
            return trimmed, "trailing digit concatenated from next column (EAN-8)"
    # Case: leading digit was dropped (11 → 12 with leading zero)
    if len(digits) == 11:
        padded = "0" + digits
        if _ean_check_digit_ok(padded):
            return padded, "leading zero re-inserted"
    # Case: length looks like UPC-A but check-digit fails → try EAN-13 padding
    if len(digits) == 12 and not _ean_check_digit_ok(digits):
        padded = "0" + digits
        if _ean_check_digit_ok(padded):
            return padded, "UPC-A padded to EAN-13"
    # Case: source EAN was 11 digits (an invalid GS1 length — the leading
    # zero got dropped somewhere along the way) AND the LLM appended a
    # price digit onto that, giving 12 bad-check digits. Strip trailing,
    # prepend zero, re-check as UPC-A. This catches truncated-source rows
    # like Calvin Klein Eternity For Women 50ml (source EAN "88300601301",
    # true UPC-A "088300601301"), which are common on older US barcodes.
    if len(digits) == 12 and not _ean_check_digit_ok(digits):
        stripped = digits[:-1]
        if len(stripped) == 11:
            padded = "0" + stripped
            if _ean_check_digit_ok(padded):
                return padded, "11-digit source padded to UPC-A after trailing digit stripped"
    return None, f"length={len(digits)} check_ok={_ean_check_digit_ok(digits)}"


def parse_buffer_data(buffer_data: dict) -> bytes:
    logger.info(f"[parse_buffer_data] ===== START — input type: {type(buffer_data)} =====")

    if isinstance(buffer_data, dict) and buffer_data.get('type') == 'Buffer':
        try:
            data_bytes = bytes(buffer_data['data'])
            logger.info(f"[parse_buffer_data] Parsed Buffer type — {len(data_bytes)} bytes")
            return data_bytes
        except Exception as e:
            logger.error(f"[parse_buffer_data] Failed to parse Buffer type: {e}")
            return b''
    elif isinstance(buffer_data, dict) and 'data' in buffer_data:
        try:
            if isinstance(buffer_data['data'], str):
                data_bytes = base64.b64decode(buffer_data['data'])
                logger.info(f"[parse_buffer_data] Parsed base64 string — {len(data_bytes)} bytes")
                return data_bytes
            elif isinstance(buffer_data['data'], list):
                data_bytes = bytes(buffer_data['data'])
                logger.info(f"[parse_buffer_data] Parsed list data — {len(data_bytes)} bytes")
                return data_bytes
            else:
                logger.warning(f"[parse_buffer_data] Unexpected data type in buffer_data['data']: {type(buffer_data['data'])}")
                return b''
        except Exception as e:
            logger.error(f"[parse_buffer_data] Failed to parse buffer_data with 'data' key: {e}")
            return b''
    elif isinstance(buffer_data, str):
        try:
            data_bytes = base64.b64decode(buffer_data)
            logger.info(f"[parse_buffer_data] Parsed base64 string directly — {len(data_bytes)} bytes")
            return data_bytes
        except Exception as e:
            logger.error(f"[parse_buffer_data] Failed to parse base64 string: {e}")
            return b''
    else:
        logger.warning(f"[parse_buffer_data] Unexpected buffer_data type: {type(buffer_data)}")
        logger.debug(f"[parse_buffer_data] buffer_data value: {buffer_data}")
        return b''