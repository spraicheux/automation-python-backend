import re
import unicodedata
from datetime import datetime, timedelta
from fastapi import APIRouter, Query, Depends, Response
from sqlalchemy.orm import Session
from sqlalchemy import func, or_, and_, case
from sqlalchemy.sql.expression import nulls_last
from typing import Optional, List
from core.database import get_db
from core.normalization import peer_group_id, peer_group_id_from_ean, is_peer_group_qualified
from models.offer_item import OfferItemDB

router = APIRouter()

# ── Search term matching (R-01) ─────────────────────────────────────────────
# Both apostrophe AND accent variants are folded, on the query and the stored
# value, so "jack daniels" matches "Jack Daniel's" and "bacardi" matches
# "Bacardí". supplier_name is intentionally NOT searched — otherwise a supplier
# like "Bacardi Martini" pulls every unrelated brand it carries into a
# brand/product query. Supplier filtering has its own dedicated facet.
_APOS_CHARS = ["'", "’", "‘", "ʼ", "`", "´"]


def _ascii_fold(s: str) -> str:
    s = str(s or "")
    for a in _APOS_CHARS:
        s = s.replace(a, "")
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


# Accented chars → ASCII, for folding the stored column in SQL (translate is
# case-sensitive, so include both cases). Built once; both strings same length.
_ACC_FROM = "áàâäãåçéèêëíìîïñóòôöõúùûüýÁÀÂÄÃÅÇÉÈÊËÍÌÎÏÑÓÒÔÖÕÚÙÛÜÝ"
_ACC_TO = _ascii_fold(_ACC_FROM)


def _fold_col(col):
    expr = col
    for a in _APOS_CHARS:
        expr = func.replace(expr, a, "")
    return func.translate(expr, _ACC_FROM, _ACC_TO)


def _term_match(term: str):
    like = f"%{_ascii_fold(term)}%"
    # EAN normalisation: a trader pastes "3349668515714" from the drawer,
    # but the extractor may have stored the raw supplier string as
    # "3 349668 515714", "EAN 3349668515714", "3.349668.515714", etc.
    # Strip non-digits from BOTH sides so the formats fold together
    # (Samuel 2026-10-27 — Paco Rabanne EAN 3349668515714 returned 0).
    term_digits = re.sub(r"\D+", "", term)
    ean_normalized = func.regexp_replace(
        func.coalesce(OfferItemDB.ean_code, ""), r"\D", "", "g"
    )
    clauses = [
        _fold_col(OfferItemDB.brand).ilike(like),
        _fold_col(OfferItemDB.product_name).ilike(like),
        OfferItemDB.ean_code.ilike(f"%{term}%"),
        # Both reference fields must be searchable — a supplier may populate
        # product_reference (an internal/catalogue code like "40746") while
        # leaving supplier_reference blank, and the trader searches the code
        # they can see in the drawer (Samuel: reference 40746 returned 0).
        OfferItemDB.product_reference.ilike(f"%{term}%"),
        OfferItemDB.supplier_reference.ilike(f"%{term}%"),
    ]
    # Only add the EAN-digits match when the input looks like an EAN
    # (≥8 digits after stripping) so we don't do an expensive regex on
    # every 2-letter search term.
    if len(term_digits) >= 8:
        clauses.append(ean_normalized.ilike(f"%{term_digits}%"))
    return or_(*clauses)


# ── Volume-alias normalisation ──────────────────────────────────────────────
_VOL_ALIAS = {
    # Litres → ml
    "1l": 1000, "1.5l": 1500, "2l": 2000, "0.7l": 700, "0.75l": 750,
    # Centilitres → ml  (most common in EU trade)
    "1cl": 10, "3cl": 30, "4cl": 40, "5cl": 50, "7cl": 70, "10cl": 100,
    "20cl": 200, "25cl": 250, "35cl": 350, "37.5cl": 375, "50cl": 500,
    "70cl": 700, "75cl": 750, "100cl": 1000, "150cl": 1500, "200cl": 2000,
}
# e.g. "100cl" → 1000  /  "1L" → 1000  /  "1000ml" → 1000
def _token_to_ml(tok: str) -> Optional[float]:
    t = tok.strip().lower().replace(",", ".")
    if m := re.fullmatch(r"(\d+(?:\.\d+)?)\s*ml", t):
        return float(m.group(1))
    if m := re.fullmatch(r"(\d+(?:\.\d+)?)\s*cl", t):
        return float(m.group(1)) * 10
    if m := re.fullmatch(r"(\d+(?:\.\d+)?)\s*l", t):
        return float(m.group(1)) * 1000
    return _VOL_ALIAS.get(t)

# Pack token: "12x70cl", "6x1L", "12x700ml", "12x0.7L" → (units_per_case, volume).
# The "x" may be a plain x or the unicode multiplication sign.
_PACK_RE = re.compile(r"(?i)^(\d+)\s*[x×]\s*(.+)$")
# A bare 4-digit year token → a vintage constraint (wines/spirits), e.g.
# "Moutai Feitian 2025". Stored in the vintage column, never the product name.
_YEAR_RE = re.compile(r"^(?:19|20)\d{2}$")


_EAN_PREFIX_RE = re.compile(r"^\s*(?:ean|gtin|barcode|code)\s*[:\-]?\s*", re.IGNORECASE)


def _parse_search_tokens(raw: str):
    """
    Break a free-text search string into structured constraints.
    Returns (text_terms, volume_ml, customs, units_per_case, vintage).

    Recognises, in addition to plain volume (1L/100cl/1000ml) and T1/T2:
      - pack tokens  "12x70cl" → units_per_case=12, volume_ml=700
      - year tokens  "2025"    → vintage="2025"
      - EAN/GTIN label prefix  "EAN 3349668515714" → "3349668515714"
        (Samuel 2026-10-27 — pasting "EAN 3349668515714" with the label
        used the "EAN" token as an AND-filter and killed the match.)
    so a trader can search exactly what the UI shows (Samuel: "12x1L",
    "12x70cl", "Moutai Feitian 2025" all returned 0).
    """
    if not raw:
        return [], None, None, None, None
    # Strip leading EAN/GTIN label (any case, with or without colon/dash) so
    # "EAN 3349668515714" and "GTIN: 3349668515714" both reduce to the bare
    # digits before tokenisation.
    raw = _EAN_PREFIX_RE.sub("", raw)
    # Glue a volume written with a space to its unit ("50 ml" → "50ml",
    # "5 cl" → "5cl", "1 L" → "1L") so the unit stays attached to its number
    # through whitespace tokenisation. Samuel 2026-11-04: "50 ml" returned 0
    # while "50ml" worked, because raw.split() separated "50" and "ml" into two
    # text terms. The \b after the unit keeps real words intact ("liter",
    # "label" are untouched).
    raw = re.sub(r'(?i)(\d+(?:[.,]\d+)?)\s+(ml|cl|l)\b', r'\1\2', raw)
    text_terms, volume_ml, customs, units_per_case, vintage = [], None, None, None, None
    for tok in raw.split():
        if tok.upper() in ("T1", "T2"):
            customs = tok.upper()
            continue
        # Pack token "NxVOL" — split into case pack + unit volume.
        m = _PACK_RE.match(tok)
        if m:
            ml = _token_to_ml(m.group(2))
            if ml is not None:
                units_per_case = int(m.group(1))
                volume_ml = ml
                continue
        ml = _token_to_ml(tok)
        if ml is not None:
            volume_ml = ml
            continue
        if _YEAR_RE.match(tok):
            vintage = tok
            continue
        text_terms.append(tok)
    return text_terms, volume_ml, customs, units_per_case, vintage


_WINDOW_DAYS = {"1M": 30, "3M": 90, "6M": 182, "12M": 365, "24M": 730, "ALL": None}


# ── Supplier resolution (reader-agnostic, enforced at READ time) ──────────
# A row the extractor affirmatively stamped as having an UNIDENTIFIED seller
# ("Not Found") is NOT commercially quotable: a buyer cannot purchase from a
# supplier the system could not name. Such a row must never set a Best Price,
# count toward the 2+-supplier comparison gate, or anchor a benchmark/alert.
# Enforcing this when the surfaces are READ (not only when a row is written)
# heals every such row already in the database — including those stored before
# supplier resolution existed — with no reprocessing and no edits to stored
# data. (Samuel recon86: the Moor NW_obN.txt supplier="Not Found" €12 row was
# the only unflagged row in its group and so became the live best price.)
#
# SCOPE: this targets the affirmative sentinel string only. A simply-absent
# supplier_name (None / "") keeps its long-standing behaviour — it still counts
# via the sender_email/'' fallback and can still anchor a historical benchmark —
# so this change does not alter any previously-accepted price/date semantics.
_UNIDENTIFIED_SUPPLIER_SENTINELS = {
    "not found", "notfound", "not-found", "unknown", "n/a", "na", "none", "-", "?",
}


def _is_unidentified_supplier(row) -> bool:
    """True only when supplier_name is a non-empty sentinel marking the seller
    as unidentified (e.g. 'Not Found'). Absent (None/'') is NOT unidentified."""
    sn = getattr(row, "supplier_name", None)
    if sn is None:
        return False
    return str(sn).strip().lower() in _UNIDENTIFIED_SUPPLIER_SENTINELS


# recon128 (Samuel 2026-12-15 pt3): supplier-identity normalization.
# One seller quoting under two names inflated the "cross-supplier" comparison —
# "BLS" and "Balkan Luxury Supply Ltd." are the same house (53 of BLS's 54 EANs
# are also Balkan's), so 52 of the 164 best-price groups were really a single
# supplier under two labels. We collapse KNOWN aliases to one canonical identity
# for the supplier COUNT (which drives the 2+-supplier comparison gate) and for
# the displayed best_supplier, without touching peer grouping or the stored
# rows. Only evidence-backed merges are listed here; name-only look-alikes
# (FBC Trades / FBC Trades India, Elixe Market / Elixemarket — no shared EANs)
# are left out until Samuel confirms them.
_SUPPLIER_ALIASES = {
    "bls": "Balkan Luxury Supply Ltd.",
    "balkan luxury supply ltd.": "Balkan Luxury Supply Ltd.",
    "balkan luxury supply ltd": "Balkan Luxury Supply Ltd.",
}


def _canonical_supplier(name):
    """Fold a supplier label to its canonical identity for counting/display.
    Unknown names pass through unchanged (trimmed)."""
    s = (name or "").strip()
    return _SUPPLIER_ALIASES.get(s.lower(), s)


def _row_flags(row) -> list:
    """error_flags is a JSON-string column; return it as a list of strings."""
    import json as _json
    ef = getattr(row, "error_flags", None)
    if isinstance(ef, str):
        try:
            ef = _json.loads(ef)
        except (ValueError, TypeError):
            return []
    return [f for f in (ef or []) if isinstance(f, str)]


# recon126 (Samuel 2026-12-15 pt1): price-basis root-cause guard.
# The extractor defaults an UNLABELLED price to per-case and then derives a
# per-bottle price by dividing by the pack (error flag "price_per_unit
# calculated from price_per_case / units_per_case"). When the source figure was
# really a per-BOTTLE price mislabelled as a case price, that division
# understates the unit price by exactly the pack factor — Clase Azul Reposado
# quoted "€121" (a bottle price) became €121/6 = €20.17 and won the headline,
# while the SAME SKU from other sellers sat at ~€128. We detect this WITHOUT any
# fixed price threshold or bottle-size gate (the retired ≥500 ml / €2.50 floor
# missed 50 ml minis and premium bottles alike): a DERIVED per-unit that is
# ~1/pack of what the same SKU costs from OTHER suppliers is a basis error. This
# needs peer context, so it runs at peer-group assembly, not in the per-file
# field check. Verified on live data 2026-12-15: catches the Clase Azul €20.17
# row (and the 7 cheap Metaxa/Jägermeister/Malibu rows) with zero false
# positives across the 40 legitimately-derived rows (Grey Goose, Dom Pérignon,
# Hennessy, Patrón …) whose per-unit agrees with their peers.
_DERIVED_PRICE_FLAG = "calculated from price_per_case"


def _basis_error_uids(pg_rows) -> set:
    """UIDs in one peer group whose DERIVED per-unit price is ~1/pack of the
    group consensus — a per-bottle price mis-divided as if per-case. Returns an
    empty set when there is no peer to compare against."""
    priced = [r for r in pg_rows
              if isinstance(getattr(r, "price_per_unit_eur", None), (int, float))
              and r.price_per_unit_eur > 0]
    if len(priced) < 2:
        return set()
    suspects = set()
    for r in priced:
        try:
            upc = float(r.units_per_case) if r.units_per_case is not None else None
        except (TypeError, ValueError):
            upc = None
        if not upc or upc <= 1:
            continue
        if not any(_DERIVED_PRICE_FLAG in f for f in _row_flags(r)):
            continue
        others = sorted(p.price_per_unit_eur for p in priced if p is not r)
        if not others:
            continue
        n = len(others)
        omed = (others[n // 2] if n % 2
                else (others[n // 2 - 1] + others[n // 2]) / 2.0)
        ratio = omed / r.price_per_unit_eur if r.price_per_unit_eur else 0
        # ratio ≈ pack size ⇒ this row's "case price" was really a bottle price.
        if abs(ratio - upc) <= max(0.5, upc * 0.15):
            suspects.add(r.uid)
    return suspects


@router.get("/benchmarks")
async def get_benchmarks(
    window: str = Query("12M", description="Time window: 1M | 3M | 6M | 12M | 24M | ALL"),
    as_of: Optional[str] = Query(None, description="Anchor the window to this ISO "
        "date (offer being examined) instead of today; offers AFTER it are "
        "excluded. Client §7 — a historical offer's benchmark must reflect what "
        "was known at its own date, not future offers."),
    db: Session = Depends(get_db),
):
    """
    Historical benchmark per genuinely comparable peer group.
    Peer key = LOWER(brand) + LOWER(product_name) + unit_volume_ml + units_per_case.

    Returns:
    {
      "window": "12M",
      "window_days": 365,
      "peers": {
        "grey goose|original|700|6": {
          "low_eur":  15.15,
          "low_uid":  "abc-…",
          "avg_eur":  16.42,
          "samples":  8,
          "since":    "2025-09-23"
        },
        ...
      }
    }
    """
    window = window.upper() if window else "12M"
    days = _WINDOW_DAYS.get(window, 365)
    # client §7 — anchor the window to the examined offer's date when as_of is
    # given, else to today. The window is [anchor - days, anchor]; offers made
    # AFTER the anchor are excluded so a historical offer is compared only
    # against what existed at or before its own date.
    anchor = datetime.utcnow()
    if as_of:
        for _fmt in (None,):  # fromisoformat handles date and datetime
            try:
                anchor = datetime.fromisoformat(str(as_of)[:19])
                break
            except Exception:
                anchor = datetime.utcnow()
    cutoff = anchor - timedelta(days=days) if days else None

    q = (db.query(OfferItemDB)
         .filter(OfferItemDB.price_per_unit_eur.isnot(None))
         # Zero / unusable prices must NOT contribute to a benchmark — a €0.00
         # row made the "12M LOW" show €0.00 and the delta +Infinity%
         # (Tanqueray Rangpur). Match the Best Prices filter (price > 0).
         .filter(OfferItemDB.price_per_unit_eur > 0)
         # A row flagged for manual review (anomalous/needs source
         # reconciliation) must NOT set a benchmark low — otherwise the
         # ALCODIS VSOP €3.33 "not a trusted best price" row became the 12M
         # LOW and poisoned the delta (Samuel P1). Exclude it from the
         # benchmark entirely; it still shows in All Offers with its REVIEW
         # badge.
         .filter(OfferItemDB.needs_manual_review.isnot(True)))
         # NOTE: expired offers are DELIBERATELY retained here. The "12M Low" is a
         # HISTORICAL benchmark — an offer made at €15 two months ago is a real
         # historical data point and must set the historical low even once it has
         # expired. Expiry is a CURRENT-availability fact, handled by Best Prices
         # (headline/actionable), NOT by history (Samuel 2026-11-01: the NARS €15
         # expired offer was wrongly absent from its own peer's 12M Low while it
         # sat plainly in the export). Zero/POR and needs_manual_review stay
         # excluded above — those are data-trust filters, not recency.
    if cutoff:
        q = q.filter(func.coalesce(OfferItemDB.offer_date, OfferItemDB.created_at) >= cutoff)
    if as_of:
        # Exclude offers made AFTER the examined offer's date (client §7).
        q = q.filter(func.coalesce(OfferItemDB.offer_date, OfferItemDB.created_at) <= anchor)

    rows = q.all()
    peers = {}
    for r in rows:
        # Peer identity comes from the ONE canonicalisation defined in
        # core.normalization. The full commercial key includes location,
        # ABV, vintage, age_statement, edition — so an EXW Rotterdam 40%
        # offer never gets peered with an EXW Dubai 43% offer.
        # Key MUST match the Best Prices roll-up (sku_identity/peer_group_id)
        # so the "12M LOW" badge in All Offers and the Best Prices benchmark
        # describe the SAME peer — including perfume/cosmetics discriminators.
        # Must reproduce EXACTLY what OfferItemDB.to_dict() emits as
        # `peer_group_id` (the dashboard looks up benchmarks[item.peer_group_id]),
        # which includes ean_code. Omitting it produced a different key and left
        # the All Offers "12M LOW" blank while Best Prices showed the history.
        # EAN-primary key (matches models.offer_item.to_dict and Best Prices):
        # same EAN + incoterm + location is ONE peer even if shade/range/name
        # differ, so the All Offers "12M LOW" badge and Best Prices describe the
        # SAME peer. Falls back to the attribute key when no valid EAN.
        # A row whose seller is affirmatively unidentified ("Not Found") is not
        # quotable and must not anchor a historical benchmark low/average or
        # sample count — same read-time rule as Best Prices and alerts. This
        # heals stored rows (e.g. the Moor NW_obN.txt "Not Found" €12) without
        # reprocessing. An absent supplier keeps its legacy benchmark behaviour.
        if _is_unidentified_supplier(r):
            continue
        key = peer_group_id_from_ean(r.ean_code, r.incoterm, r.location, r.custom_status, r.perfume_format, r.retail_state) or peer_group_id(
            r.brand, r.product_name,
            unit_volume_ml=r.unit_volume_ml,
            units_per_case=r.units_per_case,
            incoterm=r.incoterm,
            location=r.location,
            alcohol_percent=r.alcohol_percent,
            vintage=r.vintage,
            ean_code=r.ean_code,
            category_slug=getattr(r, 'category_slug', None),
            perfume_format=getattr(r, 'perfume_format', None),
            retail_state=getattr(r, 'retail_state', None),
            gender=getattr(r, 'gender', None),
            shade=getattr(r, 'shade', None),
            product_type=getattr(r, 'product_type', None),
            size_weight_g=getattr(r, 'size_weight_g', None),
            range_name=getattr(r, 'range_name', None),
            custom_status=getattr(r, 'custom_status', None),
        )
        entry = peers.setdefault(key, {"samples": [], "all_qualified": True, "_seen": set()})
        # Effective date = offer_date, else created_at (same coalesce used by the
        # window cutoff above). Carried per observation so the frontend can build
        # a DATE-AWARE prior history for each offer.
        _eff_dt = r.offer_date or r.created_at
        # A peer group is "qualified" only when EVERY row it contains has
        # both a known incoterm and a known location. One unqualified row
        # poisons the whole group — otherwise a trusted NEW XM LOW could
        # fire when the current row is Rotterdam-EXW but the "prior best"
        # is a row with no known origin, and that's exactly the falsely-
        # precise trading signal the client asked us to avoid. (Evaluated on
        # EVERY row, before the dedup below.)
        if not is_peer_group_qualified(r.incoterm, r.location):
            entry["all_qualified"] = False
        # De-duplicate identical re-imported observations: the SAME offer (same
        # peer, same unit price, same COMMERCIAL date, same supplier) must count
        # ONCE no matter how many times the file/message was ingested — otherwise
        # re-importing a price list inflates the historical sample count. Samuel
        # 2026-11-10 (round 3) saw the QA Atlantic €10 low backed by "8 prior
        # observations" that were repeated re-ingests of the same two €10 offers.
        # Keyed on offer_date (stable across re-imports), never created_at, so a
        # re-import of the same offer is idempotent for the benchmark.
        _dk = (round(r.price_per_unit_eur, 4),
               str(r.offer_date)[:10] if r.offer_date else None,
               (getattr(r, "supplier_name", None) or "").strip().lower())
        if _dk in entry["_seen"]:
            continue
        entry["_seen"].add(_dk)
        entry["samples"].append(
            (r.price_per_unit_eur, r.uid, _eff_dt.isoformat() if _eff_dt else None))

    out = {}
    for k, v in peers.items():
        samples = v["samples"]
        if not samples:
            continue
        # Sort ascending so [0] is the group min and [1] is the second-lowest
        # (used as prior-low when the current row IS the group min).
        samples.sort(key=lambda t: t[0])
        low_price, low_uid = samples[0][0], samples[0][1]
        second_low_price, second_low_uid = ((samples[1][0], samples[1][1])
                                            if len(samples) > 1 else (None, None))
        avg_price = sum(p for p, _, _ in samples) / len(samples)
        # Per-observation list (date-ordered) so the frontend can compute a
        # DATE-AWARE prior history for every offer: an offer's "XM Low" must only
        # reflect peers dated BEFORE it, never a later (future) sibling offer
        # (Samuel 2026-11-04 — the 24-Mar offer must not be the 16-Mar offer's
        # historical reference, and an offer must not count itself). The
        # whole-group aggregates below are retained for any roll-up caller.
        obs = sorted(
            [{"uid": u, "eur": round(p, 4), "date": d} for p, u, d in samples],
            key=lambda o: (o["date"] is None, o["date"] or ""),
        )
        out[k] = {
            "low_eur": round(low_price, 4),
            "low_uid": low_uid,
            # The 2nd lowest lets the frontend show a genuine PRIOR low when
            # the current row is itself the group minimum — otherwise a row
            # would show up as "12M Low = itself".
            "second_low_eur": round(second_low_price, 4) if second_low_price is not None else None,
            "second_low_uid": second_low_uid,
            "avg_eur": round(avg_price, 4),
            "samples": len(samples),
            "obs": obs,
            # True only when every row in this group has known incoterm AND
            # known location. Callers must downgrade "NEW XM LOW" and other
            # confident signals when this is False.
            "is_qualified": v["all_qualified"],
        }

    return {
        "window": window,
        "window_days": days,
        "since": cutoff.isoformat() if cutoff else None,
        # client §7 — the date the window is anchored to (the examined offer's
        # date when as_of was given, else today) so the scope is traceable.
        "anchored_to": anchor.isoformat(),
        "as_of": as_of or None,
        "peers": out,
        "peer_count": len(out),
    }


_RECORDS_SORT_KEYS = {
    "offer_date_desc", "offer_date_asc",
    "price_per_unit_eur_asc", "price_per_case_eur_asc",
    "supplier_asc", "created_at_desc",
}


@router.get("/records")
async def get_records(
    response: Response,
    skip: int = Query(0),
    limit: int = Query(24),
    source_file_id: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    category: Optional[str] = Query(None),
    sub_category: Optional[str] = Query(None),
    category_slug: Optional[str] = Query(None, description="wines_spirits | perfumes | cosmetics"),
    custom_status: Optional[str] = Query(None, description="T1 | T2 | __none__ (no customs status)"),
    supplier: Optional[str] = Query(None, description="exact supplier_name"),
    source_channel: Optional[str] = Query(None, description="mcp (integration offers only) | __direct__ (genuine email/WhatsApp/manual only)"),
    sort: Optional[str] = Query(None, description="offer_date_desc | offer_date_asc | price_per_unit_eur_asc | price_per_case_eur_asc | supplier_asc | created_at_desc"),
    db: Session = Depends(get_db),
):
    # The dashboard polls this endpoint after every ingest, backfill or
    # drawer edit and the trader expects to see the latest state on the
    # next load. No cache header means some browsers (notably Safari)
    # heuristically cache GETs for 10 minutes, so a post-backfill UPDATE
    # looks like it did not land until the next hard refresh. Force
    # no-store so the response is always fresh (Samuel 2026-10-27 —
    # flag text was correct in the DB but his browser kept serving the
    # pre-UPDATE JSON until a full cache clear).
    response.headers["Cache-Control"] = "no-store"
    # Same-file duplicate guard — only collapses TRUE extractor duplicates
    # (LLM sometimes emits the same line twice within a batch). A supplier
    # can legitimately list the same SKU multiple times in the same file
    # with a different price, quantity, incoterm, location, EAN, lot
    # reference or expiry — those are separate commercial lines and MUST
    # remain distinct offers. The fingerprint below includes every field
    # that could vary between two legitimate lines of the same SKU; if
    # every one of them matches, the row is a real duplicate.
    subquery = db.query(
        OfferItemDB.uid,
        func.row_number().over(
            partition_by=(
                # Product identity
                func.lower(func.coalesce(OfferItemDB.brand, '')),
                func.lower(func.coalesce(OfferItemDB.product_name, '')),
                func.coalesce(OfferItemDB.unit_volume_ml, 0),
                func.coalesce(OfferItemDB.units_per_case, 0),
                # Pack FORMAT: two distinct formats of one SKU at the same pack
                # count/price ("24 x 330ml" vs "4 x 6 x 330ml", both 24/case)
                # must BOTH stay visible, not collapse to one; a true re-statement
                # shares the identical format and still collapses (Samuel
                # 2026-11-22 Iron Gate / Carlsberg).
                func.lower(func.coalesce(OfferItemDB.packaging_raw, '')),
                # Supplier + source file
                func.coalesce(OfferItemDB.supplier_name, ''),
                OfferItemDB.source_file_id,
                # Commercial fields that can legitimately differ across
                # lots of the same SKU within one file:
                func.upper(func.coalesce(OfferItemDB.incoterm, '')),
                func.lower(func.coalesce(OfferItemDB.location, '')),
                func.coalesce(OfferItemDB.price_per_unit, 0),
                func.coalesce(OfferItemDB.price_per_case, 0),
                func.coalesce(OfferItemDB.currency, ''),
                func.coalesce(OfferItemDB.quantity_case, 0),
                # quantity_unit MUST be part of the fingerprint — "11 btls",
                # "11 cs" and "11 pallets" all have quantity_case=11 but
                # are completely different commercial lines.
                func.lower(func.coalesce(OfferItemDB.quantity_unit, '')),
                func.coalesce(OfferItemDB.ean_code, ''),
                func.coalesce(OfferItemDB.product_reference, ''),
                func.coalesce(OfferItemDB.valid_until, ''),
                func.coalesce(OfferItemDB.best_before_date, ''),
                func.coalesce(OfferItemDB.vintage, ''),
                func.coalesce(OfferItemDB.custom_status, ''),
                # offer_date + original-unit quantities MUST be in the display
                # fingerprint too, so it matches the ingest-time dedup key
                # (workers.processor._canon_key). Two lines of the same SKU at
                # the same price but a DIFFERENT offer date are distinct offers
                # (price history) and must both show — otherwise the table (30)
                # under-counts the stored rows (31) and disagrees with the
                # sidebar (client §3: QA01 vs QA02 collapsed).
                # offer_date is a DateTime column — no coalesce('') (type
                # mismatch). PARTITION BY already groups NULLs together.
                OfferItemDB.offer_date,
                func.coalesce(OfferItemDB.quantity_bottles, 0),
                func.coalesce(OfferItemDB.quantity_pallets, 0),
            ),
            order_by=[
                nulls_last(OfferItemDB.price_per_unit_eur.asc()),
                nulls_last(OfferItemDB.price_per_case_eur.asc()),
                OfferItemDB.created_at.desc()
            ]
        ).label("rn")
    )

    if source_file_id:
        subquery = subquery.filter(OfferItemDB.source_file_id == source_file_id)

    if search:
        text_terms, volume_ml, customs, units_per_case, vintage = _parse_search_tokens(search)
        # Volume token → exact ml match
        if volume_ml is not None:
            subquery = subquery.filter(OfferItemDB.unit_volume_ml == volume_ml)
        # Pack token (the "12x" of "12x70cl") → exact case-pack match.
        if units_per_case is not None:
            subquery = subquery.filter(OfferItemDB.units_per_case == units_per_case)
        # Year token → vintage match.
        if vintage is not None:
            subquery = subquery.filter(OfferItemDB.vintage == vintage)
        # Customs token (T1/T2) — match structured field OR product_name fallback
        # for rows where T1/T2 hasn't been backfilled into custom_status yet.
        if customs:
            subquery = subquery.filter(or_(
                OfferItemDB.custom_status == customs,
                OfferItemDB.product_name.ilike(f"%{customs}%"),
            ))
        # Remaining text terms — each must match a product-identity field
        # (apostrophe-folded; supplier_name excluded — see _term_match).
        for term in text_terms:
            subquery = subquery.filter(_term_match(term))

    if category:
        subquery = subquery.filter(OfferItemDB.category.ilike(category))

    if sub_category:
        subquery = subquery.filter(OfferItemDB.sub_category.ilike(sub_category))

    if category_slug:
        cslug = category_slug.lower().strip()
        if cslug == "__none__":
            # The "Other" pill: offers that fell outside the three trade
            # categories (no category_slug). Makes the 10-offer gap between
            # the pills and the total visible and reconcilable (Samuel #04).
            subquery = subquery.filter(or_(OfferItemDB.category_slug.is_(None),
                                           OfferItemDB.category_slug == ""))
        else:
            subquery = subquery.filter(OfferItemDB.category_slug == cslug)

    # Customs status + supplier are SERVER-side filters so they apply to the
    # whole dataset, not just the loaded page (fixes "T1/T2 filter returns
    # nothing without a search" and "clearing category drops the supplier").
    if custom_status:
        cs = custom_status.strip()
        if cs == "__none__":
            subquery = subquery.filter(or_(OfferItemDB.custom_status.is_(None),
                                           OfferItemDB.custom_status == ""))
        else:
            subquery = subquery.filter(OfferItemDB.custom_status == cs)

    if supplier:
        subquery = subquery.filter(OfferItemDB.supplier_name == supplier)

    # Integration / source filter: "mcp" (or a specific channel) shows only
    # connected-feed offers (e.g. Akay); "__direct__" shows only genuine
    # emailed/WhatsApp/manual offers (excludes integrations). Lets the dashboard
    # Integration dropdown isolate or hide integration data in the main view.
    if source_channel:
        sc = source_channel.strip()
        if sc == "__direct__":
            subquery = subquery.filter(or_(OfferItemDB.source_channel != "mcp",
                                           OfferItemDB.source_channel.is_(None)))
        else:
            subquery = subquery.filter(OfferItemDB.source_channel == sc)

    subquery = subquery.subquery()

    query = db.query(OfferItemDB).join(
        subquery, OfferItemDB.uid == subquery.c.uid
    ).filter(
        subquery.c.rn == 1
    )

    # Server-side sort (Samuel 2026-10-28 — "Oldest first" was returning
    # the latest page sorted locally, which only covered the first 100
    # loaded rows). Unknown sort keys fall back to created_at.desc.
    # For price sorts, push zero / null / needs_manual_review rows to
    # the tail together so an unusable €0 historical row cannot lead a
    # trusted lowest-price ranking.
    sort_key = sort if sort in _RECORDS_SORT_KEYS else None
    if sort_key == "offer_date_desc":
        query = query.order_by(nulls_last(OfferItemDB.offer_date.desc()),
                               OfferItemDB.created_at.desc())
    elif sort_key == "offer_date_asc":
        query = query.order_by(nulls_last(OfferItemDB.offer_date.asc()),
                               OfferItemDB.created_at.asc())
    elif sort_key in ("price_per_unit_eur_asc", "price_per_case_eur_asc"):
        _price_col = (OfferItemDB.price_per_unit_eur
                      if sort_key == "price_per_unit_eur_asc"
                      else OfferItemDB.price_per_case_eur)
        # "Unusable" = null / 0 / needs_manual_review → sort to the tail.
        _unusable = case(
            (OfferItemDB.needs_manual_review.is_(True), 1),
            (_price_col.is_(None), 1),
            (_price_col == 0, 1),
            else_=0,
        )
        query = query.order_by(_unusable.asc(),
                               nulls_last(_price_col.asc()),
                               OfferItemDB.created_at.desc())
    elif sort_key == "supplier_asc":
        query = query.order_by(nulls_last(func.lower(OfferItemDB.supplier_name).asc()),
                               OfferItemDB.created_at.desc())
    else:
        query = query.order_by(OfferItemDB.created_at.desc())

    total = query.count()
    rows = query.offset(skip).limit(limit).all()

    # Full-dataset facet lists (Samuel 2026-10-28 — the supplier dropdown
    # only showed "Balkan Luxury Supply" because it was built client-side
    # from the loaded page). Facets are built from the SAME filtered base
    # query (minus the dedup partition), so they reflect every supplier
    # whose rows match the user's current filter, not just the loaded 100.
    _facet_q = db.query(OfferItemDB)
    if source_file_id:
        _facet_q = _facet_q.filter(OfferItemDB.source_file_id == source_file_id)
    if category:
        _facet_q = _facet_q.filter(OfferItemDB.category.ilike(category))
    if sub_category:
        _facet_q = _facet_q.filter(OfferItemDB.sub_category.ilike(sub_category))
    if category_slug:
        cslug = category_slug.lower().strip()
        if cslug == "__none__":
            _facet_q = _facet_q.filter(or_(OfferItemDB.category_slug.is_(None),
                                           OfferItemDB.category_slug == ""))
        else:
            _facet_q = _facet_q.filter(OfferItemDB.category_slug == cslug)
    if custom_status:
        cs = custom_status.strip()
        if cs == "__none__":
            _facet_q = _facet_q.filter(or_(OfferItemDB.custom_status.is_(None),
                                           OfferItemDB.custom_status == ""))
        else:
            _facet_q = _facet_q.filter(OfferItemDB.custom_status == cs)
    # Deliberately NOT applying `supplier=` to the facet query so the user
    # still sees every other supplier available after selecting one.
    _distinct_suppliers = sorted({
        (s or "").strip()
        for (s,) in _facet_q.with_entities(OfferItemDB.supplier_name).distinct().all()
        if s
    })
    # Currency facet comes from the full filtered dataset too — the dashboard
    # used to build it client-side from the loaded 100 rows only, so a USD row
    # outside that page (Samuel: Moutai drawer shows USD, dropdown missing it)
    # never appeared in the filter. Mirrors the supplier-facet treatment above.
    _distinct_currencies = sorted({
        (c or "").strip()
        for (c,) in _facet_q.with_entities(OfferItemDB.currency).distinct().all()
        if c
    })

    # Cross-category EAN conflict detection (Samuel 2026-10-25). A valid GS1
    # EAN identifies a single physical product, so the same EAN appearing in
    # two or more `category_slug` values across the DB is a classification
    # inconsistency between source ingestions, not a different product.
    # Build the EAN → distinct-categories map ONCE across the whole table and
    # tag every row whose EAN is multi-category with a read-only flag. The
    # flag is informational only (dashboard surfaces it); no stored field,
    # no production data change. Scoped to EANs that pass GS1 validation.
    from core.normalization import ean_key
    from collections import defaultdict
    _ean_cats = defaultdict(set)
    for (ean, cat) in db.query(OfferItemDB.ean_code, OfferItemDB.category_slug).all():
        ek = ean_key(ean)
        if ek and cat:
            _ean_cats[ek].add(cat)
    _conflicts = {e: sorted(cs) for e, cs in _ean_cats.items() if len(cs) > 1}

    records = []
    for row in rows:
        d = row.to_dict()
        ek = ean_key(row.ean_code) if row.ean_code else ""
        if ek and ek in _conflicts:
            d["cross_category_ean_conflict"] = _conflicts[ek]
        records.append(d)
    return {
        "total": total,
        "skip": skip,
        "limit": limit,
        "records": records,
        "facets": {
            "supplier": _distinct_suppliers,
            "currency": _distinct_currencies,
        },
    }


@router.get("/best-prices")
async def get_best_prices(
    skip: int = Query(0),
    limit: int = Query(24),
    search: Optional[str] = Query(None),
    category: Optional[str] = Query(None),
    sub_category: Optional[str] = Query(None),
    category_slug: Optional[str] = Query(None, description="wines_spirits | perfumes | cosmetics"),
    db: Session = Depends(get_db),
):
    """
    Returns products that appear under multiple suppliers,
    showing all supplier offers side by side so buyers can compare.
    Grouped by: product_name + unit_volume_ml + category + sub_category + brand
    Only groups with 2+ distinct suppliers are returned.
    """
    from sqlalchemy import case, cast, String

    # Candidate universe: every priced offer. The 2+-supplier comparison gate
    # used to run in SQL on a RAW key — coalesce(EAN, lower(name)) + volume +
    # lower(category) + lower(brand). That raw key scattered ONE product across
    # separate buckets whenever two suppliers (or two LLM passes over the same
    # text) spelled the brand/name differently or left the free-form `category`
    # column null. Concretely (Samuel recon86): Ashmere 'Rowan' / 'Ferry Whisky
    # 700 ml 46%' with category=NULL and Northwick 'Rowan Ferry' / 'Whisky' with
    # category='Spirits' never landed in the same bucket, so each counted as a
    # single-supplier group and Best Prices showed only one supplier even though
    # BOTH rows share one sku_identity ('wines_spirits|rowan ferry whisky|…').
    # The genuine multi-supplier test now runs in Python on the NORMALISED
    # sku_identity roll-up below — the exact identity get_benchmarks already
    # groups on — so Best Prices and the benchmark agree on who competes with
    # whom. Grouping moved to Python; the SQL layer only strips unpriced rows.
    query = (
        db.query(OfferItemDB)
        # Zero / null EUR prices are not actionable and must not surface as
        # "€0.00" offers in Best Prices or its benchmark history (Samuel: the
        # Baileys €0.00 rows). They are flagged "Unusable: no price" elsewhere.
        .filter(OfferItemDB.price_per_unit_eur.isnot(None))
        .filter(OfferItemDB.price_per_unit_eur > 0)
    )

    if search:
        text_terms, volume_ml, customs, units_per_case, vintage = _parse_search_tokens(search)
        if volume_ml is not None:
            query = query.filter(OfferItemDB.unit_volume_ml == volume_ml)
        if units_per_case is not None:
            query = query.filter(OfferItemDB.units_per_case == units_per_case)
        if vintage is not None:
            query = query.filter(OfferItemDB.vintage == vintage)
        if customs:
            query = query.filter(or_(
                OfferItemDB.custom_status == customs,
                OfferItemDB.product_name.ilike(f"%{customs}%"),
            ))
        for term in text_terms:
            query = query.filter(_term_match(term))

    if category:
        query = query.filter(OfferItemDB.category.ilike(category))

    if sub_category:
        query = query.filter(OfferItemDB.sub_category.ilike(sub_category))

    if category_slug:
        query = query.filter(OfferItemDB.category_slug == category_slug.lower().strip())

    query = query.order_by(
        func.lower(func.coalesce(OfferItemDB.product_name, '')),
        func.coalesce(OfferItemDB.unit_volume_ml, 0),
        nulls_last(OfferItemDB.price_per_unit_eur.asc())
    )

    # Fetch ALL rows in the multi-supplier universe (bounded — only products
    # with 2+ suppliers qualify), then paginate at the GROUP level after the
    # sku/EAN roll-up below. Paginating rows here cut groups at page
    # boundaries, so "Load more" could land entirely inside already-shown
    # groups and appear to do nothing.
    rows = query.all()

    # ── Best Prices: two-level roll-up ───────────────────────────────
    # Level 1 (outer): sku_identity — gather all competing offers for the
    # same physical SKU so a buyer sees every option side by side.
    # Level 2 (inner): peer_group_id — determine the trusted Best Price
    # per commercial peer. Same SKU at EXW Rotterdam and DAP Paris shows
    # BOTH prices with their own trusted-best label; we never mash them
    # into a single "best" that mixes commercial terms.
    #
    # EAN reconciliation. sku_identity is attribute-only, so a supplier
    # who left EAN blank still merges with an EAN-bearing supplier of the
    # same product. Within an SKU group we then look at the distinct EANs
    # present:
    #   - 0 or 1 distinct EAN → clean merge (client's fallback rule).
    #   - ≥ 2 distinct EANs   → ean_conflict=True; buyer sees Needs Review.
    from collections import defaultdict
    from core.normalization import (
        sku_identity, ean_key, peer_group_id, peer_group_id_from_ean,
        is_peer_group_qualified,
    )

    sku_groups = defaultdict(list)
    for row in rows:
        sku = sku_identity(
            row.brand, row.product_name,
            unit_volume_ml=row.unit_volume_ml,
            units_per_case=row.units_per_case,
            alcohol_percent=row.alcohol_percent,
            vintage=row.vintage,
            # Phase 3 M1: perfume/cosmetics discriminators are part of the
            # attribute-only SKU key so EDT vs EDP, retail vs tester, 91 vs
            # 116 shades don't collapse into one SKU when EAN is missing on
            # either side. Same EAN across suppliers is reconciled in the
            # union-find pass below regardless of these values.
            category_slug=getattr(row, 'category_slug', None),
            perfume_format=getattr(row, 'perfume_format', None),
            retail_state=getattr(row, 'retail_state', None),
            gender=getattr(row, 'gender', None),
            shade=getattr(row, 'shade', None),
            product_type=getattr(row, 'product_type', None),
            size_weight_g=getattr(row, 'size_weight_g', None),
            range_name=getattr(row, 'range_name', None),
        )
        sku_groups[sku].append(row)

    # ── EAN-first reconciliation across attribute-differing sku_identity
    # buckets (Phase 3 M1, client requirement §5 + §4-attribute-conflict).
    # Same EAN + one side blank on gender/retail_state → merge (§5 fallback).
    # Same EAN + BOTH sides populated with different CRITICAL attribute
    # values (unit_volume_ml, perfume_format, retail_state, product_type)
    # → do NOT merge; those are material contradictions that shouldn't be
    # collapsed into one SKU without human review. Genuinely-different-EANs
    # rows stay split and surface the ean_conflict flag downstream.
    _CRITICAL_ATTRS = ("unit_volume_ml", "perfume_format", "retail_state",
                       "product_type", "shade", "size_weight_g")
    def _attr_conflict(a_row, b_row):
        for attr in _CRITICAL_ATTRS:
            av = getattr(a_row, attr, None)
            bv = getattr(b_row, attr, None)
            # Only a mismatch when BOTH sides are populated and differ.
            # Blank vs populated is not a conflict (client §5 fallback).
            if av not in (None, "", 0, 0.0) and bv not in (None, "", 0, 0.0):
                # numeric compare with a tiny epsilon for ml/g
                if isinstance(av, (int, float)) and isinstance(bv, (int, float)):
                    if abs(av - bv) > 0.5:
                        return attr, av, bv
                elif str(av).strip().lower() != str(bv).strip().lower():
                    return attr, av, bv
        return None

    parent = {k: k for k in sku_groups}
    def _find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    def _union(a, b):
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[ra] = rb
    ean_to_sku_keys = defaultdict(set)
    for sku_k, rows_in in sku_groups.items():
        for r in rows_in:
            ek = ean_key(r.ean_code)
            if ek:
                ean_to_sku_keys[ek].add(sku_k)
    ean_attribute_conflicts = {}  # sku_key → list of (ean, attr, va, vb) rejected unions
    # Deterministic iteration: Python sets are unordered, so converting a set
    # to list produces a run-to-run shuffle of which key becomes the union root.
    # That shuffled the Best Prices group order across API calls, so paginating
    # with ?skip=24 on the second call could return groups already shown on
    # ?skip=0 (Samuel: "after Load more the first 24 groups appeared again").
    # Sort both the outer EAN iteration and the inner sku-key list so the
    # union-find root — and therefore the merged group order — is stable.
    for ek in sorted(ean_to_sku_keys.keys()):
        ks = sorted(ean_to_sku_keys[ek])
        base = ks[0]
        base_rep = sku_groups[base][0]  # exemplar row
        for i in range(1, len(ks)):
            other_rep = sku_groups[ks[i]][0]
            conflict = _attr_conflict(base_rep, other_rep)
            if conflict:
                attr, va, vb = conflict
                # Do not union — record the conflict for downstream flagging.
                ean_attribute_conflicts.setdefault(base, []).append(
                    {"ean": ek, "attribute": attr, "values": [va, vb]}
                )
                ean_attribute_conflicts.setdefault(ks[i], []).append(
                    {"ean": ek, "attribute": attr, "values": [va, vb]}
                )
            else:
                _union(base, ks[i])
    merged_groups = defaultdict(list)
    merged_attribute_conflicts = defaultdict(list)
    for sku_k, rows_in in sku_groups.items():
        root = _find(sku_k)
        merged_groups[root].extend(rows_in)
        if sku_k in ean_attribute_conflicts:
            merged_attribute_conflicts[root].extend(ean_attribute_conflicts[sku_k])
    sku_groups = merged_groups

    grouped_list = []
    for sku_key, rows_in in sku_groups.items():
        # EAN reconciliation across the SKU cluster
        distinct_eans = {ean_key(r.ean_code) for r in rows_in}
        known_eans = sorted(e for e in distinct_eans if e)
        ean_conflict = len(known_eans) > 1

        # Sub-group by commercial peer for trusted-best-per-peer.
        # EAN-primary, exactly like get_benchmarks: two rows with the same
        # valid EAN + incoterm + location are ONE peer no matter how each
        # supplier spelled the product name ("Angel Fantasm" vs "Angel
        # Fantasm Tester"). Without this they split into two one-supplier
        # peer groups even though the SKU card shows both suppliers (Samuel:
        # Mugler EAN 3614274085518). Falls back to the attribute peer key
        # when no valid EAN is present.
        peer_buckets = defaultdict(list)
        for r in rows_in:
            pg = peer_group_id_from_ean(r.ean_code, r.incoterm, r.location, r.custom_status, r.perfume_format, r.retail_state) or peer_group_id(
                r.brand, r.product_name,
                unit_volume_ml=r.unit_volume_ml,
                units_per_case=r.units_per_case,
                incoterm=r.incoterm, location=r.location,
                alcohol_percent=r.alcohol_percent, vintage=r.vintage,
                ean_code=r.ean_code, custom_status=r.custom_status,
            )
            peer_buckets[pg].append(r)

        peers = []
        # SKU-level headline: "lowest QUALIFIED nominal price". Precision
        # matters here — this is the min across peer groups whose commercial
        # terms are known (is_peer_group_qualified). An unqualified offer
        # at a lower raw price is intentionally EXCLUDED, so the label
        # reads "lowest qualified nominal" rather than "lowest nominal"
        # (there could be a lower unqualified offer sitting in the data).
        # It is NOT "Trusted Best Price": €20 EXW Rotterdam and €21 DAP
        # Paris still can't be traded against each other without freight /
        # landed-cost normalisation. Each peer group has its own trusted
        # best; the SKU-level number is nominal-only and clearly labelled.
        today_str = datetime.utcnow().strftime('%Y-%m-%d')
        lowest_qualified_nominal_price = None
        lowest_qualified_nominal_peer = None
        lowest_qualified_nominal_date = None
        # recon126 (Samuel pt1): detect per-bottle prices mis-divided as if
        # per-case across the WHOLE SKU group, not per commercial peer. The two
        # Clase Azul Reposado rows (€20.17 and €128.58) sit in different peer
        # buckets — one carries T1 customs — so a per-peer comparison sees only
        # one offer each and cannot spot the 6× (= pack) gap. The consensus that
        # reveals a basis error lives at the SKU level, and a 6× price gap on the
        # same bottle is never explained by incoterm/customs, so comparing across
        # the SKU group is sound for this signal. Rows named here are excluded
        # from every peer's trusted headline below and annotated on their offer.
        _basis_bad = _basis_error_uids(rows_in)
        for pg_key, pg_rows in peer_buckets.items():
            pg_sorted = sorted(pg_rows, key=lambda r: r.price_per_unit_eur or float('inf'))
            head = pg_sorted[0]
            qualified = all(
                is_peer_group_qualified(r.incoterm, r.location) for r in pg_rows
            )
            def _is_expired(r):
                vu = r.valid_until
                if not vu:
                    return False
                vu_str = str(vu)[:10]
                return vu_str < today_str
            def _offer_dict(r):
                d = r.to_dict()
                d['is_expired'] = _is_expired(r)
                # A row is actionable when it can be traded today. Mirrors the
                # eligibility used by alerts (api/alerts._is_commercially_
                # eligible) and the best_price_eur winner selection above so
                # the dashboard "Actionable current" bucket, the alerts, and
                # the headline all agree on one truth. A row that is undated
                # (offer_date NULL), needs manual review, has no positive
                # price, or has expired is relegated to Benchmark history even
                # when its received date is recent.
                # Age gate: the UI section header promises
                # "Actionable current (≤ 60 days)". A row older than that
                # must not land in the actionable bucket, even when its
                # valid_until happens to be null or still in the future —
                # Samuel reported Elixe Market / FBC Hennessy 1L offers
                # from 8 months ago showing up as BEST (current). The age
                # is measured from offer_date so that the backend truth
                # matches the label the operator reads.
                _age_days = None
                if r.offer_date is not None:
                    try:
                        _age_days = (datetime.utcnow() - r.offer_date).days
                    except (TypeError, ValueError):
                        _age_days = None
                d['is_actionable'] = bool(
                    r.offer_date is not None
                    and _age_days is not None
                    and _age_days <= 60
                    and not _is_expired(r)
                    and not getattr(r, 'needs_manual_review', False)
                    and r.price_per_unit_eur is not None
                    and r.price_per_unit_eur > 0
                    # R-07: an offer the supplier themselves announced as
                    # replaced ("New supplier offer replaces our earlier
                    # A01 price") is HISTORY, not an actionable current
                    # price. The drawer still shows the full row and the
                    # replacement chain.
                    and not getattr(r, 'superseded_by_uid', None)
                )
                # Implausible pack guard: a full-size perfume/cosmetic does not
                # come in a case of hundreds. A mis-extracted units_per_case
                # (e.g. 380) produced absurd case prices (€12,730). Treat such a
                # row as loose for display — no case price, no case pack.
                try:
                    _upc = float(d.get('units_per_case')) if d.get('units_per_case') is not None else None
                except (TypeError, ValueError):
                    _upc = None
                try:
                    _pce = float(d.get('price_per_case_eur')) if d.get('price_per_case_eur') is not None else None
                except (TypeError, ValueError):
                    _pce = None
                if (d.get('category_slug') in ('perfumes', 'cosmetics')
                        and ((_upc is not None and _upc > 60)
                             or (_pce is not None and _pce > 2000))):
                    d['price_per_case'] = None
                    d['price_per_case_eur'] = None
                    d['units_per_case'] = None
                # recon126 pt1: surface a mis-divided per-bottle price so the
                # drawer shows it as under review and never as a live quote.
                if r.uid in _basis_bad:
                    d['needs_manual_review'] = True
                    d['is_actionable'] = False
                    d['basis_error'] = True
                    _efl = list(d.get('error_flags') or [])
                    _why = ("price basis error — this per-bottle price is ~1/pack "
                            "of what the same product costs from other suppliers, "
                            "so the quoted figure was a bottle price mislabelled as "
                            "a case price; excluded from the best-price comparison "
                            "until the basis is confirmed")
                    if _why not in _efl:
                        _efl.append(_why)
                    d['error_flags'] = _efl
                return d
            offers_with_flag = [_offer_dict(r) for r in pg_sorted]
            # Best price: prefer non-expired AND non-review offers for the
            # trusted headline. A needs_manual_review row (e.g. the ALCODIS
            # VSOP €3.33 anomaly) must never become the trusted best — it
            # still renders in the offer list with its REVIEW badge, it just
            # cannot set the peer's best_price_eur or the SKU headline.
            # Mirror the ≤60-day actionable gate on BEST-winner selection
            # so the "BEST (current)" badge cannot land on a months-old
            # row with an open-ended validity window.
            def _within_actionable_window(r):
                if r.offer_date is None:
                    return False
                try:
                    return (datetime.utcnow() - r.offer_date).days <= 60
                except (TypeError, ValueError):
                    return False
            active_rows = [r for r in pg_sorted
                           if not _is_expired(r)
                           and not r.needs_manual_review
                           and not getattr(r, 'superseded_by_uid', None)
                           # A row whose seller is unidentified ("Not Found")
                           # is not quotable and must never be the trusted best
                           # (Samuel recon86: the Moor "Not Found" €12 row was
                           # the only unflagged row and so won the headline).
                           and not _is_unidentified_supplier(r)
                           # recon126 pt1: a per-bottle price mis-divided as a
                           # case price (~1/pack of its peers) is not a real
                           # unit price and must not set the headline.
                           and r.uid not in _basis_bad
                           and _within_actionable_window(r)]
            # Historical fallback — rows that would be eligible if not for
            # the ≤60-day actionable window. Used so a peer whose only
            # offers are stale still carries a headline reference price
            # (marked historical downstream); the "BEST (current)" badge
            # in the UI stays off because it keys on each offer's
            # is_actionable flag, not on best_row.
            historical_rows = [r for r in pg_sorted
                               if not _is_expired(r)
                               and not r.needs_manual_review
                               and not getattr(r, 'superseded_by_uid', None)
                               and not _is_unidentified_supplier(r)
                               and r.uid not in _basis_bad]
            # Ultimate display fallback still prefers a row with a named seller
            # over an unidentified one, so best_supplier can only read
            # "Not Found" for a peer that has no identifiable seller at all.
            # recon126 pt1: a basis-error row is preferred last, so a peer with
            # any clean row never displays the mis-divided price as its best.
            _resolved_sorted = [r for r in pg_sorted
                                if not _is_unidentified_supplier(r)
                                and r.uid not in _basis_bad]
            best_row = (active_rows[0] if active_rows
                        else historical_rows[0] if historical_rows
                        else _resolved_sorted[0] if _resolved_sorted
                        else pg_sorted[0])
            entry = {
                "peer_group_id": pg_key,
                "incoterm": head.incoterm,
                "location": head.location,
                "is_qualified": qualified,
                "has_active_offers": len(active_rows) > 0,
                # R10 (Samuel 2026-12-09): a GREEN headline must be backed by an
                # identifiable ACTIVE offer. When every offer in the peer is
                # expired/ineligible, best_row falls through to an expired row —
                # flag it so the UI shows "No current offer" and labels the price
                # historical instead of a live green quote (the €0.47 Ashmere Quay
                # headline whose six entries were all EXPIRED).
                # recon126 (Samuel pt6): "current" must mean an ACTIVE offer
                # inside the ≤60-day actionable window. A peer whose only eligible
                # rows are historical (not expired, but older than the window)
                # previously reported has_current_offer=true, so the dashboard
                # showed a stale price as a live quote. Key off active_rows only;
                # the historical headline still renders, flagged as historical.
                "has_current_offer": bool(active_rows),
                "best_is_expired": bool(_is_expired(best_row)),
                "supplier_count": len({_canonical_supplier(r.supplier_name or r.sender_email or '')
                                       for r in pg_rows
                                       if not _is_unidentified_supplier(r)}),
                "best_price_eur": best_row.price_per_unit_eur,
                "best_uid": best_row.uid,
                "best_supplier": _canonical_supplier(best_row.supplier_name),
                "offers": offers_with_flag,
            }
            peers.append(entry)
            # Headline uses the peer's best candidate (active-first, else
            # historical). headline_age_days + headline_is_stale downstream
            # mark the headline when it is drawn from an old offer.
            headline_candidate = best_row if (active_rows or historical_rows) else None
            if (qualified and headline_candidate is not None
                    and headline_candidate.price_per_unit_eur is not None):
                if lowest_qualified_nominal_price is None or headline_candidate.price_per_unit_eur < lowest_qualified_nominal_price:
                    lowest_qualified_nominal_price = headline_candidate.price_per_unit_eur
                    lowest_qualified_nominal_peer = pg_key
                    lowest_qualified_nominal_date = headline_candidate.offer_date

        # Sort peers: qualified first, then by best price ascending.
        peers.sort(key=lambda p: (not p["is_qualified"],
                                  p["best_price_eur"] or float('inf')))

        head_row = rows_in[0]
        # Distinct IDENTIFIED sellers only — an affirmatively-unidentified
        # ("Not Found") row does not make a product "multi-supplier". This both
        # de-pollutes the count and drives the 2+-supplier comparison gate
        # applied after the roll-up (Samuel recon86). An absent supplier keeps
        # its legacy '' bucketing. recon128 pt3: fold known aliases (BLS =
        # Balkan Luxury Supply Ltd.) so one seller under two names is not counted
        # as a cross-supplier comparison.
        supplier_count = len({_canonical_supplier(r.supplier_name or r.sender_email or '')
                              for r in rows_in
                              if not _is_unidentified_supplier(r)})

        # EAN conflict rule: when two suppliers disagree on the EAN for
        # the same-attribute SKU, we DO NOT surface a SKU-level headline
        # at all. Per-peer trusted bests continue to render inside the
        # card, but the cross-peer comparison is disabled until the
        # conflict is resolved (client's rule).
        if ean_conflict:
            lowest_qualified_nominal_price = None
            lowest_qualified_nominal_peer = None

        # Same-EAN attribute-conflict rule (client §4): when the same EAN
        # appears with a materially different critical attribute (volume,
        # perfume_format, retail_state, product_type, shade, size_weight_g),
        # we did NOT union the sku_identity clusters upstream, but we still
        # want the UI to render both under the same product name with a
        # visible "Needs Review — same EAN, conflicting attributes" flag
        # and no trusted Best Price until the conflict is resolved.
        ean_attr_conflicts = merged_attribute_conflicts.get(sku_key, [])
        if ean_attr_conflicts:
            lowest_qualified_nominal_price = None
            lowest_qualified_nominal_peer = None
            lowest_qualified_nominal_date = None

        # Freshness of the headline. A "lowest nominal" drawn from a months-old
        # offer must not read like a live quote (Samuel: Hennessy VS headline
        # was €24.77 from 7-month-old EXW offers while the current DAP offer
        # sat in its own peer). Expose the headline offer's date and a stale
        # flag (> 120 days) so the UI can mark it "historical".
        headline_age_days = None
        headline_is_stale = False
        if lowest_qualified_nominal_date:
            try:
                _d = lowest_qualified_nominal_date
                if isinstance(_d, str):
                    _d = datetime.fromisoformat(_d.replace('Z', '')[:19]) if 'T' in _d else datetime.strptime(_d[:10], '%Y-%m-%d')
                headline_age_days = (datetime.utcnow() - _d).days
                headline_is_stale = headline_age_days is not None and headline_age_days > 120
            except (ValueError, TypeError):
                headline_age_days = None

        grouped_list.append({
            "sku_identity": sku_key,
            "brand": head_row.brand,
            "product_name": head_row.product_name,
            "category": head_row.category,
            "sub_category": head_row.sub_category,
            "unit_volume_ml": head_row.unit_volume_ml,
            "units_per_case": head_row.units_per_case,
            "known_eans": known_eans,
            "ean_conflict": ean_conflict,
            "ean_attribute_conflicts": ean_attr_conflicts,
            "supplier_count": supplier_count,
            "peer_count": len(peers),
            # Nominal, cross-peer headline. Not a trusted trading signal —
            # it does not correct for freight or terms, and it stays null
            # when peer groups have unknown terms, the SKU has an EAN
            # conflict, OR a same-EAN attribute conflict is unresolved.
            "lowest_qualified_nominal_price_eur": lowest_qualified_nominal_price,
            "lowest_qualified_nominal_peer_id": lowest_qualified_nominal_peer,
            # Headline freshness (Samuel #07): date the headline price comes
            # from, its age in days, and whether it is stale (> 120 days). The
            # dashboard shows an "as of <date> · historical" tag when stale.
            "lowest_qualified_nominal_offer_date": (
                lowest_qualified_nominal_date.isoformat()
                if hasattr(lowest_qualified_nominal_date, 'isoformat')
                else lowest_qualified_nominal_date),
            "headline_age_days": headline_age_days,
            "headline_is_stale": headline_is_stale,
            "peers": peers,
        })

    # Multi-supplier comparison gate, now applied AFTER the normalised roll-up
    # instead of before it in SQL: keep only products with 2+ distinct resolved
    # sellers. A product that is really single-supplier — or whose only "second
    # supplier" was an unattributed row — correctly drops out here, while two
    # suppliers who spelled the same product differently (Rowan: Ashmere vs
    # Northwick) are now reconciled by sku_identity first and kept (recon86).
    grouped_list = [g for g in grouped_list if g["supplier_count"] >= 2]

    # Final stable sort so ?skip=0 and ?skip=24 slice a consistent order
    # across calls — defaultdict iteration preserves insertion order, but the
    # upstream union-find root selection was non-deterministic; this is the
    # second layer of defence on top of the sorted-ks fix above.
    grouped_list.sort(key=lambda g: (
        (g.get("brand") or "").lower(),
        (g.get("product_name") or "").lower(),
        g.get("unit_volume_ml") or 0,
        g.get("sku_identity") or "",
    ))

    return {
        "total": len(grouped_list),          # real comparable-GROUP count
        "skip": skip,
        "limit": limit,
        "groups": grouped_list[skip:skip + limit],   # paginate groups, not rows
    }