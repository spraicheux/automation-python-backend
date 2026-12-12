"""core/akay_mcp.py — pull live trade offers from Akay's MCP feed.

Akay Ireland Ltd publish their full trade catalogue as a read-only MCP server
(`https://mcp.akay.ie/mcp`). The offers are already STRUCTURED (brand, pack,
price per unit/case, currency, incoterm, location, duty status, stock), so they
map straight into OfferItemDB rows with NO LLM step and $0 AI cost.

This module is the validated method (see scratchpad METHOD.md, proven live
2026-12-11). It does three things and nothing with side effects by default:

    client = AkayMCPClient(); client.initialize()
    for offer in client.iter_offers():        # raw feed dicts
        row = map_akay_offer(offer)            # OfferItemDB-shaped dict

    summary = sync_akay(dry_run=True)          # pull+map+report, writes nothing

SAFETY / AUTHORISATION:
  * The alcohol catalogue (spirits/wine/champagne/beer/cider) is withheld by
    Akay until `confirm_age_and_trade` is sent. That is a state-asserting
    external call, so `include_alcohol` is OFF by default and must be turned on
    explicitly by the operator.
  * `sync_akay` is DRY-RUN by default and is NOT scheduled anywhere. Writing to
    the database requires `dry_run=False` AND `confirm_write=True`.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import ssl
import urllib.error
import urllib.request
from typing import Any, Dict, Iterator, List, Optional

logger = logging.getLogger(__name__)

ENDPOINT = "https://mcp.akay.ie/mcp"
PROTOCOL_VERSION = "2024-11-05"
SUPPLIER_NAME = "Akay Ireland Ltd"
SOURCE_CHANNEL = "mcp"
SOURCE_TYPE = "akay-mcp-feed"

# framework Python ships no CA bundle → verify with certifi (never disabled)
try:  # pragma: no cover - environment dependent
    import certifi
    _SSL_CTX = ssl.create_default_context(cafile=certifi.where())
except Exception:  # pragma: no cover
    _SSL_CTX = ssl.create_default_context()


# ─────────────────────────── MCP transport ────────────────────────────────

class AkayMCPError(RuntimeError):
    pass


class AkayMCPClient:
    """Minimal streamable-HTTP MCP client (no SDK dependency)."""

    def __init__(self, endpoint: str = ENDPOINT, timeout: int = 60):
        self.endpoint = endpoint
        self.timeout = timeout
        self.session_id: Optional[str] = None
        self._id = 0
        self._alcohol_confirmed = False

    # -- low level ----------------------------------------------------------
    def _next_id(self) -> int:
        self._id += 1
        return self._id

    def _post(self, body: Dict[str, Any], notify: bool = False):
        data = json.dumps(body).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        req = urllib.request.Request(self.endpoint, data=data, headers=headers, method="POST")
        try:
            resp = urllib.request.urlopen(req, timeout=self.timeout, context=_SSL_CTX)
        except urllib.error.HTTPError as e:  # pragma: no cover
            raise AkayMCPError(f"HTTP {e.code}: {e.read().decode('utf-8', 'ignore')[:400]}")
        except urllib.error.URLError as e:  # pragma: no cover
            raise AkayMCPError(f"connection error: {e}")
        sid = resp.headers.get("Mcp-Session-Id")
        if sid:
            self.session_id = sid
        raw = resp.read().decode("utf-8", "ignore")
        if notify:
            return None
        return self._parse_body(raw)

    @staticmethod
    def _parse_body(raw: str):
        """Handle both application/json and text/event-stream (SSE) bodies."""
        raw = (raw or "").strip()
        if not raw:
            return None
        if raw[:1] in "{[":
            return json.loads(raw)
        chunks = [ln[5:].strip() for ln in raw.splitlines() if ln.strip().startswith("data:")]
        return json.loads("".join(chunks) if chunks else raw)

    # -- handshake ----------------------------------------------------------
    def initialize(self) -> Dict[str, Any]:
        res = self._post({
            "jsonrpc": "2.0", "id": self._next_id(), "method": "initialize",
            "params": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "loxo-offer-intelligence", "version": "1.0.0"},
            },
        })
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"}, notify=True)
        return res or {}

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None):
        res = self._post({
            "jsonrpc": "2.0", "id": self._next_id(), "method": "tools/call",
            "params": {"name": name, "arguments": arguments or {}},
        })
        if res and "error" in res:
            raise AkayMCPError(f"tool {name}: {json.dumps(res['error'])[:400]}")
        return res

    @staticmethod
    def _tool_payload(res):
        if not res or "result" not in res:
            return None
        r = res["result"]
        if isinstance(r, dict) and r.get("structuredContent") is not None:
            return r["structuredContent"]
        for block in (r.get("content") or []):
            if block.get("type") == "text":
                try:
                    return json.loads(block.get("text", ""))
                except Exception:
                    return block.get("text")
        return r

    # -- trade/age gate (explicit, operator-authorised only) ----------------
    def confirm_age_and_trade(self, *, country: str,
                              of_legal_age: bool = True,
                              buying_for_business: bool = True) -> Dict[str, Any]:
        """Unlock the alcohol catalogue. STATE-ASSERTING external call — only
        invoke when the operator has authorised asserting legal-age + business
        trade to Akay for a specific country."""
        res = self.call_tool("confirm_age_and_trade", {
            "of_legal_age": of_legal_age,
            "buying_for_business": buying_for_business,
            "country": country,
        })
        self._alcohol_confirmed = True
        return self._tool_payload(res) or {}

    # -- paged pull ---------------------------------------------------------
    MAX_PAGE_SIZE = 25  # Akay rejects page_size > 25 with a validation error

    def search_offers(self, *, page: int = 1, page_size: int = 25,
                      **filters) -> Dict[str, Any]:
        args = {"page": page, "page_size": min(max(1, page_size), self.MAX_PAGE_SIZE)}
        args.update({k: v for k, v in filters.items() if v is not None})
        payload = self._tool_payload(self.call_tool("search_offers", args))
        if payload is None:
            return {}
        if not isinstance(payload, dict):
            # Akay returned an error/notice as a text block (e.g. a validation
            # message) rather than the structured result — surface it clearly
            # instead of crashing on .get downstream.
            raise AkayMCPError(f"search_offers error: {str(payload)[:200]}")
        return payload

    def iter_offers(self, *, page_size: int = 25, max_offers: Optional[int] = None,
                    **filters) -> Iterator[Dict[str, Any]]:
        """Yield raw offer dicts across all pages of a search."""
        page = 1
        seen = 0
        while True:
            payload = self.search_offers(page=page, page_size=page_size, **filters)
            results = _extract_results(payload)
            if not results:
                break
            for o in results:
                yield o
                seen += 1
                if max_offers and seen >= max_offers:
                    return
            pages = payload.get("pages") or 0
            if page >= pages:
                break
            page += 1


def _extract_results(payload) -> List[Dict[str, Any]]:
    if isinstance(payload, dict):
        for k in ("results", "offers", "items", "data"):
            if isinstance(payload.get(k), list):
                return payload[k]
    return []


# ─────────────────────── deterministic field map ──────────────────────────

_PALLET_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:full\s*)?pallet", re.I)
_CASE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:cases?|cs|cartons?)\b", re.I)


def _num(v) -> Optional[float]:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().replace(",", "")
    try:
        return float(s)
    except Exception:
        return None


def _first(o: Dict[str, Any], *keys):
    for k in keys:
        v = o.get(k)
        if v not in (None, "", []):
            return v
    return None


def akay_uid(offer_id: Optional[str]) -> str:
    """Stable uid (<=64 chars) so a re-sync upserts the same row, not a dup."""
    oid = (offer_id or "").strip() or "unknown"
    base = f"akay_{oid}"
    if len(base) <= 64:
        return base
    return "akay_" + hashlib.sha1(oid.encode("utf-8")).hexdigest()[:40]


def _moq_fields(o: Dict[str, Any]) -> Dict[str, Any]:
    raw = _first(o, "moq", "min_order_qty", "minimum_order")
    out: Dict[str, Any] = {}
    if raw is None:
        return out
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        out["moq_cases"] = float(raw)
        return out
    s = str(raw).strip()
    out["moq_text"] = s
    mp = _PALLET_RE.search(s)
    mc = _CASE_RE.search(s)
    if mp:
        out["moq_pallets"] = float(mp.group(1))
    elif mc:
        out["moq_cases"] = float(mc.group(1))
    return out


# Akay top-level category → LOXO category_slug (feeds the dashboard category
# filter + sku identity). Akay FMCG (toiletries/grocery/confectionery/household)
# has no LOXO slug → left null (still shown by its human `category` label).
_CAT_SLUG = {
    "spirits": "wines_spirits", "wine": "wines_spirits", "wines": "wines_spirits",
    "champagne": "wines_spirits", "beer": "wines_spirits", "cider": "wines_spirits",
    "sparkling": "wines_spirits", "liqueur": "wines_spirits", "liqueurs": "wines_spirits",
    "perfume": "perfumes", "perfumes": "perfumes", "fragrance": "perfumes",
    "fragrances": "perfumes", "eau de toilette": "perfumes", "eau de parfum": "perfumes",
    "cosmetics": "cosmetics", "cosmetic": "cosmetics", "makeup": "cosmetics",
    "make-up": "cosmetics", "skincare": "cosmetics", "skin care": "cosmetics",
}


def akay_category_slug(category: Optional[str], name: Optional[str] = None) -> Optional[str]:
    """Deterministic LOXO slug from Akay's category (or a name hint)."""
    c = (category or "").strip().lower()
    if c in _CAT_SLUG:
        return _CAT_SLUG[c]
    blob = f"{c} {(name or '').lower()}"
    for kw, slug in _CAT_SLUG.items():
        if kw in blob:
            return slug
    return None


def map_akay_offer(o: Dict[str, Any]) -> Dict[str, Any]:
    """Map ONE raw Akay offer dict to an OfferItemDB-shaped dict.

    Deterministic, tolerant of the per-category key differences in the feed.
    No LLM. Currency stays native here; call `_normalize_currency_and_prices`
    (the existing pipeline step) before persisting so EUR fields + FX are set.
    """
    offer_id = _first(o, "offer_id", "id", "sku", "reference")
    name = _first(o, "name", "product_name", "title", "description")
    row: Dict[str, Any] = {
        "uid": akay_uid(offer_id),
        "product_name": name,
        "product_name_raw": name,
        "brand": _first(o, "brand", "manufacturer"),
        "category": _first(o, "category"),
        "sub_category": _first(o, "sub_category", "subcategory"),
        "ean_code": _first(o, "ean", "ean_code", "barcode", "gtin"),
        "unit_volume_ml": _num(_first(o, "unit_volume_ml", "volume_ml", "size_ml")),
        "units_per_case": _num(_first(o, "pack", "units_per_case", "pack_size", "case_size")),
        "currency": _first(o, "currency", "ccy"),
        "price_per_unit": _num(_first(o, "price_per_unit", "unit_price")),
        "price_per_case": _num(_first(o, "price_per_case", "case_price")),
        "incoterm": _first(o, "incoterm", "incoterms", "delivery_terms"),
        "location": _first(o, "location", "warehouse", "stock_location"),
        "origin_country": _first(o, "origin", "origin_country", "country_of_origin"),
        "alcohol_percent": _num(_first(o, "abv", "alcohol", "alcohol_percent")),
        "category_slug": akay_category_slug(_first(o, "category"), name),
        # T1/T2 duty status IS part of LOXO peer identity → custom_status
        "custom_status": _first(o, "duty_status", "duty"),
        "quantity_case": _num(_first(o, "stock_cases", "stock", "available_qty", "quantity")),
        "product_reference": offer_id,
        "supplier_reference": offer_id,
        "supplier_name": SUPPLIER_NAME,
        "supplier_country": "Ireland",
        "source_channel": SOURCE_CHANNEL,
        "source_type": SOURCE_TYPE,
        "source_message_id": offer_id,
        "source_filename": f"akay-mcp:{offer_id}" if offer_id else None,
    }
    if row["quantity_case"] is not None:
        row["quantity_unit"] = "cases"
    row.update(_moq_fields(o))

    cond = []
    for label, key in (("stock", "stock_status"), ("price basis", "price_basis"),
                       ("price status", "price_status"), ("source", "url")):
        if o.get(key):
            cond.append(f"{label}: {o[key]}")
    if cond:
        row["commercial_conditions"] = " | ".join(cond)

    # soft listings (Enquire / indicative) are not firm live offers → flag so
    # they stay out of the Best Prices headline (same rule as any uncertain row)
    stock = (o.get("stock_status") or "").lower()
    pstat = (o.get("price_status") or "").lower()
    if (stock and "in stock" not in stock) or pstat == "indicative":
        row["needs_manual_review"] = True
        row["error_flags"] = ["Akay listing not firm (confirm via Instant Quote)"]

    return {k: v for k, v in row.items() if v not in (None, "", [])}


# ──────────────────────── integration identity ────────────────────────────
# Every Akay row + its container source_file is prefixed "akay-mcp:" so the
# WHOLE integration deletes cleanly with one pattern and never touches genuine
# supplier data: purge-by-filename pattern = "akay-mcp:%".
PURGE_PATTERN = "akay-mcp:%"


def _container_filename(slug: Optional[str]) -> str:
    return f"akay-mcp:cat:{slug or 'other'}"


# OfferItemDB columns we populate from a mapped Akay row (upsert allow-list).
_ROW_COLS = (
    "product_name", "product_name_raw", "brand", "category", "sub_category",
    "category_slug", "ean_code", "unit_volume_ml", "units_per_case",
    "currency", "price_per_unit", "price_per_unit_eur", "price_per_case",
    "price_per_case_eur", "fx_rate", "fx_date", "fx_source",
    "incoterm", "location", "origin_country", "alcohol_percent",
    "custom_status", "quantity_case", "quantity_unit",
    "moq_cases", "moq_pallets", "moq_text",
    "product_reference", "supplier_reference", "supplier_name",
    "supplier_country", "source_channel", "source_type",
    "source_message_id", "source_filename", "commercial_conditions",
    "needs_manual_review", "document_date", "date_received",
)


def persist_akay_offers(rows: List[Dict[str, Any]], *, feed_date=None,
                        batch: int = 500) -> Dict[str, Any]:
    """Upsert mapped Akay rows into the DB (server-side). Idempotent by uid.

    One container SourceFileDB per category keeps the normal Source Files view
    tidy while every row carries its own `akay-mcp:<id>` for provenance + the
    one-pattern purge. Reuses the pipeline FX/EUR step. Commits in batches.
    """
    import json as _json
    from datetime import datetime as _dt
    import uuid as _uuid
    from core.database import get_session_factory
    from models.offer_item import OfferItemDB
    from models.source_file import SourceFileDB
    from workers.processor import _normalize_currency_and_prices

    now = _dt.utcnow()
    db = get_session_factory()()
    containers: Dict[str, Any] = {}
    written = updated = 0

    def container_for(slug, cat_label):
        key = slug or "other"
        if key in containers:
            return containers[key]
        fname = _container_filename(slug)
        sf = db.query(SourceFileDB).filter(SourceFileDB.source_filename == fname).first()
        if not sf:
            sf = SourceFileDB(
                id=str(_uuid.uuid4()), job_id=f"akay-{key}", source_filename=fname,
                supplier_name=SUPPLIER_NAME, source_channel=SOURCE_CHANNEL,
                source_message_id="akay-mcp-feed", product_count=0,
                source_text=f"Akay Ireland Ltd — live MCP trade feed ({cat_label or key}). "
                            f"Source: mcp.akay.ie. Pulled {now.isoformat()}Z.",
            )
            db.add(sf)
            db.flush()
        containers[key] = sf
        return sf

    try:
        for i, r in enumerate(rows, 1):
            try:
                r = _normalize_currency_and_prices(dict(r))  # sets *_eur + fx
                if feed_date:
                    r["document_date"] = feed_date
                r["date_received"] = now
                sf = container_for(r.get("category_slug"), r.get("category"))
                vals = {c: r.get(c) for c in _ROW_COLS if c in r}
                # list/json columns stored as text
                ef = r.get("error_flags")
                existing = db.get(OfferItemDB, r["uid"])
                if existing:
                    for k, v in vals.items():
                        setattr(existing, k, v)
                    existing.source_file_id = sf.id
                    if ef is not None:
                        existing.error_flags = _json.dumps(ef)
                    updated += 1
                else:
                    row = OfferItemDB(uid=r["uid"], job_id=sf.job_id,
                                      source_file_id=sf.id, **vals)
                    if ef is not None:
                        row.error_flags = _json.dumps(ef)
                    db.add(row)
                    sf.product_count = (sf.product_count or 0) + 1
                    written += 1
            except Exception as e:
                logger.warning("akay persist: row %s failed: %s", r.get("uid"), e)
                db.rollback()
                continue
            if i % batch == 0:
                db.commit()
        db.commit()
    finally:
        db.close()
    return {"written": written, "updated": updated,
            "containers": len(containers)}


def harvest_category_brands(category: str, *, include_alcohol: bool = False,
                            country: Optional[str] = None) -> List[str]:
    """Best-effort enumeration of the brands in a category.

    Akay caps every query at 250 results and exposes no facet list, so we union
    the brands seen across several reachable slices (base + duty + currency).
    This surfaces far more brands than the base 250, though not provably all.
    """
    client = AkayMCPClient()
    client.initialize()
    if include_alcohol and country:
        client.confirm_age_and_trade(country=country)
    slices = [{}, {"duty_status": "T1"}, {"duty_status": "T2"},
              {"currency": "EUR"}, {"currency": "USD"}, {"currency": "GBP"}]
    brands = set()
    for s in slices:
        for p in range(1, 11):
            try:
                pay = client.search_offers(page=p, page_size=25, category=category, **s)
            except AkayMCPError:
                break
            results = _extract_results(pay)
            if not results:
                break
            for o in results:
                b = o.get("brand")
                if b:
                    brands.add(b)
            if p >= (pay.get("pages") or 0):
                break
    return sorted(brands)


# ──────────────────────────── sync entry ──────────────────────────────────

def run_akay_sync(*, apply: bool = False, include_alcohol: bool = False,
                  country: Optional[str] = None, category: Optional[str] = None,
                  start_page: int = 1, pages_per_call: Optional[int] = None,
                  page_size: int = 100, max_offers: Optional[int] = None,
                  **filters) -> Dict[str, Any]:
    """Pull one slice of the Akay feed, map it, and (if apply) persist it.

    Chunkable for a large load: pass `category` + `start_page` + `pages_per_call`
    and loop on the returned `next_page` until `done`. `apply=False` is a dry run
    (counts only, no write). `include_alcohol=True` needs `country` (trade gate).
    """
    client = AkayMCPClient()
    init = client.initialize()
    srv = (init or {}).get("result", {}).get("serverInfo", {})
    if include_alcohol:
        if not country:
            raise AkayMCPError("include_alcohol=True requires a country for the trade/age gate")
        client.confirm_age_and_trade(country=country)
    if category:
        filters["category"] = category

    rows: List[Dict[str, Any]] = []
    page = start_page
    total_matches = None
    feed_date = None
    pages_seen = 0
    done = False
    while True:
        payload = client.search_offers(page=page, page_size=page_size, **filters)
        if total_matches is None:
            total_matches = payload.get("total_matches")
            feed_date = payload.get("feed_published_at")
        results = _extract_results(payload)
        for o in results:
            row = map_akay_offer(o)
            # Akay carries the category in the search filter, not on each offer —
            # stamp the human label (and backfill the slug) when syncing a category.
            if category and not row.get("category"):
                row["category"] = category
                if not row.get("category_slug"):
                    _slug = akay_category_slug(category, row.get("product_name"))
                    if _slug:
                        row["category_slug"] = _slug
            rows.append(row)
        pages_seen += 1
        pages_total = payload.get("pages") or 0
        if not results or page >= pages_total:
            done = True
            break
        page += 1
        if pages_per_call and pages_seen >= pages_per_call:
            break
        if max_offers and len(rows) >= max_offers:
            break

    firm = sum(1 for r in rows if not r.get("needs_manual_review"))
    out = {
        "server": f"{srv.get('name')} v{srv.get('version')}",
        "category": category, "start_page": start_page,
        "pages_pulled": pages_seen, "next_page": None if done else page,
        "done": done, "total_matches": total_matches, "feed_published_at": feed_date,
        "mapped": len(rows), "firm": firm, "flagged": len(rows) - firm,
        "include_alcohol": include_alcohol, "applied": apply, "written": 0, "updated": 0,
    }
    if not apply:
        out["note"] = "dry-run: nothing written (pass apply=true to persist)."
        return out
    res = persist_akay_offers(rows, feed_date=feed_date)
    out.update(res)
    return out
