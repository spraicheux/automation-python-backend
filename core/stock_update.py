"""Cross-message stock updates (Samuel 2026-12-10, FB1207 follow-up).

A later message can change what is buyable *without quoting a price* —
e.g. "The remaining 30 cases are now sold." On its own such a message has no
price and no reference, so the extractor produces no offer and the earlier
offer would otherwise stay live in Best Prices. This module links a
reference-less, price-less availability-DOWN update back to the supplier's most
recent active offer(s) and decides:

  • CONFIDENT  — a single active offer from that supplier matches the update on
                 product (and on quantity, when the update states one). The
                 matched offer is marked sold-out: quantity cleared, held for
                 review, excluded from active comparisons, price retained as
                 reference.
  • UNCERTAIN  — the update cannot be pinned to exactly one offer (quantity-only
                 match, several candidates, or weak product overlap). Every
                 plausible candidate is held for review and its price WITHHELD
                 from active comparisons until availability is confirmed. A
                 no-price message can change what we can buy, so the safe default
                 is to withhold, never to keep showing the old price.
  • NONE       — nothing from that supplier plausibly matches; the update itself
                 is surfaced for review rather than silently dropped.

Pure/deterministic: no DB, no LLM. The processor supplies candidate rows and
applies the decision.
"""
from __future__ import annotations

import re
from typing import Optional, List, Dict, Any, Tuple

from core.availability import classify_availability, UNAVAILABLE

CONFIDENT = "confident"
UNCERTAIN = "uncertain"
NONE = "none"

_UNIT_FAMILY = {
    "case": "case", "cases": "case", "cs": "case", "carton": "case", "cartons": "case",
    "bottle": "bottle", "bottles": "bottle", "btl": "bottle", "btls": "bottle",
    "unit": "bottle", "units": "bottle", "pc": "bottle", "pcs": "bottle",
    "piece": "bottle", "pieces": "bottle",
}
_QTY_RE = re.compile(
    r"\b(\d[\d,]*)\s+(cases?|cs|cartons?|bottles?|btls?|units?|pcs|pieces?)\b",
    re.IGNORECASE,
)

# Words that never identify a product — stripped before token matching.
_STOP = {
    "the", "a", "an", "of", "to", "for", "at", "in", "on", "and", "or", "is", "are",
    "was", "were", "has", "have", "had", "been", "be", "now", "all", "any", "no",
    "not", "we", "they", "these", "those", "this", "that", "it", "them", "our",
    "your", "with", "from", "by", "as", "please", "note", "update", "fyi",
    # availability / quantity vocabulary
    "remaining", "rest", "others", "other", "balance", "last", "final", "lot",
    "lots", "parcel", "stock", "sold", "gone", "taken", "booked", "reserved",
    "committed", "allocated", "available", "unavailable", "free", "left", "out",
    "longer", "withdrawn", "cancel", "cancelled", "order", "orders", "new",
    # units
    "case", "cases", "cs", "carton", "cartons", "bottle", "bottles", "btl", "btls",
    "unit", "units", "pc", "pcs", "piece", "pieces",
    # incoterms / delivery
    "exw", "dap", "ddp", "fob", "cif", "fca", "cpt", "delivery", "delivered",
    "ex", "works", "rotterdam", "bordeaux", "vilnius",
}
_WORD_RE = re.compile(r"[a-z][a-z'&-]{1,}", re.IGNORECASE)


def is_stock_down_update(text: Optional[str]) -> bool:
    """True when a message (that produced no priced offer) signals that stock
    has gone DOWN / away — sold out, now sold, withdrawn, all gone, …"""
    if not text:
        return False
    return classify_availability(text) == UNAVAILABLE


def _tokens(s: Optional[str]) -> set:
    if not s:
        return set()
    return {w.lower() for w in _WORD_RE.findall(s) if w.lower() not in _STOP and len(w) >= 3}


def product_hint(text: str) -> Dict[str, Any]:
    """Pull the product tokens and any stated quantity from an update message."""
    qty = None
    unit = None
    m = _QTY_RE.search(text or "")
    if m:
        try:
            qty = int(m.group(1).replace(",", ""))
        except ValueError:
            qty = None
        unit = _UNIT_FAMILY.get(m.group(2).lower())
    return {"tokens": _tokens(text), "quantity": qty, "unit": unit}


def _candidate_qty(c: Dict[str, Any], unit: Optional[str]) -> Optional[float]:
    if unit == "bottle":
        return c.get("quantity_bottles")
    # default to case quantity
    return c.get("quantity_case")


def decide_match(hint: Dict[str, Any],
                 candidates: List[Dict[str, Any]]) -> Tuple[str, List[Dict[str, Any]]]:
    """Decide how an update maps onto a supplier's active offers.

    candidates: dicts with uid, brand, product_name, quantity_case,
    quantity_bottles. Returns (decision, matched_rows)."""
    if not candidates:
        return NONE, []

    htok = hint.get("tokens") or set()
    hqty = hint.get("quantity")
    hunit = hint.get("unit")

    def qty_match(c) -> bool:
        if hqty is None:
            return False
        cq = _candidate_qty(c, hunit)
        return cq is not None and abs(float(cq) - hqty) < 0.5

    # ── product-token matching ──────────────────────────────────────────────
    scored = []
    for c in candidates:
        ctok = _tokens(f"{c.get('brand') or ''} {c.get('product_name') or ''}")
        overlap = len(htok & ctok)
        scored.append((overlap, qty_match(c), c))

    strong = [c for (ov, qm, c) in scored if ov >= 2 or (ov >= 1 and qm)]
    if len(strong) == 1:
        c = strong[0]
        # product pinned to one offer; confident when quantity agrees or none given
        if hqty is None or qty_match(c):
            return CONFIDENT, [c]
        return UNCERTAIN, [c]
    if len(strong) > 1:
        return UNCERTAIN, strong

    # ── quantity-only fallback (no usable product tokens) ───────────────────
    if hqty is not None:
        qcands = [c for (ov, qm, c) in scored if qm]
        if qcands:
            # quantity alone can coincide — never "confident", always withhold+review
            return UNCERTAIN, qcands

    return NONE, []
